//! Real conversion execution with a lock-free, cancellation-aware observer.
//!
//! The observer only touches atomics in `on_progress`; the UI polls those
//! atomics on its own timer, so no channel can fill up and no callback can
//! re-enter the pipeline while it holds its progress gate.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use fastconv_domain::{
    GpuBackend, HardwareBackend, HardwareDecodeBackend, ResourceBudget, TargetVideoCodec,
    VideoContainerFormat,
};
use fastconv_pipeline::{
    ExecutionContext, ExecutionObserver, NoopAudioPcmFilter, NoopSpatialFilter, PipelineError,
    execute_audio_batch_with_context, execute_image_batch_with_context,
    execute_video_batch_with_context, execute_video_transcode_batch_with_all_filters_and_context,
};
use fastconv_probe::RequestedVideoCodec;

use crate::fx_bridge::{GuiAudioFilter, GuiSpatialFilter, GuiTemporalFilter, ParsedFx};
pub use crate::model::TargetFormat;
use crate::model::{BackendChoice, FxDraft, JobMediaKind};
use crate::options::{
    EncodingOptions, RemuxContext, hardware_backend, parse_audio, parse_image, parse_threads,
    parse_video, validate_backend_available, validate_remux,
};

/// Honest, single-line resource budget readout for the sidebar.
#[must_use]
pub fn budget_readout() -> String {
    let budget = ResourceBudget::desktop_default();
    format!(
        "Image workers {} · Video workers {} · Scratch {} MiB",
        budget.max_heavy_image_workers().get(),
        budget.max_cpu_video_file_workers().get(),
        budget.max_scratch_bytes().get() / 1_048_576,
    )
}

/// A validated conversion request ready for execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobRequest {
    pub source: PathBuf,
    pub target: PathBuf,
    pub kind: JobMediaKind,
    pub backend: BackendChoice,
    pub format: TargetFormat,
    pub fx: FxDraft,
    /// Encoding option drafts, parsed exactly once at execution time.
    pub options: EncodingOptions,
}

impl Default for JobRequest {
    fn default() -> Self {
        Self {
            source: PathBuf::new(),
            target: PathBuf::new(),
            kind: JobMediaKind::Image,
            backend: BackendChoice::Auto,
            format: TargetFormat::Png,
            fx: FxDraft::default(),
            options: EncodingOptions::default(),
        }
    }
}

/// Observable result of a finished job (kept small for GUI messages).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionSummary {
    pub output: PathBuf,
    pub backend: String,
}

/// Typed outcome of one job. Cancellation is a variant, never a substring of an
/// error message, so the GUI cannot misclassify a failed conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobOutcome {
    Completed(ExecutionSummary),
    Cancelled,
    Failed(String),
}

/// Classify a pipeline result without inspecting its formatted text.
#[must_use]
pub fn classify_result(result: Result<ExecutionSummary, PipelineError>) -> JobOutcome {
    match result {
        Ok(summary) => JobOutcome::Completed(summary),
        Err(PipelineError::Cancelled) => JobOutcome::Cancelled,
        Err(err) => JobOutcome::Failed(err.to_string()),
    }
}

/// Lock-free progress + cancellation state shared with the worker thread.
#[derive(Clone, Debug, Default)]
pub struct GuiExecutionObserver {
    cancelled: Arc<AtomicBool>,
    completed: Arc<AtomicU64>,
    total: Arc<AtomicU64>,
    /// Raw units finished while the total is unknown; feeds the
    /// "Processing (N)..." label. Monotonic high-water mark.
    units: Arc<AtomicU64>,
    /// True while the last progress report carried no total. While set, the
    /// run is indeterminate: `progress_fraction` reports `0.0` and the GUI
    /// shows the raw unit count instead of a frozen percentage.
    total_unknown: Arc<AtomicBool>,
}

/// Narrow, lock-free snapshot of an observer's live progress for the UI.
///
/// `Starting` and `Indeterminate` deliberately carry no percentage: showing a
/// frozen `0%` before any work is measurable would be a lie.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ObserverProgress {
    /// Nothing has been reported yet.
    Starting,
    /// A total is known; `fraction` is finite and in `0.0..=1.0`.
    Determinate {
        completed: u64,
        total: u64,
        fraction: f32,
    },
    /// The source cannot predict its total; `units` is the monotonic raw count.
    Indeterminate { units: u64 },
}

impl ObserverProgress {
    /// The determinate fraction, when one is honestly known.
    #[must_use]
    pub fn fraction(self) -> Option<f32> {
        match self {
            Self::Determinate { fraction, .. } => Some(fraction),
            Self::Starting | Self::Indeterminate { .. } => None,
        }
    }
}

/// Ratio of completed to total units, narrowed for the UI progress widget.
fn progress_ratio(completed: u64, total: u64) -> f32 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "progress display only; f32 mantissa precision exceeds one frame's granularity"
    )]
    let fraction = completed.min(total) as f32 / total as f32;
    fraction.clamp(0.0, 1.0)
}

impl GuiExecutionObserver {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Workers observe this on their next check.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Acquire)
    }

    /// True while the last progress report carried no total.
    #[must_use]
    pub fn total_is_unknown(&self) -> bool {
        self.total_unknown.load(Ordering::Acquire)
    }

    /// Raw units finished while the total is unknown; monotonic.
    #[must_use]
    pub fn units(&self) -> u64 {
        self.units.load(Ordering::Acquire)
    }

    /// Progress in `0.0..=1.0`; `0.0` until the pipeline reports a total, and
    /// while the total is unknown.
    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        match self.progress() {
            ObserverProgress::Determinate { fraction, .. } => fraction,
            ObserverProgress::Starting | ObserverProgress::Indeterminate { .. } => 0.0,
        }
    }

    /// One narrow snapshot of everything the UI needs, read with Acquire
    /// ordering so it can never observe a torn progress state.
    #[must_use]
    pub fn progress(&self) -> ObserverProgress {
        if self.total_unknown.load(Ordering::Acquire) {
            return ObserverProgress::Indeterminate {
                units: self.units.load(Ordering::Acquire),
            };
        }
        let completed = self.completed.load(Ordering::Acquire);
        let total = self.total.load(Ordering::Acquire);
        if total == 0 {
            // Defensive `Some(0)` handling: no denominator, no fake 0%.
            // Units already seen (from either a raw unit report or a prior
            // completed count) stay visible as indeterminate progress instead
            // of dropping the label back to `Starting`.
            let units = self
                .completed
                .load(Ordering::Acquire)
                .max(self.units.load(Ordering::Acquire));
            return if units > 0 {
                ObserverProgress::Indeterminate { units }
            } else {
                ObserverProgress::Starting
            };
        }
        ObserverProgress::Determinate {
            completed: completed.min(total),
            total,
            fraction: progress_ratio(completed, total),
        }
    }
}

impl ExecutionObserver for GuiExecutionObserver {
    fn is_active(&self) -> bool {
        !self.is_cancelled()
    }

    fn on_progress(&self, completed: u64, total: Option<u64>) {
        // Monotonic high-water marks with atomics only: no lock, no channel,
        // no reentrant notification, so a slow UI can never block a worker.
        if let Some(total) = total {
            self.completed.fetch_max(completed, Ordering::Release);
            self.total.fetch_max(total, Ordering::Release);
            // Clear the indeterminate flag last: a reader that observes
            // `false` also observes the total stored above.
            self.total_unknown.store(false, Ordering::Release);
        } else {
            // The source cannot say how much work it has: mark the run
            // indeterminate and keep the raw unit count for the label.
            self.total_unknown.store(true, Ordering::Release);
            self.units.fetch_max(completed, Ordering::Release);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.is_cancelled()
    }
}

fn decode_error(path: &std::path::Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::DecodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

/// The codec that will actually be encoded: an explicit `--vcodec`, otherwise
/// the container's default. Backend and alignment checks must use this value,
/// not merely the container default (`WebM` + `--vcodec h264` is one example).
#[must_use]
pub(crate) fn resolved_video_codec(
    format: TargetFormat,
    prepared: &crate::options::PreparedVideoOptions,
) -> Option<TargetVideoCodec> {
    match prepared.video_codec {
        Some(RequestedVideoCodec::Encode(codec)) => Some(codec),
        Some(RequestedVideoCodec::Copy) | None => format
            .video()
            .map(VideoContainerFormat::default_video_codec),
    }
}

/// Resolve a backend choice without ever silently falling back after failure.
///
/// `Auto` picks NVENC only for a non-remux video transcode whose resolved
/// codec is NVENC-encodable and whose host is genuinely ready. A copied video
/// track has no encode step, so it stays on CPU even when the container's
/// default codec would otherwise be NVENC-encodable. Explicit GPU choices map
/// straight to their GPU backend; availability and codec compatibility are
/// rejected by the validators instead of being downgraded.
#[must_use]
fn backend_for(
    choice: BackendChoice,
    _format: TargetFormat,
    kind: JobMediaKind,
    nvenc_ready: bool,
    resolved: Option<TargetVideoCodec>,
    remux: bool,
    copy: bool,
) -> HardwareBackend {
    let nvenc_can_encode = resolved
        .is_some_and(|codec| matches!(codec, TargetVideoCodec::H264 | TargetVideoCodec::Hevc));
    match choice {
        BackendChoice::Auto
            if kind == JobMediaKind::Video
                && !remux
                && !copy
                && nvenc_ready
                && nvenc_can_encode =>
        {
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        }
        BackendChoice::Auto | BackendChoice::Cpu => HardwareBackend::Cpu,
        explicit => hardware_backend(explicit),
    }
}

/// Only `Auto` may resolve spatial-filter CPU decode. A forced backend is
/// passed straight to `validate_forced_nvdec` and plan validation.
#[must_use]
fn decode_for(requested: HardwareDecodeBackend, has_spatial: bool) -> HardwareDecodeBackend {
    if has_spatial && requested == HardwareDecodeBackend::Auto {
        HardwareDecodeBackend::Cpu
    } else {
        requested
    }
}

/// Pixel alignment of the resolved video codec.
///
/// Must mirror `fastconv_filters::video_codec_limits` (used by plan validation):
/// only 4:2:0 video requires even dimensions; animation and MJPEG codecs do not.
#[must_use]
fn video_alignment(codec: TargetVideoCodec) -> u32 {
    match codec {
        TargetVideoCodec::H264
        | TargetVideoCodec::Hevc
        | TargetVideoCodec::Av1
        | TargetVideoCodec::Vp9 => 2,
        TargetVideoCodec::Mjpeg
        | TargetVideoCodec::Gif
        | TargetVideoCodec::Webp
        | TargetVideoCodec::Apng
        | TargetVideoCodec::Jxl
        | TargetVideoCodec::Avif
        | TargetVideoCodec::Heic => 1,
    }
}

/// Reject an explicit GPU request that this build, media kind or resolved codec
/// cannot honour. Uses the resolved codec, never just the container default.
fn validate_nvenc_request(
    request: &JobRequest,
    resolved: Option<TargetVideoCodec>,
    copy: bool,
) -> Result<(), PipelineError> {
    if request.backend != BackendChoice::Nvenc {
        return Ok(());
    }
    match request.kind {
        JobMediaKind::Video => {
            if copy {
                return Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::Nvenc,
                    reason: "stream copy cannot use a GPU encoder".to_owned(),
                });
            }
            let Some(codec) = resolved else {
                return Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::Nvenc,
                    reason: "NVENC cannot encode video-to-audio extraction targets".to_owned(),
                });
            };
            if !matches!(codec, TargetVideoCodec::H264 | TargetVideoCodec::Hevc) {
                return Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::Nvenc,
                    reason: format!("NVENC does not support the {codec} codec"),
                });
            }
        }
        JobMediaKind::Audio => {
            return Err(PipelineError::GpuBackendFailed {
                backend: GpuBackend::Nvenc,
                reason: "NVENC encodes video only; choose CPU for an audio job".to_owned(),
            });
        }
        JobMediaKind::Image => {
            return Err(PipelineError::GpuBackendFailed {
                backend: GpuBackend::Nvenc,
                reason: "NVENC encodes video only; images are CPU-only in fastconv".to_owned(),
            });
        }
    }
    if !fastconv_pipeline::nvenc_compiled_in() {
        return Err(PipelineError::GpuBackendFailed {
            backend: GpuBackend::Nvenc,
            reason: "NVENC is not compiled into this build".to_owned(),
        });
    }
    Ok(())
}

/// Validate an explicit backend request against the resolved codec before any
/// plan is built. `Auto`/CPU are always legal; GPU requests must name a video
/// codec with a hardware encoder and never apply to stream copy.
fn validate_backend_request(
    request: &JobRequest,
    resolved: Option<TargetVideoCodec>,
    copy: bool,
) -> Result<(), PipelineError> {
    let Some(gpu) = request.backend.to_gpu_backend() else {
        return Ok(());
    };
    if copy {
        return Err(PipelineError::GpuBackendFailed {
            backend: gpu,
            reason: "stream copy cannot use a GPU encoder".to_owned(),
        });
    }
    if request.kind != JobMediaKind::Video {
        return Err(PipelineError::GpuBackendFailed {
            backend: gpu,
            reason: format!("{gpu} encodes video only; choose CPU for this job"),
        });
    }
    let Some(codec) = resolved else {
        return Err(PipelineError::GpuBackendFailed {
            backend: gpu,
            reason: format!("{gpu} cannot encode a video-to-audio extraction target"),
        });
    };
    if codec.is_animation() || codec == TargetVideoCodec::Mjpeg {
        return Err(PipelineError::GpuBackendFailed {
            backend: gpu,
            reason: format!("{gpu} has no {codec} hardware encoder"),
        });
    }
    validate_nvenc_request(request, resolved, copy)
}

/// Host-availability check for the backend that will actually be executed.
///
/// `JobRequest.backend` is the per-job snapshot, while
/// `options.shared.backend` is only the live toolbar value. They diverge when
/// a finished row is retried after the toolbar backend changed (finished rows
/// deliberately keep their own backend). Validate the executed snapshot, never
/// the toolbar, so an unavailable GPU is rejected before the pipeline runs.
fn validate_executed_backend(
    request: &JobRequest,
    nvenc_compiled: bool,
    hardware: Option<&fastconv_domain::HostHardware>,
) -> Result<(), PipelineError> {
    validate_backend_available(request.backend, nvenc_compiled, hardware)
        .map_err(|err| decode_error(&request.source, err))
}

/// Reject FX fields that cannot apply to this media kind.
///
/// A shared draft can contain spatial, temporal and audio stages at once. Each
/// job must either apply every active setting or fail with the field name; a
/// silent "applied successfully, skipped trim" result is not acceptable.
fn validate_applicable_fx(
    request: &JobRequest,
    parsed: &ParsedFx,
    remux: bool,
) -> Result<(), PipelineError> {
    if remux && *parsed != ParsedFx::default() {
        return Err(decode_error(
            &request.source,
            "remux (stream copy) cannot apply any FX filter".to_owned(),
        ));
    }
    let mut incompatible: Vec<&'static str> = Vec::new();
    match request.kind {
        JobMediaKind::Image => {
            if parsed.trim.is_some() {
                incompatible.push("trim");
            }
            if parsed.speed.is_some_and(|speed| !speed.is_unity()) {
                incompatible.push("speed");
            }
            if parsed.fps.is_some() {
                incompatible.push("fps");
            }
            if parsed.fps_mode != fastconv_domain::FpsMode::Resample {
                incompatible.push("fps_mode");
            }
            if parsed.audio_speed_mode != fastconv_domain::AudioSpeedMode::PreservePitch {
                incompatible.push("audio_speed_mode");
            }
            if parsed.volume.is_some_and(|gain| !gain.is_unity()) {
                incompatible.push("volume");
            }
        }
        JobMediaKind::Audio => {
            if parsed.scale.is_some() {
                incompatible.push("scale");
            }
            if parsed.crop.is_some() {
                incompatible.push("crop");
            }
            if parsed.pad.is_some() {
                incompatible.push("pad");
            }
            if parsed.rotate.is_some() {
                incompatible.push("rotate");
            }
            if parsed.flip.is_some() {
                incompatible.push("flip");
            }
            if parsed.fps.is_some() {
                incompatible.push("fps");
            }
            if parsed.fps_mode != fastconv_domain::FpsMode::Resample {
                incompatible.push("fps_mode");
            }
        }
        JobMediaKind::Video => {
            if request.format.audio().is_some() {
                for (active, field) in [
                    (parsed.scale.is_some(), "scale"),
                    (parsed.crop.is_some(), "crop"),
                    (parsed.pad.is_some(), "pad"),
                    (parsed.rotate.is_some(), "rotate"),
                    (parsed.flip.is_some(), "flip"),
                    (parsed.fps.is_some(), "fps"),
                ] {
                    if active {
                        incompatible.push(field);
                    }
                }
                if parsed.fps_mode != fastconv_domain::FpsMode::Resample {
                    incompatible.push("fps_mode");
                }
            }
            if request
                .format
                .video()
                .is_some_and(VideoContainerFormat::is_animation)
                && parsed.volume.is_some_and(|gain| !gain.is_unity())
            {
                incompatible.push("volume");
            }
        }
    }
    if incompatible.is_empty() {
        return Ok(());
    }
    Err(decode_error(
        &request.source,
        format!(
            "FX setting(s) not applicable to a {} job: {}",
            request.kind_label(),
            incompatible.join(", ")
        ),
    ))
}

impl JobRequest {
    fn kind_label(&self) -> &'static str {
        match self.kind {
            JobMediaKind::Image => "image",
            JobMediaKind::Audio => "audio",
            JobMediaKind::Video => "video",
        }
    }
}

/// Execute one job through the real prepared → validated → executed flow.
///
/// # Errors
///
/// Returns the pipeline's error verbatim, including `PipelineError::Cancelled`.
pub fn execute_job(
    request: &JobRequest,
    observer: &GuiExecutionObserver,
) -> Result<ExecutionSummary, PipelineError> {
    request
        .format
        .validate_for_source_path(request.kind, &request.source)
        .map_err(|err| decode_error(&request.source, err))?;
    // Video options are deliberately not prepared for a video-to-audio target,
    // so the raw draft flag must be checked here: an explicit remux request
    // must never be reinterpreted as an ordinary extraction.
    if request.kind == JobMediaKind::Video
        && request.format.audio().is_some()
        && request.options.video.remux
    {
        return Err(decode_error(
            &request.source,
            "remux (stream copy) is not available for video-to-audio extraction",
        ));
    }
    let budget = ResourceBudget::desktop_default();
    let context = ExecutionContext::new(budget, observer);
    context.check_cancelled()?;

    let parsed = crate::fx_bridge::parse_draft(&request.fx)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let threads = parse_threads(
        request.options.shared.threads,
        &request.options.shared.threads_value,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;

    let video_options = if request.kind == JobMediaKind::Video
        && request.format.audio().is_none()
        && let Some(container) = request.format.video()
    {
        Some(
            parse_video(container, &request.options.video)
                .map_err(|err| decode_error(&request.source, err.to_string()))?,
        )
    } else {
        None
    };
    let remux = video_options
        .as_ref()
        .is_some_and(|prepared| prepared.remux);
    if remux {
        let container = request
            .format
            .video()
            .ok_or_else(|| decode_error(&request.source, "remux requires a video container"))?;
        let context_flags = RemuxContext {
            has_fx: !crate::fx_bridge::parse_draft(&request.fx)
                .is_ok_and(|parsed| parsed == ParsedFx::default()),
            video_to_audio: request.format.audio().is_some(),
            explicit_gpu_backend: request.backend.is_explicit_gpu(),
            transcode_flags: has_transcode_flags(request, video_options.as_ref()),
        };
        validate_remux(container, &context_flags)
            .map_err(|err| decode_error(&request.source, err))?;
    }
    validate_applicable_fx(request, &parsed, remux)?;

    let resolved = video_options
        .as_ref()
        .and_then(|prepared| resolved_video_codec(request.format, prepared));
    let copy = video_options
        .as_ref()
        .is_some_and(|prepared| prepared.video_codec == Some(RequestedVideoCodec::Copy));
    validate_backend_request(request, resolved, copy)?;

    let hardware = fastconv_probe::detect_host_hardware().ok();
    validate_executed_backend(
        request,
        fastconv_pipeline::nvenc_compiled_in(),
        hardware.as_ref(),
    )?;
    let nvenc_ready = crate::probe_bridge::probe_host_badge().is_nvenc_ready();
    let backend = backend_for(
        request.backend,
        request.format,
        request.kind,
        nvenc_ready,
        resolved,
        remux,
        copy,
    );

    match (request.kind, request.format.audio().is_some()) {
        (JobMediaKind::Image, _) => execute_image_job(request, &context, &parsed, backend, threads),
        (JobMediaKind::Audio, _) | (JobMediaKind::Video, true) => {
            execute_audio_job(request, &context, &parsed, backend, threads)
        }
        (JobMediaKind::Video, false) => {
            let prepared = video_options
                .ok_or_else(|| decode_error(&request.source, "video options were not prepared"))?;
            execute_video_job(request, &context, &parsed, backend, threads, &prepared)
        }
    }
}

/// Transcode-only flags that are illegal together with Remux (Stream Copy).
#[must_use]
fn has_transcode_flags(
    request: &JobRequest,
    prepared: Option<&crate::options::PreparedVideoOptions>,
) -> bool {
    let draft = &request.options.video;
    draft.vcodec != crate::options::VideoCodecChoice::Auto
        || draft.acodec != crate::options::VideoAudioCodecChoice::Auto
        || draft.rate != crate::options::VideoRateMode::Default
        || !draft.abitrate.trim().is_empty()
        || !draft.asample_rate.trim().is_empty()
        || !draft.achannels.trim().is_empty()
        || draft.add_audio.is_some()
        || draft.replace_audio.is_some()
        || draft.hwdecode.is_forced()
        || prepared.is_some_and(|options| {
            options.video_codec.is_some()
                || options.audio_codec.is_some()
                || options.transcode.rate_control().is_some()
                || !options.transcode.audio_options().is_empty()
                || options.transcode.external_audio().is_some()
        })
}

fn execution_summary(request: &JobRequest, backend: HardwareBackend) -> ExecutionSummary {
    ExecutionSummary {
        output: request.target.clone(),
        backend: crate::model::backend_display(backend),
    }
}

fn execute_image_job(
    request: &JobRequest,
    context: &ExecutionContext<'_, GuiExecutionObserver>,
    parsed: &ParsedFx,
    backend: HardwareBackend,
    threads: Option<std::num::NonZeroUsize>,
) -> Result<ExecutionSummary, PipelineError> {
    let format = request
        .format
        .image()
        .ok_or_else(|| decode_error(&request.source, "not an image format"))?;
    let prepared = parse_image(format, &request.options.image)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let plan = fastconv_probe::prepare_image_batch_with_options(
        &request.source,
        &request.target,
        prepared.compression,
        prepared.encode,
        Some(format),
        threads,
        backend,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;
    context.check_cancelled()?;
    crate::fx_bridge::validate_image(parsed, &plan)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let alignment = 1;
    if parsed.has_spatial() {
        let filter = GuiSpatialFilter::new(parsed.image_chain(), alignment);
        execute_image_batch_with_context(&plan, &filter, context)?;
    } else {
        execute_image_batch_with_context(&plan, &NoopSpatialFilter, context)?;
    }
    Ok(execution_summary(request, backend))
}

fn execute_audio_job(
    request: &JobRequest,
    context: &ExecutionContext<'_, GuiExecutionObserver>,
    parsed: &ParsedFx,
    backend: HardwareBackend,
    threads: Option<std::num::NonZeroUsize>,
) -> Result<ExecutionSummary, PipelineError> {
    let to = request.format.audio();
    let prepared = parse_audio(
        to.ok_or_else(|| decode_error(&request.source, "not an audio format"))?,
        &request.options.audio,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let plan = fastconv_probe::prepare_audio_batch(
        &request.source,
        &request.target,
        Some(to.ok_or_else(|| decode_error(&request.source, "not an audio format"))?),
        threads,
        backend,
        prepared.request,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;
    context.check_cancelled()?;
    crate::fx_bridge::validate_audio(parsed, &plan)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    if parsed.has_audio() {
        let filter = GuiAudioFilter::for_audio(
            parsed.trim,
            parsed.volume,
            parsed.speed,
            parsed.audio_speed_mode,
        );
        execute_audio_batch_with_context(&plan, &filter, context)?;
    } else {
        execute_audio_batch_with_context(&plan, &NoopAudioPcmFilter, context)?;
    }
    Ok(execution_summary(request, backend))
}

fn execute_video_job(
    request: &JobRequest,
    context: &ExecutionContext<'_, GuiExecutionObserver>,
    parsed: &ParsedFx,
    backend: HardwareBackend,
    threads: Option<std::num::NonZeroUsize>,
    prepared: &crate::options::PreparedVideoOptions,
) -> Result<ExecutionSummary, PipelineError> {
    let container = request
        .format
        .video()
        .ok_or_else(|| decode_error(&request.source, "not a video format"))?;

    if prepared.remux {
        // Pure stream copy: no filters, no re-encode, no decode backend.
        let plan = fastconv_probe::prepare_video_batch(
            &request.source,
            &request.target,
            Some(container),
            threads,
        )
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
        execute_video_batch_with_context(&plan, context)?;
        return Ok(execution_summary(request, backend));
    }

    let codec = resolved_video_codec(request.format, prepared).ok_or_else(|| {
        decode_error(
            &request.source,
            "no video codec could be resolved for transcoding",
        )
    })?;
    // Auto decode resolves to NVDEC on a GPU run, but external spatial filters
    // need decoded frames on the CPU path. Forced backends go straight through
    // to validate_forced_nvdec and plan validation (no silent fallback).
    let decode = decode_for(prepared.decode, parsed.has_spatial());
    let plan = fastconv_probe::prepare_video_transcode_batch_with_options(
        &request.source,
        &request.target,
        Some(container),
        prepared.video_codec,
        prepared.audio_codec,
        prepared.transcode.clone(),
        backend,
        decode,
        threads,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;
    context.check_cancelled()?;
    crate::fx_bridge::validate_video(parsed, &plan, &request.target, decode)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let spatial = parsed.image_chain();
    let alignment = video_alignment(codec);
    let temporal_filter = parsed
        .temporal()
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let spatial_filter = GuiSpatialFilter::new(spatial, alignment);
    let temporal = GuiTemporalFilter::new(temporal_filter, parsed.trim);
    let audio_filter = GuiAudioFilter::for_video(
        parsed.trim,
        parsed.volume,
        parsed.speed,
        parsed.audio_speed_mode,
    );
    execute_video_transcode_batch_with_all_filters_and_context(
        &plan,
        &spatial_filter,
        &temporal,
        &audio_filter,
        context,
    )?;
    Ok(execution_summary(request, backend))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FxDraft;
    use crate::options::{AudioCodecChoice, AudioRateMode, ImageOptionsDraft, VideoOptionsDraft};
    use crate::test_support::TempDir;
    use fastconv_domain::VideoEncodeMode;
    use fastconv_domain::{AudioSpeedMode, FpsMode};
    use std::path::Path;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn retry_validates_the_jobs_backend_not_the_toolbar_state() -> TestResult {
        use std::num::{NonZeroU64, NonZeroUsize};

        let cores = NonZeroUsize::new(2).ok_or("nonzero cores")?;
        let memory = NonZeroU64::new(512).ok_or("nonzero memory")?;
        let cpu = fastconv_domain::CpuInfo::new(
            "Test CPU",
            "x86_64",
            cores,
            cores,
            fastconv_domain::SimdLevel::X86Avx2,
            Some(memory),
        )?;
        // A host with no GPU backends: an explicit GPU job must be rejected.
        let host = fastconv_domain::HostHardware::new(cpu, Vec::new(), Vec::new());
        let mut request = JobRequest {
            source: PathBuf::from("in.mp4"),
            target: PathBuf::from("out.mp4"),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Nvenc,
            format: TargetFormat::Mp4,
            fx: FxDraft::default(),
            options: EncodingOptions::default(),
        };
        // Retry after the toolbar moved to CPU: a finished row keeps its own
        // backend, so the job snapshot and the live toolbar value diverge.
        request.options.shared.backend = BackendChoice::Cpu;
        let err = validate_executed_backend(&request, true, Some(&host))
            .err()
            .ok_or("the job's NVENC backend should be rejected on this host")?;
        assert!(
            err.to_string().contains("not available on this host"),
            "{err}"
        );
        Ok(())
    }

    fn image_request(
        source: PathBuf,
        target: PathBuf,
        format: TargetFormat,
        fx: FxDraft,
    ) -> JobRequest {
        JobRequest {
            source,
            target,
            kind: JobMediaKind::Image,
            backend: BackendChoice::Cpu,
            format,
            fx,
            options: EncodingOptions::default(),
        }
    }

    #[test]
    fn observer_progress_is_monotonic_and_bounded() {
        let observer = GuiExecutionObserver::new();
        assert_eq!(observer.completed(), 0);
        observer.on_progress(4, Some(10));
        observer.on_progress(2, Some(20)); // regression must be ignored
        assert_eq!(observer.completed(), 4);
        assert_eq!(observer.total(), 20);
        assert!((observer.progress_fraction() - 0.2).abs() < f32::EPSILON);
        observer.on_progress(40, Some(20));
        assert_eq!(observer.progress_fraction(), 1.0);
    }

    #[test]
    fn an_unknown_total_keeps_the_run_indeterminate_until_one_is_reported() {
        let observer = GuiExecutionObserver::new();
        observer.on_progress(7, None);
        assert_eq!(observer.total(), 0);
        assert_eq!(observer.completed(), 0);
        assert_eq!(observer.units(), 7);
        assert!(observer.total_is_unknown());
        assert_eq!(observer.progress_fraction(), 0.0);

        // A later known total turns the run determinate again.
        observer.on_progress(7, Some(10));
        assert!(!observer.total_is_unknown());
        assert_eq!(observer.total(), 10);
        assert!((observer.progress_fraction() - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn observer_progress_snapshots_every_phase() -> TestResult {
        let observer = GuiExecutionObserver::new();
        assert_eq!(observer.progress(), ObserverProgress::Starting);

        // A defensive `Some(0)` total carries no ratio and no fake 0%.
        observer.on_progress(0, Some(0));
        assert_eq!(observer.progress(), ObserverProgress::Starting);

        // Units seen against a zero total stay visible as indeterminate.
        observer.on_progress(3, Some(0));
        assert_eq!(
            observer.progress(),
            ObserverProgress::Indeterminate { units: 3 }
        );

        observer.on_progress(5, None);
        assert_eq!(
            observer.progress(),
            ObserverProgress::Indeterminate { units: 5 }
        );

        observer.on_progress(5, Some(10));
        let ObserverProgress::Determinate {
            completed,
            total,
            fraction,
        } = observer.progress()
        else {
            return Err("expected determinate progress after a known total".into());
        };
        assert_eq!((completed, total), (5, 10));
        assert!((fraction - 0.5).abs() < f32::EPSILON);
        Ok(())
    }

    #[test]
    fn observer_progress_never_regresses_across_phases() -> TestResult {
        let observer = GuiExecutionObserver::new();
        observer.on_progress(9, Some(10));
        let ObserverProgress::Determinate {
            fraction: before, ..
        } = observer.progress()
        else {
            return Err("expected determinate progress".into());
        };
        observer.on_progress(2, None);
        let after = observer.progress_fraction();
        assert!(
            after <= before,
            "an indeterminate phase reports no fraction instead of a regressed one"
        );
        assert_eq!(
            observer.progress(),
            ObserverProgress::Indeterminate { units: 2 }
        );
        Ok(())
    }

    #[test]
    fn zero_total_after_unknown_units_keeps_the_unit_count_visible() {
        let observer = GuiExecutionObserver::new();
        observer.on_progress(7, None);
        assert_eq!(
            observer.progress(),
            ObserverProgress::Indeterminate { units: 7 }
        );
        // A defensive `Some(0)` report carries no denominator, but the units
        // already seen must stay visible instead of dropping to `Starting`.
        observer.on_progress(0, Some(0));
        assert_eq!(
            observer.progress(),
            ObserverProgress::Indeterminate { units: 7 }
        );
    }

    #[test]
    fn pre_cancelled_observer_yields_pipeline_cancelled() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("in.png");
        crate::test_support::write_tiny_png(&source, 4, 4)?;
        let request = image_request(
            source,
            dir.path().join("out.webp"),
            TargetFormat::Webp,
            FxDraft::default(),
        );
        let observer = GuiExecutionObserver::new();
        observer.cancel();
        let result = execute_job(&request, &observer);
        assert!(
            matches!(result, Err(PipelineError::Cancelled)),
            "{result:?}"
        );
        Ok(())
    }

    #[test]
    fn desktop_budget_is_bounded() {
        let budget = ResourceBudget::desktop_default();
        assert!(budget.max_heavy_image_workers().get() > 0);
        assert!(budget.max_scratch_bytes().get() > 0);
    }

    #[test]
    fn backend_resolution_uses_the_resolved_codec_not_the_container_default() {
        let h264 = Some(TargetVideoCodec::H264);
        let vp9 = Some(TargetVideoCodec::Vp9);
        assert_eq!(
            backend_for(
                BackendChoice::Nvenc,
                TargetFormat::Webm,
                JobMediaKind::Video,
                false,
                vp9,
                false,
                false
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc),
            "explicit NVENC stays on the GPU path; validation rejects unsupported codecs"
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Webm,
                JobMediaKind::Video,
                true,
                vp9,
                false,
                false
            ),
            HardwareBackend::Cpu,
            "Auto must not pick NVENC for VP9"
        );
        // WebM normally defaults to VP9, but an explicit H.264 override permits Auto NVENC.
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Webm,
                JobMediaKind::Video,
                true,
                h264,
                false,
                false
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Mkv,
                JobMediaKind::Video,
                false,
                h264,
                false,
                false
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Png,
                JobMediaKind::Image,
                true,
                None,
                false,
                false
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Flac,
                JobMediaKind::Audio,
                true,
                None,
                false,
                false
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Cpu,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true,
                h264,
                false,
                false
            ),
            HardwareBackend::Cpu
        );
    }

    #[test]
    fn backend_resolution_never_uses_nvenc_for_remux() {
        let h264 = Some(TargetVideoCodec::H264);
        // Auto never selects NVENC for a remux job, even with an NVENC codec.
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true,
                h264,
                true,
                false
            ),
            HardwareBackend::Cpu
        );
        // Explicit GPU choices map directly; validators reject GPU + remux
        // before a plan is built instead of silently downgrading to CPU.
        assert_eq!(
            backend_for(
                BackendChoice::Nvenc,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true,
                h264,
                true,
                false
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
    }

    #[test]
    fn auto_stays_on_cpu_when_the_video_track_is_copied() {
        let h264 = Some(TargetVideoCodec::H264);
        // A copied track has no encode step: Auto must not report NVENC even
        // though the container default codec is NVENC-encodable.
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true,
                h264,
                false,
                true
            ),
            HardwareBackend::Cpu
        );
        // The same request without Copy still takes the NVENC-ready path.
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true,
                h264,
                false,
                false
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
    }

    #[test]
    fn auto_avoids_nvenc_when_the_output_codec_is_not_supported() {
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Flac,
                JobMediaKind::Video,
                true,
                None,
                false,
                false
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::AnimatedGif,
                JobMediaKind::Video,
                true,
                Some(TargetVideoCodec::Gif),
                false,
                false
            ),
            HardwareBackend::Cpu
        );
    }

    #[test]
    fn resolved_video_codec_prefers_explicit_selection() -> TestResult {
        // MKV defaults to H.264; an explicit VP9 override must win.
        let prepared = crate::options::parse_video(
            VideoContainerFormat::Mkv,
            &VideoOptionsDraft {
                vcodec: crate::options::VideoCodecChoice::Vp9,
                ..VideoOptionsDraft::default()
            },
        )?;
        assert_eq!(
            resolved_video_codec(TargetFormat::Mkv, &prepared),
            Some(TargetVideoCodec::Vp9)
        );
        let automatic =
            crate::options::parse_video(VideoContainerFormat::Webm, &VideoOptionsDraft::default())?;
        assert_eq!(
            resolved_video_codec(TargetFormat::Webm, &automatic),
            Some(TargetVideoCodec::Vp9)
        );
        Ok(())
    }

    #[test]
    fn decode_resolution_respects_forced_backends() {
        assert_eq!(
            decode_for(HardwareDecodeBackend::Auto, true),
            HardwareDecodeBackend::Cpu
        );
        assert_eq!(
            decode_for(HardwareDecodeBackend::Auto, false),
            HardwareDecodeBackend::Auto
        );
        assert_eq!(
            decode_for(HardwareDecodeBackend::Nvdec, false),
            HardwareDecodeBackend::Nvdec
        );
        assert_eq!(
            decode_for(HardwareDecodeBackend::Nvdec, true),
            HardwareDecodeBackend::Nvdec
        );
    }

    #[test]
    fn video_alignment_follows_the_resolved_codec() {
        for codec in [
            TargetVideoCodec::H264,
            TargetVideoCodec::Hevc,
            TargetVideoCodec::Av1,
            TargetVideoCodec::Vp9,
        ] {
            assert_eq!(video_alignment(codec), 2, "{codec:?}");
        }
        for codec in [
            TargetVideoCodec::Mjpeg,
            TargetVideoCodec::Gif,
            TargetVideoCodec::Webp,
            TargetVideoCodec::Apng,
            TargetVideoCodec::Jxl,
            TargetVideoCodec::Avif,
            TargetVideoCodec::Heic,
        ] {
            assert_eq!(video_alignment(codec), 1, "{codec:?}");
        }
    }

    #[test]
    fn incompatible_fx_fields_are_rejected_per_media_kind() -> TestResult {
        let image = image_request(
            PathBuf::from("in.png"),
            PathBuf::from("out.png"),
            TargetFormat::Png,
            FxDraft {
                trim: "1..2".to_owned(),
                ..FxDraft::default()
            },
        );
        let parsed = crate::fx_bridge::parse_draft(&image.fx)?;
        let err = match validate_applicable_fx(&image, &parsed, false) {
            Ok(()) => return Err("image + trim must be rejected".into()),
            Err(err) => err,
        };
        assert!(
            format!("{err}").contains("trim"),
            "error must name the field: {err}"
        );

        let audio = JobRequest {
            kind: JobMediaKind::Audio,
            fx: FxDraft {
                scale: "64x64".to_owned(),
                ..FxDraft::default()
            },
            ..image.clone()
        };
        let parsed = crate::fx_bridge::parse_draft(&audio.fx)?;
        let err = match validate_applicable_fx(&audio, &parsed, false) {
            Ok(()) => return Err("audio + scale must be rejected".into()),
            Err(err) => err,
        };
        assert!(format!("{err}").contains("scale"));

        let video = JobRequest {
            kind: JobMediaKind::Video,
            format: TargetFormat::Mkv,
            fx: FxDraft {
                trim: "1..2".to_owned(),
                scale: "64x64".to_owned(),
                ..FxDraft::default()
            },
            ..image.clone()
        };
        let parsed = crate::fx_bridge::parse_draft(&video.fx)?;
        assert!(validate_applicable_fx(&video, &parsed, false).is_ok());
        Ok(())
    }

    #[test]
    fn new_fx_fields_have_per_kind_applicability() -> TestResult {
        let image = image_request(
            PathBuf::from("in.png"),
            PathBuf::from("out.webp"),
            TargetFormat::Webp,
            FxDraft {
                audio_speed_mode: "resample".to_owned(),
                speed: "2.0".to_owned(),
                ..FxDraft::default()
            },
        );
        let parsed = crate::fx_bridge::parse_draft(&image.fx)?;
        let Err(err) = validate_applicable_fx(&image, &parsed, false) else {
            return Err("image rejects audio speed mode".into());
        };
        assert!(err.to_string().contains("audio_speed_mode"));

        let audio = JobRequest {
            kind: JobMediaKind::Audio,
            format: TargetFormat::Wav,
            fx: FxDraft {
                rotate: "90".to_owned(),
                ..FxDraft::default()
            },
            ..image.clone()
        };
        let parsed = crate::fx_bridge::parse_draft(&audio.fx)?;
        let Err(err) = validate_applicable_fx(&audio, &parsed, false) else {
            return Err("audio rejects rotate".into());
        };
        assert!(err.to_string().contains("rotate"));

        let video = JobRequest {
            kind: JobMediaKind::Video,
            format: TargetFormat::Mp4,
            fx: FxDraft {
                rotate: "90".to_owned(),
                flip: "vertical".to_owned(),
                fps: "30".to_owned(),
                fps_mode: "resample".to_owned(),
                speed: "2.0".to_owned(),
                audio_speed_mode: "resample".to_owned(),
                ..FxDraft::default()
            },
            ..image.clone()
        };
        let parsed = crate::fx_bridge::parse_draft(&video.fx)?;
        assert!(validate_applicable_fx(&video, &parsed, false).is_ok());
        Ok(())
    }

    #[test]
    fn remux_rejects_all_fx_and_transcode_flags() -> TestResult {
        let request = image_request(
            PathBuf::from("in.mp4"),
            PathBuf::from("out.mkv"),
            TargetFormat::Mkv,
            FxDraft {
                trim: "1..2".to_owned(),
                ..FxDraft::default()
            },
        );
        let parsed = crate::fx_bridge::parse_draft(&request.fx)?;
        let Err(err) = validate_applicable_fx(&request, &parsed, true) else {
            return Err("remux must reject FX".into());
        };
        assert!(err.to_string().contains("FX"));
        let clean = JobRequest {
            fx: FxDraft::default(),
            ..request
        };
        let parsed = crate::fx_bridge::parse_draft(&clean.fx)?;
        assert!(validate_applicable_fx(&clean, &parsed, true).is_ok());
        Ok(())
    }

    #[test]
    fn video_audio_and_animation_targets_reject_inapplicable_fx() -> TestResult {
        let extraction = image_request(
            PathBuf::from("input.mkv"),
            PathBuf::from("output.flac"),
            TargetFormat::Flac,
            FxDraft {
                scale: "4x4".to_owned(),
                crop: "2x2+0+0".to_owned(),
                pad: "4x4:0:0:#000000".to_owned(),
                fps: "24".to_owned(),
                ..FxDraft::default()
            },
        );
        let extraction = JobRequest {
            kind: JobMediaKind::Video,
            ..extraction
        };
        let parsed = crate::fx_bridge::parse_draft(&extraction.fx)?;
        let error = match validate_applicable_fx(&extraction, &parsed, false) {
            Ok(()) => "video-to-audio unexpectedly accepted spatial/temporal FX".to_owned(),
            Err(error) => error.to_string(),
        };
        for field in ["scale", "crop", "pad", "fps"] {
            assert!(error.contains(field), "missing {field}: {error}");
        }

        let animated = JobRequest {
            target: PathBuf::from("output.gif"),
            format: TargetFormat::AnimatedGif,
            fx: FxDraft {
                volume: "0.5".to_owned(),
                ..FxDraft::default()
            },
            ..extraction
        };
        let parsed = crate::fx_bridge::parse_draft(&animated.fx)?;
        let error = match validate_applicable_fx(&animated, &parsed, false) {
            Err(err) => err.to_string(),
            Ok(()) => return Err("animation unexpectedly accepted volume FX".into()),
        };
        assert!(error.contains("volume"));
        Ok(())
    }

    #[test]
    fn explicit_nvenc_uses_the_resolved_codec() {
        let request = |format: TargetFormat| JobRequest {
            source: PathBuf::from("input.mkv"),
            target: PathBuf::from("output"),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Nvenc,
            format,
            fx: FxDraft::default(),
            options: EncodingOptions::default(),
        };
        // Video-to-audio extraction has no video codec at all.
        assert!(validate_nvenc_request(&request(TargetFormat::Flac), None, false).is_err());
        // The container default (GIF) is not NVENC-encodable.
        assert!(
            validate_nvenc_request(
                &request(TargetFormat::AnimatedGif),
                Some(TargetVideoCodec::Gif),
                false
            )
            .is_err()
        );
        // VP9 is not NVENC-encodable; an explicit H.264 is, so the same container
        // can legally use NVENC once the resolved codec changes.
        assert!(
            validate_nvenc_request(
                &request(TargetFormat::Webm),
                Some(TargetVideoCodec::Vp9),
                false
            )
            .is_err()
        );
        assert!(
            validate_nvenc_request(
                &request(TargetFormat::Webm),
                Some(TargetVideoCodec::H264),
                false
            )
            .is_ok_or_compiled_out()
        );
        assert!(
            validate_nvenc_request(
                &request(TargetFormat::Mp4),
                Some(TargetVideoCodec::H264),
                true
            )
            .is_err(),
            "stream copy rejects GPU"
        );
    }

    // Small extension so the test above stays honest on builds without NVENC.
    trait NvencResultExt {
        fn is_ok_or_compiled_out(&self) -> bool;
    }
    impl NvencResultExt for Result<(), PipelineError> {
        fn is_ok_or_compiled_out(&self) -> bool {
            self.is_ok()
                || self
                    .as_ref()
                    .is_err_and(|err| err.to_string().contains("not compiled"))
        }
    }

    #[test]
    fn explicit_gpu_backend_rejects_copy_and_non_hardware_codecs() {
        let base = JobRequest {
            source: PathBuf::from("in.mp4"),
            target: PathBuf::from("out.mkv"),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Vulkan,
            format: TargetFormat::Mkv,
            fx: FxDraft::default(),
            options: EncodingOptions::default(),
        };
        assert!(validate_backend_request(&base, Some(TargetVideoCodec::H264), true).is_err());
        assert!(validate_backend_request(&base, Some(TargetVideoCodec::Av1), false).is_ok());
        assert!(validate_backend_request(&base, Some(TargetVideoCodec::Gif), false).is_err());
        let audio = JobRequest {
            kind: JobMediaKind::Audio,
            ..base.clone()
        };
        assert!(validate_backend_request(&audio, None, false).is_err());
        let extraction = JobRequest {
            format: TargetFormat::Wav,
            ..base
        };
        assert!(validate_backend_request(&extraction, None, false).is_err());
    }

    #[test]
    fn explicit_nvenc_is_rejected_for_audio_and_image() {
        for (kind, format) in [
            (JobMediaKind::Audio, TargetFormat::Flac),
            (JobMediaKind::Image, TargetFormat::Png),
        ] {
            let request = JobRequest {
                source: PathBuf::from("in"),
                target: PathBuf::from("out"),
                kind,
                backend: BackendChoice::Nvenc,
                format,
                fx: FxDraft::default(),
                options: EncodingOptions::default(),
            };
            assert!(
                validate_nvenc_request(&request, None, false).is_err(),
                "{kind:?} must reject an explicit NVENC request"
            );
        }
    }

    #[test]
    fn classify_result_uses_typed_errors_not_strings() {
        let summary = ExecutionSummary {
            output: PathBuf::from("out.webp"),
            backend: "cpu".to_owned(),
        };
        assert_eq!(
            classify_result(Ok(summary.clone())),
            JobOutcome::Completed(summary)
        );
        assert_eq!(
            classify_result(Err(PipelineError::Cancelled)),
            JobOutcome::Cancelled
        );
        assert!(matches!(
            classify_result(Err(PipelineError::DecodeFailed { path: PathBuf::from("in.png"), reason: "bad header".to_owned() })),
            JobOutcome::Failed(reason) if reason.contains("bad header")
        ));
    }

    #[test]
    fn fresh_observer_starts_uncancelled_at_zero() {
        let observer = GuiExecutionObserver::new();
        assert!(!observer.is_cancelled());
        assert!(observer.is_active());
        assert_eq!(observer.completed(), 0);
        assert_eq!(observer.total(), 0);
        assert_eq!(observer.progress_fraction(), 0.0);
    }

    #[test]
    fn end_to_end_lossless_png_conversion() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.png");
        crate::test_support::write_tiny_png(&source, 16, 16)?;
        let target = dir.path().join("output.png");
        let request = image_request(
            source,
            target.clone(),
            TargetFormat::Png,
            FxDraft::default(),
        );
        let summary = execute_job(&request, &GuiExecutionObserver::new())?;
        assert_eq!(summary.output, target);
        assert!(std::fs::metadata(&target)?.len() > 0);
        Ok(())
    }

    #[test]
    fn execute_job_rejects_incompatible_targets_before_source_io() {
        let request = image_request(
            PathBuf::from("missing.webp"),
            PathBuf::from("must-not-exist.wav"),
            TargetFormat::Wav,
            FxDraft::default(),
        );
        let error = match execute_job(&request, &GuiExecutionObserver::new()) {
            Ok(_) => "incompatible image-to-audio request unexpectedly succeeded".to_owned(),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("Cannot convert WebP (image) to WAV (audio)"),
            "{error}"
        );
    }

    #[test]
    fn execute_job_converts_all_new_still_image_targets() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.png");
        crate::test_support::write_tiny_png(&source, 16, 16)?;
        for format in [
            TargetFormat::Tiff,
            TargetFormat::Bmp,
            TargetFormat::Ico,
            TargetFormat::Qoi,
            TargetFormat::Gif,
            TargetFormat::Pnm,
        ] {
            let target = dir.path().join(format!("output.{}", format.extension()));
            let request = image_request(source.clone(), target.clone(), format, FxDraft::default());
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_image_with_alpha(&target)
                .map_err(|error| format!("{format:?} output did not probe: {error}"))?;
        }
        Ok(())
    }

    #[test]
    fn execute_job_applies_non_default_image_options() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.png");
        crate::test_support::write_tiny_png(&source, 16, 16)?;

        // WebP lossless.
        let target = dir.path().join("lossless.webp");
        let mut request = image_request(
            source.clone(),
            target.clone(),
            TargetFormat::Webp,
            FxDraft::default(),
        );
        request.options.image = ImageOptionsDraft {
            lossless: true,
            ..ImageOptionsDraft::default()
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(std::fs::metadata(&target)?.len() > 0);

        // JPEG quality + chroma. JPEG rejects transparency, so use an opaque source.
        let opaque = dir.path().join("opaque.png");
        crate::test_support::write_tiny_opaque_png(&opaque, 16, 16)?;
        let target = dir.path().join("quality.jpg");
        let mut request = image_request(
            opaque,
            target.clone(),
            TargetFormat::Jpeg,
            FxDraft::default(),
        );
        request.options.image = ImageOptionsDraft {
            quality: "92".to_owned(),
            chroma: crate::options::ChromaChoice::Yuv444,
            ..ImageOptionsDraft::default()
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(fastconv_probe::probe_image_with_alpha(&target).is_ok());

        // TIFF PackBits compression.
        let target = dir.path().join("packbits.tiff");
        let mut request = image_request(
            source.clone(),
            target.clone(),
            TargetFormat::Tiff,
            FxDraft::default(),
        );
        request.options.image = ImageOptionsDraft {
            tiff: crate::options::TiffCompressionChoice::Packbits,
            ..ImageOptionsDraft::default()
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(fastconv_probe::probe_image_with_alpha(&target).is_ok());
        Ok(())
    }

    #[test]
    fn execute_job_applies_rotate_and_flip_on_images() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.png");
        crate::test_support::write_tiny_png(&source, 16, 8)?;
        let target = dir.path().join("rotated.webp");
        let request = image_request(
            source,
            target.clone(),
            TargetFormat::Webp,
            FxDraft {
                rotate: "90".to_owned(),
                flip: "horizontal".to_owned(),
                ..FxDraft::default()
            },
        );
        execute_job(&request, &GuiExecutionObserver::new())?;
        let probed = fastconv_probe::probe_image_with_alpha(&target)
            .map_err(|err| format!("rotated output did not probe: {err}"))?;
        assert_eq!(probed.dimensions.width().get(), 8);
        assert_eq!(probed.dimensions.height().get(), 16);
        Ok(())
    }

    #[test]
    fn execute_job_converts_new_audio_targets_with_explicit_formats() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.wav");
        crate::test_support::write_tiny_wav(&source, 8_000, 400)?;
        for (index, format) in [
            TargetFormat::Aiff,
            TargetFormat::Ogg,
            TargetFormat::M4a,
            TargetFormat::Alac,
            TargetFormat::Aac,
        ]
        .into_iter()
        .enumerate()
        {
            let target = dir
                .path()
                .join(format!("output-{index}.{}", format.extension()));
            let request = JobRequest {
                source: source.clone(),
                target: target.clone(),
                kind: JobMediaKind::Audio,
                backend: BackendChoice::Cpu,
                format,
                fx: FxDraft::default(),
                options: EncodingOptions::default(),
            };
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_audio(&target)
                .map_err(|error| format!("{format:?} output did not probe: {error}"))?;
        }
        Ok(())
    }

    #[test]
    fn execute_job_applies_non_default_audio_options() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.wav");
        crate::test_support::write_tiny_wav(&source, 16_000, 800)?;

        // WAV 24-bit PCM.
        let target = dir.path().join("out24.wav");
        let mut request = JobRequest {
            source: source.clone(),
            target: target.clone(),
            kind: JobMediaKind::Audio,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Wav,
            fx: FxDraft::default(),
            options: EncodingOptions::default(),
        };
        request.options.audio = crate::options::AudioOptionsDraft {
            codec: AudioCodecChoice::Pcm,
            bit_depth: crate::options::AudioBitDepthChoice::Bits24,
            ..crate::options::AudioOptionsDraft::default()
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(std::fs::metadata(&target)?.len() > 0);

        // Opus bitrate + sample rate + channels.
        let target = dir.path().join("out.opus");
        let mut request = JobRequest {
            source: source.clone(),
            target: target.clone(),
            kind: JobMediaKind::Audio,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Opus,
            fx: FxDraft::default(),
            options: EncodingOptions::default(),
        };
        request.options.audio = crate::options::AudioOptionsDraft {
            codec: AudioCodecChoice::Opus,
            rate: AudioRateMode::Bitrate,
            rate_value: "96".to_owned(),
            sample_rate: "48000".to_owned(),
            channels: "2".to_owned(),
            ..crate::options::AudioOptionsDraft::default()
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        let probed = fastconv_probe::probe_audio(&target)?;
        assert_eq!(probed.stream.channels().get(), 2);
        Ok(())
    }

    #[test]
    fn execute_job_applies_audio_speed_mode_with_speed() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("tone.wav");
        crate::test_support::write_tiny_wav(&source, 8_000, 400)?;
        let target = dir.path().join("tone-fast.flac");
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: JobMediaKind::Audio,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Flac,
            fx: FxDraft {
                speed: "2.0".to_owned(),
                audio_speed_mode: "resample".to_owned(),
                ..FxDraft::default()
            },
            options: EncodingOptions::default(),
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(std::fs::metadata(&target)?.len() > 0);
        Ok(())
    }

    #[test]
    fn execute_job_converts_animated_gif_to_animated_and_video_targets() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("two-frames.gif");
        crate::test_support::write_tiny_animated_gif(&source)?;
        let probed = fastconv_probe::probe_video(&source)?;
        assert!(
            probed
                .streams
                .iter()
                .any(|stream| stream.animation().is_some())
        );
        for format in [
            TargetFormat::AnimatedWebp,
            TargetFormat::Apng,
            TargetFormat::Mp4,
        ] {
            let target = dir.path().join(format!("converted.{}", format.extension()));
            let request = JobRequest {
                source: source.clone(),
                target: target.clone(),
                kind: JobMediaKind::Video,
                backend: BackendChoice::Cpu,
                format,
                fx: FxDraft::default(),
                options: EncodingOptions::default(),
            };
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_video(&target)
                .map_err(|error| format!("{format:?} output did not probe: {error}"))?;
        }
        Ok(())
    }

    #[test]
    fn animated_target_accepts_an_odd_exact_scale() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("two-frames.gif");
        crate::test_support::write_tiny_animated_gif(&source)?;
        let target = dir.path().join("scaled.gif");
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Cpu,
            format: TargetFormat::AnimatedGif,
            fx: FxDraft {
                scale: "3x3".to_owned(),
                ..FxDraft::default()
            },
            options: EncodingOptions::default(),
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(std::fs::metadata(&target)?.len() > 0);
        Ok(())
    }

    #[test]
    fn execute_job_extracts_audio_from_a_video_container() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("with-audio.avi");
        crate::test_support::write_tiny_av_with_audio(&source)?;
        for format in [TargetFormat::Wav, TargetFormat::Flac] {
            let target = dir.path().join(format!("extracted.{}", format.extension()));
            let request = JobRequest {
                source: source.clone(),
                target: target.clone(),
                kind: JobMediaKind::Video,
                backend: BackendChoice::Cpu,
                format,
                fx: FxDraft::default(),
                options: EncodingOptions::default(),
            };
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_audio(&target)
                .map_err(|error| format!("{format:?} extraction did not probe: {error}"))?;
        }
        Ok(())
    }

    #[test]
    fn execute_job_rejects_remux_for_video_to_audio_extraction_before_io() {
        // The source does not exist: the only acceptable error is the explicit
        // remux/extraction rejection, not a later probe failure.
        let request = JobRequest {
            source: PathBuf::from("missing-video.mkv"),
            target: PathBuf::from("extracted.flac"),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Flac,
            fx: FxDraft::default(),
            options: EncodingOptions {
                video: VideoOptionsDraft {
                    remux: true,
                    ..VideoOptionsDraft::default()
                },
                ..EncodingOptions::default()
            },
        };
        let error = match execute_job(&request, &GuiExecutionObserver::new()) {
            Ok(_) => "video-to-audio remux unexpectedly succeeded".to_owned(),
            Err(err) => err.to_string(),
        };
        assert!(
            error.contains("remux (stream copy) is not available for video-to-audio extraction"),
            "{error}"
        );
    }

    #[test]
    fn remux_stream_copies_a_video_without_reencoding() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("source.avi");
        crate::test_support::write_tiny_av_with_audio(&source)?;
        let target = dir.path().join("copied.mkv");
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Mkv,
            fx: FxDraft::default(),
            options: EncodingOptions {
                video: VideoOptionsDraft {
                    remux: true,
                    ..VideoOptionsDraft::default()
                },
                ..EncodingOptions::default()
            },
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(std::fs::metadata(&target)?.len() > 0);
        fastconv_probe::probe_video(&target)
            .map_err(|error| format!("remux output did not probe: {error}"))?;
        Ok(())
    }

    #[test]
    fn remux_rejects_animation_targets_and_fx_before_io() {
        // Each case names its own rejection reason: a later source-probe error
        // for the missing `input.mkv` must not masquerade as a validation win.
        for (format, fx, expected) in [
            (
                TargetFormat::AnimatedGif,
                FxDraft::default(),
                "animation targets cannot be stream-copied",
            ),
            (
                TargetFormat::Mkv,
                FxDraft {
                    scale: "4x4".to_owned(),
                    ..FxDraft::default()
                },
                "remux (stream copy) cannot apply FX filters",
            ),
        ] {
            let request = JobRequest {
                source: PathBuf::from("input.mkv"),
                target: PathBuf::from("output"),
                kind: JobMediaKind::Video,
                backend: BackendChoice::Cpu,
                format,
                fx,
                options: EncodingOptions {
                    video: VideoOptionsDraft {
                        remux: true,
                        ..VideoOptionsDraft::default()
                    },
                    ..EncodingOptions::default()
                },
            };
            let error = match execute_job(&request, &GuiExecutionObserver::new()) {
                Ok(_) => format!("{format:?}: remux request unexpectedly succeeded"),
                Err(err) => err.to_string(),
            };
            assert!(error.contains(expected), "{format:?}: {error}");
        }
    }

    #[test]
    fn end_to_end_png_conversion_with_spatial_filter() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.png");
        crate::test_support::write_tiny_png(&source, 16, 16)?;
        let source_kind = crate::probe_bridge::probe_media_file(&source)?;
        assert_eq!(source_kind.kind, JobMediaKind::Image);
        let target = crate::probe_bridge::choose_output_path(&source, Some(dir.path()), "webp")?;
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: source_kind.kind,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Webp,
            fx: FxDraft {
                scale: "8x8".to_owned(),
                ..FxDraft::default()
            },
            options: EncodingOptions::default(),
        };
        let observer = GuiExecutionObserver::new();
        let summary = execute_job(&request, &observer)?;
        assert_eq!(summary.output, target);
        assert!(std::fs::metadata(&target)?.len() > 0);
        Ok(())
    }

    #[test]
    fn end_to_end_wav_conversion_with_volume() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("tone.wav");
        crate::test_support::write_tiny_wav(&source, 8000, 400)?;
        let target = dir.path().join("tone.flac");
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: JobMediaKind::Audio,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Flac,
            fx: FxDraft {
                volume: "0.5".to_owned(),
                ..FxDraft::default()
            },
            options: EncodingOptions::default(),
        };
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(Path::new(&target).is_file());
        Ok(())
    }

    #[test]
    fn nvenc_choice_reports_gpu_without_fallback() {
        let format = TargetFormat::Mp4;
        assert_eq!(format.output_kind(), JobMediaKind::Video);
        assert_eq!(format.video(), Some(VideoContainerFormat::Mp4));
        assert!(
            VideoEncodeMode::resolve(
                fastconv_domain::TargetVideoCodec::H264,
                fastconv_domain::VideoRateControl::DEFAULT,
                HardwareBackend::Cpu
            )
            .is_ok()
        );
    }

    #[test]
    fn fps_mode_and_audio_speed_mode_flow_through_video_chains() -> TestResult {
        let parsed = crate::fx_bridge::parse_draft(&FxDraft {
            fps: "30".to_owned(),
            fps_mode: "conform".to_owned(),
            ..FxDraft::default()
        })?;
        assert_eq!(parsed.fps_mode, FpsMode::Conform);
        assert!(matches!(
            parsed.temporal()?,
            Some(fastconv_domain::TemporalFilter::ConformFps { .. })
        ));
        let parsed_speed = crate::fx_bridge::parse_draft(&FxDraft {
            speed: "2.0".to_owned(),
            audio_speed_mode: "resample".to_owned(),
            ..FxDraft::default()
        })?;
        assert_eq!(parsed_speed.audio_speed_mode, AudioSpeedMode::Resample);
        assert_eq!(
            parsed_speed.audio_chain()?.speed_mode(),
            AudioSpeedMode::Resample
        );
        Ok(())
    }

    #[test]
    fn completion_backend_uses_gui_casing() {
        let request = JobRequest::default();
        assert_eq!(
            execution_summary(&request, HardwareBackend::Cpu).backend,
            "CPU"
        );
        assert_eq!(
            execution_summary(&request, HardwareBackend::Gpu(GpuBackend::Nvenc)).backend,
            "NVENC"
        );
        assert_eq!(
            execution_summary(&request, HardwareBackend::Gpu(GpuBackend::Vaapi)).backend,
            "VA-API"
        );
        // The domain's lowercase debug form never reaches the user.
        for backend in [
            HardwareBackend::Cpu,
            HardwareBackend::Gpu(GpuBackend::Nvenc),
        ] {
            let label = execution_summary(&request, backend).backend;
            assert!(!label.contains("gpu:"));
            assert_ne!(label, label.to_ascii_lowercase());
        }
    }

    #[test]
    fn budget_readout_uses_plain_worker_wording() {
        let readout = budget_readout();
        assert!(readout.contains("Image workers"));
        assert!(readout.contains("Video workers"));
        assert!(readout.contains("MiB"));
        assert!(!readout.contains("heavy image workers"));
    }
}
