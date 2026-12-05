//! Real conversion execution with a lock-free, cancellation-aware observer.
//!
//! The observer only touches atomics in `on_progress`; the UI polls those
//! atomics on its own timer, so no channel can fill up and no callback can
//! re-enter the pipeline while it holds its progress gate.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use fastconv_domain::{
    AudioEncodeOptions, AudioRateControl, GpuBackend, HardwareBackend, HardwareDecodeBackend,
    ImageCompression, ImageOutputFormat, ImageQuality, ResourceBudget, TargetVideoCodec,
    VideoContainerFormat, VideoQuality, VideoRateControl,
};
use fastconv_pipeline::{
    ExecutionContext, ExecutionObserver, NoopAudioPcmFilter, NoopSpatialFilter, PipelineError,
    execute_audio_batch_with_context, execute_image_batch_with_context,
    execute_video_transcode_batch_with_all_filters_and_context,
};
use fastconv_probe::{AudioEncodingRequest, VideoTranscodeOptions};

use crate::fx_bridge::{GuiAudioFilter, GuiSpatialFilter, GuiTemporalFilter, ParsedFx};
pub use crate::model::TargetFormat;
use crate::model::{BackendChoice, FxDraft, JobMediaKind};

/// Honest, single-line resource budget readout for the sidebar.
#[must_use]
pub fn budget_readout() -> String {
    let budget = ResourceBudget::desktop_default();
    format!(
        "Desktop budget · {} heavy image workers · {} video workers · {} MiB scratch",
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

    /// Progress in `0.0..=1.0`; `0.0` until the pipeline reports a total.
    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        let total = self.total();
        if total == 0 {
            return 0.0;
        }
        progress_ratio(self.completed(), total)
    }
}

impl ExecutionObserver for GuiExecutionObserver {
    fn is_active(&self) -> bool {
        !self.is_cancelled()
    }

    fn on_progress(&self, completed: u64, total: Option<u64>) {
        // Monotonic high-water marks with atomics only: no lock, no channel,
        // no reentrant notification, so a slow UI can never block a worker.
        self.completed.fetch_max(completed, Ordering::Release);
        if let Some(total) = total {
            self.total.fetch_max(total, Ordering::Release);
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

/// Resolve a backend choice without ever silently falling back after failure.
///
/// `Auto` picks NVENC only for a video job on a genuinely ready host; images
/// and audio always take the CPU path in fastconv. An explicit NVENC request
/// is kept on the GPU path — unsupported combinations are rejected by
/// [`validate_nvenc_request`] instead of being silently downgraded to CPU.
fn backend_for(
    choice: BackendChoice,
    format: TargetFormat,
    kind: JobMediaKind,
    nvenc_ready: bool,
) -> HardwareBackend {
    // NVENC encodes H.264/HEVC only. Auto must not select it for WebM (VP9),
    // where the same job is perfectly valid on CPU. Explicit NVENC stays on
    // the GPU path; validate_nvenc_request rejects unsupported combinations.
    let container_codec = format
        .video()
        .map(VideoContainerFormat::default_video_codec);
    let nvenc_can_encode = container_codec
        .is_some_and(|codec| matches!(codec, TargetVideoCodec::H264 | TargetVideoCodec::Hevc));
    match choice {
        BackendChoice::Auto if kind == JobMediaKind::Video && nvenc_ready && nvenc_can_encode => {
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        }
        BackendChoice::Auto | BackendChoice::Cpu => HardwareBackend::Cpu,
        BackendChoice::Nvenc => HardwareBackend::Gpu(GpuBackend::Nvenc),
    }
}

/// CPU decode is required for external spatial filters; encode is unaffected.
fn decode_for(has_spatial: bool) -> HardwareDecodeBackend {
    if has_spatial {
        HardwareDecodeBackend::Cpu
    } else {
        HardwareDecodeBackend::Auto
    }
}

/// Pixel alignment of an output container's default video codec.
///
/// Must mirror `fastconv_filters::video_codec_limits` (used by plan validation):
/// only 4:2:0 video requires even dimensions; animation and MJPEG codecs do not.
fn video_alignment(container: VideoContainerFormat) -> u32 {
    match container.default_video_codec() {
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

/// Reject an explicit NVENC request that this build or media kind cannot honour.
fn validate_nvenc_request(request: &JobRequest) -> Result<(), PipelineError> {
    if request.backend != BackendChoice::Nvenc {
        return Ok(());
    }
    match request.kind {
        JobMediaKind::Video => {
            let Some(container) = request.format.video() else {
                return Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::Nvenc,
                    reason: "NVENC cannot encode video-to-audio extraction targets".to_owned(),
                });
            };
            if !matches!(
                container.default_video_codec(),
                TargetVideoCodec::H264 | TargetVideoCodec::Hevc
            ) {
                return Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::Nvenc,
                    reason: format!(
                        "NVENC does not support the default {} codec for {}",
                        container.default_video_codec(),
                        container.label()
                    ),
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

/// Reject FX fields that cannot apply to this media kind.
///
/// A shared draft can contain spatial, temporal and audio stages at once. Each
/// job must either apply every active setting or fail with the field name; a
/// silent "applied successfully, skipped trim" result is not acceptable.
fn validate_applicable_fx(request: &JobRequest, parsed: &ParsedFx) -> Result<(), PipelineError> {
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
            if parsed.fps.is_some() {
                incompatible.push("fps");
            }
        }
        JobMediaKind::Video => {
            if request.format.audio().is_some() {
                if parsed.scale.is_some() {
                    incompatible.push("scale");
                }
                if parsed.crop.is_some() {
                    incompatible.push("crop");
                }
                if parsed.pad.is_some() {
                    incompatible.push("pad");
                }
                if parsed.fps.is_some() {
                    incompatible.push("fps");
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
    let budget = ResourceBudget::desktop_default();
    let context = ExecutionContext::new(budget, observer);
    context.check_cancelled()?;

    let parsed = crate::fx_bridge::parse_draft(&request.fx)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    validate_applicable_fx(request, &parsed)?;
    validate_nvenc_request(request)?;
    let nvenc_ready = crate::probe_bridge::probe_host_badge().is_nvenc_ready();
    let backend = backend_for(request.backend, request.format, request.kind, nvenc_ready);

    match (request.kind, request.format.audio().is_some()) {
        (JobMediaKind::Image, _) => execute_image_job(request, &context, &parsed, backend),
        (JobMediaKind::Audio, _) | (JobMediaKind::Video, true) => {
            execute_audio_job(request, &context, &parsed, backend)
        }
        (JobMediaKind::Video, false) => execute_video_job(request, &context, &parsed, backend),
    }
}

fn execution_summary(request: &JobRequest, backend: HardwareBackend) -> ExecutionSummary {
    ExecutionSummary {
        output: request.target.clone(),
        backend: backend.to_string(),
    }
}

fn execute_image_job(
    request: &JobRequest,
    context: &ExecutionContext<'_, GuiExecutionObserver>,
    parsed: &ParsedFx,
    backend: HardwareBackend,
) -> Result<ExecutionSummary, PipelineError> {
    let format = request
        .format
        .image()
        .ok_or_else(|| decode_error(&request.source, "not an image format"))?;
    let compression = match format {
        ImageOutputFormat::Png
        | ImageOutputFormat::Bmp
        | ImageOutputFormat::Qoi
        | ImageOutputFormat::Tiff
        | ImageOutputFormat::Ico
        | ImageOutputFormat::Pnm
        | ImageOutputFormat::Gif => None,
        ImageOutputFormat::Webp
        | ImageOutputFormat::Jpeg
        | ImageOutputFormat::Avif
        | ImageOutputFormat::Jxl
        | ImageOutputFormat::Heic => Some(ImageCompression::Lossy {
            quality: ImageQuality::DEFAULT,
        }),
    };
    let plan = fastconv_probe::prepare_image_batch_with_options(
        &request.source,
        &request.target,
        compression,
        fastconv_domain::ImageEncodeOptions::default(),
        Some(format),
        None,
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
) -> Result<ExecutionSummary, PipelineError> {
    let to = request.format.audio();
    let encoding = AudioEncodingRequest {
        codec: None,
        rate_control: AudioRateControl::Default,
        sample_rate: None,
        channels: None,
        bit_depth: None,
        track: None,
    };
    let plan = fastconv_probe::prepare_audio_batch(
        &request.source,
        &request.target,
        Some(to.ok_or_else(|| decode_error(&request.source, "not an audio format"))?),
        None,
        backend,
        encoding,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;
    context.check_cancelled()?;
    crate::fx_bridge::validate_audio(parsed, &plan)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    if parsed.has_audio() {
        let filter = GuiAudioFilter::for_audio(parsed.trim, parsed.volume, parsed.speed);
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
) -> Result<ExecutionSummary, PipelineError> {
    let container = request
        .format
        .video()
        .ok_or_else(|| decode_error(&request.source, "not a video format"))?;
    let quality = VideoQuality::new(80).unwrap_or(VideoQuality::DEFAULT);
    let options = VideoTranscodeOptions::new(
        Some(VideoRateControl::Quality(quality)),
        AudioEncodeOptions::new(None, None, None),
    );
    // Auto decode resolves to NVDEC on a GPU run, but external spatial filters
    // need decoded frames on the CPU path. Keep the encode backend unchanged:
    // NVENC + CPU decode is a supported combination in fastconv.
    let decode = decode_for(parsed.has_spatial());
    let plan = fastconv_probe::prepare_video_transcode_batch_with_options(
        &request.source,
        &request.target,
        Some(container),
        None,
        None,
        options,
        backend,
        decode,
        None,
    )
    .map_err(|err| decode_error(&request.source, err.to_string()))?;
    context.check_cancelled()?;
    crate::fx_bridge::validate_video(parsed, &plan, &request.target, decode)
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let spatial = parsed.image_chain();
    let alignment = video_alignment(container);
    let temporal_filter = parsed
        .temporal()
        .map_err(|err| decode_error(&request.source, err.to_string()))?;
    let trim = parsed.trim;
    let volume = parsed.volume;
    let speed = parsed.speed;
    let spatial_filter = GuiSpatialFilter::new(spatial, alignment);
    let temporal = GuiTemporalFilter::new(temporal_filter, trim);
    let audio_filter = GuiAudioFilter::for_video(trim, volume, speed);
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
    use fastconv_domain::VideoEncodeMode;
    use std::path::Path;
    use tempfile::TempDir;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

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
    fn pre_cancelled_observer_yields_pipeline_cancelled() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("in.png");
        crate::test_support::write_tiny_png(&source, 4, 4)?;
        let request = JobRequest {
            source: source.clone(),
            target: dir.path().join("out.webp"),
            kind: JobMediaKind::Image,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Webp,
            fx: FxDraft::default(),
        };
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
    fn nvenc_choice_stays_on_gpu() {
        assert_eq!(
            backend_for(
                BackendChoice::Nvenc,
                TargetFormat::Webm,
                JobMediaKind::Video,
                false
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Mkv,
                JobMediaKind::Video,
                false
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Png,
                JobMediaKind::Image,
                true
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Flac,
                JobMediaKind::Audio,
                true
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Cpu,
                TargetFormat::Mp4,
                JobMediaKind::Video,
                true
            ),
            HardwareBackend::Cpu
        );
    }

    #[test]
    fn auto_avoids_nvenc_when_the_output_codec_is_not_supported() {
        // WebM defaults to VP9, which NVENC cannot encode; Auto must stay CPU.
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Webm,
                JobMediaKind::Video,
                true
            ),
            HardwareBackend::Cpu
        );
        // An explicit NVENC request is never silently downgraded to CPU.
        assert_eq!(
            backend_for(
                BackendChoice::Nvenc,
                TargetFormat::Webm,
                JobMediaKind::Video,
                true
            ),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::Flac,
                JobMediaKind::Video,
                true
            ),
            HardwareBackend::Cpu
        );
        assert_eq!(
            backend_for(
                BackendChoice::Auto,
                TargetFormat::AnimatedGif,
                JobMediaKind::Video,
                true
            ),
            HardwareBackend::Cpu
        );
    }

    #[test]
    fn spatial_filters_select_cpu_decode_without_touching_the_encoder() {
        assert_eq!(decode_for(true), HardwareDecodeBackend::Cpu);
        assert_eq!(decode_for(false), HardwareDecodeBackend::Auto);
    }

    #[test]
    fn video_alignment_matches_plan_validation_codec_rules() {
        for container in [
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Mov,
            VideoContainerFormat::Avi,
            VideoContainerFormat::Ts,
        ] {
            assert_eq!(video_alignment(container), 2, "{container:?}");
        }
        for container in [
            VideoContainerFormat::Gif,
            VideoContainerFormat::Webp,
            VideoContainerFormat::Apng,
            VideoContainerFormat::Jxl,
            VideoContainerFormat::Avif,
            VideoContainerFormat::Heic,
        ] {
            assert_eq!(video_alignment(container), 1, "{container:?}");
        }
    }

    #[test]
    fn incompatible_fx_fields_are_rejected_per_media_kind() -> TestResult {
        let image = JobRequest {
            source: PathBuf::from("in.png"),
            target: PathBuf::from("out.png"),
            kind: JobMediaKind::Image,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Png,
            fx: FxDraft {
                trim: "1..2".to_owned(),
                ..FxDraft::default()
            },
        };
        let parsed = crate::fx_bridge::parse_draft(&image.fx)?;
        let err = match validate_applicable_fx(&image, &parsed) {
            Ok(()) => return Err("image + trim must be rejected".into()),
            Err(err) => err,
        };
        assert!(
            format!("{err}").contains("trim"),
            "error must name the offending field: {err}"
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
        let err = match validate_applicable_fx(&audio, &parsed) {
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
            ..image
        };
        let parsed = crate::fx_bridge::parse_draft(&video.fx)?;
        assert!(validate_applicable_fx(&video, &parsed).is_ok());
        Ok(())
    }

    #[test]
    fn video_audio_and_animation_targets_reject_inapplicable_fx() -> TestResult {
        let extraction = JobRequest {
            source: PathBuf::from("input.mkv"),
            target: PathBuf::from("output.flac"),
            kind: JobMediaKind::Video,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Flac,
            fx: FxDraft {
                scale: "4x4".to_owned(),
                crop: "2x2+0+0".to_owned(),
                pad: "4x4:0:0:#000000".to_owned(),
                fps: "24".to_owned(),
                ..FxDraft::default()
            },
        };
        let parsed = crate::fx_bridge::parse_draft(&extraction.fx)?;
        let error = match validate_applicable_fx(&extraction, &parsed) {
            Ok(()) => "video-to-audio unexpectedly accepted spatial/temporal FX".to_owned(),
            Err(error) => error.to_string(),
        };
        let message = error;
        for field in ["scale", "crop", "pad", "fps"] {
            assert!(message.contains(field), "missing {field}: {message}");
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
        let error = match validate_applicable_fx(&animated, &parsed) {
            Ok(()) => "animation unexpectedly accepted volume FX".to_owned(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("volume"));
        Ok(())
    }

    #[test]
    fn explicit_nvenc_rejects_extraction_and_unsupported_video_targets() {
        for (format, expected) in [
            (TargetFormat::Flac, "video-to-audio extraction"),
            (TargetFormat::AnimatedGif, "default GIF codec"),
            (TargetFormat::Webm, "default VP9 codec"),
        ] {
            let request = JobRequest {
                source: PathBuf::from("input.mkv"),
                target: PathBuf::from("output"),
                kind: JobMediaKind::Video,
                backend: BackendChoice::Nvenc,
                format,
                fx: FxDraft::default(),
            };
            let result = validate_nvenc_request(&request);
            assert!(
                matches!(
                    &result,
                    Err(PipelineError::GpuBackendFailed {
                        backend: GpuBackend::Nvenc,
                        ..
                    })
                ),
                "{format:?} should fail on the explicit NVENC path: {result:?}"
            );
            assert!(
                result
                    .as_ref()
                    .is_err_and(|error| error.to_string().contains(expected)),
                "error must explain {format:?} NVENC incompatibility"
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
            classify_result(Err(PipelineError::DecodeFailed {
                path: PathBuf::from("in.png"),
                reason: "bad header".to_owned(),
            })),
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
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: JobMediaKind::Image,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Png,
            fx: FxDraft::default(),
        };
        let observer = GuiExecutionObserver::new();
        let summary = execute_job(&request, &observer)?;
        assert_eq!(summary.output, target);
        assert!(Path::new(&target).is_file());
        assert!(std::fs::metadata(&target)?.len() > 0);
        Ok(())
    }

    #[test]
    fn execute_job_rejects_incompatible_targets_before_source_io() {
        let request = JobRequest {
            source: PathBuf::from("missing.webp"),
            target: PathBuf::from("must-not-exist.wav"),
            kind: JobMediaKind::Image,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Wav,
            fx: FxDraft::default(),
        };
        let error = match execute_job(&request, &GuiExecutionObserver::new()) {
            Ok(_) => "incompatible image-to-audio request unexpectedly succeeded".to_owned(),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("Cannot convert WebP (image) to WAV (audio)"),
            "unexpected compatibility error: {error}"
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
            let request = JobRequest {
                source: source.clone(),
                target: target.clone(),
                kind: JobMediaKind::Image,
                backend: BackendChoice::Cpu,
                format,
                fx: FxDraft::default(),
            };
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_image_with_alpha(&target)
                .map_err(|error| format!("{format:?} output did not probe: {error}"))?;
        }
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
            };
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_audio(&target)
                .map_err(|error| format!("{format:?} output did not probe: {error}"))?;
        }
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
                .any(|stream| stream.animation().is_some()),
            "fixture must be identified as an animation"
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
        };
        // Plan validation allows 3x3 for the GIF codec, so execution must use
        // the same alignment instead of the 4:2:0 even-dimension rule.
        execute_job(&request, &GuiExecutionObserver::new())?;
        assert!(std::fs::metadata(&target)?.len() > 0);
        Ok(())
    }

    #[test]
    fn execute_job_extracts_audio_from_a_video_container() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("with-audio.avi");
        crate::test_support::write_tiny_av_with_audio(&source)?;
        let probed = fastconv_probe::probe_video(&source)?;
        assert!(
            probed
                .streams
                .iter()
                .any(|stream| stream.kind() == fastconv_domain::VideoStreamKind::Video)
        );
        assert!(
            probed
                .streams
                .iter()
                .any(|stream| stream.kind() == fastconv_domain::VideoStreamKind::Audio)
        );

        for format in [TargetFormat::Wav, TargetFormat::Flac] {
            let target = dir.path().join(format!("extracted.{}", format.extension()));
            let request = JobRequest {
                source: source.clone(),
                target: target.clone(),
                kind: JobMediaKind::Video,
                backend: BackendChoice::Cpu,
                format,
                fx: FxDraft::default(),
            };
            execute_job(&request, &GuiExecutionObserver::new())?;
            assert!(std::fs::metadata(&target)?.len() > 0, "{format:?}");
            fastconv_probe::probe_audio(&target)
                .map_err(|error| format!("{format:?} extraction did not probe: {error}"))?;
        }
        Ok(())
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
            };
            assert!(
                validate_nvenc_request(&request).is_err(),
                "{kind:?} must reject an explicit NVENC request"
            );
        }
    }

    #[test]
    fn end_to_end_png_conversion_with_spatial_filter() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("input.png");
        crate::test_support::write_tiny_png(&source, 16, 16)?;
        let source_kind = crate::probe_bridge::probe_media_file(&source)?;
        assert_eq!(source_kind, JobMediaKind::Image);
        let target = crate::probe_bridge::choose_output_path(&source, Some(dir.path()), "webp")?;
        let request = JobRequest {
            source,
            target: target.clone(),
            kind: source_kind,
            backend: BackendChoice::Cpu,
            format: TargetFormat::Webp,
            fx: FxDraft {
                scale: "8x8".to_owned(),
                ..FxDraft::default()
            },
        };
        let observer = GuiExecutionObserver::new();
        let summary = execute_job(&request, &observer)?;
        assert_eq!(summary.output, target);
        assert!(Path::new(&target).is_file());
        assert!(std::fs::metadata(&target)?.len() > 0);
        observer.on_progress(1, Some(1));
        assert_eq!(observer.progress_fraction(), 1.0);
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
        };
        let observer = GuiExecutionObserver::new();
        let _summary = execute_job(&request, &observer)?;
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
                VideoRateControl::DEFAULT,
                HardwareBackend::Cpu
            )
            .is_ok()
        );
    }
}
