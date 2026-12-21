//! Strict FX parsing and concrete filter adapters.
//!
//! All user text is parsed once through the canonical `fastconv-domain`
//! parsers, then validated with `fastconv-filters` before any plan executes.
//! The adapters below are the GUI equivalents of the `fastconv-fx` ones: they
//! reuse the shared, bounded kernels instead of reimplementing them.

use std::fmt;

use fastconv_domain::filters::TargetFps as FilterTargetFps;
use fastconv_domain::{
    AudioFilterChain, AudioSpeedMode, CropSpec, FilterError, FlipAxis, FpsMode, ImageFilterChain,
    PadSpec, ResizeAlgorithm, RotateAngle, ScaleSpec, SpeedFactor, TemporalFilter, TrimRange,
    VideoFilterChain, VolumeGain,
};
use fastconv_filters::scale::PackedPixelFormat;
use fastconv_filters::{
    AudioSpeedProcessor, FrameEmission, MAX_AUDIO_CHANNELS, RationalFps as FilterRationalFps,
    SpatialError, SpatialProcessor, TemporalFrameClock,
    audio_speed_finish_output_upper_bound_frames, audio_speed_output_upper_bound_frames,
    audio_speed_workspace_upper_bound,
};
use fastconv_pipeline::{
    AudioPcmFilter, Nv12Destination, Nv12Source, PackedFilterResult, PackedFormat, PackedSource,
    PipelineError, RationalFps, SpatialFilter, TemporalEmission, VideoTemporalFilter,
    Yuv420Destination, Yuv420Source,
};

use crate::model::{FxDraft, FxValidationState, fx_field_label, gui_error_text};

/// An FX error names the field that caused it, so the drawer can point at it.
#[derive(Debug)]
pub enum FxError {
    Parse {
        field: &'static str,
        source: FilterError,
    },
    Validation(String),
}

impl fmt::Display for FxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse { field, source } => write!(
                f,
                "{}: {}",
                fx_field_label(field),
                gui_error_text(&source.to_string())
            ),
            Self::Validation(reason) => write!(f, "Filter plan: {}", gui_error_text(reason)),
        }
    }
}

impl std::error::Error for FxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Parse { source, .. } => Some(source),
            Self::Validation(_) => None,
        }
    }
}

impl From<fastconv_filters::FilterValidationError> for FxError {
    fn from(err: fastconv_filters::FilterValidationError) -> Self {
        Self::Validation(err.to_string())
    }
}

/// Fully parsed FX values. No raw strings survive past [`parse_draft`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedFx {
    pub scale: Option<ScaleSpec>,
    pub algorithm: ResizeAlgorithm,
    pub crop: Option<CropSpec>,
    pub pad: Option<PadSpec>,
    pub rotate: Option<RotateAngle>,
    pub flip: Option<FlipAxis>,
    pub trim: Option<TrimRange>,
    pub speed: Option<SpeedFactor>,
    pub fps: Option<FilterTargetFps>,
    pub fps_mode: FpsMode,
    pub audio_speed_mode: AudioSpeedMode,
    pub volume: Option<VolumeGain>,
}

impl ParsedFx {
    /// Image chain used for image batches. Stages follow the canonical domain
    /// order: crop → rotate/flip → scale → pad.
    #[must_use]
    pub fn image_chain(&self) -> ImageFilterChain {
        let mut chain = ImageFilterChain::new(self.scale, self.algorithm);
        if let Some(rotate) = self.rotate {
            chain = chain.with_rotate(rotate);
        }
        if let Some(flip) = self.flip {
            chain = chain.with_flip(flip);
        }
        if let Some(crop) = self.crop {
            chain = chain.with_crop(crop);
        }
        if let Some(pad) = self.pad {
            chain = chain.with_pad(pad);
        }
        chain
    }

    /// Video chain used by the video transcode plan validator.
    ///
    /// # Errors
    ///
    /// Returns an [`FxError::Parse`] when speed or FPS values cannot form a
    /// valid temporal filter.
    pub fn video_chain(&self) -> Result<VideoFilterChain, FxError> {
        let temporal = self.temporal()?;
        let mut chain =
            VideoFilterChain::new(self.scale, self.algorithm, temporal, self.audio_speed_mode)
                .with_image_filters(self.image_chain());
        if let Some(trim) = self.trim {
            chain = chain.with_trim(trim);
        }
        if let Some(volume) = self.volume {
            chain = chain.with_volume(volume);
        }
        Ok(chain)
    }

    /// Audio chain used by the audio plan validator.
    ///
    /// # Errors
    ///
    /// Returns an [`FxError::Parse`] when the speed value is invalid.
    pub fn audio_chain(&self) -> Result<AudioFilterChain, FxError> {
        // Unity speed is not a retiming request. Passing it explicitly makes
        // the shared validator reject a video with audio (audio chain says
        // "speed", video chain does not), even though playback is unchanged.
        let speed = self.speed.filter(|speed| !speed.is_unity());
        let mut chain = AudioFilterChain::new(speed, self.audio_speed_mode).map_err(|source| {
            FxError::Parse {
                field: "audio_speed_mode",
                source,
            }
        })?;
        if let Some(trim) = self.trim {
            chain = chain.with_trim(trim);
        }
        if let Some(volume) = self.volume {
            chain = chain.with_volume(volume);
        }
        Ok(chain)
    }

    /// Audio chain used to validate a video job.
    ///
    /// A Conform FPS filter derives the audio speed from the video temporal
    /// clock, so the standalone explicit-speed rule of [`Self::audio_chain`]
    /// does not apply here: the video chain carries both the retiming and the
    /// audio speed mode, as in the FX CLI. Plain Resample without either an
    /// explicit speed or a Conform clock still has no speed source and is
    /// rejected.
    ///
    /// # Errors
    ///
    /// Returns an [`FxError::Parse`] when a speed mode has no speed source.
    pub fn audio_chain_for_video(&self) -> Result<AudioFilterChain, FxError> {
        let speed = self.speed.filter(|speed| !speed.is_unity());
        let mode = if speed.is_none() && self.conform_supplies_speed() {
            // The video chain keeps the Resample mode; this standalone chain
            // only carries stages that execute independently of the clock.
            AudioSpeedMode::PreservePitch
        } else {
            self.audio_speed_mode
        };
        let mut chain = AudioFilterChain::new(speed, mode).map_err(|source| FxError::Parse {
            field: "audio_speed_mode",
            source,
        })?;
        if let Some(trim) = self.trim {
            chain = chain.with_trim(trim);
        }
        if let Some(volume) = self.volume {
            chain = chain.with_volume(volume);
        }
        Ok(chain)
    }

    /// Whether the video temporal clock supplies a speed for audio retiming.
    fn conform_supplies_speed(&self) -> bool {
        // Decide from the resolved temporal filter: `temporal()` already drops
        // a unity `1x` speed, so Conform is just as valid with an explicit 1x
        // as when the speed field is empty.
        self.fps_mode == FpsMode::Conform
            && matches!(self.temporal(), Ok(Some(TemporalFilter::ConformFps { .. })))
    }

    /// Resolved temporal filter (speed / FPS), if any was typed.
    ///
    /// # Errors
    ///
    /// Returns an [`FxError::Parse`] when speed and FPS cannot be combined into
    /// one temporal filter.
    pub fn temporal(&self) -> Result<Option<TemporalFilter>, FxError> {
        let speed = self.speed.filter(|speed| !speed.is_unity());
        let field = if self.fps_mode == FpsMode::Conform {
            "fps_mode"
        } else {
            "fps"
        };
        TemporalFilter::from_options(speed, self.fps, self.fps_mode)
            .map_err(|source| FxError::Parse { field, source })
    }

    /// Whether any spatial stage is active.
    #[must_use]
    pub fn has_spatial(&self) -> bool {
        self.image_chain().has_spatial_filters()
    }

    /// Whether any temporal stage is active.
    #[must_use]
    pub fn has_temporal(&self) -> bool {
        self.speed.is_some_and(|speed| !speed.is_unity())
            || self.fps.is_some()
            || self.trim.is_some()
    }

    /// Whether any audio PCM stage is active.
    #[must_use]
    pub fn has_audio(&self) -> bool {
        self.trim.is_some()
            || self.volume.is_some_and(|gain| !gain.is_unity())
            || self.speed.is_some_and(|speed| !speed.is_unity())
    }
}

fn parse_field<T>(
    raw: &str,
    field: &'static str,
    parser: fn(&str) -> Result<T, FilterError>,
) -> Result<Option<T>, FxError> {
    if raw.trim().is_empty() {
        return Ok(None);
    }
    parser(raw.trim())
        .map(Some)
        .map_err(|source| FxError::Parse { field, source })
}

/// Parse every non-empty draft field strictly, rejecting malformed input.
///
/// # Errors
///
/// Returns an [`FxError::Parse`] naming the first malformed field.
pub fn parse_draft(draft: &FxDraft) -> Result<ParsedFx, FxError> {
    let algorithm = if draft.algorithm.trim().is_empty() {
        ResizeAlgorithm::Lanczos3
    } else {
        ResizeAlgorithm::parse(draft.algorithm.trim()).map_err(|source| FxError::Parse {
            field: "algorithm",
            source,
        })?
    };
    let fps_mode = if draft.fps_mode.trim().is_empty() {
        FpsMode::default()
    } else {
        FpsMode::parse(draft.fps_mode.trim()).map_err(|source| FxError::Parse {
            field: "fps_mode",
            source,
        })?
    };
    let audio_speed_mode = if draft.audio_speed_mode.trim().is_empty() {
        AudioSpeedMode::default()
    } else {
        AudioSpeedMode::parse(draft.audio_speed_mode.trim()).map_err(|source| FxError::Parse {
            field: "audio_speed_mode",
            source,
        })?
    };
    Ok(ParsedFx {
        scale: parse_field(&draft.scale, "scale", ScaleSpec::parse)?,
        algorithm,
        crop: parse_field(&draft.crop, "crop", CropSpec::parse)?,
        pad: parse_field(&draft.pad, "pad", PadSpec::parse)?,
        rotate: parse_field(&draft.rotate, "rotate", RotateAngle::parse)?,
        flip: parse_field(&draft.flip, "flip", FlipAxis::parse)?,
        trim: parse_field(&draft.trim, "trim", TrimRange::parse)?,
        speed: parse_field(&draft.speed, "speed", SpeedFactor::parse)?,
        fps: parse_field(&draft.fps, "fps", FilterTargetFps::parse)?,
        fps_mode,
        audio_speed_mode,
        volume: parse_field(&draft.volume, "volume", VolumeGain::parse)?,
    })
}

/// Live drawer status: parses without a plan so typos surface immediately.
#[must_use]
pub fn validate_draft(draft: &FxDraft) -> FxValidationState {
    if draft.is_empty() {
        return FxValidationState::Idle;
    }
    match parse_draft(draft) {
        Ok(parsed) => {
            // Derived chains must be buildable from the draft alone so the
            // live indicator catches Conform-without-FPS and Resample-without-
            // speed before execution, not just malformed field syntax.
            if let Err(err) = parsed.temporal() {
                return invalid_state(&err);
            }
            if let Err(err) = parsed.video_chain() {
                return invalid_state(&err);
            }
            // Video Conform derives audio speed from the temporal clock, so a
            // video draft with Conform + Resample is valid without `--speed`.
            if let Err(err) = parsed.audio_chain_for_video() {
                return invalid_state(&err);
            }
            let mut stages = Vec::new();
            if parsed.has_spatial() {
                stages.push("spatial");
            }
            if parsed.has_temporal() {
                stages.push("temporal");
            }
            if parsed.has_audio() {
                stages.push("audio");
            }
            let summary = if stages.is_empty() {
                "no active stages".to_owned()
            } else {
                stages.join(" + ")
            };
            FxValidationState::Valid { summary }
        }
        Err(err) => invalid_state(&err),
    }
}

fn invalid_state(err: &FxError) -> FxValidationState {
    let (field, message) = match err {
        FxError::Parse { field, source } => (*field, gui_error_text(&source.to_string())),
        FxError::Validation(reason) => ("plan", gui_error_text(reason)),
    };
    FxValidationState::Invalid { field, message }
}

/// Validate a prepared image plan against the parsed FX chain.
///
/// # Errors
///
/// Returns an error when the image chain violates the plan's filter invariants.
pub fn validate_image(
    parsed: &ParsedFx,
    plan: &fastconv_domain::ImageBatchPlan,
) -> Result<(), FxError> {
    fastconv_filters::validate_image_batch_plan(plan, &parsed.image_chain())?;
    Ok(())
}

/// Validate a prepared audio plan against the parsed FX chain.
///
/// # Errors
///
/// Returns an error for invalid parsed FX values or an audio plan that breaks
/// filter invariants.
pub fn validate_audio(
    parsed: &ParsedFx,
    plan: &fastconv_domain::AudioBatchPlan,
) -> Result<(), FxError> {
    fastconv_filters::validate_audio_batch_plan(plan, &parsed.audio_chain()?)?;
    Ok(())
}

/// Validate a prepared video plan, including forced-NVDEC legality.
///
/// # Errors
///
/// Returns an error for invalid parsed FX values, forced-NVDEC incompatibility,
/// or a video plan that breaks filter invariants.
pub fn validate_video(
    parsed: &ParsedFx,
    plan: &fastconv_domain::VideoTranscodePlan,
    target: &std::path::Path,
    decode: fastconv_domain::HardwareDecodeBackend,
) -> Result<(), FxError> {
    let video_chain = parsed.video_chain()?;
    // Video audio retiming is driven by the temporal clock, which Conform FPS
    // supplies implicitly. The standalone chain would reject that valid case.
    let audio_chain = parsed.audio_chain_for_video()?;
    fastconv_filters::validate_forced_nvdec(decode, &video_chain, target)?;
    fastconv_filters::validate_video_transcode_plan(plan, &video_chain, &audio_chain)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Pipeline filter adapters (reuse fastconv-filters kernels, bounded scratch).
// ---------------------------------------------------------------------------

/// State for [`GuiSpatialFilter`]: one reusable processor per worker.
#[derive(Debug)]
pub struct GuiSpatialState {
    processor: SpatialProcessor,
}

/// Spatial adapter built from a validated `ImageFilterChain`.
#[derive(Clone, Copy, Debug)]
pub struct GuiSpatialFilter {
    chain: ImageFilterChain,
    alignment: u32,
}

impl GuiSpatialFilter {
    /// Build an adapter for the given chain and codec pixel alignment.
    #[must_use]
    pub const fn new(chain: ImageFilterChain, alignment: u32) -> Self {
        Self { chain, alignment }
    }

    fn error(err: &SpatialError) -> PipelineError {
        PipelineError::SpatialFilterFailed {
            reason: err.to_string(),
        }
    }
}

impl SpatialFilter for GuiSpatialFilter {
    type State = GuiSpatialState;

    fn new_state(&self) -> Self::State {
        GuiSpatialState {
            processor: SpatialProcessor::new(self.chain),
        }
    }

    fn new_state_with_max_bytes(&self, max_scratch_bytes: usize) -> Self::State {
        GuiSpatialState {
            processor: SpatialProcessor::with_max_bytes(self.chain, max_scratch_bytes),
        }
    }

    fn is_active(&self) -> bool {
        self.chain.has_spatial_filters()
    }

    fn target_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
        self.chain
            .resolve_dimensions(width, height, self.alignment)
            .map_err(|err| Self::error(&SpatialError::ResizeFailed(err.to_string())))
    }

    fn workspace_bytes(
        &self,
        src_width: u32,
        src_height: u32,
        dst_width: u32,
        dst_height: u32,
    ) -> u64 {
        SpatialProcessor::new(self.chain)
            .workspace_bytes(src_width, src_height, dst_width, dst_height)
    }

    fn filter_packed(
        &self,
        state: &mut Self::State,
        dst: &mut Vec<u8>,
        src: PackedSource<'_>,
    ) -> Result<PackedFilterResult, PipelineError> {
        let format = match src.format {
            PackedFormat::L8 => PackedPixelFormat::L8,
            PackedFormat::La8 => PackedPixelFormat::La8,
            PackedFormat::Rgb8 => PackedPixelFormat::Rgb8,
            PackedFormat::Rgba8 => PackedPixelFormat::Rgba8,
        };
        let output = state
            .processor
            .filter_packed(
                src.pixels,
                src.width,
                src.height,
                format,
                dst,
                self.alignment,
                fastconv_domain::YuvColor::default(),
            )
            .map_err(|err| Self::error(&err))?;
        Ok(PackedFilterResult {
            width: output.width,
            height: output.height,
            format: src.format,
            byte_len: output.byte_len,
        })
    }

    fn filter_yuv420(
        &self,
        state: &mut Self::State,
        dst: &mut Yuv420Destination,
        src: Yuv420Source<'_>,
    ) -> Result<(), PipelineError> {
        let (width, height) = state
            .processor
            .filter_yuv420(
                src.y,
                src.u,
                src.v,
                src.width,
                src.height,
                &mut dst.y,
                &mut dst.u,
                &mut dst.v,
                self.alignment,
                src.color,
            )
            .map_err(|err| Self::error(&err))?;
        dst.width = width;
        dst.height = height;
        Ok(())
    }

    fn filter_nv12(
        &self,
        state: &mut Self::State,
        dst: &mut Nv12Destination,
        src: Nv12Source<'_>,
    ) -> Result<(), PipelineError> {
        let (width, height) = state
            .processor
            .filter_nv12(
                src.y,
                src.uv,
                src.width,
                src.height,
                src.y_pitch,
                src.uv_pitch,
                &mut dst.y,
                &mut dst.uv,
                self.alignment,
                src.color,
            )
            .map_err(|err| Self::error(&err))?;
        dst.width = width;
        dst.height = height;
        Ok(())
    }
}

/// Per-worker temporal clock with an exact rational speed ratio.
pub struct GuiTemporalState {
    /// Present only when a speed/FPS filter is active. Trim-only jobs keep a
    /// `None` clock: `next_frame` handles trimming without validating src FPS.
    clock: Option<TemporalFrameClock>,
    speed_num: u64,
    speed_den: u64,
    trim_shift_us: Option<i64>,
}

/// Temporal adapter from validated speed/FPS/trim values.
#[derive(Clone, Copy, Debug)]
pub struct GuiTemporalFilter {
    filter: Option<TemporalFilter>,
    trim: Option<TrimRange>,
}

impl GuiTemporalFilter {
    /// Build a temporal adapter; `None` filter means trim-only.
    #[must_use]
    pub const fn new(filter: Option<TemporalFilter>, trim: Option<TrimRange>) -> Self {
        Self { filter, trim }
    }

    fn error(reason: impl std::fmt::Display) -> PipelineError {
        PipelineError::TemporalFilterFailed {
            reason: reason.to_string(),
        }
    }

    fn to_pipeline_fps(fps: FilterRationalFps) -> Result<RationalFps, PipelineError> {
        RationalFps::new(fps.numerator(), fps.denominator())
    }

    fn to_filter_fps(fps: RationalFps) -> Result<FilterRationalFps, PipelineError> {
        FilterRationalFps::new(fps.numerator(), fps.denominator()).map_err(Self::error)
    }

    fn speed_ratio(
        filter: TemporalFilter,
        src: FilterRationalFps,
    ) -> Result<(u64, u64), PipelineError> {
        let rational = match filter {
            TemporalFilter::ResampleFps { .. } => return Ok((1, 1)),
            TemporalFilter::Speed { speed, .. } => {
                FilterRationalFps::from_speed(speed).map_err(Self::error)?
            }
            TemporalFilter::ConformFps { fps } => {
                let out = FilterRationalFps::from_target(fps).map_err(Self::error)?;
                out.divided_by(src).map_err(Self::error)?
            }
        };
        Ok((
            u64::from(rational.numerator()),
            u64::from(rational.denominator()),
        ))
    }
}

impl VideoTemporalFilter for GuiTemporalFilter {
    type State = GuiTemporalState;

    fn new_state_for_fps(&self, src_fps: RationalFps) -> Result<Self::State, PipelineError> {
        let Some(filter) = self.filter else {
            // Trim-only: no clock is needed and no source FPS is validated as
            // a target. `next_frame` returns explicit trim emissions directly.
            return Ok(GuiTemporalState {
                clock: None,
                speed_num: 1,
                speed_den: 1,
                trim_shift_us: None,
            });
        };
        let src = Self::to_filter_fps(src_fps)?;
        // The explicit filter is the target; `src_fps` is only the input rate.
        // Validating it here would reject odd rational sources (e.g. 1250/1)
        // even when the requested filter is a perfectly valid 30 FPS.
        let (speed_num, speed_den) = Self::speed_ratio(filter, src)?;
        let clock = TemporalFrameClock::new(filter, src).map_err(Self::error)?;
        Ok(GuiTemporalState {
            clock: Some(clock),
            speed_num,
            speed_den,
            trim_shift_us: None,
        })
    }

    fn is_active(&self) -> bool {
        self.filter.is_some() || self.trim.is_some()
    }

    fn trim(&self) -> Option<TrimRange> {
        self.trim
    }

    fn output_fps(&self, src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
        let Some(filter) = self.filter else {
            return Ok(src_fps);
        };
        let src = Self::to_filter_fps(src_fps)?;
        let clock = TemporalFrameClock::new(filter, src).map_err(Self::error)?;
        Self::to_pipeline_fps(clock.output_fps())
    }

    fn effective_speed(&self, src_fps: RationalFps) -> Result<f64, PipelineError> {
        let Some(filter) = self.filter else {
            return Ok(1.0);
        };
        filter
            .effective_speed(src_fps.as_f64())
            .map_err(Self::error)
    }

    fn next_frame(
        &self,
        state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, PipelineError> {
        let (pts_us, keep) = match self.trim {
            Some(trim) if trim.contains(pts_us) => (
                pts_us.saturating_sub(i64::try_from(trim.start_us()).unwrap_or(i64::MAX)),
                true,
            ),
            Some(_) => (pts_us, false),
            None => (pts_us, true),
        };
        if !keep {
            return Ok(TemporalEmission::with_explicit(
                0,
                0,
                RationalFps::new(1, 1)?,
                pts_us,
                duration_us,
            ));
        }
        if self.filter.is_none() {
            return Ok(TemporalEmission::with_explicit(
                0,
                1,
                RationalFps::new(1, 1)?,
                pts_us,
                duration_us,
            ));
        }
        if state.trim_shift_us.is_none() {
            // Only a trimmed timeline needs rebasing to the trim start. A
            // nonzero-start video without trim must keep its original PTS
            // offset when a speed/FPS filter runs.
            let shift = self.trim.map_or(0, |_| {
                let scaled = (i128::from(pts_us) * i128::from(state.speed_den)
                    + i128::from(state.speed_num) / 2)
                    / i128::from(state.speed_num).max(1);
                i64::try_from(scaled).unwrap_or(i64::MAX)
            });
            state.trim_shift_us = Some(shift);
        }
        let clock = state.clock.as_mut().ok_or_else(|| {
            Self::error("temporal clock is missing while a speed/FPS filter is active")
        })?;
        let emission: FrameEmission = clock.next_frame(pts_us, duration_us).map_err(Self::error)?;
        let out_fps = Self::to_pipeline_fps(emission.output_fps())?;
        let natural = TemporalEmission::new(emission.first_index(), emission.count(), out_fps);
        if let Some(shift) = state.trim_shift_us
            && shift != 0
            && emission.count() > 0
        {
            let timing = natural.timing(0);
            return Ok(TemporalEmission::with_explicit(
                emission.first_index(),
                emission.count(),
                out_fps,
                timing.pts_us.saturating_add(shift),
                timing.duration_us,
            ));
        }
        Ok(natural)
    }
}

/// Bounded trim selector: copies frames without clamping so the final volume
/// stage can scale over-range float PCM (same ordering as `fastconv-fx`).
#[derive(Debug)]
struct GuiTrimSelector {
    range: TrimRange,
    sample_rate: u32,
    channels: u16,
    next_frame: u64,
    kept_frames: u64,
}

impl GuiTrimSelector {
    fn push(&mut self, pcm: &[f32], out: &mut Vec<f32>) -> Result<(), PipelineError> {
        let channels = usize::from(self.channels);
        if !pcm.len().is_multiple_of(channels) {
            return Err(GuiAudioFilter::error(format!(
                "audio block of {} samples is not aligned to {channels} channels",
                pcm.len()
            )));
        }
        let rate = u128::from(self.sample_rate);
        for frame in pcm.chunks_exact(channels) {
            let index = self.next_frame;
            self.next_frame = self.next_frame.saturating_add(1);
            let offset_us = u128::from(index).saturating_mul(1_000_000) / rate;
            let pts_us = i64::try_from(offset_us).unwrap_or(i64::MAX);
            if self.range.contains(pts_us) {
                out.extend_from_slice(frame);
                self.kept_frames = self.kept_frames.saturating_add(1);
            }
        }
        Ok(())
    }
}

const STAGE_CHUNK_FRAMES: usize = 4096;

/// Per-worker audio state with at most two bounded scratch buffers.
pub struct GuiAudioState {
    trim: Option<GuiTrimSelector>,
    speed: Option<AudioSpeedProcessor>,
    trimmed: Vec<f32>,
    sped: Vec<f32>,
}

/// Audio adapter: trim → speed → volume, then clamp to `[-1.0, 1.0]`.
#[derive(Clone, Copy, Debug)]
pub struct GuiAudioFilter {
    trim: Option<TrimRange>,
    volume: VolumeGain,
    /// In video mode the pipeline owns frame selection, so the PCM adapter
    /// only applies volume and retiming instead of trimming twice.
    pipeline_trim: bool,
    /// Video mode can receive its speed from the temporal clock at runtime.
    video_dynamic: bool,
    speed: Option<f64>,
    mode: AudioSpeedMode,
}

impl GuiAudioFilter {
    /// Build a standalone audio adapter from parsed values.
    #[must_use]
    pub fn for_audio(
        trim: Option<TrimRange>,
        volume: Option<VolumeGain>,
        speed: Option<SpeedFactor>,
        mode: AudioSpeedMode,
    ) -> Self {
        Self {
            trim,
            volume: volume.unwrap_or(VolumeGain::UNITY),
            pipeline_trim: false,
            video_dynamic: false,
            speed: speed.map(SpeedFactor::get),
            mode,
        }
    }

    /// Build a video-mode adapter: trim is applied by the pipeline and speed is
    /// supplied by the temporal clock, so this adapter stays speed-sync capable.
    #[must_use]
    pub fn for_video(
        trim: Option<TrimRange>,
        volume: Option<VolumeGain>,
        speed: Option<SpeedFactor>,
        mode: AudioSpeedMode,
    ) -> Self {
        Self {
            pipeline_trim: true,
            video_dynamic: true,
            ..Self::for_audio(trim, volume, speed, mode)
        }
    }

    fn error(reason: impl std::fmt::Display) -> PipelineError {
        PipelineError::AudioFilterFailed {
            reason: reason.to_string(),
        }
    }

    fn apply_volume(&self, samples: &[f32], out: &mut Vec<f32>) {
        let gain = self.volume.get();
        for sample in samples {
            let scaled = f64::from(*sample) * gain;
            let finite = if scaled.is_finite() { scaled } else { 0.0 };
            let clamped = finite.clamp(-1.0, 1.0);
            #[allow(
                clippy::cast_possible_truncation,
                reason = "clamped to [-1.0, 1.0] before narrowing to f32"
            )]
            let value = clamped as f32;
            out.push(value);
        }
    }
}

impl AudioPcmFilter for GuiAudioFilter {
    type State = GuiAudioState;

    fn is_active(&self) -> bool {
        self.video_dynamic
            || self.trim.is_some()
            || !self.volume.is_unity()
            || self
                .speed
                .is_some_and(|speed| !SpeedFactor::is_unity_value(speed))
    }

    fn trim(&self) -> Option<TrimRange> {
        self.pipeline_trim.then_some(self.trim).flatten()
    }

    fn supports_speed_sync(&self) -> bool {
        self.video_dynamic || self.speed.is_none()
    }

    fn speed_factor(&self) -> f64 {
        self.speed.unwrap_or(1.0)
    }

    fn new_state(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
    ) -> Result<Self::State, PipelineError> {
        let speed = speed_override.or(self.speed);
        let speed_processor = speed
            .filter(|value| !SpeedFactor::is_unity_value(*value))
            .map(|value| {
                AudioSpeedProcessor::new(sample_rate, channels, value, self.mode)
                    .map_err(Self::error)
            })
            .transpose()?;
        // Standalone audio owns the trim; in video mode the pipeline selects
        // frames, so this adapter only retimes and applies volume.
        let trim = if let (false, Some(range)) = (self.pipeline_trim, self.trim) {
            if sample_rate == 0 || channels == 0 {
                return Err(Self::error(format!(
                    "invalid audio format for trim/volume: {sample_rate} Hz, {channels} channels"
                )));
            }
            Some(GuiTrimSelector {
                range,
                sample_rate,
                channels,
                next_frame: 0,
                kept_frames: 0,
            })
        } else {
            None
        };
        Ok(GuiAudioState {
            trim,
            speed: speed_processor,
            trimmed: Vec::new(),
            sped: Vec::new(),
        })
    }

    fn new_state_with_max_bytes(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
        max_scratch_bytes: usize,
    ) -> Result<Self::State, PipelineError> {
        let speed = speed_override.or(self.speed);
        let speed_processor = speed
            .filter(|value| !SpeedFactor::is_unity_value(*value))
            .map(|value| {
                AudioSpeedProcessor::with_max_buffer_bytes(
                    sample_rate,
                    channels,
                    value,
                    self.mode,
                    max_scratch_bytes,
                )
                .map_err(Self::error)
            })
            .transpose()?;
        // Standalone audio owns the trim; in video mode the pipeline selects
        // frames, so this adapter only retimes and applies volume.
        let trim = if let (false, Some(range)) = (self.pipeline_trim, self.trim) {
            if sample_rate == 0 || channels == 0 {
                return Err(Self::error(format!(
                    "invalid audio format for trim/volume: {sample_rate} Hz, {channels} channels"
                )));
            }
            Some(GuiTrimSelector {
                range,
                sample_rate,
                channels,
                next_frame: 0,
                kept_frames: 0,
            })
        } else {
            None
        };
        Ok(GuiAudioState {
            trim,
            speed: speed_processor,
            trimmed: Vec::new(),
            sped: Vec::new(),
        })
    }

    fn scratch_bytes_upper_bound(&self, _sample_rate: u32, channels: u16) -> usize {
        if !self.is_active() {
            return 0;
        }
        // The video path receives its speed from the temporal clock, so bound
        // the worst-case six-stage chain there instead of assuming 1x.
        // Drop an explicit 1x before the fallback: it is no speed change, so a
        // clock-driven video job still needs the full retiming bound. Standalone
        // audio has no fallback and continues to report no speed workspace.
        let bound_speed = self
            .speed
            .filter(|value| !SpeedFactor::is_unity_value(*value))
            .or(self.video_dynamic.then_some(64.0));
        let workspace = bound_speed.map_or(0, |value| {
            audio_speed_workspace_upper_bound(channels, value, self.mode)
        });
        // Reusable stage buffers: the trimmed piece (one PCM chunk) plus the
        // sped piece, whose peak is the speed processor's per-push output
        // bound for one chunk — a slowdown expands it well past one chunk.
        // The workspace bound above sizes the stage count from the fastest
        // fallback speed, but per-push output peaks at the slowest speed the
        // clock can emit, so a video job takes the maximum of both ends.
        // Stage buffers are retained across pushes (`clear` keeps capacity),
        // and Vec growth can leave capacity at twice the peak length, hence
        // the factor of two.
        let sped_frames = bound_speed.map_or(STAGE_CHUNK_FRAMES, |value| {
            let bound = audio_speed_output_upper_bound_frames(STAGE_CHUNK_FRAMES, value, self.mode);
            if self.video_dynamic {
                bound.max(audio_speed_output_upper_bound_frames(
                    STAGE_CHUNK_FRAMES,
                    SpeedFactor::MIN,
                    self.mode,
                ))
            } else {
                bound
            }
        });
        let stages = usize::from(channels.min(MAX_AUDIO_CHANNELS))
            .saturating_mul(STAGE_CHUNK_FRAMES.saturating_add(sped_frames))
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        workspace.saturating_add(stages)
    }

    fn peak_output_upper_bound_frames(
        &self,
        input_frames: usize,
        _channels: u16,
        speed_override: Option<f64>,
    ) -> usize {
        let speed = speed_override
            .or(self.speed)
            .filter(|value| !SpeedFactor::is_unity_value(*value));
        match speed {
            Some(value) => audio_speed_output_upper_bound_frames(input_frames, value, self.mode)
                .max(audio_speed_finish_output_upper_bound_frames(
                    value, self.mode,
                )),
            None => input_frames,
        }
    }

    fn push(
        &self,
        state: &mut Self::State,
        pcm: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), PipelineError> {
        let trimmed = if let Some(trim) = state.trim.as_mut() {
            state.trimmed.clear();
            trim.push(pcm, &mut state.trimmed).map_err(Self::error)?;
            state.trimmed.as_slice()
        } else {
            pcm
        };
        let sped = if let Some(speed) = state.speed.as_mut() {
            state.sped.clear();
            speed.push(trimmed, &mut state.sped).map_err(Self::error)?;
            state.sped.as_slice()
        } else {
            trimmed
        };
        self.apply_volume(sped, out);
        Ok(())
    }

    fn finish(&self, state: &mut Self::State, out: &mut Vec<f32>) -> Result<(), PipelineError> {
        if state
            .trim
            .as_ref()
            .is_some_and(|trim| trim.kept_frames == 0)
        {
            return Err(Self::error("trim selected no audio frames"));
        }
        let Some(speed) = state.speed.as_mut() else {
            return Ok(());
        };
        state.sped.clear();
        speed.finish(&mut state.sped).map_err(Self::error)?;
        self.apply_volume(&state.sped, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastconv_domain::ImageOutputFormat;
    use fastconv_pipeline::NoopSpatialFilter;

    #[test]
    fn empty_draft_is_idle() {
        assert_eq!(validate_draft(&FxDraft::default()), FxValidationState::Idle);
    }

    #[test]
    fn valid_chains_are_accepted() -> Result<(), Box<dyn std::error::Error>> {
        let draft = FxDraft {
            scale: "64x64".to_owned(),
            crop: "32x32+0+0".to_owned(),
            pad: "80x80:0:0:#102030".to_owned(),
            trim: "0.0..0.5".to_owned(),
            speed: "1.5x".to_owned(),
            fps: "30".to_owned(),
            volume: "-6dB".to_owned(),
            algorithm: "lanczos3".to_owned(),
            ..FxDraft::default()
        };
        let state = validate_draft(&draft);
        assert!(
            matches!(state, FxValidationState::Valid { .. }),
            "{state:?}"
        );
        let parsed = parse_draft(&draft)?;
        assert!(parsed.has_spatial());
        assert!(parsed.has_temporal());
        assert!(parsed.has_audio());
        let _image = parsed.image_chain();
        let _video = parsed.video_chain()?;
        let _audio = parsed.audio_chain()?;
        let filter = GuiSpatialFilter::new(parsed.image_chain(), 1);
        assert!(SpatialFilter::is_active(&filter));
        assert!(!NoopSpatialFilter.is_active());
        Ok(())
    }

    #[test]
    fn invalid_fields_are_rejected_with_the_field_name() {
        let cases = [
            ("scale", "bogus"),
            ("crop", "bad-crop"),
            ("pad", "??"),
            ("trim", "1.0..0.0"),
            ("speed", "0"),
            ("fps", "0"),
            ("volume", "abc"),
            ("algorithm", "nearest"),
        ];
        for (field, raw) in cases {
            let draft = match field {
                "scale" => FxDraft {
                    scale: raw.to_owned(),
                    ..FxDraft::default()
                },
                "crop" => FxDraft {
                    crop: raw.to_owned(),
                    ..FxDraft::default()
                },
                "pad" => FxDraft {
                    pad: raw.to_owned(),
                    ..FxDraft::default()
                },
                "trim" => FxDraft {
                    trim: raw.to_owned(),
                    ..FxDraft::default()
                },
                "speed" => FxDraft {
                    speed: raw.to_owned(),
                    ..FxDraft::default()
                },
                "fps" => FxDraft {
                    fps: raw.to_owned(),
                    ..FxDraft::default()
                },
                "volume" => FxDraft {
                    volume: raw.to_owned(),
                    ..FxDraft::default()
                },
                _ => FxDraft {
                    algorithm: raw.to_owned(),
                    ..FxDraft::default()
                },
            };
            match validate_draft(&draft) {
                FxValidationState::Invalid {
                    field: reported,
                    message,
                } => {
                    assert_eq!(reported, field);
                    assert_ne!(message, "");
                }
                other => unreachable!("expected invalid {field}, got {other:?}"),
            }
        }
    }

    #[test]
    fn unity_speed_is_not_an_audio_retiming_request() -> Result<(), Box<dyn std::error::Error>> {
        let draft = FxDraft {
            speed: "1x".to_owned(),
            ..FxDraft::default()
        };
        let parsed = parse_draft(&draft)?;
        assert!(parsed.speed.is_some_and(SpeedFactor::is_unity));
        assert!(!parsed.has_audio());
        assert!(!parsed.has_temporal());
        assert_eq!(parsed.audio_chain()?.speed(), None);
        assert_eq!(parsed.temporal()?, None);
        Ok(())
    }

    #[test]
    fn explicit_fps_does_not_validate_the_source_rate_as_a_target()
    -> Result<(), Box<dyn std::error::Error>> {
        let draft = FxDraft {
            fps: "30".to_owned(),
            ..FxDraft::default()
        };
        let parsed = parse_draft(&draft)?;
        let filter = GuiTemporalFilter::new(parsed.temporal()?, None);
        // 1250/1 fps (800 µs frames) would be rejected if the source rate were
        // validated as the filter target; the explicit 30 fps filter is valid.
        let src = RationalFps::new(1250, 1)?;
        let state = VideoTemporalFilter::new_state_for_fps(&filter, src)?;
        assert!(state.clock.is_some());
        let out = VideoTemporalFilter::output_fps(&filter, src)?;
        assert!((out.as_f64() - 30.0).abs() < 0.001);
        Ok(())
    }

    #[test]
    fn trim_only_temporal_state_needs_no_clock() -> Result<(), Box<dyn std::error::Error>> {
        let trim = TrimRange::parse("1..2")?;
        let filter = GuiTemporalFilter::new(None, Some(trim));
        assert!(VideoTemporalFilter::is_active(&filter));
        let src = RationalFps::new(1250, 1)?;
        let state = VideoTemporalFilter::new_state_for_fps(&filter, src)?;
        assert!(state.clock.is_none());
        Ok(())
    }

    #[test]
    fn audio_and_temporal_adapters_report_activity() -> Result<(), Box<dyn std::error::Error>> {
        let draft = FxDraft {
            trim: "0.0..0.25".to_owned(),
            volume: "2.0".to_owned(),
            speed: "2.0".to_owned(),
            ..FxDraft::default()
        };
        let parsed = parse_draft(&draft)?;
        let audio = GuiAudioFilter::for_audio(
            parsed.trim,
            parsed.volume,
            parsed.speed,
            parsed.audio_speed_mode,
        );
        assert!(AudioPcmFilter::is_active(&audio));
        let temporal = GuiTemporalFilter::new(parsed.temporal()?, parsed.trim);
        assert!(VideoTemporalFilter::is_active(&temporal));
        let fps = RationalFps::new(30, 1)?;
        let out = VideoTemporalFilter::output_fps(&temporal, fps)?;
        assert!(out.as_f64() > 0.0);
        Ok(())
    }

    #[test]
    fn video_audio_filter_exposes_trim_and_speed_sync() -> Result<(), Box<dyn std::error::Error>> {
        let trim = TrimRange::parse("1..2")?;
        let volume = VolumeGain::new(0.5)?;
        let speed = SpeedFactor::new(2.0)?;
        let audio = GuiAudioFilter::for_audio(
            Some(trim),
            Some(volume),
            Some(speed),
            AudioSpeedMode::default(),
        );
        let video = GuiAudioFilter::for_video(
            Some(trim),
            Some(volume),
            Some(speed),
            AudioSpeedMode::Resample,
        );

        // Standalone audio trims internally; video reports trim to the pipeline.
        assert_eq!(AudioPcmFilter::trim(&audio), None);
        assert_eq!(AudioPcmFilter::trim(&video), Some(trim));
        assert!(!AudioPcmFilter::supports_speed_sync(&audio));
        assert!(AudioPcmFilter::supports_speed_sync(&video));
        assert_eq!(AudioPcmFilter::speed_factor(&video), 2.0);
        Ok(())
    }

    #[test]
    fn video_audio_filter_bounds_worst_case_scratch_bytes() {
        let channels = 2;
        let idle_audio = GuiAudioFilter::for_audio(None, None, None, AudioSpeedMode::default());
        let idle_video = GuiAudioFilter::for_video(None, None, None, AudioSpeedMode::default());
        let explicit_audio = GuiAudioFilter::for_audio(
            None,
            None,
            SpeedFactor::new(8.0).ok(),
            AudioSpeedMode::default(),
        );

        assert_eq!(
            AudioPcmFilter::scratch_bytes_upper_bound(&idle_audio, 48_000, channels),
            0
        );
        let video_bound = AudioPcmFilter::scratch_bytes_upper_bound(&idle_video, 48_000, channels);
        let explicit_bound =
            AudioPcmFilter::scratch_bytes_upper_bound(&explicit_audio, 48_000, channels);
        assert!(video_bound > 0);
        assert!(
            video_bound >= explicit_bound,
            "video bound {video_bound} must cover explicit speed bound {explicit_bound}"
        );

        // The sped stage peaks at the slowest clock speed, not the 64x
        // workspace fallback; retained stage capacity is charged at twice
        // the peak length.
        let sped_frames = audio_speed_output_upper_bound_frames(
            STAGE_CHUNK_FRAMES,
            64.0,
            AudioSpeedMode::PreservePitch,
        )
        .max(audio_speed_output_upper_bound_frames(
            STAGE_CHUNK_FRAMES,
            SpeedFactor::MIN,
            AudioSpeedMode::PreservePitch,
        ));
        let stages = usize::from(channels)
            .saturating_mul(STAGE_CHUNK_FRAMES.saturating_add(sped_frames))
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        let worst =
            audio_speed_workspace_upper_bound(channels, 64.0, AudioSpeedMode::PreservePitch)
                .saturating_add(stages);
        assert_eq!(video_bound, worst);

        // The output bound must be speed-aware: a 0.5x slowdown expands one
        // 4096-frame piece to about 8192 output frames, far past identity.
        let slow_audio = GuiAudioFilter::for_audio(
            None,
            None,
            SpeedFactor::new(0.5).ok(),
            AudioSpeedMode::PreservePitch,
        );
        assert!(
            AudioPcmFilter::peak_output_upper_bound_frames(
                &slow_audio,
                STAGE_CHUNK_FRAMES,
                channels,
                None,
            ) >= 2 * STAGE_CHUNK_FRAMES
        );
        assert_eq!(
            AudioPcmFilter::peak_output_upper_bound_frames(
                &idle_video,
                STAGE_CHUNK_FRAMES,
                channels,
                Some(0.5),
            ),
            AudioPcmFilter::peak_output_upper_bound_frames(
                &slow_audio,
                STAGE_CHUNK_FRAMES,
                channels,
                None,
            )
        );

        // An explicit 1x is not a speed change: the video fallback must still
        // bound the clock-driven workspace, while standalone audio reports 0.
        let unity = SpeedFactor::new(1.0).ok();
        let unity_video = GuiAudioFilter::for_video(None, None, unity, AudioSpeedMode::default());
        let unity_audio = GuiAudioFilter::for_audio(None, None, unity, AudioSpeedMode::default());
        assert_eq!(
            AudioPcmFilter::scratch_bytes_upper_bound(&unity_video, 48_000, channels),
            video_bound
        );
        assert_eq!(
            AudioPcmFilter::scratch_bytes_upper_bound(&unity_audio, 48_000, channels),
            0
        );
    }

    #[test]
    fn forced_nvdec_rejects_spatial_filters() -> Result<(), Box<dyn std::error::Error>> {
        let parsed = parse_draft(&FxDraft {
            scale: "32x32".to_owned(),
            ..FxDraft::default()
        })?;
        let chain = parsed.video_chain()?;
        let target = std::path::Path::new("/tmp/out.mp4");
        assert!(
            fastconv_filters::validate_forced_nvdec(
                fastconv_domain::HardwareDecodeBackend::Nvdec,
                &chain,
                target,
            )
            .is_err()
        );
        assert!(
            fastconv_filters::validate_forced_nvdec(
                fastconv_domain::HardwareDecodeBackend::Auto,
                &chain,
                target,
            )
            .is_ok()
        );
        assert_eq!(ImageOutputFormat::Png.extension(), "png");
        Ok(())
    }

    #[test]
    fn rotate_flip_fps_mode_and_audio_speed_mode_parse_into_chains()
    -> Result<(), Box<dyn std::error::Error>> {
        let parsed = parse_draft(&FxDraft {
            rotate: "90".to_owned(),
            flip: "horizontal".to_owned(),
            fps: "30".to_owned(),
            fps_mode: "conform".to_owned(),
            ..FxDraft::default()
        })?;
        assert_eq!(parsed.rotate, Some(RotateAngle::Deg90));
        assert_eq!(parsed.flip, Some(FlipAxis::Horizontal));
        assert_eq!(parsed.fps_mode, FpsMode::Conform);

        // A 90° rotation swaps width/height; the shared spatial kernel owns the
        // rotated canvas, so the adapter resolves the swapped target dimensions.
        let filter = GuiSpatialFilter::new(parsed.image_chain(), 1);
        assert!(SpatialFilter::is_active(&filter));
        assert_eq!(SpatialFilter::target_dimensions(&filter, 16, 8)?, (8, 16));

        let temporal = parsed.temporal()?.ok_or("conform fps")?;
        assert!(matches!(temporal, TemporalFilter::ConformFps { .. }));

        let resampled = parse_draft(&FxDraft {
            speed: "2.0".to_owned(),
            audio_speed_mode: "resample".to_owned(),
            ..FxDraft::default()
        })?;
        assert_eq!(resampled.audio_speed_mode, AudioSpeedMode::Resample);
        assert_eq!(
            resampled.audio_chain()?.speed_mode(),
            AudioSpeedMode::Resample
        );
        Ok(())
    }

    #[test]
    fn invalid_new_fx_fields_are_rejected_live() {
        let conform_without_fps = FxDraft {
            fps_mode: "conform".to_owned(),
            ..FxDraft::default()
        };
        assert!(matches!(
            validate_draft(&conform_without_fps),
            FxValidationState::Invalid {
                field: "fps_mode",
                ..
            }
        ));

        let conform_with_speed = FxDraft {
            fps: "30".to_owned(),
            speed: "2.0".to_owned(),
            fps_mode: "conform".to_owned(),
            ..FxDraft::default()
        };
        assert!(
            validate_draft(&conform_with_speed)
                .label()
                .contains("FPS mode")
        );

        let resample_without_speed = FxDraft {
            audio_speed_mode: "resample".to_owned(),
            ..FxDraft::default()
        };
        assert!(matches!(
            validate_draft(&resample_without_speed),
            FxValidationState::Invalid {
                field: "audio_speed_mode",
                ..
            }
        ));

        for (field, value) in [
            ("rotate", "45"),
            ("flip", "diagonal"),
            ("fps_mode", "magic"),
        ] {
            let draft = FxDraft {
                rotate: if field == "rotate" {
                    value.to_owned()
                } else {
                    String::new()
                },
                flip: if field == "flip" {
                    value.to_owned()
                } else {
                    String::new()
                },
                fps_mode: if field == "fps_mode" {
                    value.to_owned()
                } else {
                    String::new()
                },
                ..FxDraft::default()
            };
            assert!(
                matches!(validate_draft(&draft), FxValidationState::Invalid { .. }),
                "invalid {field} must be reported"
            );
        }
    }

    #[test]
    fn conform_fps_supplies_video_resample_speed_without_an_explicit_speed()
    -> Result<(), Box<dyn std::error::Error>> {
        let draft = FxDraft {
            fps: "30".to_owned(),
            fps_mode: "conform".to_owned(),
            audio_speed_mode: "resample".to_owned(),
            ..FxDraft::default()
        };
        let parsed = parse_draft(&draft)?;
        assert_eq!(
            parsed.video_chain()?.audio_speed_mode(),
            AudioSpeedMode::Resample
        );
        assert!(matches!(
            parsed.temporal()?,
            Some(TemporalFilter::ConformFps { .. })
        ));
        assert!(parsed.audio_chain_for_video().is_ok());
        assert!(matches!(
            validate_draft(&draft),
            FxValidationState::Valid { .. }
        ));
        // Standalone audio still needs an explicit speed factor.
        assert!(parsed.audio_chain().is_err());

        let plain_resample = FxDraft {
            audio_speed_mode: "resample".to_owned(),
            ..FxDraft::default()
        };
        let parsed_plain = parse_draft(&plain_resample)?;
        assert!(parsed_plain.audio_chain_for_video().is_err());
        assert!(matches!(
            validate_draft(&plain_resample),
            FxValidationState::Invalid {
                field: "audio_speed_mode",
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn unity_speed_does_not_hide_a_conform_clock() -> Result<(), Box<dyn std::error::Error>> {
        let draft = FxDraft {
            fps: "30".to_owned(),
            fps_mode: "conform".to_owned(),
            speed: "1x".to_owned(),
            audio_speed_mode: "resample".to_owned(),
            ..FxDraft::default()
        };
        let parsed = parse_draft(&draft)?;
        assert!(matches!(
            parsed.temporal()?,
            Some(TemporalFilter::ConformFps { .. })
        ));
        assert!(parsed.audio_chain_for_video().is_ok());
        assert!(matches!(
            validate_draft(&draft),
            FxValidationState::Valid { .. }
        ));
        Ok(())
    }

    #[test]
    fn gui_audio_filter_passes_the_selected_speed_mode_to_the_processor()
    -> Result<(), Box<dyn std::error::Error>> {
        let speed = SpeedFactor::new(2.0)?;
        let preserve =
            GuiAudioFilter::for_audio(None, None, Some(speed), AudioSpeedMode::PreservePitch);
        let resample = GuiAudioFilter::for_audio(None, None, Some(speed), AudioSpeedMode::Resample);
        let state_preserve = AudioPcmFilter::new_state(&preserve, 48_000, 2, None)?;
        let state_resample = AudioPcmFilter::new_state(&resample, 48_000, 2, None)?;
        let processor_preserve = state_preserve.speed.ok_or("speed processor")?;
        let processor_resample = state_resample.speed.ok_or("speed processor")?;
        assert_eq!(processor_preserve.mode(), AudioSpeedMode::PreservePitch);
        assert_eq!(processor_resample.mode(), AudioSpeedMode::Resample);
        Ok(())
    }
}
