//! Plan-vs-filter validation for `fastconv`.
//!
//! The domain layer makes individual filters unrepresentable when invalid;
//! this crate makes *filter/plan combinations* unrepresentable. It is a pure
//! library: it performs no I/O and depends only on `fastconv-domain`.

#![forbid(unsafe_code)]

pub mod audio_extra;
pub mod audio_speed;
pub mod scale;
pub mod spatial;
pub mod temporal;

pub use audio_extra::{AudioExtraError, AudioTrimVolumeProcessor};
pub use audio_speed::{
    AudioSpeedError, AudioSpeedMode, AudioSpeedProcessor, DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES,
    MAX_AUDIO_CHANNELS, audio_speed_finish_output_upper_bound_frames,
    audio_speed_output_upper_bound_frames, audio_speed_workspace_upper_bound,
};
pub use scale::{
    DEFAULT_MAX_SCALE_BUFFER_BYTES, PackedPixelFormat, PackedResizer, ResizeAlgorithm, ScaleError,
    Yuv420Resizer, resize_workspace_upper_bound,
};
pub use spatial::{DEFAULT_MAX_SPATIAL_BUFFER_BYTES, PackedOutput, SpatialError, SpatialProcessor};
pub use temporal::{
    FrameEmission, FrameEmissionIter, MAX_DUPLICATES_PER_FRAME, MAX_RATIONAL_DEN,
    MAX_TOTAL_OUTPUT_FRAMES, OutputTiming, RationalFps, TemporalError, TemporalFrameClock,
};

use std::fmt;
use std::path::PathBuf;

#[cfg(test)]
use fastconv_domain::ScaleSpec;
use fastconv_domain::{
    AudioBatchPlan, AudioFilterChain, AudioTrackAction, FrameExtractionPlan, FrameSequencePlan,
    HardwareDecodeBackend, ImageBatchPlan, ImageFilterChain, ImageOutputFormat, StackFrame,
    StackTargetFormat, TemporalFilter, VideoCodec, VideoDecodeMode, VideoFilterChain,
    VideoRemuxPlan, VideoStreamInfo, VideoStreamKind, VideoTrackAction, VideoTranscodeItem,
    VideoTranscodePlan,
};

/// Maximum axis a video track can store (`u16` dimensions).
const VIDEO_U16_AXIS: u32 = 65_535;
/// MJPEG encoder limit, both per axis and on total pixels (`4096 * 4096`).
const MJPEG_MAX_AXIS: u32 = 8192;
const MJPEG_MAX_PIXELS: u64 = 16_777_216;
/// WebP RIFF canvas limit (14 bits per axis).
const WEBP_MAX_AXIS: u32 = 16_383;
/// ICO encoder limit.
const ICO_MAX_AXIS: u32 = 256;
/// HEVC-Intra/HEIC axis and luma-sample limits.
const HEIC_MAX_AXIS: u32 = 256 * 512;
/// Video-frame HEIC output limit, matching `fastconv-domain::frames`.
const HEIC_FRAME_MAX_PIXELS: u64 = 4_096 * 4_096;
/// Still-image HEIC output limit, shared with probe and the CPU pipeline
/// (half of `heifer`'s 2^28-pixel cap). Applying the smaller frame limit here
/// would reject an unfiltered image that probe admitted and the encoder accepts.
const HEIC_STILL_MAX_PIXELS: u64 = 128 * 1024 * 1024;

/// A filter chain is incompatible with a validated execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterValidationError {
    /// Remux plans copy packets byte-for-byte and cannot carry filters.
    FiltersOnRemux { chains: String },
    /// A stream-copied video track cannot be filtered before encoding.
    VideoFilterOnStreamCopy { target: PathBuf },
    /// A stream-copied audio track cannot have its timing changed.
    AudioTimingFilterOnStreamCopy { target: PathBuf },
    /// A video speed/conform filter would desynchronise an encoded audio track.
    /// Audio timing filters are not implemented yet, so the user must drop it.
    AudioSpeedRequiresDrop { target: PathBuf },
    /// An audio timing operation has no implemented execution path.
    UnsupportedAudioTiming { target: PathBuf, reason: String },
    /// NVDEC zero-copy paths cannot feed pixel filters: they would force a
    /// CPU round trip, which is rejected instead of silently falling back.
    PixelFilterOnNvdecZeroCopy { target: PathBuf },
    /// Post-filter dimensions violate the target codec/format limits.
    DimensionLimit {
        label: String,
        width: u32,
        height: u32,
        detail: String,
    },
    /// A scale needs known source dimensions to be resolved.
    UnknownSourceDimensions { target: PathBuf },
    /// An audio filter chain is internally inconsistent for this plan.
    InvalidAudioFilter { reason: String },
}

impl fmt::Display for FilterValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FiltersOnRemux { chains } => write!(
                f,
                "filters ({chains}) cannot be applied to a remux plan; use `video` to re-encode"
            ),
            Self::VideoFilterOnStreamCopy { target } => write!(
                f,
                "video filters cannot be applied to a stream-copied video track: {}",
                target.display()
            ),
            Self::AudioTimingFilterOnStreamCopy { target } => write!(
                f,
                "audio timing filters cannot be applied to a stream-copied audio track: {}; pass --acodec none to drop audio",
                target.display()
            ),
            Self::AudioSpeedRequiresDrop { target } => write!(
                f,
                "video speed/fps conform changes timeline duration, but audio timing filters are not implemented yet: {}; pass --acodec none to drop audio; if the external track is the problem, remove --add-audio/--replace-audio",
                target.display()
            ),
            Self::UnsupportedAudioTiming { target, reason } => write!(
                f,
                "unsupported audio timing for '{}': {reason}; pass --acodec none to drop audio",
                target.display()
            ),
            Self::PixelFilterOnNvdecZeroCopy { target } => write!(
                f,
                "pixel filters are incompatible with strict nvdec zero-copy: {}; use --hwdecode cpu",
                target.display()
            ),
            Self::DimensionLimit {
                label,
                width,
                height,
                detail,
            } => write!(
                f,
                "{label} rejects post-filter dimensions {width}x{height}: {detail}"
            ),
            Self::UnknownSourceDimensions { target } => write!(
                f,
                "cannot apply a scale to {} without known source dimensions",
                target.display()
            ),
            Self::InvalidAudioFilter { reason } => {
                write!(f, "invalid audio filter chain: {reason}")
            }
        }
    }
}

impl std::error::Error for FilterValidationError {}

/// Axis and pixel budget of one target codec or image format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DimensionLimits {
    max_axis: u32,
    max_pixels: u64,
    require_even: bool,
}

impl DimensionLimits {
    const UNLIMITED: Self = Self {
        max_axis: u32::MAX,
        max_pixels: u64::MAX,
        require_even: false,
    };
    const U16_AXIS: Self = Self {
        max_axis: VIDEO_U16_AXIS,
        ..Self::UNLIMITED
    };

    fn check(self, label: &str, width: u32, height: u32) -> Result<(), FilterValidationError> {
        let error = |detail: String| FilterValidationError::DimensionLimit {
            label: label.to_owned(),
            width,
            height,
            detail,
        };
        if self.require_even && (!width.is_multiple_of(2) || !height.is_multiple_of(2)) {
            return Err(error(
                "4:2:0 video requires even width and height".to_owned(),
            ));
        }
        if width > self.max_axis || height > self.max_axis {
            return Err(error(format!(
                "each axis must be at most {} pixels",
                self.max_axis
            )));
        }
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels > self.max_pixels {
            return Err(error(format!(
                "at most {} pixels are supported",
                self.max_pixels
            )));
        }
        Ok(())
    }
}

/// Dimension limits of a target video codec. Codecs not listed here store
/// each axis as a `u16` in the video track header.
#[must_use]
pub(crate) fn video_codec_limits(codec: VideoCodec) -> DimensionLimits {
    match codec {
        VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Av1 | VideoCodec::Vp9 => {
            DimensionLimits {
                require_even: true,
                ..DimensionLimits::U16_AXIS
            }
        }
        VideoCodec::Mjpeg => DimensionLimits {
            max_axis: MJPEG_MAX_AXIS,
            max_pixels: MJPEG_MAX_PIXELS,
            require_even: false,
        },
        VideoCodec::Webp => DimensionLimits {
            max_axis: WEBP_MAX_AXIS,
            ..DimensionLimits::UNLIMITED
        },
        VideoCodec::Gif => DimensionLimits {
            max_axis: VIDEO_U16_AXIS,
            ..DimensionLimits::UNLIMITED
        },
        VideoCodec::Heic => DimensionLimits {
            max_axis: HEIC_MAX_AXIS,
            max_pixels: HEIC_FRAME_MAX_PIXELS,
            require_even: false,
        },
        VideoCodec::Apng | VideoCodec::Jxl | VideoCodec::Avif => DimensionLimits::UNLIMITED,
        VideoCodec::Aac
        | VideoCodec::Opus
        | VideoCodec::Mp3
        | VideoCodec::Vorbis
        | VideoCodec::Flac
        | VideoCodec::Pcm
        | VideoCodec::TimedText
        | VideoCodec::Unknown => DimensionLimits::U16_AXIS,
    }
}

/// Dimension limits of a still-image output format.
#[must_use]
pub(crate) fn image_format_limits(format: ImageOutputFormat) -> DimensionLimits {
    match format {
        ImageOutputFormat::Ico => DimensionLimits {
            max_axis: ICO_MAX_AXIS,
            ..DimensionLimits::UNLIMITED
        },
        ImageOutputFormat::Webp => DimensionLimits {
            max_axis: WEBP_MAX_AXIS,
            ..DimensionLimits::UNLIMITED
        },
        ImageOutputFormat::Gif | ImageOutputFormat::Jpeg => DimensionLimits {
            max_axis: VIDEO_U16_AXIS,
            ..DimensionLimits::UNLIMITED
        },
        ImageOutputFormat::Heic => DimensionLimits {
            max_axis: HEIC_MAX_AXIS,
            max_pixels: HEIC_STILL_MAX_PIXELS,
            require_even: false,
        },
        ImageOutputFormat::Png
        | ImageOutputFormat::Bmp
        | ImageOutputFormat::Qoi
        | ImageOutputFormat::Tiff
        | ImageOutputFormat::Jxl
        | ImageOutputFormat::Avif
        | ImageOutputFormat::Pnm => DimensionLimits::UNLIMITED,
    }
}

#[cfg(test)]
fn resolve_dimensions(
    scale: Option<ScaleSpec>,
    src: (u32, u32),
    alignment: u32,
) -> Result<(u32, u32), FilterValidationError> {
    let Some(scale) = scale else {
        return Ok(src);
    };
    let dimensions = scale
        .resolve(src.0, src.1, alignment, u32::MAX)
        .map_err(|err| FilterValidationError::DimensionLimit {
            label: "scale".to_owned(),
            width: src.0,
            height: src.1,
            detail: err.to_string(),
        })?;
    Ok((dimensions.width().get(), dimensions.height().get()))
}

/// Resolves the *full* spatial chain (crop -> rotate/flip -> scale -> pad)
/// before comparing it with the target codec's limits.
fn resolve_chain_dimensions(
    chain: &ImageFilterChain,
    src: (u32, u32),
    alignment: u32,
) -> Result<(u32, u32), FilterValidationError> {
    if chain.is_empty() {
        return Ok(src);
    }
    chain
        .resolve_dimensions(src.0, src.1, alignment)
        .map_err(|err| FilterValidationError::DimensionLimit {
            label: "spatial filters".to_owned(),
            width: src.0,
            height: src.1,
            detail: err.to_string(),
        })
}

fn source_dimensions_for_chain(
    item: &VideoTranscodeItem,
    chain: &ImageFilterChain,
) -> Result<Option<(u32, u32)>, FilterValidationError> {
    let found = item.streams().iter().find_map(|stream| {
        stream
            .width()
            .zip(stream.height())
            .map(|(w, h)| (w.get(), h.get()))
    });
    if found.is_none() && !chain.is_empty() {
        return Err(FilterValidationError::UnknownSourceDimensions {
            target: item.target().to_path_buf(),
        });
    }
    Ok(found)
}

fn video_limits_for_item(item: &VideoTranscodeItem) -> (String, DimensionLimits) {
    let codec = match item.video_action() {
        VideoTrackAction::Encode(mode) => mode.codec().as_video_codec(),
        VideoTrackAction::Copy => item
            .streams()
            .iter()
            .find(|stream| stream.width().is_some() && stream.height().is_some())
            .map_or(VideoCodec::Unknown, VideoStreamInfo::codec),
    };
    (
        format!("{} video", codec.cli_name()),
        video_codec_limits(codec),
    )
}

/// Rejects any filter chain on a byte-for-byte remux plan.
///
/// # Errors
///
/// Returns [`FilterValidationError::FiltersOnRemux`] when either chain is
/// non-empty.
pub fn validate_video_remux_filters(
    plan: &VideoRemuxPlan,
    video: &VideoFilterChain,
    audio: &AudioFilterChain,
) -> Result<(), FilterValidationError> {
    // The plan has no encoding step, so even a scale that would otherwise be
    // legal has no place to execute. Naming the output keeps the message actionable.
    if video.is_empty() && audio.is_empty() {
        return Ok(());
    }
    let target = format!(".{}", plan.output_format().extension());
    let mut chains = Vec::new();
    if !video.is_empty() {
        chains.push(format!("video ({video}) -> {target}"));
    }
    if !audio.is_empty() {
        chains.push(format!("audio ({audio}) -> {target}"));
    }
    Err(FilterValidationError::FiltersOnRemux {
        chains: chains.join(" and "),
    })
}

/// Rejects pixel filters on a strict NVDEC zero-copy decode path.
///
/// # Errors
///
/// Returns [`FilterValidationError::PixelFilterOnNvdecZeroCopy`] when a
/// non-default pixel filter is combined with NVDEC decode.
pub fn validate_nvdec_zero_copy(
    decode: VideoDecodeMode,
    video: &VideoFilterChain,
    target: &std::path::Path,
) -> Result<(), FilterValidationError> {
    if decode.is_nvdec() && video.has_pixel_filters() {
        return Err(FilterValidationError::PixelFilterOnNvdecZeroCopy {
            target: target.to_path_buf(),
        });
    }
    Ok(())
}

/// Rejects pixel filters when NVDEC was explicitly forced via `--hwdecode nvdec`.
///
/// # Errors
///
/// Returns [`FilterValidationError::PixelFilterOnNvdecZeroCopy`] when a
/// non-default pixel filter is combined with a forced NVDEC request.
pub fn validate_forced_nvdec(
    backend: HardwareDecodeBackend,
    video: &VideoFilterChain,
    target: &std::path::Path,
) -> Result<(), FilterValidationError> {
    if backend == HardwareDecodeBackend::Nvdec && video.has_pixel_filters() {
        return Err(FilterValidationError::PixelFilterOnNvdecZeroCopy {
            target: target.to_path_buf(),
        });
    }
    Ok(())
}

/// True when the *video* filter changes the timeline a kept audio track must
/// follow. Resampling FPS and an explicit `1.0x` speed keep A/V alignment and
/// are legal with copied or encoded audio. A trim selects a different source
/// interval, so it changes timing for admission even without a speed change.
fn video_changes_timing(video: &VideoFilterChain) -> bool {
    video.trim().is_some()
        || match video.temporal() {
            Some(TemporalFilter::Speed { speed, .. }) => !speed.is_unity(),
            Some(TemporalFilter::ConformFps { .. }) => true,
            Some(TemporalFilter::ResampleFps { .. }) | None => false,
        }
}

/// True only when the video chain applies an actual tempo change that execution
/// can derive a non-unity audio speed from.
///
/// `ConformFps` is deliberately excluded: the derived speed is 1x when the
/// target fps matches the source, so a kept audio track's explicit speed would
/// be silently ignored. Validation has no source fps to *prove* a conform
/// changes tempo, so only an explicit non-unity `Speed` qualifies.
fn video_changes_audio_tempo(video: &VideoFilterChain) -> bool {
    matches!(
        video.temporal(),
        Some(TemporalFilter::Speed { speed, .. }) if !speed.is_unity()
    )
}

/// Whether the item has at least one source audio track.
fn item_has_source_audio(item: &VideoTranscodeItem) -> bool {
    item.streams()
        .iter()
        .any(|stream| stream.kind() == VideoStreamKind::Audio)
}

/// Whether any timing filter would change the timeline an audio track follows.
fn is_audio_timing_filter(video: &VideoFilterChain, audio: &AudioFilterChain) -> bool {
    video_changes_timing(video)
        || video.trim().is_some()
        || video.volume().is_some()
        || video.audio_speed_mode() != AudioSpeedMode::PreservePitch
        || audio.speed().is_some()
        || audio.trim().is_some()
        || audio.volume().is_some()
        || audio.speed_mode() != AudioSpeedMode::PreservePitch
}

/// Validates one transcode item against the filter chains that would run on it.
///
/// # Errors
///
/// Returns a [`FilterValidationError`] when a filter cannot be executed on the
/// item's track actions/decode path, or when post-filter dimensions violate the
/// target codec's limits.
pub fn validate_video_transcode_item(
    item: &VideoTranscodeItem,
    video: &VideoFilterChain,
    audio: &AudioFilterChain,
) -> Result<(), FilterValidationError> {
    if item.video_action() == VideoTrackAction::Copy && !video.is_empty() {
        return Err(FilterValidationError::VideoFilterOnStreamCopy {
            target: item.target().to_path_buf(),
        });
    }
    // Copying audio packets cannot follow a changed timeline. An external
    // track appended to a silent video is the one case where no source track
    // is copied, so it must not be rejected here.
    if item.audio_action() == AudioTrackAction::Copy
        && is_audio_timing_filter(video, audio)
        && (item.external_audio().is_none() || item_has_source_audio(item))
    {
        return Err(FilterValidationError::AudioTimingFilterOnStreamCopy {
            target: item.target().to_path_buf(),
        });
    }
    // A standalone audio speed chain has no execution path here: the video
    // worker supplies the audio speed from its temporal clock, so without a
    // proven tempo change the chain would be silently ignored and the track
    // encoded at its original speed. A ConformFps alone cannot prove a
    // non-unity tempo (25 -> 25 yields 1x), so reject rather than write a
    // mis-timed file.
    if audio.speed().is_some()
        && !video_changes_audio_tempo(video)
        && (item.external_audio().is_some()
            || (matches!(item.audio_action(), AudioTrackAction::Encode(_))
                && item_has_source_audio(item)))
    {
        return Err(FilterValidationError::UnsupportedAudioTiming {
            target: item.target().to_path_buf(),
            reason: "audio speed needs a non-unity video speed filter to drive the timing clock; \
                     a conform filter cannot prove a tempo change"
                .to_owned(),
        });
    }
    validate_nvdec_zero_copy(item.decode_mode(), video, item.target())?;

    // A copied track is never decoded or encoded, so its declared dimensions
    // pass through untouched; encoder geometry rules do not apply to it.
    if item.video_action() == VideoTrackAction::Copy {
        return Ok(());
    }

    if let Some(src) = source_dimensions_for_chain(item, &video.as_image_chain())? {
        let (label, limits) = video_limits_for_item(item);
        let alignment = if limits.require_even { 2 } else { 1 };
        let (width, height) = resolve_chain_dimensions(&video.as_image_chain(), src, alignment)?;
        limits.check(&label, width, height)?;
    }
    Ok(())
}

/// Validates a whole transcode plan against the filter chains that would run.
///
/// # Errors
///
/// Returns a [`FilterValidationError`] for any item that
/// [`validate_video_transcode_item`] rejects.
pub fn validate_video_transcode_plan(
    plan: &VideoTranscodePlan,
    video: &VideoFilterChain,
    audio: &AudioFilterChain,
) -> Result<(), FilterValidationError> {
    for item in plan.items() {
        validate_video_transcode_item(item, video, audio)?;
    }
    Ok(())
}

/// Validates post-filter dimensions of an image batch plan.
///
/// # Errors
///
/// Returns [`FilterValidationError::UnknownSourceDimensions`] or a
/// [`FilterValidationError::DimensionLimit`] when a filter cannot legally be
/// encoded into the plan's output format.
pub fn validate_image_batch_plan(
    plan: &ImageBatchPlan,
    filters: &ImageFilterChain,
) -> Result<(), FilterValidationError> {
    let label = format!("{} image", plan.output_format().extension());
    let limits = image_format_limits(plan.output_format());
    for item in plan.items() {
        let dimensions = item.dimensions();
        let (width, height) = resolve_chain_dimensions(
            filters,
            (dimensions.width().get(), dimensions.height().get()),
            1,
        )?;
        limits.check(&label, width, height)?;
    }
    Ok(())
}

/// Validates post-filter dimensions of a frame-extraction plan.
///
/// Extraction never re-encodes video, so an image scale keeps the still-image
/// alignment and limit of the chosen output format.
///
/// # Errors
///
/// Returns [`FilterValidationError::UnknownSourceDimensions`] when a scale is
/// requested but the source geometry was not probed, or a
/// [`FilterValidationError::DimensionLimit`] when the scaled frame would exceed
/// the output format's static limits.
pub fn validate_frame_extraction_plan(
    plan: &FrameExtractionPlan,
    filters: &ImageFilterChain,
) -> Result<(), FilterValidationError> {
    let Some(source) = plan.source_dimensions() else {
        if !filters.is_empty() {
            return Err(FilterValidationError::UnknownSourceDimensions {
                target: plan.output_dir().to_path_buf(),
            });
        }
        return Ok(());
    };
    let label = format!("{} frame", plan.output_format().extension());
    let limits = image_format_limits(plan.output_format());
    let (width, height) =
        resolve_chain_dimensions(filters, (source.width().get(), source.height().get()), 1)?;
    limits.check(&label, width, height)
}

/// Validates post-filter dimensions of a frame-sequence (stack) plan.
///
/// A video stack requires even axes and obeys the target codec's u16/pixel
/// limits; an animation stack obeys its container's per-axis limit.
///
/// # Errors
///
/// Returns [`FilterValidationError::DimensionLimit`] when a scale would push
/// the canonical frame size outside the target's representable dimensions.
pub fn validate_frame_sequence_plan(
    plan: &FrameSequencePlan,
    filters: &ImageFilterChain,
) -> Result<(), FilterValidationError> {
    let animation = plan.animation_format();
    // Probe may have already written the scaled geometry into `plan.dimensions()`.
    // Re-resolving from the first frame's source dimensions keeps the check
    // accurate instead of applying the scale twice.
    let base = if filters.is_empty() {
        plan.dimensions()
    } else {
        plan.frames()
            .first()
            .and_then(StackFrame::source_dimensions)
            .unwrap_or_else(|| plan.dimensions())
    };
    let (width, height) = resolve_chain_dimensions(
        filters,
        (base.width().get(), base.height().get()),
        if animation.is_some() { 1 } else { 2 },
    )?;
    if let Some(format) = animation {
        let (max_width, max_height) = format.max_dimensions();
        let label = format!("{} animation", format.extension());
        let error = |detail: String| FilterValidationError::DimensionLimit {
            label: label.clone(),
            width,
            height,
            detail,
        };
        if width > max_width {
            return Err(error(format!("width must be at most {max_width} pixels")));
        }
        if height > max_height {
            return Err(error(format!("height must be at most {max_height} pixels")));
        }
        let limits = DimensionLimits {
            max_axis: u32::MAX,
            max_pixels: if format == StackTargetFormat::Heic {
                HEIC_FRAME_MAX_PIXELS
            } else {
                u64::MAX
            },
            ..DimensionLimits::UNLIMITED
        };
        return limits.check(&label, width, height);
    }
    let (label, limits) = (
        format!("{} video", plan.video_codec().cli_name()),
        video_codec_limits(plan.video_codec().as_video_codec()),
    );
    limits.check(&label, width, height)
}

/// Validates an audio batch plan against its filter chain.
///
/// Audio batches have no copy path, so timing filters are legal here. The
/// chain constructor already rejects a speed mode without a speed factor;
/// this check stays as defense in depth for any chain that reaches it.
///
/// # Errors
///
/// Returns [`FilterValidationError::InvalidAudioFilter`] for that combination.
pub fn validate_audio_batch_plan(
    plan: &AudioBatchPlan,
    filters: &AudioFilterChain,
) -> Result<(), FilterValidationError> {
    if filters.speed().is_none() && filters.speed_mode() != AudioSpeedMode::PreservePitch {
        return Err(FilterValidationError::InvalidAudioFilter {
            reason: format!(
                "a speed mode requires a speed factor for {} output",
                plan.output_format()
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        FilterValidationError, image_format_limits, resolve_dimensions, validate_audio_batch_plan,
        validate_forced_nvdec, validate_image_batch_plan, validate_nvdec_zero_copy,
        validate_video_remux_filters, validate_video_transcode_item, validate_video_transcode_plan,
        video_codec_limits,
    };
    use super::{validate_frame_extraction_plan, validate_frame_sequence_plan};
    use fastconv_domain::filters::TargetFps;
    use fastconv_domain::{
        AnimationLoop, AudioBatchItem, AudioBatchPlan, AudioEncodeConfig, AudioEncodeOptions,
        AudioExecutionMode, AudioFilterChain, AudioInputFormat, AudioOutputFormat, AudioSpeedMode,
        AudioStreamInfo, AudioTrackAction, CropSpec, ExternalAudioMode, ExternalAudioTrack,
        FrameExtractionPlan, FrameRange, FrameSelection, FrameSequencePlan, HardwareBackend,
        HardwareDecodeBackend, ImageBatchItem, ImageBatchPlan, ImageDimensions, ImageExecutionMode,
        ImageFilterChain, ImageInputFormat, ImageOutputFormat, PadSpec, ResizeAlgorithm, ScaleSpec,
        SpeedFactor, StackExecutionMode, StackFps, StackFrame, StackTargetFormat, TargetAudioCodec,
        TemporalFilter, TrimRange, VideoCodec, VideoContainerFormat, VideoDecodeMode,
        VideoEncodeMode, VideoFilterChain, VideoQuality, VideoRateControl, VideoRemuxItem,
        VideoRemuxPlan, VideoStreamInfo, VideoStreamKind, VideoTrackAction, VideoTranscodeItem,
        VideoTranscodePlan, VolumeGain,
    };
    use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
    use std::path::PathBuf;

    fn workers() -> NonZeroUsize {
        NonZeroUsize::new(2)
            .ok_or_else(|| "nonzero".to_owned())
            .unwrap_or(NonZeroUsize::MIN)
    }

    fn nz(value: u32) -> NonZeroU32 {
        NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
    }

    fn stream(codec: VideoCodec, width: u32, height: u32) -> VideoStreamInfo {
        VideoStreamInfo::new(
            codec,
            VideoStreamKind::Video,
            Some(width),
            Some(height),
            None,
            None,
            1,
            30,
            Some(30),
            None,
        )
    }

    fn audio_stream() -> VideoStreamInfo {
        VideoStreamInfo::new(
            VideoCodec::Aac,
            VideoStreamKind::Audio,
            None,
            None,
            Some(2),
            Some(48_000),
            1,
            48_000,
            None,
            None,
        )
    }

    fn transcode_plan_with_audio(
        video_action: VideoTrackAction,
        audio_action: AudioTrackAction,
    ) -> Result<VideoTranscodePlan, String> {
        let item = VideoTranscodeItem::new(
            PathBuf::from("in.mp4"),
            PathBuf::from("out.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            vec![stream(VideoCodec::H264, 1920, 1080), audio_stream()],
            video_action,
            audio_action,
            VideoDecodeMode::Cpu,
        )
        .map_err(|err| err.to_string())?;
        VideoTranscodePlan::new(vec![item], workers()).map_err(|err| err.to_string())
    }

    fn video_chain(temporal: Option<TemporalFilter>) -> VideoFilterChain {
        VideoFilterChain::new(
            None,
            ResizeAlgorithm::Lanczos3,
            temporal,
            AudioSpeedMode::PreservePitch,
        )
    }

    fn remux_plan() -> Result<VideoRemuxPlan, String> {
        let item = VideoRemuxItem::new(
            PathBuf::from("in.mp4"),
            PathBuf::from("out.mkv"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            vec![stream(VideoCodec::H264, 1920, 1080)],
        );
        VideoRemuxPlan::new(vec![item], workers()).map_err(|err| err.to_string())
    }

    fn transcode_plan(
        video_action: VideoTrackAction,
        audio_action: AudioTrackAction,
        decode: VideoDecodeMode,
    ) -> Result<VideoTranscodePlan, String> {
        let item = VideoTranscodeItem::new(
            PathBuf::from("in.mp4"),
            PathBuf::from("out.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            vec![stream(VideoCodec::H264, 1920, 1080)],
            video_action,
            audio_action,
            decode,
        )
        .map_err(|err| err.to_string())?;
        VideoTranscodePlan::new(vec![item], workers()).map_err(|err| err.to_string())
    }

    fn encode_h264() -> Result<VideoTrackAction, String> {
        let mode = VideoEncodeMode::resolve(
            fastconv_domain::TargetVideoCodec::H264,
            VideoRateControl::Quality(VideoQuality::new(80).map_err(|e| e.to_string())?),
            HardwareBackend::Cpu,
        )
        .map_err(|err| err.to_string())?;
        Ok(VideoTrackAction::Encode(mode))
    }

    fn encode_nvenc_h264() -> Result<VideoTrackAction, String> {
        Ok(VideoTrackAction::Encode(VideoEncodeMode::NvencH264 {
            rate_control: VideoRateControl::Quality(
                VideoQuality::new(80).map_err(|e| e.to_string())?,
            ),
        }))
    }

    fn image_plan(
        format: ImageOutputFormat,
        width: u32,
        height: u32,
    ) -> Result<ImageBatchPlan, String> {
        let item = ImageBatchItem::new(
            PathBuf::from("in.png"),
            PathBuf::from("out.png"),
            ImageInputFormat::Png,
            ImageDimensions::new(width, height).map_err(|e| e.to_string())?,
        )
        .map_err(|err| err.to_string())?;
        ImageBatchPlan::new(
            vec![item],
            ImageExecutionMode::resolve_cpu(format, None).map_err(|err| err.to_string())?,
            workers(),
        )
        .map_err(|err| err.to_string())
    }

    fn audio_plan() -> Result<AudioBatchPlan, String> {
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(2).ok_or("nonzero")?,
            nz(48_000),
            Some(NonZeroU16::new(16).ok_or("nonzero")?),
            None,
        )
        .map_err(|err| err.to_string())?;
        let item = AudioBatchItem::new(
            PathBuf::from("in.wav"),
            PathBuf::from("out.wav"),
            AudioInputFormat::Wav,
            stream,
        )
        .map_err(|err| err.to_string())?;
        AudioBatchPlan::new(
            vec![item],
            AudioExecutionMode::resolve(AudioOutputFormat::Wav, HardwareBackend::Cpu)
                .map_err(|err| err.to_string())?,
            workers(),
        )
        .map_err(|err| err.to_string())
    }

    #[test]
    fn remux_rejects_all_filters() -> Result<(), String> {
        let plan = remux_plan()?;
        assert!(
            validate_video_remux_filters(
                &plan,
                &VideoFilterChain::default(),
                &AudioFilterChain::default()
            )
            .is_ok()
        );
        let video = VideoFilterChain::new(
            None,
            ResizeAlgorithm::Bilinear,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(matches!(
            validate_video_remux_filters(&plan, &video, &AudioFilterChain::default()),
            Err(FilterValidationError::FiltersOnRemux { .. })
        ));
        let audio = AudioFilterChain::new(
            Some(SpeedFactor::new(2.0).map_err(|e| e.to_string())?),
            AudioSpeedMode::Resample,
        )?;
        assert!(matches!(
            validate_video_remux_filters(&plan, &VideoFilterChain::default(), &audio),
            Err(FilterValidationError::FiltersOnRemux { .. })
        ));
        Ok(())
    }

    #[test]
    fn video_filters_rejected_on_stream_copy() -> Result<(), String> {
        let plan = transcode_plan(
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )?;
        let video = VideoFilterChain::new(
            Some(ScaleSpec::FitWidth { width: nz(640) }),
            ResizeAlgorithm::Lanczos3,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(matches!(
            validate_video_transcode_plan(&plan, &video, &AudioFilterChain::default()),
            Err(FilterValidationError::VideoFilterOnStreamCopy { .. })
        ));
        Ok(())
    }

    #[test]
    fn audio_timing_filters_rejected_on_audio_stream_copy() -> Result<(), String> {
        let plan = transcode_plan(encode_h264()?, AudioTrackAction::Copy, VideoDecodeMode::Cpu)?;
        let audio = AudioFilterChain::new(
            Some(SpeedFactor::new(2.0).map_err(|e| e.to_string())?),
            AudioSpeedMode::PreservePitch,
        )?;
        assert!(matches!(
            validate_video_transcode_plan(&plan, &VideoFilterChain::default(), &audio),
            Err(FilterValidationError::AudioTimingFilterOnStreamCopy { .. })
        ));
        let temporal = TemporalFilter::Speed {
            speed: SpeedFactor::new(2.0).map_err(|e| e.to_string())?,
            output_fps: None,
        };
        let video = VideoFilterChain::new(
            None,
            ResizeAlgorithm::Lanczos3,
            Some(temporal),
            AudioSpeedMode::PreservePitch,
        );
        assert!(matches!(
            validate_video_transcode_plan(&plan, &video, &AudioFilterChain::default()),
            Err(FilterValidationError::AudioTimingFilterOnStreamCopy { .. })
        ));
        // Resampling FPS alone does not change audio timing.
        let resample = VideoFilterChain::new(
            None,
            ResizeAlgorithm::Lanczos3,
            Some(TemporalFilter::ResampleFps {
                fps: TargetFps::new(30.0).map_err(|e| e.to_string())?,
            }),
            AudioSpeedMode::PreservePitch,
        );
        assert!(
            validate_video_transcode_plan(&plan, &resample, &AudioFilterChain::default()).is_ok()
        );
        Ok(())
    }

    #[test]
    fn speed_filter_accepts_encoded_audio_but_rejects_copied_audio() -> Result<(), String> {
        let speed = SpeedFactor::new(2.0).map_err(|e| e.to_string())?;
        let plan = transcode_plan_with_audio(encode_h264()?, AudioTrackAction::Copy)?;
        assert!(matches!(
            validate_video_transcode_plan(
                &plan,
                &video_chain(Some(TemporalFilter::Speed {
                    speed,
                    output_fps: None
                })),
                &AudioFilterChain::default()
            ),
            Err(FilterValidationError::AudioTimingFilterOnStreamCopy { .. })
        ));

        let plan = transcode_plan_with_audio(
            encode_h264()?,
            AudioTrackAction::Encode(
                AudioEncodeConfig::new(TargetAudioCodec::Aac, AudioEncodeOptions::default())
                    .map_err(|err| err.to_string())?,
            ),
        )?;
        for temporal in [
            TemporalFilter::Speed {
                speed,
                output_fps: None,
            },
            TemporalFilter::ConformFps {
                fps: TargetFps::new(24.0).map_err(|e| e.to_string())?,
            },
        ] {
            assert!(
                validate_video_transcode_plan(
                    &plan,
                    &video_chain(Some(temporal)),
                    &AudioFilterChain::default()
                )
                .is_ok(),
                "encoded audio must now follow the video timeline"
            );
        }
        Ok(())
    }

    #[test]
    fn speed_filter_allows_external_audio_but_rejects_copy_with_source() -> Result<(), String> {
        // `--add-audio song.wav --replace-audio` drops every source audio
        // track, so the external track can be time-stretched with the video.
        let external_stream = AudioStreamInfo::new(
            NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN),
            nz(48_000),
            None,
            Some(1_920),
        )
        .map_err(|err| err.to_string())?;
        let external = ExternalAudioTrack::new(
            PathBuf::from("song.wav"),
            AudioInputFormat::Wav,
            external_stream,
            AudioEncodeConfig::default_for(TargetAudioCodec::Aac),
            ExternalAudioMode::Replace,
            VideoContainerFormat::Mp4,
        )
        .map_err(|err| err.to_string())?;
        let item = VideoTranscodeItem::with_external_audio(
            PathBuf::from("in.mp4"),
            PathBuf::from("out.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            vec![stream(VideoCodec::H264, 1920, 1080)],
            encode_h264()?,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
            Some(external),
        )
        .map_err(|err| err.to_string())?;
        let plan = VideoTranscodePlan::new(vec![item], workers()).map_err(|err| err.to_string())?;
        for temporal in [
            TemporalFilter::Speed {
                speed: SpeedFactor::new(2.0).map_err(|err| err.to_string())?,
                output_fps: None,
            },
            TemporalFilter::ConformFps {
                fps: TargetFps::new(24.0).map_err(|err| err.to_string())?,
            },
        ] {
            assert!(
                validate_video_transcode_plan(
                    &plan,
                    &video_chain(Some(temporal)),
                    &AudioFilterChain::default()
                )
                .is_ok()
            );
        }
        assert!(
            validate_video_transcode_plan(&plan, &video_chain(None), &AudioFilterChain::default())
                .is_ok()
        );
        let audio_speed = AudioFilterChain::new(
            Some(SpeedFactor::new(2.0).map_err(|err| err.to_string())?),
            AudioSpeedMode::Resample,
        )?;
        // Without a video timing change the chain has no clock to consume:
        // reject it rather than silently encoding the track at 1x.
        assert!(matches!(
            validate_video_transcode_plan(&plan, &video_chain(None), &audio_speed),
            Err(FilterValidationError::UnsupportedAudioTiming { .. })
        ));
        // With a temporal clock the same chain is driven by the video speed.
        assert!(
            validate_video_transcode_plan(
                &plan,
                &video_chain(Some(TemporalFilter::Speed {
                    speed: SpeedFactor::new(2.0).map_err(|err| err.to_string())?,
                    output_fps: None,
                })),
                &audio_speed
            )
            .is_ok()
        );

        // Copying a source track, on the other hand, is still rejected: there
        // is no PCM stage that could follow the new timeline.
        let copied = transcode_plan_with_audio(encode_h264()?, AudioTrackAction::Copy)?;
        let speed = video_chain(Some(TemporalFilter::Speed {
            speed: SpeedFactor::new(2.0).map_err(|err| err.to_string())?,
            output_fps: None,
        }));
        assert!(matches!(
            validate_video_transcode_plan(&copied, &speed, &AudioFilterChain::default()),
            Err(FilterValidationError::AudioTimingFilterOnStreamCopy { .. })
        ));
        Ok(())
    }

    #[test]
    fn standalone_audio_speed_without_video_timing_is_rejected() -> Result<(), String> {
        let encoded = AudioTrackAction::Encode(
            AudioEncodeConfig::new(TargetAudioCodec::Aac, AudioEncodeOptions::default())
                .map_err(|err| err.to_string())?,
        );
        let plan = transcode_plan_with_audio(encode_h264()?, encoded)?;
        let audio_speed = AudioFilterChain::new(
            Some(SpeedFactor::new(2.0).map_err(|err| err.to_string())?),
            AudioSpeedMode::Resample,
        )?;
        // No video temporal filter: `execute_video_transcode_batch` has no
        // clock override to pass to `new_state`, so this chain cannot run.
        assert!(matches!(
            validate_video_transcode_plan(&plan, &video_chain(None), &audio_speed),
            Err(FilterValidationError::UnsupportedAudioTiming { .. })
        ));
        // Only a real tempo change supplies the override the chain needs; a
        // conform filter cannot prove one at validation time.
        let speed = video_chain(Some(TemporalFilter::Speed {
            speed: SpeedFactor::new(2.0).map_err(|err| err.to_string())?,
            output_fps: None,
        }));
        assert!(validate_video_transcode_plan(&plan, &speed, &audio_speed).is_ok());
        assert!(matches!(
            validate_video_transcode_plan(
                &plan,
                &video_chain(Some(TemporalFilter::ConformFps {
                    fps: TargetFps::new(24.0).map_err(|err| err.to_string())?,
                })),
                &audio_speed
            ),
            Err(FilterValidationError::UnsupportedAudioTiming { .. })
        ));
        // With no kept audio track there is nothing to retime, so the chain is
        // inert and harmless.
        let dropped = transcode_plan_with_audio(encode_h264()?, AudioTrackAction::Drop)?;
        assert!(validate_video_transcode_plan(&dropped, &video_chain(None), &audio_speed).is_ok());
        Ok(())
    }

    #[test]
    fn conform_only_cannot_drive_explicit_audio_speed() -> Result<(), String> {
        let encoded = AudioTrackAction::Encode(
            AudioEncodeConfig::new(TargetAudioCodec::Aac, AudioEncodeOptions::default())
                .map_err(|err| err.to_string())?,
        );
        // A 25 fps source conformed to 25 fps derives a 1x speed at execution,
        // so the requested 2x audio speed would be silently ignored. Validation
        // has no source fps, so it must conservatively reject any conform-only
        // chain carrying an explicit audio speed on a kept track.
        let kept = transcode_plan_with_audio(encode_h264()?, encoded)?;
        let audio_speed = AudioFilterChain::new(
            Some(SpeedFactor::new(2.0).map_err(|err| err.to_string())?),
            AudioSpeedMode::Resample,
        )?;
        let conform_25 = video_chain(Some(TemporalFilter::ConformFps {
            fps: TargetFps::new(25.0).map_err(|err| err.to_string())?,
        }));
        assert!(matches!(
            validate_video_transcode_plan(&kept, &conform_25, &audio_speed),
            Err(FilterValidationError::UnsupportedAudioTiming { .. })
        ));
        // A real tempo change still drives the same explicit speed.
        let speed = video_chain(Some(TemporalFilter::Speed {
            speed: SpeedFactor::new(2.0).map_err(|err| err.to_string())?,
            output_fps: None,
        }));
        assert!(validate_video_transcode_plan(&kept, &speed, &audio_speed).is_ok());
        // Dropped audio leaves nothing to retime, so the conform-only chain is
        // legal again.
        let dropped = transcode_plan_with_audio(encode_h264()?, AudioTrackAction::Drop)?;
        assert!(validate_video_transcode_plan(&dropped, &conform_25, &audio_speed).is_ok());
        Ok(())
    }

    #[test]
    fn unity_speed_and_resample_keep_audio_legal() -> Result<(), String> {
        let plan = transcode_plan_with_audio(encode_h264()?, AudioTrackAction::Copy)?;
        let unity = video_chain(Some(TemporalFilter::Speed {
            speed: SpeedFactor::new(1.0).map_err(|e| e.to_string())?,
            output_fps: None,
        }));
        assert!(validate_video_transcode_plan(&plan, &unity, &AudioFilterChain::default()).is_ok());
        let resample = video_chain(Some(TemporalFilter::ResampleFps {
            fps: TargetFps::new(60.0).map_err(|e| e.to_string())?,
        }));
        assert!(
            validate_video_transcode_plan(&plan, &resample, &AudioFilterChain::default()).is_ok()
        );
        Ok(())
    }

    #[test]
    fn stream_copy_passes_source_geometry_through_unchanged() -> Result<(), String> {
        // A copy item is never encoded, so even odd dimensions that would
        // violate a 4:2:0 encoder are valid pass-through geometry.
        let item = VideoTranscodeItem::new(
            PathBuf::from("in.mp4"),
            PathBuf::from("out.mkv"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            vec![stream(VideoCodec::H264, 1921, 1081)],
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )
        .map_err(|err| err.to_string())?;
        let plan = VideoTranscodePlan::new(vec![item], workers()).map_err(|err| err.to_string())?;
        assert!(
            validate_video_transcode_plan(
                &plan,
                &VideoFilterChain::default(),
                &AudioFilterChain::default()
            )
            .is_ok()
        );
        Ok(())
    }

    #[test]
    fn pixel_filters_rejected_on_nvdec_zero_copy() -> Result<(), String> {
        let plan = transcode_plan(
            encode_nvenc_h264()?,
            AudioTrackAction::Drop,
            VideoDecodeMode::Nvdec,
        )?;
        let pixel = VideoFilterChain::new(
            Some(ScaleSpec::FitWidth { width: nz(640) }),
            ResizeAlgorithm::Lanczos3,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(matches!(
            validate_video_transcode_plan(&plan, &pixel, &AudioFilterChain::default()),
            Err(FilterValidationError::PixelFilterOnNvdecZeroCopy { .. })
        ));
        assert!(matches!(
            validate_nvdec_zero_copy(VideoDecodeMode::Nvdec, &pixel, plan.items()[0].target()),
            Err(FilterValidationError::PixelFilterOnNvdecZeroCopy { .. })
        ));
        assert!(matches!(
            validate_forced_nvdec(
                HardwareDecodeBackend::Nvdec,
                &pixel,
                plan.items()[0].target()
            ),
            Err(FilterValidationError::PixelFilterOnNvdecZeroCopy { .. })
        ));
        assert!(
            validate_forced_nvdec(
                HardwareDecodeBackend::Auto,
                &pixel,
                plan.items()[0].target()
            )
            .is_ok()
        );
        assert!(
            validate_nvdec_zero_copy(VideoDecodeMode::Cpu, &pixel, plan.items()[0].target())
                .is_ok()
        );
        Ok(())
    }

    #[test]
    fn post_filter_dimension_limits_are_enforced() -> Result<(), String> {
        // Scaling an H.264 item to an odd width is rejected: 4:2:0 needs even axes.
        let plan = transcode_plan(encode_h264()?, AudioTrackAction::Drop, VideoDecodeMode::Cpu)?;
        let odd = VideoFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(801),
                height: nz(600),
            }),
            ResizeAlgorithm::Lanczos3,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(matches!(
            validate_video_transcode_plan(&plan, &odd, &AudioFilterChain::default()),
            Err(FilterValidationError::DimensionLimit { .. })
        ));
        // A legal even scale is accepted.
        let even = VideoFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(800),
                height: nz(600),
            }),
            ResizeAlgorithm::Lanczos3,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(validate_video_transcode_plan(&plan, &even, &AudioFilterChain::default()).is_ok());
        Ok(())
    }

    #[test]
    fn fit_width_resolves_to_codec_aligned_dimensions() -> Result<(), String> {
        // H.264 is 4:2:0: a fit-width scale must resolve to even axes rather
        // than being rejected for an odd derived height.
        let plan = transcode_plan(encode_h264()?, AudioTrackAction::Drop, VideoDecodeMode::Cpu)?;
        let scale = Some(ScaleSpec::FitWidth { width: nz(1000) });
        let (width, height) =
            resolve_dimensions(scale, (1920, 1080), 2).map_err(|e| e.to_string())?;
        assert_eq!(width % 2, 0);
        assert_eq!(height % 2, 0);
        let fit = VideoFilterChain::new(
            scale,
            ResizeAlgorithm::Lanczos3,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(validate_video_transcode_plan(&plan, &fit, &AudioFilterChain::default()).is_ok());

        // An explicitly unaligned exact size is still rejected.
        let odd = VideoFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(801),
                height: nz(600),
            }),
            ResizeAlgorithm::Lanczos3,
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(matches!(
            validate_video_transcode_plan(&plan, &odd, &AudioFilterChain::default()),
            Err(FilterValidationError::DimensionLimit { .. })
        ));
        Ok(())
    }

    #[test]
    fn codec_and_image_limits_are_specific() {
        assert!(video_codec_limits(VideoCodec::H264).require_even);
        assert!(!video_codec_limits(VideoCodec::Mjpeg).require_even);
        assert_eq!(video_codec_limits(VideoCodec::Mjpeg).max_axis, 8192);
        assert_eq!(video_codec_limits(VideoCodec::Webp).max_axis, 16_383);
        assert_eq!(video_codec_limits(VideoCodec::Heic).max_pixels, 16_777_216);
        assert_eq!(image_format_limits(ImageOutputFormat::Ico).max_axis, 256);
        assert_eq!(
            image_format_limits(ImageOutputFormat::Jpeg).max_axis,
            65_535
        );
        assert_eq!(
            image_format_limits(ImageOutputFormat::Webp).max_axis,
            16_383
        );
    }

    #[test]
    fn image_batch_post_filter_limits() -> Result<(), String> {
        let ico = image_plan(ImageOutputFormat::Ico, 200, 200)?;
        assert!(validate_image_batch_plan(&ico, &ImageFilterChain::default()).is_ok());
        let too_big = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(500),
                height: nz(500),
            }),
            ResizeAlgorithm::Lanczos3,
        );
        assert!(matches!(
            validate_image_batch_plan(&ico, &too_big),
            Err(FilterValidationError::DimensionLimit { .. })
        ));
        let png = image_plan(ImageOutputFormat::Png, 1920, 1080)?;
        assert!(validate_image_batch_plan(&png, &too_big).is_ok());

        // Unfiltered still HEIC uses the shared 128 Mi-pixel probe/pipeline
        // budget, not the smaller video-frame ceiling.
        assert_eq!(
            image_format_limits(ImageOutputFormat::Heic).max_pixels,
            128 * 1024 * 1024
        );
        let heic = image_plan(ImageOutputFormat::Heic, 5000, 4000)?;
        assert!(validate_image_batch_plan(&heic, &ImageFilterChain::default()).is_ok());
        Ok(())
    }

    #[test]
    fn audio_chain_rejects_orphan_speed_mode_at_construction() -> Result<(), String> {
        let plan = audio_plan()?;
        assert!(validate_audio_batch_plan(&plan, &AudioFilterChain::default()).is_ok());
        assert!(AudioFilterChain::new(None, AudioSpeedMode::Resample).is_err());
        let speed = AudioFilterChain::new(
            Some(SpeedFactor::new(2.0).map_err(|e| e.to_string())?),
            AudioSpeedMode::Resample,
        )?;
        assert!(validate_audio_batch_plan(&plan, &speed).is_ok());
        Ok(())
    }

    #[test]
    fn frame_extraction_and_sequence_plans_validate_post_filter_limits() -> Result<(), String> {
        let extraction = FrameExtractionPlan::new(
            PathBuf::from("in.mp4"),
            VideoContainerFormat::Mp4,
            Some(ImageDimensions::new(64, 48).map_err(|e| e.to_string())?),
            PathBuf::from("frames"),
            ImageOutputFormat::Ico,
            ImageExecutionMode::resolve_cpu(ImageOutputFormat::Ico, None)
                .map_err(|e| e.to_string())?,
            FrameSelection::All,
            FrameRange::new(0, None).map_err(|e| e.to_string())?,
            workers(),
        )
        .map_err(|e| e.to_string())?;
        let no_filter = ImageFilterChain::default();
        assert!(validate_frame_extraction_plan(&extraction, &no_filter).is_ok());
        let too_big = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(500),
                height: nz(500),
            }),
            ResizeAlgorithm::Lanczos3,
        );
        assert!(matches!(
            validate_frame_extraction_plan(&extraction, &too_big),
            Err(FilterValidationError::DimensionLimit { .. })
        ));

        let frames = vec![
            StackFrame::new(PathBuf::from("frame.png"), ImageInputFormat::Png, false)
                .map_err(|e| e.to_string())?,
        ];
        let stack = FrameSequencePlan::new(
            frames,
            ImageDimensions::new(64, 48).map_err(|e| e.to_string())?,
            StackFps::DEFAULT,
            PathBuf::from("out.gif"),
            StackExecutionMode::animation(
                StackTargetFormat::Gif,
                VideoQuality::DEFAULT,
                AnimationLoop::Infinite,
            ),
            workers(),
        )
        .map_err(|e| e.to_string())?;
        assert!(validate_frame_sequence_plan(&stack, &no_filter).is_ok());
        let too_big_stack = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(70_000),
                height: nz(70_000),
            }),
            ResizeAlgorithm::Lanczos3,
        );
        assert!(matches!(
            validate_frame_sequence_plan(&stack, &too_big_stack),
            Err(FilterValidationError::DimensionLimit { .. })
        ));
        Ok(())
    }

    #[test]
    fn single_item_validation_matches_plan_validation() -> Result<(), String> {
        let plan = transcode_plan(encode_h264()?, AudioTrackAction::Drop, VideoDecodeMode::Cpu)?;
        let item = &plan.items()[0];
        assert!(
            validate_video_transcode_item(
                item,
                &VideoFilterChain::default(),
                &AudioFilterChain::default()
            )
            .is_ok()
        );
        Ok(())
    }

    #[test]
    fn extra_filters_are_rejected_on_remux_and_stream_copy() -> Result<(), String> {
        let remux = remux_plan()?;
        let trim = TrimRange::parse("1..2").map_err(|err| err.to_string())?;
        let volume = VolumeGain::new(0.5).map_err(|err| err.to_string())?;
        let video = VideoFilterChain::default().with_volume(volume);
        let audio = AudioFilterChain::default().with_trim(trim);
        assert!(matches!(
            validate_video_remux_filters(&remux, &video, &audio),
            Err(FilterValidationError::FiltersOnRemux { .. })
        ));

        let copied = transcode_plan(
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )?;
        let item = &copied.items()[0];
        let crop = VideoFilterChain::default().with_image_filters(
            ImageFilterChain::default()
                .with_crop(CropSpec::parse("16x16+0+0").map_err(|err| err.to_string())?),
        );
        assert!(matches!(
            validate_video_transcode_item(item, &crop, &AudioFilterChain::default()),
            Err(FilterValidationError::VideoFilterOnStreamCopy { .. })
        ));
        let audio_trim = AudioFilterChain::default().with_trim(trim);
        let with_audio = transcode_plan_with_audio(VideoTrackAction::Copy, AudioTrackAction::Copy)?;
        let audio_item = &with_audio.items()[0];
        assert!(matches!(
            validate_video_transcode_item(audio_item, &VideoFilterChain::default(), &audio_trim),
            Err(FilterValidationError::AudioTimingFilterOnStreamCopy { .. })
        ));
        Ok(())
    }

    #[test]
    fn every_pixel_filter_is_rejected_on_nvdec_zero_copy() -> Result<(), String> {
        let target = std::path::Path::new("out.mp4");
        let cases = [
            VideoFilterChain::default().with_image_filters(
                ImageFilterChain::default()
                    .with_crop(CropSpec::parse("16x16+0+0").map_err(|err| err.to_string())?),
            ),
            VideoFilterChain::default().with_image_filters(
                ImageFilterChain::default().with_rotate(fastconv_domain::RotateAngle::Deg90),
            ),
            VideoFilterChain::default().with_image_filters(
                ImageFilterChain::default().with_flip(fastconv_domain::FlipAxis::Horizontal),
            ),
            VideoFilterChain::default().with_image_filters(
                ImageFilterChain::default()
                    .with_pad(PadSpec::parse("1920x1080").map_err(|err| err.to_string())?),
            ),
        ];
        for chain in cases {
            assert!(matches!(
                validate_forced_nvdec(HardwareDecodeBackend::Nvdec, &chain, target),
                Err(FilterValidationError::PixelFilterOnNvdecZeroCopy { .. })
            ));
        }
        let plan = transcode_plan(
            encode_nvenc_h264()?,
            AudioTrackAction::Drop,
            VideoDecodeMode::Nvdec,
        )?;
        let item = &plan.items()[0];
        assert!(matches!(
            validate_video_transcode_item(item, &cases[0], &AudioFilterChain::default()),
            Err(FilterValidationError::PixelFilterOnNvdecZeroCopy { .. })
        ));
        Ok(())
    }

    #[test]
    fn final_dimensions_after_all_spatial_stages_are_validated() -> Result<(), String> {
        let plan = image_plan(ImageOutputFormat::Ico, 1920, 1080)?;
        // Crop to 256x256, rotate, then scale up: the final canvas exceeds ICO.
        let chain = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(512),
                height: nz(512),
            }),
            ResizeAlgorithm::Bilinear,
        )
        .with_crop(CropSpec::parse("256x256+0+0").map_err(|err| err.to_string())?)
        .with_rotate(fastconv_domain::RotateAngle::Deg90);
        assert!(matches!(
            validate_image_batch_plan(&plan, &chain),
            Err(FilterValidationError::DimensionLimit { .. })
        ));
        Ok(())
    }
}
