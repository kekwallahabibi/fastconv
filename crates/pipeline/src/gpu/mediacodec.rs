//! Android `MediaCodec` / NDK media pipeline.
//!
//! All policy, configuration and state-machine logic in the top section is
//! pure Rust and unit-tested on every host. The `libmediandk.so` boundary is
//! dynamically loaded so a build can carry the code on hosts without Android
//! libraries: an explicit error is returned there, never a silent CPU fallback.
//!
//! RAII handles drop in reverse creation order (image reader -> codec ->
//! window -> format). No panic may unwind across an `extern "C"` boundary.

use std::path::Path;

use fastconv_domain::{
    DomainError, GpuBackend, HardwareBackend, ImageBatchPlan, ImageConversionReport, ImageQuality,
    TargetVideoCodec, VideoCodec, VideoDecodeMode, VideoEncodeMode, VideoRateControl,
};

use crate::observer::{ExecutionContext, ExecutionObserver};
use crate::{PipelineError, filter_hook::SpatialFilter};

/// MIME type accepted by `AMediaCodec_createCodecByName` / `AMediaFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaCodecMime {
    Avc,
    Hevc,
    Av1,
    Vp9,
}

impl MediaCodecMime {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avc => "video/avc",
            Self::Hevc => "video/hevc",
            Self::Av1 => "video/av01",
            Self::Vp9 => "video/x-vnd.on2.vp9",
        }
    }

    #[must_use]
    pub fn from_target(codec: TargetVideoCodec) -> Option<Self> {
        match codec {
            TargetVideoCodec::H264 => Some(Self::Avc),
            TargetVideoCodec::Hevc => Some(Self::Hevc),
            TargetVideoCodec::Av1 => Some(Self::Av1),
            TargetVideoCodec::Vp9 => Some(Self::Vp9),
            TargetVideoCodec::Mjpeg
            | TargetVideoCodec::Gif
            | TargetVideoCodec::Webp
            | TargetVideoCodec::Apng
            | TargetVideoCodec::Jxl
            | TargetVideoCodec::Avif
            | TargetVideoCodec::Heic => None,
        }
    }

    #[must_use]
    pub fn from_codec(codec: VideoCodec) -> Option<Self> {
        match codec {
            VideoCodec::H264 => Some(Self::Avc),
            VideoCodec::Hevc => Some(Self::Hevc),
            VideoCodec::Av1 => Some(Self::Av1),
            VideoCodec::Vp9 => Some(Self::Vp9),
            _ => None,
        }
    }

    #[must_use]
    pub const fn platform_encoding_supported(self) -> bool {
        !matches!(self, Self::Vp9)
    }
}

/// `AMediaCodec` color format integers. `Surface` and `Yuv420Flexible` are
/// platform constants; the remaining values are the legacy `OMX` encodings.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaCodecColorFormat {
    Surface = 0x7F00_0789,
    Yuv420Flexible = 0x7F42_0888,
    Yuv420SemiPlanar = 21,
    Yuv420Planar = 19,
    Rgba8888 = 1,
}

impl MediaCodecColorFormat {
    #[must_use]
    pub const fn value(self) -> i32 {
        self as i32
    }

    #[must_use]
    pub const fn is_surface(self) -> bool {
        matches!(self, Self::Surface)
    }
}

/// `MediaFormat.KEY_BITRATE_MODE` values.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaCodecBitrateMode {
    Cq = 0,
    Vbr = 1,
    Cbr = 2,
}

impl MediaCodecBitrateMode {
    #[must_use]
    pub const fn value(self) -> i32 {
        self as i32
    }
}

/// Profile/level pair carried as integers in `MediaFormat`. The ordinals are
/// converted to platform constants when the format is configured on Android.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaCodecProfileLevel {
    pub profile: i32,
    pub level: i32,
}

impl MediaCodecProfileLevel {
    /// Selects a profile/level that fits `width x height @ fps`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::UnsupportedVideoPipeline`] for zero dimensions
    /// or a codec with no `MediaCodec` profile table.
    pub fn select(
        mime: MediaCodecMime,
        width: u32,
        height: u32,
        fps: u32,
    ) -> Result<Self, DomainError> {
        if width == 0 || height == 0 {
            return Err(DomainError::UnsupportedVideoPipeline {
                codec: codec_for_mime(mime),
                backend: HardwareBackend::Gpu(GpuBackend::MediaCodec),
                reason: "MediaCodec profile selection needs non-zero dimensions".to_owned(),
            });
        }
        // A level must cover the macroblock count and the per-second frame budget.
        let macroblocks = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
        let macroblocks_per_sec = macroblocks.saturating_mul(u64::from(fps.max(1)));
        let level = if macroblocks_per_sec <= 14_850 {
            30
        } else if macroblocks_per_sec <= 59_400 {
            40
        } else if macroblocks_per_sec <= 118_800 {
            41
        } else {
            50
        };
        let profile = match mime {
            MediaCodecMime::Avc => 8, // AVC_HIGH
            // HEVC_MAIN, AV1_MAIN and VP9_PROFILE_0 share the base profile id.
            MediaCodecMime::Hevc | MediaCodecMime::Av1 | MediaCodecMime::Vp9 => 1,
        };
        Ok(Self { profile, level })
    }
}

fn codec_for_mime(mime: MediaCodecMime) -> VideoCodec {
    match mime {
        MediaCodecMime::Avc => VideoCodec::H264,
        MediaCodecMime::Hevc => VideoCodec::Hevc,
        MediaCodecMime::Av1 => VideoCodec::Av1,
        MediaCodecMime::Vp9 => VideoCodec::Vp9,
    }
}

/// Fully resolved bitrate settings for one `MediaCodec` encoder session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaCodecBitrateConfig {
    pub bitrate_bps: u32,
    pub mode: MediaCodecBitrateMode,
    pub i_frame_interval: u32,
}

impl MediaCodecBitrateConfig {
    /// Maps validated domain rate control into platform bitrate settings.
    #[must_use]
    pub fn from_rate_control(
        rate_control: VideoRateControl,
        width: u32,
        height: u32,
        fps: u32,
    ) -> Self {
        let fps = fps.max(1);
        let i_frame_interval = fps.saturating_mul(2).clamp(30, 300);
        match rate_control {
            VideoRateControl::Bitrate(bitrate) => Self {
                bitrate_bps: bitrate.bps(),
                mode: MediaCodecBitrateMode::Vbr,
                i_frame_interval,
            },
            VideoRateControl::Quality(quality) => {
                // Quality-driven sessions still need a target bitrate: derive
                // one from the pixel rate so higher quality scales monotonically.
                let pixels = u64::from(width.max(1)) * u64::from(height.max(1));
                let scaled = pixels
                    .saturating_mul(u64::from(fps))
                    .saturating_mul(u64::from(quality.get()) + 1)
                    / 20;
                #[allow(clippy::cast_possible_truncation)]
                let bitrate_bps = (scaled.clamp(50_000, 100_000_000)) as u32;
                Self {
                    bitrate_bps,
                    mode: MediaCodecBitrateMode::Cq,
                    i_frame_interval,
                }
            }
        }
    }
}

/// How frames move between decoder and encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaCodecTranscodePath {
    /// Decoder Surface is passed straight to the encoder: no CPU copy.
    ZeroCopySurface,
    /// `AImageReader` supplies CPU-visible buffers for pixel filtering.
    ImageReaderFiltered,
}

impl MediaCodecTranscodePath {
    /// Selects the only legal path for a request.
    ///
    /// `AImageReader` exists from API 26; Surface zero-copy from API 26 too, but
    /// buffer-only codecs work from API 21. Pixel filters always force the
    /// filtered path and never downgrade a zero-copy request to CPU decode.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::UnsupportedVideoPipeline`] when filters are
    /// requested below API 26 or an unknown API level is combined with filters.
    pub fn select(
        has_cpu_pixel_filters: bool,
        android_api_level: Option<u32>,
    ) -> Result<Self, DomainError> {
        if !has_cpu_pixel_filters {
            return Ok(Self::ZeroCopySurface);
        }
        match android_api_level {
            Some(level) if level >= 26 => Ok(Self::ImageReaderFiltered),
            Some(level) => Err(DomainError::UnsupportedVideoPipeline {
                codec: VideoCodec::Unknown,
                backend: HardwareBackend::Gpu(GpuBackend::MediaCodec),
                reason: format!(
                    "AImageReader filtered MediaCodec frames need Android API >= 26, got API {level}"
                ),
            }),
            None => Err(DomainError::UnsupportedVideoPipeline {
                codec: VideoCodec::Unknown,
                backend: HardwareBackend::Gpu(GpuBackend::MediaCodec),
                reason: "AImageReader filtered MediaCodec frames need a known Android API >= 26"
                    .to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn is_zero_copy(self) -> bool {
        matches!(self, Self::ZeroCopySurface)
    }
}

/// Events driving the codec session state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaCodecSessionEvent {
    Configure,
    Start,
    QueueInputEos,
    DrainOutput,
    OutputEos,
    Release,
}

/// Strict `MediaCodec` session lifecycle, including EOS draining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaCodecSessionState {
    Uninitialized,
    Configured,
    Started,
    InputEos,
    DrainingOutput,
    Released,
}

impl MediaCodecSessionState {
    /// Applies one event, rejecting any transition that would skip a stage.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::UnsupportedVideoPipeline`] for an illegal event
    /// in the current state.
    pub fn transition(self, event: MediaCodecSessionEvent) -> Result<Self, DomainError> {
        use MediaCodecSessionEvent as E;
        use MediaCodecSessionState as S;
        let next = match (self, event) {
            (S::Uninitialized, E::Configure) => S::Configured,
            (S::Configured, E::Start) => S::Started,
            (S::Started, E::QueueInputEos) => S::InputEos,
            (S::InputEos | S::DrainingOutput, E::DrainOutput) => S::DrainingOutput,
            (S::DrainingOutput, E::OutputEos)
            | (S::Uninitialized | S::Configured | S::Started, E::Release) => S::Released,
            _ => {
                return Err(DomainError::UnsupportedVideoPipeline {
                    codec: VideoCodec::Unknown,
                    backend: HardwareBackend::Gpu(GpuBackend::MediaCodec),
                    reason: format!("invalid MediaCodec session event {event:?} in state {self:?}"),
                });
            }
        };
        Ok(next)
    }

    #[must_use]
    pub const fn is_released(self) -> bool {
        matches!(self, Self::Released)
    }
}

/// Validated still-image HEVC-Intra configuration for a `MediaCodec` HEIC encode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaCodecHeicConfig {
    pub mime: MediaCodecMime,
    pub color: MediaCodecColorFormat,
    pub quality: ImageQuality,
    pub intra_only: bool,
    pub profile_level: MediaCodecProfileLevel,
}

impl MediaCodecHeicConfig {
    /// Builds a single-frame, intra-only HEVC configuration.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError::UnsupportedVideoPipeline`] for zero dimensions.
    pub fn new(quality: ImageQuality, width: u32, height: u32) -> Result<Self, DomainError> {
        Ok(Self {
            mime: MediaCodecMime::Hevc,
            color: MediaCodecColorFormat::Surface,
            quality,
            intra_only: true,
            profile_level: MediaCodecProfileLevel::select(MediaCodecMime::Hevc, width, height, 1)?,
        })
    }
}

#[cfg(not(all(target_os = "android", feature = "mediacodec")))]
fn backend_error() -> PipelineError {
    PipelineError::BackendNotImplemented(HardwareBackend::Gpu(GpuBackend::MediaCodec))
}

/// True when this binary was built with the Android MediaCodec/NDK backend.
#[must_use]
pub const fn mediacodec_compiled_in() -> bool {
    cfg!(all(target_os = "android", feature = "mediacodec"))
}

/// Converts one image batch to `.heic` on Android `MediaCodec`.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[cfg(all(target_os = "android", feature = "mediacodec"))]
pub fn execute_heic_batch_with_context<F: SpatialFilter, O: ExecutionObserver>(
    plan: &ImageBatchPlan,
    quality: ImageQuality,
    filter: &F,
    ctx: &ExecutionContext<'_, O>,
) -> Result<ImageConversionReport, PipelineError> {
    ffi::execute_heic_batch_with_context(plan, quality, filter, ctx)
}

/// Converts one image batch to `.heic` on Android `MediaCodec`.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[cfg(not(all(target_os = "android", feature = "mediacodec")))]
pub fn execute_heic_batch_with_context<F: SpatialFilter, O: ExecutionObserver>(
    _plan: &ImageBatchPlan,
    _quality: ImageQuality,
    _filter: &F,
    _ctx: &ExecutionContext<'_, O>,
) -> Result<ImageConversionReport, PipelineError> {
    Err(backend_error())
}

/// Executes one `MediaCodec` video transcode item.
///
/// `has_cpu_pixel_filters` is true when the caller attached a real pixel filter;
/// it selects the `ImageReader` path instead of zero-copy `Surface`.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[cfg(all(target_os = "android", feature = "mediacodec"))]
pub fn encode_video_mediacodec(
    source: &Path,
    mode: VideoEncodeMode,
    decode_mode: VideoDecodeMode,
    has_cpu_pixel_filters: bool,
) -> Result<(), PipelineError> {
    ffi::encode_video_mediacodec(source, mode, decode_mode, has_cpu_pixel_filters)
}

/// Executes one `MediaCodec` video transcode item.
///
/// `has_cpu_pixel_filters` is true when the caller attached a real pixel filter;
/// it selects the `ImageReader` path instead of zero-copy `Surface`.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[cfg(not(all(target_os = "android", feature = "mediacodec")))]
pub fn encode_video_mediacodec(
    _source: &Path,
    _mode: VideoEncodeMode,
    _decode_mode: VideoDecodeMode,
    _has_cpu_pixel_filters: bool,
) -> Result<(), PipelineError> {
    Err(backend_error())
}

#[cfg(all(test, not(all(target_os = "android", feature = "mediacodec"))))]
mod tests {
    use super::{
        MediaCodecBitrateConfig, MediaCodecBitrateMode, MediaCodecColorFormat,
        MediaCodecHeicConfig, MediaCodecMime, MediaCodecProfileLevel, MediaCodecSessionEvent,
        MediaCodecSessionState, MediaCodecTranscodePath, backend_error, encode_video_mediacodec,
        mediacodec_compiled_in,
    };
    use crate::PipelineError;
    use fastconv_domain::{
        DomainError, GpuBackend, HardwareBackend, ImageQuality, VideoBitrate, VideoDecodeMode,
        VideoEncodeMode, VideoQuality, VideoRateControl,
    };
    use std::path::Path;

    #[test]
    fn mime_maps_domain_codecs_and_rejects_vp9_encoding() {
        assert_eq!(MediaCodecMime::Avc.as_str(), "video/avc");
        assert_eq!(MediaCodecMime::Hevc.as_str(), "video/hevc");
        assert_eq!(MediaCodecMime::Av1.as_str(), "video/av01");
        assert_eq!(MediaCodecMime::Vp9.as_str(), "video/x-vnd.on2.vp9");
        assert!(!MediaCodecMime::Vp9.platform_encoding_supported());
        assert!(MediaCodecMime::Hevc.platform_encoding_supported());
    }

    #[test]
    fn color_formats_use_android_constants() {
        assert_eq!(MediaCodecColorFormat::Surface.value(), 0x7F00_0789);
        assert_eq!(MediaCodecColorFormat::Yuv420Flexible.value(), 0x7F42_0888);
        assert_eq!(MediaCodecColorFormat::Yuv420SemiPlanar.value(), 21);
        assert_eq!(MediaCodecColorFormat::Yuv420Planar.value(), 19);
        assert_eq!(MediaCodecColorFormat::Rgba8888.value(), 1);
        assert!(MediaCodecColorFormat::Surface.is_surface());
        assert!(!MediaCodecColorFormat::Yuv420Flexible.is_surface());
    }

    #[test]
    fn profile_and_level_scale_with_dimensions_and_reject_zero() -> Result<(), DomainError> {
        let small = MediaCodecProfileLevel::select(MediaCodecMime::Avc, 640, 360, 30)?;
        let large = MediaCodecProfileLevel::select(MediaCodecMime::Avc, 3840, 2160, 60)?;
        assert!(large.level > small.level);
        assert_eq!(small.profile, 8);
        assert!(matches!(
            MediaCodecProfileLevel::select(MediaCodecMime::Hevc, 0, 360, 30),
            Err(DomainError::UnsupportedVideoPipeline { .. })
        ));
        Ok(())
    }

    #[test]
    fn bitrate_config_maps_quality_and_bitrate_rate_control() -> Result<(), DomainError> {
        let quality = MediaCodecBitrateConfig::from_rate_control(
            VideoRateControl::Quality(VideoQuality::DEFAULT),
            1920,
            1080,
            30,
        );
        assert_eq!(quality.mode, MediaCodecBitrateMode::Cq);
        assert_eq!(quality.i_frame_interval, 60);
        let bitrate = MediaCodecBitrateConfig::from_rate_control(
            VideoRateControl::Bitrate(VideoBitrate::new(5_000_000)?),
            1920,
            1080,
            30,
        );
        assert_eq!(bitrate.bitrate_bps, 5_000_000);
        assert_eq!(bitrate.mode, MediaCodecBitrateMode::Vbr);
        assert_eq!(MediaCodecBitrateMode::Cbr.value(), 2);
        Ok(())
    }

    #[test]
    fn path_selection_enforces_imagereader_api_floor() -> Result<(), DomainError> {
        let surface = MediaCodecTranscodePath::select(false, None)?;
        assert_eq!(surface, MediaCodecTranscodePath::ZeroCopySurface);
        assert!(surface.is_zero_copy());
        assert_eq!(
            MediaCodecTranscodePath::select(true, Some(26))?,
            MediaCodecTranscodePath::ImageReaderFiltered
        );
        assert!(matches!(
            MediaCodecTranscodePath::select(true, Some(21)),
            Err(DomainError::UnsupportedVideoPipeline { .. })
        ));
        assert!(matches!(
            MediaCodecTranscodePath::select(true, None),
            Err(DomainError::UnsupportedVideoPipeline { .. })
        ));
        Ok(())
    }

    #[test]
    fn session_state_machine_rejects_illegal_transitions() -> Result<(), DomainError> {
        use MediaCodecSessionEvent as E;
        use MediaCodecSessionState as S;
        let mut state = S::Uninitialized;
        state = state.transition(E::Configure)?;
        assert_eq!(state, S::Configured);
        assert!(state.transition(E::QueueInputEos).is_err());
        state = state.transition(E::Start)?;
        state = state.transition(E::QueueInputEos)?;
        state = state.transition(E::DrainOutput)?;
        state = state.transition(E::DrainOutput)?;
        state = state.transition(E::OutputEos)?;
        assert!(state.is_released());
        assert!(state.transition(E::Start).is_err());
        Ok(())
    }

    #[test]
    fn heic_config_is_intra_only_surface_hevc() -> Result<(), DomainError> {
        let quality = ImageQuality::new(90)?;
        let config = MediaCodecHeicConfig::new(quality, 4032, 3024)?;
        assert_eq!(config.mime, MediaCodecMime::Hevc);
        assert!(config.color.is_surface());
        assert!(config.intra_only);
        assert_eq!(config.quality, quality);
        assert!(matches!(
            MediaCodecHeicConfig::new(quality, 0, 100),
            Err(DomainError::UnsupportedVideoPipeline { .. })
        ));
        Ok(())
    }

    #[test]
    fn non_android_build_reports_backend_not_implemented() {
        assert!(!mediacodec_compiled_in());
        assert!(matches!(
            backend_error(),
            PipelineError::BackendNotImplemented(HardwareBackend::Gpu(GpuBackend::MediaCodec))
        ));
        for mode in [
            VideoEncodeMode::MediaCodecH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            VideoEncodeMode::MediaCodecHevc {
                rate_control: VideoRateControl::DEFAULT,
            },
            VideoEncodeMode::MediaCodecAv1 {
                rate_control: VideoRateControl::DEFAULT,
            },
        ] {
            assert!(matches!(
                encode_video_mediacodec(
                    Path::new("in.mp4"),
                    mode,
                    VideoDecodeMode::MediaCodec,
                    false,
                ),
                Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
                    GpuBackend::MediaCodec
                )))
            ));
        }
    }
}

#[cfg(all(target_os = "android", feature = "mediacodec"))]
mod ffi {
    //! Dynamic `libmediandk.so` / `libandroid.so` boundary. Every symbol is
    //! resolved by name with its exact NDK C signature so the libraries are
    //! runtime dependencies, not link-time ones.
    //!
    //! Handles are RAII: codecs are deleted with `AMediaCodec_delete`, surfaces
    //! obtained from `AMediaCodec_createInputSurface` are released with
    //! `ANativeWindow_release`, reader windows stay borrowed from their reader,
    //! and images/formats are freed in reverse creation order. No panic may
    //! unwind across an `extern "C"` boundary.

    #![allow(
        clippy::similar_names,
        reason = "encoder/decoder handle pairs are named symmetrically to mirror the NDK session"
    )]

    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::marker::PhantomData;
    use std::path::Path;
    use std::sync::OnceLock;

    use fastconv_domain::{
        GpuBackend, ImageBatchPlan, ImageConversionReport, ImageQuality, VideoDecodeMode,
        VideoEncodeMode, VideoRateControl,
    };
    use libloading::Library;

    use super::{
        MediaCodecBitrateConfig, MediaCodecColorFormat, MediaCodecHeicConfig, MediaCodecMime,
        MediaCodecProfileLevel,
    };
    use crate::PipelineError;
    use crate::filter_hook::SpatialFilter;
    use crate::observer::{ExecutionContext, ExecutionObserver};

    type AMediaCodec = c_void;
    type AMediaFormat = c_void;
    type ANativeWindow = c_void;
    type AImageReader = c_void;
    type AImage = c_void;

    /// Exact `AMediaCodecBufferInfo` layout from `media/NdkMediaCodec.h`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct AMediaCodecBufferInfo {
        offset: i32,
        size: i32,
        presentation_time_us: i64,
        flags: u32,
    }

    type FormatNewFn = unsafe extern "C" fn() -> *mut AMediaFormat;
    type FormatDeleteFn = unsafe extern "C" fn(*mut AMediaFormat) -> c_int;
    // The setters return void (media_status_t is not propagated by these NDK
    // calls), so a Rust `bool`/status check here would read garbage.
    type FormatSetI32Fn = unsafe extern "C" fn(*mut AMediaFormat, *const c_char, i32) -> ();
    type FormatSetStringFn =
        unsafe extern "C" fn(*mut AMediaFormat, *const c_char, *const c_char) -> ();
    // NDK: AMediaCodec_createDecoderByType / createEncoderByType take exactly
    // one MIME string; there is no flags argument (that was the broken ABI).
    type CodecByTypeFn = unsafe extern "C" fn(*const c_char) -> *mut AMediaCodec;
    // NDK: media_status_t AMediaCodec_getName(AMediaCodec*, char**), and the
    // returned name must be released with AMediaCodec_releaseName. Available
    // from API 28, so it is optional on older Android releases.
    type CodecGetNameFn = unsafe extern "C" fn(*mut AMediaCodec, *mut *mut c_char) -> c_int;
    type CodecReleaseNameFn = unsafe extern "C" fn(*mut AMediaCodec, *mut c_char);
    type CodecConfigureFn = unsafe extern "C" fn(
        *mut AMediaCodec,
        *mut AMediaFormat,
        *mut ANativeWindow,
        *mut c_void,
        u32,
    ) -> c_int;
    type CodecStartFn = unsafe extern "C" fn(*mut AMediaCodec) -> c_int;
    type CodecStopFn = unsafe extern "C" fn(*mut AMediaCodec) -> c_int;
    type CodecDeleteFn = unsafe extern "C" fn(*mut AMediaCodec) -> c_int;
    type CodecCreateInputSurfaceFn =
        unsafe extern "C" fn(*mut AMediaCodec, *mut *mut ANativeWindow) -> c_int;
    type CodecSignalEosFn = unsafe extern "C" fn(*mut AMediaCodec) -> c_int;
    type CodecDequeueInputBufferFn = unsafe extern "C" fn(*mut AMediaCodec, i64) -> isize;
    type CodecGetInputBufferFn =
        unsafe extern "C" fn(*mut AMediaCodec, usize, *mut usize) -> *mut u8;
    type CodecQueueInputBufferFn =
        unsafe extern "C" fn(*mut AMediaCodec, usize, usize, usize, u64, u32) -> c_int;
    type CodecDequeueOutputBufferFn =
        unsafe extern "C" fn(*mut AMediaCodec, *mut AMediaCodecBufferInfo, i64) -> isize;
    type CodecGetOutputBufferFn =
        unsafe extern "C" fn(*mut AMediaCodec, usize, *mut usize) -> *mut u8;
    type CodecReleaseOutputBufferFn = unsafe extern "C" fn(*mut AMediaCodec, usize, bool) -> c_int;
    // NDK: AImageReader_new has FIVE arguments (no callback handler pointer).
    type ImageReaderNewFn =
        unsafe extern "C" fn(i32, i32, i32, i32, *mut *mut AImageReader) -> c_int;
    type ImageReaderDeleteFn = unsafe extern "C" fn(*mut AImageReader);
    type ImageReaderGetWindowFn =
        unsafe extern "C" fn(*mut AImageReader, *mut *mut ANativeWindow) -> c_int;
    type ImageReaderAcquireNextImageFn =
        unsafe extern "C" fn(*mut AImageReader, *mut *mut AImage) -> c_int;
    type ImageDeleteFn = unsafe extern "C" fn(*mut AImage);
    type NativeWindowReleaseFn = unsafe extern "C" fn(*mut ANativeWindow);

    const FLAG_ENCODE: u32 = 1;
    const FLAG_END_OF_STREAM: u32 = 4;
    const INFO_TRY_AGAIN_LATER: isize = -1;
    const INFO_OUTPUT_FORMAT_CHANGED: isize = -2;
    const INFO_OUTPUT_BUFFERS_CHANGED: isize = -3;
    const BUFFER_TIMEOUT_US: i64 = 10_000;
    const MAX_NON_PROGRESS_EVENTS: usize = 16;
    const MAX_DRAIN_ITERATIONS: usize = 64;

    /// Outcomes of `AMediaCodec_dequeueOutputBuffer`. The informational codes
    /// are signals to re-poll, not end-of-stream: collapsing them into `None`
    /// would make drain loops stop before the real EOS buffer is released.
    #[derive(Debug, Clone, Copy)]
    enum OutputEvent {
        Buffer(usize, AMediaCodecBufferInfo),
        FormatChanged,
        BuffersChanged,
        TryAgainLater,
    }

    struct NdkApi {
        _library: Library,
        _android_lib: Library,
        format_new: FormatNewFn,
        format_delete: FormatDeleteFn,
        format_set_i32: FormatSetI32Fn,
        format_set_string: FormatSetStringFn,
        codec_decoder_by_type: CodecByTypeFn,
        codec_encoder_by_type: CodecByTypeFn,
        codec_get_name: Option<CodecGetNameFn>,
        codec_release_name: Option<CodecReleaseNameFn>,
        codec_configure: CodecConfigureFn,
        codec_start: CodecStartFn,
        codec_stop: CodecStopFn,
        codec_delete: CodecDeleteFn,
        codec_create_input_surface: CodecCreateInputSurfaceFn,
        codec_signal_end_of_input_stream: CodecSignalEosFn,
        codec_dequeue_input_buffer: CodecDequeueInputBufferFn,
        codec_get_input_buffer: CodecGetInputBufferFn,
        codec_queue_input_buffer: CodecQueueInputBufferFn,
        codec_dequeue_output_buffer: CodecDequeueOutputBufferFn,
        codec_get_output_buffer: CodecGetOutputBufferFn,
        codec_release_output_buffer: CodecReleaseOutputBufferFn,
        image_reader_new: ImageReaderNewFn,
        image_reader_delete: ImageReaderDeleteFn,
        image_reader_get_window: ImageReaderGetWindowFn,
        image_reader_acquire_next_image: ImageReaderAcquireNextImageFn,
        image_delete: ImageDeleteFn,
        native_window_release: NativeWindowReleaseFn,
    }

    /// Resolves one exported symbol with its exact NDK C signature.
    ///
    /// # Safety
    ///
    /// The caller must pass a function-pointer type matching the NDK header.
    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    #[allow(
        unsafe_code,
        reason = "libloading::Library::get is an unsafe dynamic-symbol lookup guarded by the NDK signature on each call site"
    )]
    fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, String> {
        // SAFETY: the caller declares the matching extern "C" signature from
        // media/NdkMediaCodec.h / media/NdkImageReader.h for every symbol.
        unsafe {
            library.get::<T>(name).map(|symbol| *symbol).map_err(|err| {
                format!(
                    "system library is missing {}: {err}",
                    String::from_utf8_lossy(name)
                )
            })
        }
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    impl NdkApi {
        #[allow(
            unsafe_code,
            reason = "loading Android system libraries has no Rust safety contract; every symbol is resolved with its exact NDK signature"
        )]
        fn load() -> Result<Self, String> {
            // SAFETY: loading a system library has no Rust safety contract.
            let library = unsafe { Library::new("libmediandk.so") }
                .map_err(|err| format!("failed to load libmediandk.so: {err}"))?;
            // SAFETY: loading a system library has no Rust safety contract.
            let android_lib = unsafe { Library::new("libandroid.so") }
                .map_err(|err| format!("failed to load libandroid.so: {err}"))?;
            // Every symbol below is resolved with its exact NDK C signature
            // and the library handles are stored in the returned API.
            Ok(Self {
                format_new: symbol(&library, b"AMediaFormat_new\0")?,
                format_delete: symbol(&library, b"AMediaFormat_delete\0")?,
                format_set_i32: symbol(&library, b"AMediaFormat_setInt32\0")?,
                format_set_string: symbol(&library, b"AMediaFormat_setString\0")?,
                codec_decoder_by_type: symbol(&library, b"AMediaCodec_createDecoderByType\0")?,
                codec_encoder_by_type: symbol(&library, b"AMediaCodec_createEncoderByType\0")?,
                // Hardware-component verification needs API >= 28; keep older
                // devices loadable and reject their encode sessions explicitly.
                codec_get_name: symbol(&library, b"AMediaCodec_getName\0").ok(),
                codec_release_name: symbol(&library, b"AMediaCodec_releaseName\0").ok(),
                codec_configure: symbol(&library, b"AMediaCodec_configure\0")?,
                codec_start: symbol(&library, b"AMediaCodec_start\0")?,
                codec_stop: symbol(&library, b"AMediaCodec_stop\0")?,
                codec_delete: symbol(&library, b"AMediaCodec_delete\0")?,
                codec_create_input_surface: symbol(&library, b"AMediaCodec_createInputSurface\0")?,
                codec_signal_end_of_input_stream: symbol(
                    &library,
                    b"AMediaCodec_signalEndOfInputStream\0",
                )?,
                codec_dequeue_input_buffer: symbol(&library, b"AMediaCodec_dequeueInputBuffer\0")?,
                codec_get_input_buffer: symbol(&library, b"AMediaCodec_getInputBuffer\0")?,
                codec_queue_input_buffer: symbol(&library, b"AMediaCodec_queueInputBuffer\0")?,
                codec_dequeue_output_buffer: symbol(
                    &library,
                    b"AMediaCodec_dequeueOutputBuffer\0",
                )?,
                codec_get_output_buffer: symbol(&library, b"AMediaCodec_getOutputBuffer\0")?,
                codec_release_output_buffer: symbol(
                    &library,
                    b"AMediaCodec_releaseOutputBuffer\0",
                )?,
                image_reader_new: symbol(&library, b"AImageReader_new\0")?,
                image_reader_delete: symbol(&library, b"AImageReader_delete\0")?,
                image_reader_get_window: symbol(&library, b"AImageReader_getWindow\0")?,
                image_reader_acquire_next_image: symbol(
                    &library,
                    b"AImageReader_acquireNextImage\0",
                )?,
                image_delete: symbol(&library, b"AImage_delete\0")?,
                native_window_release: symbol(&android_lib, b"ANativeWindow_release\0")?,
                _android_lib: android_lib,
                _library: library,
            })
        }
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    static NDK_API: OnceLock<Result<NdkApi, String>> = OnceLock::new();

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    fn api() -> Result<&'static NdkApi, PipelineError> {
        NDK_API
            .get_or_init(NdkApi::load)
            .as_ref()
            .map_err(|reason| PipelineError::GpuBackendFailed {
                backend: GpuBackend::MediaCodec,
                reason: reason.clone(),
            })
    }

    fn backend_error(reason: impl Into<String>) -> PipelineError {
        PipelineError::GpuBackendFailed {
            backend: GpuBackend::MediaCodec,
            reason: reason.into(),
        }
    }

    fn buffer_index(index: isize, call: &str) -> Result<usize, PipelineError> {
        usize::try_from(index).map_err(|_| backend_error(format!("{call} returned {index}")))
    }

    struct MediaFormatHandle<'a> {
        api: &'a NdkApi,
        raw: *mut AMediaFormat,
    }

    impl<'a> MediaFormatHandle<'a> {
        #[allow(
            unsafe_code,
            reason = "AMediaFormat_new allocates a native format owned by this RAII handle"
        )]
        fn new(api: &'a NdkApi, mime: MediaCodecMime) -> Result<Self, PipelineError> {
            // SAFETY: `AMediaFormat_new` returns an owned format or null.
            let raw = unsafe { (api.format_new)() };
            if raw.is_null() {
                return Err(backend_error("AMediaFormat_new returned null"));
            }
            let handle = Self { api, raw };
            let value = match mime {
                MediaCodecMime::Avc => c"video/avc",
                MediaCodecMime::Hevc => c"video/hevc",
                MediaCodecMime::Av1 => c"video/av01",
                MediaCodecMime::Vp9 => c"video/x-vnd.on2.vp9",
            };
            // SAFETY: `raw` is a live format and both C strings are NUL-terminated.
            // The setter returns void, so there is no success value to check.
            unsafe { (api.format_set_string)(raw, c"mime".as_ptr(), value.as_ptr()) };
            Ok(handle)
        }

        #[allow(
            clippy::unnecessary_wraps,
            reason = "the Result signature is retained for the wired path, where format-key validation can fail again"
        )]
        #[allow(
            unsafe_code,
            reason = "AMediaFormat_setInt32 writes a key into the live format owned by this handle"
        )]
        fn set_i32(&self, key: &CStr, value: i32) -> Result<(), PipelineError> {
            // SAFETY: `self.raw` outlives this call and `key` is NUL-terminated.
            // `AMediaFormat_setInt32` returns void; no status can be validated.
            unsafe { (self.api.format_set_i32)(self.raw, key.as_ptr(), value) };
            Ok(())
        }
    }

    impl Drop for MediaFormatHandle<'_> {
        #[allow(
            unsafe_code,
            reason = "AMediaFormat_delete frees the native format; media_status_t is captured and cannot be propagated from Drop"
        )]
        fn drop(&mut self) {
            // SAFETY: the format is owned and no codec borrows it after teardown.
            let _status = unsafe { (self.api.format_delete)(self.raw) };
        }
    }

    /// A surface created by `AMediaCodec_createInputSurface`. The caller owns
    /// it and must call `ANativeWindow_release` exactly once.
    struct OwnedNativeWindow<'a> {
        api: &'a NdkApi,
        raw: *mut ANativeWindow,
    }

    impl Drop for OwnedNativeWindow<'_> {
        #[allow(
            unsafe_code,
            reason = "ANativeWindow_release frees the surface returned by AMediaCodec_createInputSurface"
        )]
        fn drop(&mut self) {
            // SAFETY: this handle has unique ownership of the native window.
            unsafe { (self.api.native_window_release)(self.raw) };
        }
    }

    /// A reader-owned window. `PhantomData<&'reader ImageReaderHandle<'a>>`
    /// makes the borrow checker reject dropping the reader while this window
    /// guard is still alive.
    struct BorrowedNativeWindow<'reader, 'a: 'reader> {
        raw: *mut ANativeWindow,
        _reader: PhantomData<&'reader ImageReaderHandle<'a>>,
    }

    struct ImageReaderHandle<'a> {
        api: &'a NdkApi,
        raw: *mut AImageReader,
    }

    impl<'a> ImageReaderHandle<'a> {
        #[allow(
            unsafe_code,
            reason = "AImageReader_new allocates a native reader owned by this RAII handle"
        )]
        fn new(
            api: &'a NdkApi,
            width: i32,
            height: i32,
            format: i32,
        ) -> Result<Self, PipelineError> {
            let mut raw = std::ptr::null_mut();
            // SAFETY: `raw` receives a newly allocated reader; no callbacks are
            // registered, so the handler argument does not exist in this ABI.
            let status = unsafe { (api.image_reader_new)(width, height, format, 4, &raw mut raw) };
            if status != 0 || raw.is_null() {
                return Err(backend_error(format!(
                    "AImageReader_new failed with status {status}"
                )));
            }
            Ok(Self { api, raw })
        }

        #[allow(
            unsafe_code,
            reason = "AImageReader_getWindow returns a reader-owned surface; the returned guard enforces that borrow"
        )]
        fn window(&self) -> Result<BorrowedNativeWindow<'_, 'a>, PipelineError> {
            let mut raw = std::ptr::null_mut();
            // SAFETY: `self.raw` is a live reader and `raw` receives its surface.
            let status = unsafe { (self.api.image_reader_get_window)(self.raw, &raw mut raw) };
            if status != 0 || raw.is_null() {
                return Err(backend_error(format!(
                    "AImageReader_getWindow failed with status {status}"
                )));
            }
            Ok(BorrowedNativeWindow {
                raw,
                _reader: PhantomData,
            })
        }

        #[allow(
            unsafe_code,
            reason = "AImageReader_acquireNextImage returns a native image wrapped in an RAII AImageHandle"
        )]
        fn acquire_next_image(&self) -> Result<AImageHandle<'a>, PipelineError> {
            let mut raw = std::ptr::null_mut();
            // SAFETY: `self.raw` is a live reader and `raw` receives one image.
            let status =
                unsafe { (self.api.image_reader_acquire_next_image)(self.raw, &raw mut raw) };
            if status != 0 || raw.is_null() {
                return Err(backend_error(format!(
                    "AImageReader_acquireNextImage failed with status {status}"
                )));
            }
            Ok(AImageHandle { api: self.api, raw })
        }
    }

    impl Drop for ImageReaderHandle<'_> {
        #[allow(
            unsafe_code,
            reason = "AImageReader_delete frees the native reader; borrow guards forbid a live window at this point"
        )]
        fn drop(&mut self) {
            // SAFETY: the reader is owned and every borrowed window/image guard
            // is dropped first by Rust's borrow checker and field order.
            unsafe { (self.api.image_reader_delete)(self.raw) };
        }
    }

    /// One `AImage` acquired from the reader. Dropping it returns the buffer to
    /// the reader without unwinding across the C boundary.
    struct AImageHandle<'a> {
        api: &'a NdkApi,
        raw: *mut AImage,
    }

    impl Drop for AImageHandle<'_> {
        #[allow(
            unsafe_code,
            reason = "AImage_delete returns an acquired AImage buffer to its reader"
        )]
        fn drop(&mut self) {
            // SAFETY: this handle has unique ownership of the acquired image.
            unsafe { (self.api.image_delete)(self.raw) };
        }
    }

    struct MediaCodecHandle<'a> {
        api: &'a NdkApi,
        raw: *mut AMediaCodec,
        is_encoder: bool,
        configured: bool,
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    impl<'a> MediaCodecHandle<'a> {
        #[allow(
            unsafe_code,
            reason = "the NDK create-by-type function returns an owned AMediaCodec selected by the exact MIME type, and AMediaCodec_getName/releaseName borrow then return its component name"
        )]
        fn new(
            api: &'a NdkApi,
            mime: MediaCodecMime,
            encoder: bool,
        ) -> Result<Self, PipelineError> {
            let name = CString::new(mime.as_str())
                .map_err(|source| backend_error(format!("invalid MIME name: {source}")))?;
            // SAFETY: `name` stays alive for the call; the returned codec is
            // owned and the decoder/encoder symbol matches `encoder`.
            let raw = unsafe {
                if encoder {
                    (api.codec_encoder_by_type)(name.as_ptr())
                } else {
                    (api.codec_decoder_by_type)(name.as_ptr())
                }
            };
            if raw.is_null() {
                return Err(backend_error(format!(
                    "no MediaCodec for {} (encoder={encoder})",
                    mime.as_str()
                )));
            }
            // Own the codec immediately so an early rejection still frees it.
            let handle = Self {
                api,
                raw,
                is_encoder: encoder,
                configured: false,
            };
            let Some(get_name) = api.codec_get_name else {
                return Err(backend_error(
                    "AMediaCodec_getName is unavailable (API < 28); cannot verify a hardware codec",
                ));
            };
            let mut component_ptr = std::ptr::null_mut();
            // SAFETY: `raw` is a live codec and `component_ptr` receives the
            // NDK-owned name, which must be released through `release_name`.
            let status = unsafe { get_name(raw, &raw mut component_ptr) };
            if status != 0 || component_ptr.is_null() {
                return Err(backend_error(format!(
                    "AMediaCodec_getName failed with status {status}"
                )));
            }
            // SAFETY: `component_ptr` was checked non-null and points to a
            // NUL-terminated C string until `release_name` is called below.
            let component = unsafe { CStr::from_ptr(component_ptr) }
                .to_string_lossy()
                .into_owned();
            // Software components would silently defeat the GPU-only path.
            let software = component.starts_with("OMX.google.")
                || component.starts_with("c2.android.")
                || component.starts_with("android.");
            if let Some(release_name) = api.codec_release_name {
                // SAFETY: the name was acquired above from this codec and is
                // released exactly once, on both acceptance and rejection.
                unsafe { release_name(raw, component_ptr) };
            }
            if software {
                return Err(backend_error(format!(
                    "selected software MediaCodec component '{component}' for GPU backend; no hardware codec"
                )));
            }
            Ok(handle)
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_configure binds a live format and optional ANativeWindow surface to this codec"
        )]
        fn configure(
            &mut self,
            format: &MediaFormatHandle<'_>,
            surface: Option<*mut ANativeWindow>,
        ) -> Result<(), PipelineError> {
            let flags = if self.is_encoder { FLAG_ENCODE } else { 0 };
            // SAFETY: all handles outlive the call; a null surface selects the
            // byte-buffer path and `flags` is a uint32_t configure flag.
            let status = unsafe {
                (self.api.codec_configure)(
                    self.raw,
                    format.raw,
                    surface.unwrap_or(std::ptr::null_mut()),
                    std::ptr::null_mut(),
                    flags,
                )
            };
            if status != 0 {
                return Err(backend_error(format!(
                    "AMediaCodec_configure failed with status {status}"
                )));
            }
            self.configured = true;
            Ok(())
        }

        /// Creates the encoder's input surface. The caller owns the returned
        /// window and must keep it alive until this codec is deleted.
        #[allow(
            unsafe_code,
            reason = "AMediaCodec_createInputSurface returns an ANativeWindow owned by the caller"
        )]
        fn create_input_surface(&self) -> Result<OwnedNativeWindow<'a>, PipelineError> {
            let mut raw = std::ptr::null_mut();
            // SAFETY: `self.raw` is a configured encoder and `raw` receives its
            // newly created input surface.
            let status = unsafe { (self.api.codec_create_input_surface)(self.raw, &raw mut raw) };
            if status != 0 || raw.is_null() {
                return Err(backend_error(format!(
                    "AMediaCodec_createInputSurface failed with status {status}"
                )));
            }
            Ok(OwnedNativeWindow { api: self.api, raw })
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_start transitions the configured codec into the running state"
        )]
        fn start(&self) -> Result<(), PipelineError> {
            // SAFETY: the codec is configured and outlives this call.
            let status = unsafe { (self.api.codec_start)(self.raw) };
            if status != 0 {
                return Err(backend_error(format!(
                    "AMediaCodec_start failed with status {status}"
                )));
            }
            Ok(())
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_stop releases codec buffers; errors cannot propagate from Drop"
        )]
        fn stop(&mut self) {
            if !self.configured {
                return;
            }
            // SAFETY: the codec is alive; the status is intentionally discarded
            // in Drop because no error can be propagated from Drop.
            let _status = unsafe { (self.api.codec_stop)(self.raw) };
            self.configured = false;
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_dequeueInputBuffer returns an index into the codec-owned input buffer array"
        )]
        fn dequeue_input(&self) -> Result<usize, PipelineError> {
            // SAFETY: `self.raw` is a started codec and the index is validated.
            let index =
                unsafe { (self.api.codec_dequeue_input_buffer)(self.raw, BUFFER_TIMEOUT_US) };
            buffer_index(index, "AMediaCodec_dequeueInputBuffer")
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_getInputBuffer exposes the writable byte buffer for one dequeued input index"
        )]
        fn queue_encoded_input(&self, data: &[u8], pts_us: u64) -> Result<(), PipelineError> {
            let index = self.dequeue_input()?;
            let mut capacity = 0usize;
            // SAFETY: `index` is a live input index and `capacity` is written by NDK.
            let buffer =
                unsafe { (self.api.codec_get_input_buffer)(self.raw, index, &raw mut capacity) };
            if buffer.is_null() {
                return Err(backend_error("AMediaCodec_getInputBuffer returned null"));
            }
            if data.len() > capacity {
                return Err(backend_error(format!(
                    "input frame of {} bytes exceeds codec buffer of {capacity} bytes",
                    data.len()
                )));
            }
            // SAFETY: `buffer` is valid for `capacity` bytes and `data` is a
            // distinct Rust slice, so the ranges cannot overlap.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buffer, data.len()) };
            self.queue_input(index, data.len(), pts_us, 0)
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_queueInputBuffer submits a filled input buffer to the codec"
        )]
        fn queue_input(
            &self,
            index: usize,
            size: usize,
            pts_us: u64,
            flags: u32,
        ) -> Result<(), PipelineError> {
            // SAFETY: all scalar arguments are plain ABI values and `self.raw`
            // is a started codec.
            let status = unsafe {
                (self.api.codec_queue_input_buffer)(self.raw, index, 0, size, pts_us, flags)
            };
            if status != 0 {
                return Err(backend_error(format!(
                    "AMediaCodec_queueInputBuffer failed with status {status}"
                )));
            }
            Ok(())
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_signalEndOfInputStream marks the end of an encoder's input surface stream"
        )]
        fn signal_end_of_input_stream(&self) -> Result<(), PipelineError> {
            // SAFETY: `self.raw` is a started encoder configured with an input surface.
            let status = unsafe { (self.api.codec_signal_end_of_input_stream)(self.raw) };
            if status != 0 {
                return Err(backend_error(format!(
                    "AMediaCodec_signalEndOfInputStream failed with status {status}"
                )));
            }
            Ok(())
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_dequeueOutputBuffer returns one output index plus its AMediaCodecBufferInfo"
        )]
        fn dequeue_output(&self) -> Result<OutputEvent, PipelineError> {
            let mut info = AMediaCodecBufferInfo::default();
            // SAFETY: `info` is a correctly laid out struct and `self.raw` is a
            // started codec.
            let index = unsafe {
                (self.api.codec_dequeue_output_buffer)(self.raw, &raw mut info, BUFFER_TIMEOUT_US)
            };
            match index {
                INFO_TRY_AGAIN_LATER => Ok(OutputEvent::TryAgainLater),
                INFO_OUTPUT_FORMAT_CHANGED => Ok(OutputEvent::FormatChanged),
                INFO_OUTPUT_BUFFERS_CHANGED => Ok(OutputEvent::BuffersChanged),
                _ => buffer_index(index, "AMediaCodec_dequeueOutputBuffer")
                    .map(|slot| OutputEvent::Buffer(slot, info)),
            }
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_getOutputBuffer exposes the codec-owned output bytes for one dequeued index"
        )]
        fn output_bytes<'b>(
            &'b self,
            index: usize,
            info: &AMediaCodecBufferInfo,
        ) -> Result<&'b [u8], PipelineError> {
            let mut out_size = 0usize;
            // SAFETY: `index` is a live output index and `out_size` is written by NDK.
            let ptr =
                unsafe { (self.api.codec_get_output_buffer)(self.raw, index, &raw mut out_size) };
            if ptr.is_null() {
                return Err(backend_error("AMediaCodec_getOutputBuffer returned null"));
            }
            let size = usize::try_from(info.size)
                .map_err(|_| backend_error("negative AMediaCodecBufferInfo size"))?;
            // SAFETY: on API 35 and older `info.offset` and the reported buffer
            // capacity are unreliable, so `ptr` is the start of the access unit
            // and `info.size` bytes are valid until `release_output(index)`.
            // The slice borrows the codec that owns the buffer and must be
            // consumed before that release; callers do so.
            Ok(unsafe { std::slice::from_raw_parts(ptr, size) })
        }

        #[allow(
            unsafe_code,
            reason = "AMediaCodec_releaseOutputBuffer returns an output index to the codec, optionally rendering it"
        )]
        fn release_output(&self, index: usize, render: bool) -> Result<(), PipelineError> {
            // SAFETY: `index` is a live output index and `self.raw` is a codec.
            let status = unsafe { (self.api.codec_release_output_buffer)(self.raw, index, render) };
            if status != 0 {
                return Err(backend_error(format!(
                    "AMediaCodec_releaseOutputBuffer failed with status {status}"
                )));
            }
            Ok(())
        }
    }

    impl Drop for MediaCodecHandle<'_> {
        #[allow(
            unsafe_code,
            reason = "AMediaCodec_delete frees the native codec after its buffers and surfaces are gone"
        )]
        fn drop(&mut self) {
            self.stop();
            // SAFETY: the codec is owned and no buffer handle outlives it.
            let _status = unsafe { (self.api.codec_delete)(self.raw) };
        }
    }

    // One format carries every MediaFormat key; grouping them in one function
    // keeps configuration atomic and avoids partially configured codecs.
    #[allow(
        clippy::too_many_arguments,
        reason = "the MediaFormat keys are set atomically in one configuration function"
    )]
    fn configure_format(
        format: &MediaFormatHandle<'_>,
        mime: MediaCodecMime,
        width: u32,
        height: u32,
        fps: u32,
        rate_control: Option<VideoRateControl>,
        color: MediaCodecColorFormat,
        intra_only: bool,
    ) -> Result<(), PipelineError> {
        let bitrate = rate_control.map_or_else(
            || {
                MediaCodecBitrateConfig::from_rate_control(
                    VideoRateControl::DEFAULT,
                    width,
                    height,
                    fps,
                )
            },
            |rc| MediaCodecBitrateConfig::from_rate_control(rc, width, height, fps),
        );
        format.set_i32(c"width", i32::try_from(width).unwrap_or(i32::MAX))?;
        format.set_i32(c"height", i32::try_from(height).unwrap_or(i32::MAX))?;
        format.set_i32(c"frame-rate", i32::try_from(fps).unwrap_or(30))?;
        format.set_i32(c"color-format", color.value())?;
        format.set_i32(
            c"bitrate",
            i32::try_from(bitrate.bitrate_bps).unwrap_or(i32::MAX),
        )?;
        format.set_i32(c"bitrate-mode", bitrate.mode.value())?;
        format.set_i32(
            c"i-frame-interval",
            i32::try_from(bitrate.i_frame_interval).unwrap_or(30),
        )?;
        let profile = MediaCodecProfileLevel::select(mime, width, height, fps)
            .map_err(PipelineError::InvalidDomain)?;
        format.set_i32(c"profile", profile.profile)?;
        // KEY_LEVEL wants codec-specific constants (e.g. AVCLevel3 = 256), not
        // the decimal ordinal from `select`; omit it and let the encoder
        // negotiate the level for the configured profile/resolution/fps.
        if intra_only {
            format.set_i32(c"intra-refresh-period", 1)?;
        }
        Ok(())
    }

    /// Decoder output is rendered onto the encoder's input `ANativeWindow`, so
    /// no pixel ever crosses into Rust memory.
    #[allow(
        dead_code,
        reason = "the format, window and encoder handles are retained solely for RAII drop order: the decoder must be deleted before its surface, and the surface before its encoder"
    )]
    struct SurfaceTranscodeSession<'a> {
        // Field order is drop order: the decoder is configured onto
        // `encoder_window`, so it must be deleted first; the window must be
        // released before the encoder that created it is deleted.
        decoder: MediaCodecHandle<'a>,
        decoder_format: MediaFormatHandle<'a>,
        encoder_window: OwnedNativeWindow<'a>,
        encoder: MediaCodecHandle<'a>,
        encoder_format: MediaFormatHandle<'a>,
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    impl<'a> SurfaceTranscodeSession<'a> {
        fn new(
            api: &'a NdkApi,
            mime: MediaCodecMime,
            width: u32,
            height: u32,
            fps: u32,
            rate_control: Option<VideoRateControl>,
        ) -> Result<Self, PipelineError> {
            let encoder_format = MediaFormatHandle::new(api, mime)?;
            configure_format(
                &encoder_format,
                mime,
                width,
                height,
                fps,
                rate_control,
                MediaCodecColorFormat::Surface,
                false,
            )?;
            let mut encoder = MediaCodecHandle::new(api, mime, true)?;
            encoder.configure(&encoder_format, None)?;
            let encoder_window = encoder.create_input_surface()?;
            encoder.start()?;

            let decoder_format = MediaFormatHandle::new(api, mime)?;
            configure_format(
                &decoder_format,
                mime,
                width,
                height,
                fps,
                None,
                MediaCodecColorFormat::Surface,
                false,
            )?;
            let mut decoder = MediaCodecHandle::new(api, mime, false)?;
            // The decoder renders directly into the encoder's input surface.
            decoder.configure(&decoder_format, Some(encoder_window.raw))?;
            decoder.start()?;

            Ok(Self {
                decoder,
                decoder_format,
                encoder_window,
                encoder,
                encoder_format,
            })
        }

        fn queue_encoded_input(&self, data: &[u8], pts_us: u64) -> Result<(), PipelineError> {
            // Compressed access units belong to the decoder; the encoder is
            // fed through its input surface and has no byte input.
            self.decoder.queue_encoded_input(data, pts_us)
        }

        /// Renders one decoded buffer and returns the released buffer's flags.
        fn render_next_decoded_to_surface(&self) -> Result<u32, PipelineError> {
            let mut non_progress = 0usize;
            loop {
                match self.decoder.dequeue_output()? {
                    OutputEvent::Buffer(index, info) => {
                        // `render = true` hands the decoded frame to the surface.
                        self.decoder.release_output(index, true)?;
                        return Ok(info.flags);
                    }
                    OutputEvent::FormatChanged | OutputEvent::BuffersChanged => {
                        non_progress += 1;
                        if non_progress > MAX_NON_PROGRESS_EVENTS {
                            return Err(backend_error(
                                "decoder emitted 16 format/buffer-change events without a buffer",
                            ));
                        }
                    }
                    OutputEvent::TryAgainLater => {
                        return Err(backend_error(
                            "decoder returned INFO_TRY_AGAIN_LATER while draining output",
                        ));
                    }
                }
            }
        }

        fn signal_eos(&self) -> Result<(), PipelineError> {
            let index = self.decoder.dequeue_input()?;
            self.decoder.queue_input(index, 0, 0, FLAG_END_OF_STREAM)?;
            // The encoder is surface-fed: signal its EOS only after the
            // decoder has released its own end-of-stream output buffer.
            for _ in 0..MAX_DRAIN_ITERATIONS {
                let flags = self.render_next_decoded_to_surface()?;
                if flags & FLAG_END_OF_STREAM != 0 {
                    self.encoder.signal_end_of_input_stream()?;
                    return Ok(());
                }
            }
            Err(backend_error(
                "decoder produced no end-of-stream output buffer within 64 iterations",
            ))
        }

        fn drain_encoded_output(
            &self,
            mut on_packet: impl FnMut(&[u8], &AMediaCodecBufferInfo),
        ) -> Result<(), PipelineError> {
            let mut non_progress = 0usize;
            loop {
                match self.encoder.dequeue_output()? {
                    OutputEvent::Buffer(index, info) => {
                        non_progress = 0;
                        let end_of_stream = info.flags & FLAG_END_OF_STREAM != 0;
                        // EOS may arrive as a separate empty buffer: skip the
                        // byte lookup and callback, but still release the slot.
                        if end_of_stream && info.size == 0 {
                            self.encoder.release_output(index, false)?;
                            return Ok(());
                        }
                        let packet = self.encoder.output_bytes(index, &info)?;
                        on_packet(packet, &info);
                        // The encoder output is a byte buffer, never rendered.
                        self.encoder.release_output(index, false)?;
                        if end_of_stream {
                            return Ok(());
                        }
                    }
                    OutputEvent::FormatChanged | OutputEvent::BuffersChanged => {
                        non_progress += 1;
                        if non_progress > MAX_NON_PROGRESS_EVENTS {
                            return Err(backend_error(
                                "encoder emitted 16 format/buffer-change events without a buffer",
                            ));
                        }
                    }
                    OutputEvent::TryAgainLater => {
                        return Err(backend_error(
                            "encoder returned INFO_TRY_AGAIN_LATER after input EOS",
                        ));
                    }
                }
            }
        }
    }

    /// A CPU-visible filtered path: the decoder renders into an `AImageReader`
    /// window and filtered bytes are fed into a byte-buffer encoder.
    #[allow(
        dead_code,
        reason = "the format handles are retained solely for RAII teardown after their codecs are deleted"
    )]
    struct ImageReaderFilteredSession<'a> {
        // The decoder is configured onto `reader`'s window, so it drops first.
        decoder: MediaCodecHandle<'a>,
        reader: ImageReaderHandle<'a>,
        encoder: MediaCodecHandle<'a>,
        decoder_format: MediaFormatHandle<'a>,
        encoder_format: MediaFormatHandle<'a>,
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    impl<'a> ImageReaderFilteredSession<'a> {
        fn new(
            api: &'a NdkApi,
            mime: MediaCodecMime,
            width: u32,
            height: u32,
            fps: u32,
            rate_control: Option<VideoRateControl>,
        ) -> Result<Self, PipelineError> {
            let iwidth =
                i32::try_from(width).map_err(|_| backend_error("filter width overflow"))?;
            let iheight =
                i32::try_from(height).map_err(|_| backend_error("filter height overflow"))?;
            let reader = ImageReaderHandle::new(
                api,
                iwidth,
                iheight,
                MediaCodecColorFormat::Rgba8888.value(),
            )?;

            let decoder_format = MediaFormatHandle::new(api, mime)?;
            configure_format(
                &decoder_format,
                mime,
                width,
                height,
                fps,
                None,
                MediaCodecColorFormat::Rgba8888,
                false,
            )?;
            let mut decoder = MediaCodecHandle::new(api, mime, false)?;
            {
                // The borrow ends before the struct is returned, but while it
                // lives Rust forbids moving/dropping `reader`.
                let window = reader.window()?;
                decoder.configure(&decoder_format, Some(window.raw))?;
            }
            decoder.start()?;

            let encoder_format = MediaFormatHandle::new(api, mime)?;
            configure_format(
                &encoder_format,
                mime,
                width,
                height,
                fps,
                rate_control,
                MediaCodecColorFormat::Yuv420SemiPlanar,
                false,
            )?;
            let mut encoder = MediaCodecHandle::new(api, mime, true)?;
            encoder.configure(&encoder_format, None)?;
            encoder.start()?;

            Ok(Self {
                decoder,
                reader,
                encoder,
                decoder_format,
                encoder_format,
            })
        }

        fn render_filtered_frame(&self, filtered: &[u8], pts_us: u64) -> Result<(), PipelineError> {
            // Hold the acquired image until the filtered bytes are queued so
            // the reader cannot recycle its buffer mid-submission.
            let image = self.reader.acquire_next_image()?;
            let queued = self.encoder.queue_encoded_input(filtered, pts_us);
            drop(image);
            queued
        }

        fn signal_eos(&self) -> Result<(), PipelineError> {
            let index = self.decoder.dequeue_input()?;
            self.decoder.queue_input(index, 0, 0, FLAG_END_OF_STREAM)?;
            // The encoder EOS must follow the drained decoder output; this
            // scaffolding is short-circuited before any session is built until
            // container muxing is wired, so no frame reaches this point.
            let eof_index = self.encoder.dequeue_input()?;
            self.encoder
                .queue_input(eof_index, 0, 0, FLAG_END_OF_STREAM)
        }

        fn drain_encoded_output(
            &self,
            mut on_packet: impl FnMut(&[u8], &AMediaCodecBufferInfo),
        ) -> Result<(), PipelineError> {
            let mut non_progress = 0usize;
            loop {
                match self.encoder.dequeue_output()? {
                    OutputEvent::Buffer(index, info) => {
                        non_progress = 0;
                        let end_of_stream = info.flags & FLAG_END_OF_STREAM != 0;
                        if end_of_stream && info.size == 0 {
                            self.encoder.release_output(index, false)?;
                            return Ok(());
                        }
                        let packet = self.encoder.output_bytes(index, &info)?;
                        on_packet(packet, &info);
                        self.encoder.release_output(index, false)?;
                        if end_of_stream {
                            return Ok(());
                        }
                    }
                    OutputEvent::FormatChanged | OutputEvent::BuffersChanged => {
                        non_progress += 1;
                        if non_progress > MAX_NON_PROGRESS_EVENTS {
                            return Err(backend_error(
                                "encoder emitted 16 format/buffer-change events without a buffer",
                            ));
                        }
                    }
                    OutputEvent::TryAgainLater => {
                        return Err(backend_error(
                            "encoder returned INFO_TRY_AGAIN_LATER after input EOS",
                        ));
                    }
                }
            }
        }
    }

    /// Single-frame intra-only HEVC encode/decode through byte buffers.
    #[allow(
        dead_code,
        reason = "the format handles are retained solely for RAII teardown after their codecs are deleted"
    )]
    struct HeicStillSession<'a> {
        decoder: MediaCodecHandle<'a>,
        encoder: MediaCodecHandle<'a>,
        decoder_format: MediaFormatHandle<'a>,
        encoder_format: MediaFormatHandle<'a>,
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until HEIF container writing lands"
    )]
    impl<'a> HeicStillSession<'a> {
        fn new(
            api: &'a NdkApi,
            config: MediaCodecHeicConfig,
            width: u32,
            height: u32,
        ) -> Result<Self, PipelineError> {
            let decoder_format = MediaFormatHandle::new(api, config.mime)?;
            configure_format(
                &decoder_format,
                config.mime,
                width,
                height,
                1,
                None,
                config.color,
                config.intra_only,
            )?;
            let mut decoder = MediaCodecHandle::new(api, config.mime, false)?;
            decoder.configure(&decoder_format, None)?;
            decoder.start()?;

            let encoder_format = MediaFormatHandle::new(api, config.mime)?;
            configure_format(
                &encoder_format,
                config.mime,
                width,
                height,
                1,
                None,
                MediaCodecColorFormat::Yuv420SemiPlanar,
                config.intra_only,
            )?;
            let mut encoder = MediaCodecHandle::new(api, config.mime, true)?;
            encoder.configure(&encoder_format, None)?;
            encoder.start()?;

            Ok(Self {
                decoder,
                encoder,
                decoder_format,
                encoder_format,
            })
        }

        fn encode_intra_frame(&self, frame: &[u8]) -> Result<(), PipelineError> {
            self.encoder.queue_encoded_input(frame, 0)
        }

        fn decode_intra_frame(&self, access_unit: &[u8]) -> Result<(), PipelineError> {
            self.decoder.queue_encoded_input(access_unit, 0)
        }
    }

    pub(super) fn execute_heic_batch_with_context<F: SpatialFilter, O: ExecutionObserver>(
        _plan: &ImageBatchPlan,
        _quality: ImageQuality,
        _filter: &F,
        _ctx: &ExecutionContext<'_, O>,
    ) -> Result<ImageConversionReport, PipelineError> {
        // HEIF container writing is absent: read no source bytes and open no
        // codec, since all of that work would be discarded.
        Err(backend_error(
            "MediaCodec HEIC session is open but writing the HEIF container is not wired yet",
        ))
    }

    #[allow(
        dead_code,
        reason = "scaffold for the wired path; intentionally unreachable until container muxing lands"
    )]
    fn fs_read_or_error(path: &Path) -> Result<Vec<u8>, PipelineError> {
        std::fs::read(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    pub(super) fn encode_video_mediacodec(
        _source: &Path,
        _mode: VideoEncodeMode,
        decode_mode: VideoDecodeMode,
        _has_cpu_pixel_filters: bool,
    ) -> Result<(), PipelineError> {
        if decode_mode == VideoDecodeMode::Cpu {
            return Err(backend_error(
                "CPU decode into the MediaCodec encoder is not wired yet",
            ));
        }
        // No container muxer and no streamed input yet: fail before loading
        // the NDK, deriving codecs or reading a multi-GB source into memory.
        Err(backend_error(
            "MediaCodec transcode session is open but container muxing is not wired yet",
        ))
    }
}
