//! Android `MediaCodec` / NDK media pipeline.
//!
//! All policy, configuration and state-machine logic in the top section is
//! pure Rust and unit-tested on every host. The `libmediandk.so` boundary is
//! dynamically loaded so a build can carry the code on hosts without Android
//! libraries: an explicit error is returned there, never a silent CPU fallback.
//!
//! RAII handles drop in reverse creation order (image reader -> codec ->
//! window -> format). No panic may unwind across an `extern "C"` boundary.

use std::collections::HashMap;
use std::path::Path;
#[cfg(all(target_os = "android", feature = "mediacodec"))]
use std::sync::OnceLock;

use fastconv_domain::{
    DomainError, GpuBackend, HardwareBackend, ImageBatchPlan, ImageConversionReport, ImageQuality,
    TargetVideoCodec, VideoCodec, VideoEncodeMode, VideoRateControl,
};

use crate::PipelineError;
use crate::filter_hook::{SpatialFilter, VideoTemporalFilter};
use crate::observer::{ExecutionContext, ExecutionObserver};
use crate::video_bitstream::{
    annex_b_to_avcc_with_keyframe, annex_b_to_hvcc_with_keyframe, extract_av1c_from_obu,
    extract_avcc_from_annex_b, extract_hvcc_from_annex_b, is_av1_keyframe,
    sample_has_coded_picture,
};
use crate::video_codecs::EncodedVideoStream;
use crate::video_container::{ContainerPacket, ContainerTrack, US_TIMESCALE};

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
    Yuv420PackedSemiPlanar = 39,
    Yuv420Planar = 19,
    Yuv420PackedPlanar = 20,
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

    /// Maps the platform integer reported by `MediaFormat` back to a known
    /// layout. Unknown vendor values stay `None` instead of being guessed.
    #[must_use]
    pub const fn from_value(value: i32) -> Option<Self> {
        match value {
            0x7F00_0789 => Some(Self::Surface),
            0x7F42_0888 => Some(Self::Yuv420Flexible),
            21 => Some(Self::Yuv420SemiPlanar),
            39 => Some(Self::Yuv420PackedSemiPlanar),
            19 => Some(Self::Yuv420Planar),
            20 => Some(Self::Yuv420PackedPlanar),
            1 => Some(Self::Rgba8888),
            _ => None,
        }
    }

    /// Whether this build knows how to read the codec's byte-buffer layout.
    #[must_use]
    pub const fn is_byte_yuv420(self) -> bool {
        matches!(
            self,
            Self::Yuv420SemiPlanar
                | Self::Yuv420PackedSemiPlanar
                | Self::Yuv420Planar
                | Self::Yuv420PackedPlanar
        )
    }
}

/// Visible window inside a decoded frame, in pixels. `right` and `bottom` are
/// exclusive, unlike Android's inclusive `crop-right`/`crop-bottom` keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaCodecCropRect {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl MediaCodecCropRect {
    #[must_use]
    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            left: 0,
            top: 0,
            right: width,
            bottom: height,
        }
    }

    #[must_use]
    pub const fn width(self) -> u32 {
        self.right.saturating_sub(self.left)
    }

    #[must_use]
    pub const fn height(self) -> u32 {
        self.bottom.saturating_sub(self.top)
    }
}

/// Converts Android's optional, inclusive `crop-*` format keys into the
/// exclusive rectangle used by the packer. All four keys are absent on codecs
/// that expose the full frame, and a partial set is rejected rather than
/// guessed.
#[cfg(any(test, all(target_os = "android", feature = "mediacodec")))]
#[allow(
    dead_code,
    reason = "used by the MediaCodec byte-buffer decode path, reachable only in builds without the CPU decoders (and by host tests)"
)]
fn crop_rect_from_platform(
    width: u32,
    height: u32,
    left: Option<u32>,
    top: Option<u32>,
    right: Option<u32>,
    bottom: Option<u32>,
) -> Result<MediaCodecCropRect, String> {
    match (left, top, right, bottom) {
        (None, None, None, None) => Ok(MediaCodecCropRect::full(width, height)),
        (Some(left), Some(top), Some(right), Some(bottom)) => Ok(MediaCodecCropRect {
            left,
            top,
            right: right
                .checked_add(1)
                .ok_or_else(|| "crop-right overflows u32".to_owned())?,
            bottom: bottom
                .checked_add(1)
                .ok_or_else(|| "crop-bottom overflows u32".to_owned())?,
        }),
        _ => Err("output format has a partial crop rectangle".to_owned()),
    }
}

fn pack_error(reason: impl Into<String>) -> PipelineError {
    PipelineError::GpuBackendFailed {
        backend: GpuBackend::MediaCodec,
        reason: reason.into(),
    }
}

fn checked_offset(row: usize, stride: usize, column: usize) -> Option<usize> {
    row.checked_mul(stride)?.checked_add(column)
}

/// Streams one decoded `MediaCodec` 4:2:0 byte buffer into the caller's NV12
/// destination, one row at a time.
///
/// `src` is the codec-owned output slice; no intermediate frame is allocated.
/// `frame_width`/`frame_height` are the coded dimensions reported by the output
/// format, `src_stride`/`slice_height` its row pitch and luma slice height, and
/// `crop` the visible window. The destination needs `dst_pitch * (h + h / 2)`
/// bytes for the cropped height `h`; padding past the visible width is never
/// touched.
///
/// Layouts (all 8-bit 4:2:0, luma first). Every layout, packed variants
/// included, places chroma after the full luma slice (`slice_height` rows), as
/// Android's `DescribeDefaultColorFormat` does:
/// - 21 `Yuv420SemiPlanar` / 39 `Yuv420PackedSemiPlanar`: interleaved UV.
/// - 19 `Yuv420Planar` / 20 `Yuv420PackedPlanar`: U then V half-width planes.
///
/// # Errors
///
/// Returns [`PipelineError::GpuBackendFailed`] for an unsupported colour
/// format, a crop outside the frame or on an odd 4:2:0 boundary, or a source or
/// destination buffer too small for the requested rows.
#[allow(
    clippy::too_many_arguments,
    reason = "each value is one independent fact of the platform buffer layout"
)]
#[allow(
    clippy::similar_names,
    reason = "U and V are the standard names of the two chroma planes"
)]
pub fn pack_yuv_buffer_to_nv12(
    src: &[u8],
    dst: &mut [u8],
    dst_pitch: usize,
    frame_width: u32,
    frame_height: u32,
    color_format: MediaCodecColorFormat,
    src_stride: usize,
    slice_height: usize,
    crop: MediaCodecCropRect,
) -> Result<(), PipelineError> {
    if !color_format.is_byte_yuv420() {
        return Err(pack_error(format!(
            "MediaCodec output colour format {} is not a supported 4:2:0 byte layout",
            color_format.value()
        )));
    }
    if frame_width == 0 || frame_height == 0 {
        return Err(pack_error("MediaCodec output has zero dimensions"));
    }
    if !frame_width.is_multiple_of(2) || !frame_height.is_multiple_of(2) {
        return Err(pack_error(format!(
            "MediaCodec 4:2:0 output needs even dimensions, got {frame_width}x{frame_height}"
        )));
    }
    if crop.left >= crop.right
        || crop.top >= crop.bottom
        || crop.right > frame_width
        || crop.bottom > frame_height
    {
        return Err(pack_error(format!(
            "MediaCodec crop {crop:?} is outside the {frame_width}x{frame_height} frame"
        )));
    }
    if !crop.left.is_multiple_of(2)
        || !crop.top.is_multiple_of(2)
        || !crop.width().is_multiple_of(2)
        || !crop.height().is_multiple_of(2)
    {
        return Err(pack_error(format!(
            "MediaCodec 4:2:0 crop {crop:?} must be even on every edge"
        )));
    }
    let frame_width = usize::try_from(frame_width)
        .map_err(|_| pack_error("MediaCodec frame width overflows usize"))?;
    let frame_height = usize::try_from(frame_height)
        .map_err(|_| pack_error("MediaCodec frame height overflows usize"))?;
    if src_stride < frame_width {
        return Err(pack_error(format!(
            "MediaCodec stride {src_stride} is smaller than width {frame_width}"
        )));
    }
    if slice_height < frame_height || !slice_height.is_multiple_of(2) {
        return Err(pack_error(format!(
            "MediaCodec slice height {slice_height} cannot hold {frame_height} even rows"
        )));
    }
    let width = usize::try_from(crop.width())
        .map_err(|_| pack_error("MediaCodec crop width overflows usize"))?;
    let height = usize::try_from(crop.height())
        .map_err(|_| pack_error("MediaCodec crop height overflows usize"))?;
    let left = usize::try_from(crop.left)
        .map_err(|_| pack_error("MediaCodec crop left overflows usize"))?;
    let top =
        usize::try_from(crop.top).map_err(|_| pack_error("MediaCodec crop top overflows usize"))?;
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    if dst_pitch < width {
        return Err(pack_error(format!(
            "NV12 destination pitch {dst_pitch} is smaller than width {width}"
        )));
    }
    let dst_rows = height
        .checked_add(chroma_height)
        .ok_or_else(|| pack_error("NV12 row count overflow"))?;
    let dst_required = dst_pitch
        .checked_mul(dst_rows)
        .ok_or_else(|| pack_error("NV12 destination size overflow"))?;
    if dst.len() < dst_required {
        return Err(pack_error(format!(
            "NV12 destination of {} bytes is smaller than required {dst_required}",
            dst.len()
        )));
    }

    let geometry = PackGeometry {
        width,
        height,
        chroma_width,
        chroma_height,
        left,
        top,
        chroma_left: left / 2,
        chroma_top: top / 2,
    };
    // Luma plane: every layout stores it identically.
    copy_luma_rows(src, dst, dst_pitch, geometry, src_stride)?;

    // Chroma planes: packed layouts leave no slice padding between luma and
    // chroma; non-packed layouts start after the full luma slice.
    let (u_base, v_base, semiplanar) = chroma_plane_bases(color_format, src_stride, slice_height)?;
    let uv_dst_base = height
        .checked_mul(dst_pitch)
        .ok_or_else(|| pack_error("NV12 chroma plane offset overflow"))?;
    let dst_uv = dst
        .get_mut(uv_dst_base..)
        .ok_or_else(|| pack_error("NV12 chroma plane out of bounds"))?;
    if semiplanar {
        copy_semiplanar_chroma_rows(src, dst_uv, dst_pitch, geometry, src_stride, u_base)
    } else {
        copy_planar_chroma_rows(src, dst_uv, dst_pitch, geometry, src_stride, u_base, v_base)
    }
}

/// One validated 4:2:0 pack geometry, in pixels.
#[derive(Debug, Clone, Copy)]
struct PackGeometry {
    width: usize,
    height: usize,
    chroma_width: usize,
    chroma_height: usize,
    left: usize,
    top: usize,
    chroma_left: usize,
    chroma_top: usize,
}

fn copy_luma_rows(
    src: &[u8],
    dst: &mut [u8],
    dst_pitch: usize,
    geometry: PackGeometry,
    src_stride: usize,
) -> Result<(), PipelineError> {
    for row in 0..geometry.height {
        let src_start = checked_offset(geometry.top.saturating_add(row), src_stride, geometry.left)
            .ok_or_else(|| pack_error("MediaCodec luma row offset overflow"))?;
        let src_row = src
            .get(src_start..src_start.saturating_add(geometry.width))
            .ok_or_else(|| pack_error("MediaCodec luma row out of bounds"))?;
        let dst_start = row
            .checked_mul(dst_pitch)
            .ok_or_else(|| pack_error("NV12 luma row offset overflow"))?;
        let dst_row = dst
            .get_mut(dst_start..dst_start.saturating_add(geometry.width))
            .ok_or_else(|| pack_error("NV12 luma row out of bounds"))?;
        dst_row.copy_from_slice(src_row);
    }
    Ok(())
}

/// Byte offsets of the U and V planes plus whether chroma is interleaved.
fn chroma_plane_bases(
    color_format: MediaCodecColorFormat,
    src_stride: usize,
    slice_height: usize,
) -> Result<(usize, usize, bool), PipelineError> {
    let luma_slice_bytes = slice_height
        .checked_mul(src_stride)
        .ok_or_else(|| pack_error("MediaCodec luma plane size overflow"))?;
    match color_format {
        // Semi-planar UV is interleaved, so a chroma row spans the full stride.
        // The packed variant keeps the same chroma placement: only the plane
        // ordering differs, the luma slice still precedes chroma.
        MediaCodecColorFormat::Yuv420SemiPlanar | MediaCodecColorFormat::Yuv420PackedSemiPlanar => {
            Ok((luma_slice_bytes, luma_slice_bytes, true))
        }
        // Planar I420 stores U and V as separate half-width planes: the V
        // plane starts after `slice_height / 2` chroma rows of `stride / 2`.
        MediaCodecColorFormat::Yuv420Planar | MediaCodecColorFormat::Yuv420PackedPlanar => {
            let chroma_stride = planar_chroma_stride(src_stride)?;
            let chroma_plane_bytes = (slice_height / 2)
                .checked_mul(chroma_stride)
                .ok_or_else(|| pack_error("MediaCodec chroma plane size overflow"))?;
            Ok((
                luma_slice_bytes,
                luma_slice_bytes
                    .checked_add(chroma_plane_bytes)
                    .ok_or_else(|| pack_error("MediaCodec V plane offset overflow"))?,
                false,
            ))
        }
        _ => Err(pack_error("MediaCodec output is not a byte 4:2:0 layout")),
    }
}

/// Row stride of one planar U/V plane: half the luma stride, because each
/// chroma sample covers two luma columns. An odd luma stride cannot describe
/// that layout, so it is rejected instead of truncated.
fn planar_chroma_stride(src_stride: usize) -> Result<usize, PipelineError> {
    if !src_stride.is_multiple_of(2) {
        return Err(pack_error(format!(
            "MediaCodec planar chroma needs an even stride, got {src_stride}"
        )));
    }
    Ok(src_stride / 2)
}

fn copy_semiplanar_chroma_rows(
    src: &[u8],
    dst_uv: &mut [u8],
    dst_pitch: usize,
    geometry: PackGeometry,
    src_stride: usize,
    uv_base: usize,
) -> Result<(), PipelineError> {
    for row in 0..geometry.chroma_height {
        let src_start = checked_offset(
            geometry.chroma_top.saturating_add(row),
            src_stride,
            geometry.chroma_left.saturating_mul(2),
        )
        .and_then(|start| start.checked_add(uv_base))
        .ok_or_else(|| pack_error("MediaCodec UV row offset overflow"))?;
        let src_row = src
            .get(src_start..src_start.saturating_add(geometry.width))
            .ok_or_else(|| pack_error("MediaCodec UV row out of bounds"))?;
        let dst_start = row
            .checked_mul(dst_pitch)
            .ok_or_else(|| pack_error("NV12 chroma row offset overflow"))?;
        let dst_row = dst_uv
            .get_mut(dst_start..dst_start.saturating_add(geometry.width))
            .ok_or_else(|| pack_error("NV12 chroma row out of bounds"))?;
        // The NV12 destination interleaves U,V exactly like the source.
        dst_row.copy_from_slice(src_row);
    }
    Ok(())
}

fn copy_planar_chroma_rows(
    src: &[u8],
    dst_uv: &mut [u8],
    dst_pitch: usize,
    geometry: PackGeometry,
    src_stride: usize,
    u_base: usize,
    v_base: usize,
) -> Result<(), PipelineError> {
    // Planar U/V rows are half-width, so the row step is half the luma stride
    // and `chroma_left` is already a byte offset inside the chroma plane.
    let chroma_stride = planar_chroma_stride(src_stride)?;
    for row in 0..geometry.chroma_height {
        let row_start = checked_offset(
            geometry.chroma_top.saturating_add(row),
            chroma_stride,
            geometry.chroma_left,
        );
        let u_start = row_start
            .and_then(|start| start.checked_add(u_base))
            .ok_or_else(|| pack_error("MediaCodec U row offset overflow"))?;
        let v_start = row_start
            .and_then(|start| start.checked_add(v_base))
            .ok_or_else(|| pack_error("MediaCodec V row offset overflow"))?;
        let u_row = src
            .get(u_start..u_start.saturating_add(geometry.chroma_width))
            .ok_or_else(|| pack_error("MediaCodec U row out of bounds"))?;
        let v_row = src
            .get(v_start..v_start.saturating_add(geometry.chroma_width))
            .ok_or_else(|| pack_error("MediaCodec V row out of bounds"))?;
        let dst_start = row
            .checked_mul(dst_pitch)
            .ok_or_else(|| pack_error("NV12 chroma row offset overflow"))?;
        let dst_row = dst_uv
            .get_mut(dst_start..dst_start.saturating_add(geometry.width))
            .ok_or_else(|| pack_error("NV12 chroma row out of bounds"))?;
        for (pair, (&u, &v)) in dst_row
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(u_row.iter().zip(v_row.iter()))
        {
            pair[0] = u;
            pair[1] = v;
        }
    }
    Ok(())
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

/// True when `MediaCodec` hardware video *output* is compiled in.
#[must_use]
pub const fn mediacodec_video_output_supported() -> bool {
    mediacodec_compiled_in()
}

/// Names of the hardware video encoder codecs verified on this device
/// (`"h264"`, `"hevc"`, `"av1"`), probed once and cached. Returns an empty
/// vector on non-Android hosts and whenever the NDK is unavailable; software
/// components are rejected by the underlying probe, never counted.
#[must_use]
pub fn probe_hardware_encode_codecs() -> Vec<&'static str> {
    #[cfg(all(target_os = "android", feature = "mediacodec"))]
    {
        static CACHE: OnceLock<Vec<&'static str>> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                let Ok(api) = ffi::api() else {
                    return Vec::new();
                };
                let mut verified = Vec::new();
                for (mime, name) in [
                    (MediaCodecMime::Avc, "h264"),
                    (MediaCodecMime::Hevc, "hevc"),
                    (MediaCodecMime::Av1, "av1"),
                ] {
                    if ffi::probe_hardware_encoder(api, mime).is_ok() {
                        verified.push(name);
                    }
                }
                verified
            })
            .clone()
    }
    #[cfg(not(all(target_os = "android", feature = "mediacodec")))]
    {
        Vec::new()
    }
}

/// `BUFFER_FLAG_KEY_FRAME` on an encoder output buffer.
#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "pure MediaCodec encode helper exercised by host tests; production caller is the Android FFI entry point"
    )
)]
pub(crate) const BUFFER_FLAG_KEY_FRAME: u32 = 1;
/// `BUFFER_FLAG_CODEC_CONFIG` on an encoder output buffer.
#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "pure MediaCodec encode helper exercised by host tests; production caller is the Android FFI entry point"
    )
)]
pub(crate) const BUFFER_FLAG_CODEC_CONFIG: u32 = 2;
/// Strict cap on codec-specific data (`avcC`/`hvcC`/`av1C` sources), checked
/// before any copy is retained.
#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "pure MediaCodec encode helper exercised by host tests; production caller is the Android FFI entry point"
    )
)]
const MAX_CSD_BYTES: usize = 1024 * 1024;
/// Default per-packet cap for the streaming entry points.
pub const DEFAULT_MAX_PACKET_BYTES: usize = 64 * 1024 * 1024;
/// Default retained-frame cap for the streaming entry points.
pub const DEFAULT_MAX_FRAMES: usize = 10_000_000;

#[derive(Debug)]
#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "pure MediaCodec encode helper exercised by host tests; production caller is the Android FFI entry point"
    )
)]
struct AssemblerPacket {
    pts_us: i64,
    duration_us: u64,
    keyframe: bool,
    data: Vec<u8>,
}

/// Pure-Rust assembler for `MediaCodec` encoder output.
///
/// Lives outside `mod ffi` so it is unit-tested on every host: it turns
/// Annex-B/OBU output buffers plus `csd-0`/`csd-1` codec config into canonical
/// [`EncodedVideoStream`] packets, enforcing per-packet, total-stream, CSD and
/// frame-count caps before anything is retained.
#[derive(Debug)]
#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "pure MediaCodec encode helper exercised by host tests; production caller is the Android FFI entry point"
    )
)]
pub(crate) struct MediaCodecPacketAssembler {
    codec: VideoCodec,
    track_index: usize,
    width: u16,
    height: u16,
    duration_by_pts: HashMap<i64, u64>,
    fallback_duration_us: u64,
    max_stream_bytes: usize,
    max_packet_bytes: usize,
    max_frames: usize,
    config: Vec<u8>,
    csd_blobs: Vec<Vec<u8>>,
    csd_bytes: usize,
    packets: Vec<AssemblerPacket>,
    retained_bytes: usize,
}

#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "pure MediaCodec encode helper exercised by host tests; production caller is the Android FFI entry point"
    )
)]
impl MediaCodecPacketAssembler {
    /// Builds an assembler for one encoded track.
    ///
    /// `source_packets` supplies per-PTS durations; the median duration (or
    /// `1_000_000 / fps`) is the fallback for encoder timestamps that carry no
    /// source duration.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::GpuBackendFailed`] for a non-encodable codec,
    /// zero/oversized dimensions, or a zero cap.
    #[allow(
        clippy::too_many_arguments,
        reason = "assembler construction needs codec, geometry, timing and every cap explicitly so no bound is implicit"
    )]
    pub(crate) fn new(
        codec: VideoCodec,
        track_index: usize,
        width: u32,
        height: u32,
        fps: u32,
        source_packets: &[ContainerPacket],
        max_stream_bytes: usize,
        max_packet_bytes: usize,
        max_frames: usize,
    ) -> Result<Self, PipelineError> {
        if !matches!(codec, VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Av1) {
            return Err(pack_error(format!(
                "MediaCodec cannot encode codec {codec}"
            )));
        }
        if width == 0 || height == 0 {
            return Err(pack_error("MediaCodec encode needs non-zero dimensions"));
        }
        let width =
            u16::try_from(width).map_err(|_| pack_error("MediaCodec encode width exceeds u16"))?;
        let height = u16::try_from(height)
            .map_err(|_| pack_error("MediaCodec encode height exceeds u16"))?;
        if max_stream_bytes == 0 || max_packet_bytes == 0 || max_frames == 0 {
            return Err(pack_error(
                "MediaCodec encode caps must be non-zero (stream, packet and frame)",
            ));
        }
        let mut duration_by_pts = HashMap::with_capacity(source_packets.len());
        let mut durations: Vec<u64> = Vec::with_capacity(source_packets.len());
        for packet in source_packets {
            duration_by_pts
                .entry(packet.pts)
                .or_insert(packet.duration.max(1));
            if packet.duration > 0 {
                durations.push(packet.duration);
            }
        }
        durations.sort_unstable();
        let fallback_duration_us = if durations.is_empty() {
            1_000_000 / u64::from(fps.max(1))
        } else {
            let mid = durations.len() / 2;
            if durations.len().is_multiple_of(2) {
                durations[mid.saturating_sub(1)].saturating_add(durations[mid]) / 2
            } else {
                durations[mid]
            }
        }
        .max(1);
        Ok(Self {
            codec,
            track_index,
            width,
            height,
            duration_by_pts,
            fallback_duration_us,
            max_stream_bytes,
            max_packet_bytes,
            max_frames,
            config: Vec::new(),
            csd_blobs: Vec::new(),
            csd_bytes: 0,
            packets: Vec::new(),
            retained_bytes: 0,
        })
    }

    /// Absorbs one `csd-0`/`csd-1` blob. H.264/HEVC parameter sets may arrive
    /// split across blobs, so they accumulate until a full config can be
    /// extracted; AV1 accepts both a pre-formatted `av1C` record (leading
    /// `0x81`) and a sequence-header OBU.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::GpuBackendFailed`] when the cumulative CSD
    /// exceeds [`MAX_CSD_BYTES`], checked before retention.
    pub(crate) fn absorb_csd(&mut self, data: &[u8]) -> Result<(), PipelineError> {
        if data.is_empty() {
            return Ok(());
        }
        let total = self
            .csd_bytes
            .checked_add(data.len())
            .ok_or_else(|| pack_error("MediaCodec codec config size overflow"))?;
        if total > MAX_CSD_BYTES {
            return Err(pack_error(format!(
                "MediaCodec codec config exceeds the {MAX_CSD_BYTES}-byte cap"
            )));
        }
        match self.codec {
            VideoCodec::Av1 => {
                if data.first().is_some_and(|byte| byte & 0x80 != 0) {
                    // Pre-formatted av1C record: validate the header now so a
                    // truncated record fails before a clip is buffered.
                    if data.len() < 4 || data.first().is_none_or(|byte| byte & 0x7f != 1) {
                        return Err(pack_error(format!(
                            "MediaCodec AV1 CSD av1C record is malformed ({} bytes)",
                            data.len()
                        )));
                    }
                    self.config = data.to_vec();
                } else {
                    let Some(config) = extract_av1c_from_obu(data) else {
                        return Err(pack_error(
                            "MediaCodec AV1 CSD is neither an av1C record nor a sequence header OBU",
                        ));
                    };
                    if self.config.is_empty() {
                        self.config = config;
                    }
                }
                self.csd_bytes = total;
            }
            VideoCodec::H264 | VideoCodec::Hevc => {
                self.csd_blobs.push(data.to_vec());
                self.csd_bytes = total;
                if self.config.is_empty()
                    && let Some(config) = self.extract_config_from_csd()
                {
                    self.config = config;
                    self.csd_blobs.clear();
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn extract_config_from_csd(&self) -> Option<Vec<u8>> {
        let pending: usize = self.csd_blobs.iter().map(Vec::len).sum();
        let mut joined = Vec::with_capacity(pending);
        for blob in &self.csd_blobs {
            joined.extend_from_slice(blob);
        }
        match self.codec {
            VideoCodec::H264 => extract_avcc_from_annex_b(&joined),
            VideoCodec::Hevc => extract_hvcc_from_annex_b(&joined),
            _ => None,
        }
    }

    fn extract_config_from_sample(&mut self, data: &[u8]) {
        if !self.config.is_empty() {
            return;
        }
        let extracted = match self.codec {
            VideoCodec::H264 => extract_avcc_from_annex_b(data),
            VideoCodec::Hevc => extract_hvcc_from_annex_b(data),
            VideoCodec::Av1 => extract_av1c_from_obu(data),
            _ => None,
        };
        if let Some(config) = extracted {
            self.config = config;
            return;
        }
        if let Some(config) = self.extract_config_from_csd() {
            self.config = config;
            self.csd_blobs.clear();
        }
    }

    /// Bytes retained by accepted packets so far.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Narrows the packet budget when live frame buffers grow. Retained
    /// packets are not dropped; the next pushed packet is rejected when it no
    /// longer fits the combined live + packet cap.
    pub(crate) fn set_stream_budget(&mut self, max_stream_bytes: usize) {
        self.max_stream_bytes = max_stream_bytes;
    }

    /// Records the emitted duration for a queued PTS, overriding the source
    /// packet lookup. CPU decode can resample the frame rate, so the encoder
    /// sees PTS values that no source packet carries.
    pub(crate) fn record_duration(&mut self, pts_us: i64, duration_us: u64) {
        self.duration_by_pts.insert(pts_us, duration_us.max(1));
    }

    /// Feeds one encoder output buffer. Returns `true` when a frame was
    /// retained (the caller then runs its per-frame hook); codec-config and
    /// empty buffers return `false`.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::GpuBackendFailed`] when a cap would be exceeded.
    /// Every cap is checked before the converted sample is retained.
    pub(crate) fn push_output(
        &mut self,
        data: &[u8],
        pts_us: i64,
        flags: u32,
    ) -> Result<bool, PipelineError> {
        if flags & BUFFER_FLAG_CODEC_CONFIG != 0 {
            self.absorb_csd(data)?;
            return Ok(false);
        }
        if data.is_empty() {
            return Ok(false);
        }
        if data.len() > self.max_packet_bytes {
            return Err(pack_error(format!(
                "MediaCodec encoded packet of {} bytes exceeds the {}-byte packet cap",
                data.len(),
                self.max_packet_bytes
            )));
        }
        let keyframe_hint = flags & BUFFER_FLAG_KEY_FRAME != 0;
        let (sample, bitstream_keyframe) = match self.codec {
            VideoCodec::H264 => annex_b_to_avcc_with_keyframe(data),
            VideoCodec::Hevc => annex_b_to_hvcc_with_keyframe(data),
            VideoCodec::Av1 => (data.to_vec(), is_av1_keyframe(data)),
            _ => (data.to_vec(), false),
        };
        // Parameter-set-only buffers can arrive without BUFFER_FLAG_CODEC_CONFIG;
        // extract the config before an empty converted sample is dropped.
        self.extract_config_from_sample(data);
        if sample.is_empty() || !sample_has_coded_picture(self.codec, &sample) {
            return Ok(false);
        }
        // A parameter-set-only buffer is not a frame, so the frame cap applies
        // only to buffers that carry a coded picture.
        if self.packets.len() >= self.max_frames {
            return Err(pack_error(format!(
                "MediaCodec encoded frame count exceeds the {} frame cap",
                self.max_frames
            )));
        }
        if sample.len() > self.max_packet_bytes {
            return Err(pack_error(format!(
                "MediaCodec converted packet of {} bytes exceeds the {}-byte packet cap",
                sample.len(),
                self.max_packet_bytes
            )));
        }
        let retained = self
            .retained_bytes
            .checked_add(sample.len())
            .ok_or_else(|| pack_error("MediaCodec retained packet bytes overflow"))?;
        if retained > self.max_stream_bytes {
            return Err(pack_error(format!(
                "MediaCodec retained packets would exceed the {}-byte stream cap",
                self.max_stream_bytes
            )));
        }
        let duration_us = self
            .duration_by_pts
            .get(&pts_us)
            .copied()
            .unwrap_or(self.fallback_duration_us)
            .max(1);
        self.retained_bytes = retained;
        self.packets.push(AssemblerPacket {
            pts_us,
            duration_us,
            keyframe: keyframe_hint || bitstream_keyframe,
            data: sample,
        });
        Ok(true)
    }

    /// Finishes the encoded track, repairing decode-order timestamps to a
    /// strictly monotonic DTS while preserving every PTS.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::GpuBackendFailed`] for zero encoded frames or a
    /// missing codec config (`avcC`/`hvcC`/`av1C`).
    pub(crate) fn finish(self) -> Result<EncodedVideoStream, PipelineError> {
        let Self {
            codec,
            track_index,
            width,
            height,
            config,
            packets,
            ..
        } = self;
        if packets.is_empty() {
            return Err(pack_error("MediaCodec produced no encoded frames"));
        }
        if config.is_empty() {
            return Err(pack_error(format!(
                "MediaCodec produced no codec config for {codec} (avcC/hvcC/av1C is required by the container muxers)"
            )));
        }
        // Modelled on NVENC `assign_reordered_timestamps`: a strictly
        // increasing decode clock `g`, uniformly shifted so `dts <= pts`.
        let mut increasing: Vec<i128> = Vec::with_capacity(packets.len());
        for packet in &packets {
            let pts = i128::from(packet.pts_us);
            let cadence = i128::from(packet.duration_us).max(12);
            let next = match increasing.last().copied() {
                Some(prev) if pts < prev => prev.saturating_add(cadence),
                Some(prev) if pts == prev => prev.saturating_add(1),
                _ => pts,
            };
            increasing.push(next);
        }
        let shift = increasing
            .iter()
            .zip(&packets)
            .fold(0_i128, |max, (&g, packet)| {
                max.max(g - i128::from(packet.pts_us))
            });
        let mut out_packets = Vec::with_capacity(packets.len());
        for (packet, &g) in packets.into_iter().zip(&increasing) {
            let dts = i64::try_from(g - shift)
                .map_err(|_| pack_error("MediaCodec DTS exceeds i64 range"))?;
            out_packets.push(ContainerPacket {
                track: track_index,
                pts: packet.pts_us,
                dts,
                duration: packet.duration_us.max(1),
                keyframe: packet.keyframe,
                data: packet.data,
            });
        }
        Ok(EncodedVideoStream {
            track: ContainerTrack {
                codec,
                width: Some(width),
                height: Some(height),
                channels: None,
                sample_rate: None,
                config,
                timescale: US_TIMESCALE,
                presentation_edit: None,
                pcm_format: None,
            },
            packets: out_packets,
        })
    }
}

/// Enforces the shared cap for live frame buffers plus retained packets and
/// narrows the assembler's packet budget to the remaining room.
///
/// `retained_scratch` is what the filter state actually holds, not the static
/// admission estimate: a worker reused across frame sizes keeps the largest
/// capacities it ever grew.
#[cfg_attr(
    not(all(target_os = "android", feature = "mediacodec")),
    allow(
        dead_code,
        reason = "shared-cap arithmetic exercised by host tests; production caller is the Android FFI entry point"
    )
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the shared-cap check needs every live buffer, both caps and the running maximum explicitly"
)]
fn charge_live_buffers(
    assembler: &mut MediaCodecPacketAssembler,
    source_capacity: usize,
    destination_capacity: usize,
    retained_scratch: usize,
    stream_cap: usize,
    packet_cap: usize,
    max_live: &mut usize,
) -> Result<(), PipelineError> {
    let cap_error = |reason: String| PipelineError::GpuBackendFailed {
        backend: GpuBackend::MediaCodec,
        reason,
    };
    let live = source_capacity
        .checked_add(destination_capacity)
        .and_then(|bytes| bytes.checked_add(retained_scratch))
        .ok_or_else(|| cap_error("MediaCodec live capacity overflow".to_owned()))?;
    let projected = assembler
        .retained_bytes()
        .checked_add(live)
        .ok_or_else(|| cap_error("MediaCodec retained plus live size overflow".to_owned()))?;
    if projected > stream_cap {
        return Err(cap_error(format!(
            "MediaCodec live frame plus retained packets need {projected} bytes, exceeding the {stream_cap} byte budget"
        )));
    }
    *max_live = (*max_live).max(live);
    assembler.set_stream_budget(packet_cap.min(stream_cap.saturating_sub(*max_live)));
    Ok(())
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

/// Encodes one track through a `MediaCodec` decoder feeding the encoder input
/// `Surface` (zero-copy), streaming encoded packets into canonical form.
///
/// `on_frame_encoded` runs once per encoded frame for cancellation/progress.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the NVENC streaming signature so the transcode dispatcher stays symmetric"
)]
#[cfg(all(target_os = "android", feature = "mediacodec"))]
pub(crate) fn encode_video_mediacodec_surface_streaming<F>(
    path: &Path,
    source_track: &ContainerTrack,
    track_packets: &[ContainerPacket],
    mode: VideoEncodeMode,
    track_index: usize,
    max_stream_bytes: usize,
    on_frame_encoded: F,
    cancel: &dyn Fn() -> bool,
) -> Result<(EncodedVideoStream, u64, String), PipelineError>
where
    F: FnMut() -> Result<(), PipelineError>,
{
    ffi::encode_video_mediacodec_surface_streaming(
        path,
        source_track,
        track_packets,
        mode,
        track_index,
        max_stream_bytes,
        on_frame_encoded,
        cancel,
    )
}

/// Encodes one track through a `MediaCodec` decoder feeding the encoder input
/// `Surface` (zero-copy), streaming encoded packets into canonical form.
///
/// `on_frame_encoded` runs once per encoded frame for cancellation/progress.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the NVENC streaming signature so the transcode dispatcher stays symmetric"
)]
#[cfg(not(all(target_os = "android", feature = "mediacodec")))]
pub(crate) fn encode_video_mediacodec_surface_streaming<F>(
    _path: &Path,
    _source_track: &ContainerTrack,
    _track_packets: &[ContainerPacket],
    _mode: VideoEncodeMode,
    _track_index: usize,
    _max_stream_bytes: usize,
    _on_frame_encoded: F,
    _cancel: &dyn Fn() -> bool,
) -> Result<(EncodedVideoStream, u64, String), PipelineError>
where
    F: FnMut() -> Result<(), PipelineError>,
{
    Err(backend_error())
}

/// Encodes one track by CPU-decoding it, applying the caller's spatial and
/// temporal filters, and feeding packed frames to a hardware `MediaCodec`
/// byte-buffer encoder.
///
/// `on_frame_encoded` runs once per encoded frame for cancellation/progress.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[cfg(all(target_os = "android", feature = "mediacodec"))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the NVENC streaming signature so the transcode dispatcher stays symmetric"
)]
pub(crate) fn encode_video_mediacodec_cpu_decode_streaming<F, S, T>(
    path: &Path,
    source_track: &ContainerTrack,
    track_packets: &[ContainerPacket],
    mode: VideoEncodeMode,
    track_index: usize,
    timeline_origin_us: i64,
    filter: &S,
    temporal: &T,
    max_scratch_bytes: usize,
    frame_pool_cap: u64,
    on_frame_encoded: F,
    cancel: &dyn Fn() -> bool,
) -> Result<(EncodedVideoStream, u64, String), PipelineError>
where
    F: FnMut() -> Result<(), PipelineError>,
    S: SpatialFilter,
    T: VideoTemporalFilter,
{
    ffi::encode_video_mediacodec_cpu_decode_streaming(
        path,
        source_track,
        track_packets,
        mode,
        track_index,
        timeline_origin_us,
        filter,
        temporal,
        max_scratch_bytes,
        frame_pool_cap,
        on_frame_encoded,
        cancel,
    )
}

/// Encodes one track by CPU-decoding it, applying the caller's spatial and
/// temporal filters, and feeding packed frames to a hardware `MediaCodec`
/// byte-buffer encoder.
///
/// `on_frame_encoded` runs once per encoded frame for cancellation/progress.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] on non-Android hosts or
/// builds without the `mediacodec` feature. Never silently falls back to CPU.
#[cfg(not(all(target_os = "android", feature = "mediacodec")))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the NVENC streaming signature so the transcode dispatcher stays symmetric"
)]
pub(crate) fn encode_video_mediacodec_cpu_decode_streaming<F, S, T>(
    _path: &Path,
    _source_track: &ContainerTrack,
    _track_packets: &[ContainerPacket],
    _mode: VideoEncodeMode,
    _track_index: usize,
    _timeline_origin_us: i64,
    _filter: &S,
    _temporal: &T,
    _max_scratch_bytes: usize,
    _frame_pool_cap: u64,
    _on_frame_encoded: F,
    _cancel: &dyn Fn() -> bool,
) -> Result<(EncodedVideoStream, u64, String), PipelineError>
where
    F: FnMut() -> Result<(), PipelineError>,
    S: SpatialFilter,
    T: VideoTemporalFilter,
{
    Err(backend_error())
}

/// Decodes one video track through the Android `MediaCodec` byte-buffer path,
/// streaming each frame into the caller's NV12 buffer.
///
/// # Errors
///
/// Returns [`PipelineError::GpuBackendFailed`] when the NDK is unavailable or
/// the codec output layout is unsupported, and [`PipelineError::DecodeFailed`]
/// for invalid bitstream data. Never silently falls back to CPU.
#[cfg(all(target_os = "android", feature = "mediacodec"))]
#[allow(
    dead_code,
    reason = "reachable only when the matching CPU decoder feature is compiled out; see the dispatch in video_codecs"
)]
pub(crate) fn decode_video_track_mediacodec_streaming<F>(
    path: &Path,
    track: &crate::video_container::ContainerTrack,
    ordered: &[&crate::video_container::ContainerPacket],
    packets: &[crate::video_container::ContainerPacket],
    on_frame: &mut F,
    cancel: &dyn Fn() -> bool,
) -> Result<(), PipelineError>
where
    F: FnMut(
        crate::video_codecs::DecodedFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    ffi::decode_video_track_mediacodec_streaming(path, track, ordered, packets, on_frame, cancel)
}

#[cfg(all(test, not(all(target_os = "android", feature = "mediacodec"))))]
mod tests {
    use super::{
        BUFFER_FLAG_KEY_FRAME, MediaCodecBitrateConfig, MediaCodecBitrateMode,
        MediaCodecColorFormat, MediaCodecCropRect, MediaCodecHeicConfig, MediaCodecMime,
        MediaCodecPacketAssembler, MediaCodecProfileLevel, MediaCodecSessionEvent,
        MediaCodecSessionState, MediaCodecTranscodePath, backend_error, charge_live_buffers,
        encode_video_mediacodec_cpu_decode_streaming, encode_video_mediacodec_surface_streaming,
        mediacodec_compiled_in, mediacodec_video_output_supported, pack_yuv_buffer_to_nv12,
        probe_hardware_encode_codecs,
    };
    use crate::PipelineError;
    use crate::filter_hook::{NoopSpatialFilter, NoopTemporalFilter};
    use crate::video_container::{ContainerPacket, ContainerTrack, US_TIMESCALE};
    use fastconv_domain::{
        DomainError, GpuBackend, HardwareBackend, ImageQuality, VideoBitrate, VideoCodec,
        VideoContainerFormat, VideoEncodeMode, VideoQuality, VideoRateControl,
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
        assert_eq!(MediaCodecColorFormat::Yuv420PackedSemiPlanar.value(), 39);
        assert_eq!(MediaCodecColorFormat::Yuv420Planar.value(), 19);
        assert_eq!(MediaCodecColorFormat::Yuv420PackedPlanar.value(), 20);
        assert_eq!(MediaCodecColorFormat::Rgba8888.value(), 1);
        assert!(MediaCodecColorFormat::Surface.is_surface());
        assert!(!MediaCodecColorFormat::Yuv420Flexible.is_surface());
        for format in [
            MediaCodecColorFormat::Yuv420SemiPlanar,
            MediaCodecColorFormat::Yuv420PackedSemiPlanar,
            MediaCodecColorFormat::Yuv420Planar,
            MediaCodecColorFormat::Yuv420PackedPlanar,
        ] {
            assert_eq!(
                MediaCodecColorFormat::from_value(format.value()),
                Some(format)
            );
            assert!(format.is_byte_yuv420());
        }
        assert_eq!(
            MediaCodecColorFormat::from_value(MediaCodecColorFormat::Surface.value()),
            Some(MediaCodecColorFormat::Surface)
        );
        assert_eq!(MediaCodecColorFormat::from_value(0x1234), None);
        assert!(!MediaCodecColorFormat::Yuv420Flexible.is_byte_yuv420());
        assert!(!MediaCodecColorFormat::Rgba8888.is_byte_yuv420());
    }

    #[test]
    fn platform_crop_keys_convert_from_inclusive_to_exclusive() -> Result<(), String> {
        assert_eq!(
            super::crop_rect_from_platform(8, 6, None, None, None, None)?,
            MediaCodecCropRect::full(8, 6)
        );
        // Android reports the last visible column/row, hence the +1.
        assert_eq!(
            super::crop_rect_from_platform(8, 6, Some(2), Some(1), Some(7), Some(4))?,
            MediaCodecCropRect {
                left: 2,
                top: 1,
                right: 8,
                bottom: 5,
            }
        );
        assert!(super::crop_rect_from_platform(8, 6, Some(2), None, Some(7), Some(4)).is_err());
        assert!(
            super::crop_rect_from_platform(8, 6, Some(0), Some(0), Some(u32::MAX), Some(0))
                .is_err()
        );
        Ok(())
    }

    fn pattern(value: usize) -> u8 {
        u8::try_from(value % 251).unwrap_or(0)
    }

    fn write_plane(
        buf: &mut [u8],
        base: usize,
        stride: usize,
        rows: usize,
        cols: usize,
        seed: usize,
    ) {
        for row in 0..rows {
            for col in 0..cols {
                buf[base + row * stride + col] = pattern(seed + row * stride + col);
            }
        }
    }

    /// Source buffer plus chroma base offsets for one legacy layout.
    #[allow(
        clippy::similar_names,
        reason = "U and V are the standard names of the two chroma planes"
    )]
    fn packer_source(format: MediaCodecColorFormat) -> (Vec<u8>, usize, usize) {
        let (stride, slice, frame_w, frame_h) = (16_usize, 8_usize, 8_usize, 6_usize);
        let luma = slice * stride;
        let plane_rows = slice / 2;
        // Planar I420 planes are half-width; semi-planar UV spans the full stride.
        let planar = matches!(
            format,
            MediaCodecColorFormat::Yuv420Planar | MediaCodecColorFormat::Yuv420PackedPlanar
        );
        let chroma_stride = if planar { stride / 2 } else { stride };
        let plane_bytes = plane_rows * chroma_stride;
        let mut src = vec![0_u8; luma + 2 * plane_bytes];
        // Only the visible luma rows are meaningful; slice padding stays free
        // because every layout places chroma after the full luma slice.
        write_plane(&mut src, 0, stride, frame_h, frame_w, 1);
        let (u_base, v_base) = match format {
            MediaCodecColorFormat::Yuv420SemiPlanar
            | MediaCodecColorFormat::Yuv420PackedSemiPlanar => (luma, luma),
            MediaCodecColorFormat::Yuv420Planar | MediaCodecColorFormat::Yuv420PackedPlanar => {
                (luma, luma + plane_bytes)
            }
            _ => (0, 0),
        };
        write_plane(
            &mut src,
            u_base,
            chroma_stride,
            plane_rows,
            chroma_stride,
            101,
        );
        write_plane(
            &mut src,
            v_base,
            chroma_stride,
            plane_rows,
            chroma_stride,
            201,
        );
        (src, u_base, v_base)
    }

    #[test]
    fn packer_streams_every_legacy_yuv420_layout() -> Result<(), PipelineError> {
        let (pitch, stride, slice) = (8_usize, 16_usize, 8_usize);
        let (width, height) = (8_u32, 6_u32);
        for format in [
            MediaCodecColorFormat::Yuv420SemiPlanar,
            MediaCodecColorFormat::Yuv420PackedSemiPlanar,
            MediaCodecColorFormat::Yuv420Planar,
            MediaCodecColorFormat::Yuv420PackedPlanar,
        ] {
            let (src, u_base, v_base) = packer_source(format);
            let mut dst = vec![0_u8; pitch * 9];
            pack_yuv_buffer_to_nv12(
                &src,
                &mut dst,
                pitch,
                width,
                height,
                format,
                stride,
                slice,
                MediaCodecCropRect::full(width, height),
            )?;
            for row in 0..6 {
                for col in 0..8 {
                    assert_eq!(
                        dst[row * pitch + col],
                        src[row * stride + col],
                        "{format:?} luma {row},{col}"
                    );
                }
            }
            let semiplanar = matches!(
                format,
                MediaCodecColorFormat::Yuv420SemiPlanar
                    | MediaCodecColorFormat::Yuv420PackedSemiPlanar
            );
            // Planar U/V rows are half-width, semi-planar UV rows are full-width.
            let chroma_stride = if semiplanar { stride } else { stride / 2 };
            for row in 0..3 {
                for col in 0..8 {
                    let expected = if semiplanar {
                        src[u_base + row * chroma_stride + col]
                    } else if col % 2 == 0 {
                        src[u_base + row * chroma_stride + col / 2]
                    } else {
                        src[v_base + row * chroma_stride + col / 2]
                    };
                    assert_eq!(
                        dst[(6 + row) * pitch + col],
                        expected,
                        "{format:?} chroma {row},{col}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packer_applies_crop_and_stride_offsets() -> Result<(), PipelineError> {
        let (stride, slice, pitch) = (16_usize, 8_usize, 6_usize);
        let crop = MediaCodecCropRect {
            left: 2,
            top: 2,
            right: 8,
            bottom: 6,
        };
        assert_eq!((crop.width(), crop.height()), (6, 4));
        for format in [
            MediaCodecColorFormat::Yuv420SemiPlanar,
            MediaCodecColorFormat::Yuv420Planar,
            MediaCodecColorFormat::Yuv420PackedPlanar,
        ] {
            let (src, u_base, v_base) = packer_source(format);
            let mut dst = vec![0_u8; pitch * 6];
            pack_yuv_buffer_to_nv12(&src, &mut dst, pitch, 8, 6, format, stride, slice, crop)?;
            assert_eq!(dst[0], src[2 * stride + 2], "{format:?} luma origin");
            assert_eq!(dst[5], src[2 * stride + 7], "{format:?} luma edge");
            // Chroma starts one row and one sample pair into the source plane.
            if format == MediaCodecColorFormat::Yuv420SemiPlanar {
                assert_eq!(dst[4 * pitch], src[u_base + stride + 2], "{format:?} U");
                assert_eq!(dst[4 * pitch + 5], src[u_base + stride + 7], "{format:?} V");
            } else {
                // Planar I420 rows are half-width: even columns are U, odd are V.
                let chroma_stride = stride / 2;
                assert_eq!(
                    dst[4 * pitch],
                    src[u_base + chroma_stride + 1],
                    "{format:?} U"
                );
                assert_eq!(
                    dst[4 * pitch + 1],
                    src[v_base + chroma_stride + 1],
                    "{format:?} V"
                );
                assert_eq!(
                    dst[4 * pitch + 5],
                    src[v_base + chroma_stride + 3],
                    "{format:?} V edge"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn packer_planar_handles_padded_stride() -> Result<(), PipelineError> {
        // 10x8 coded frame in a 24-byte luma stride: chroma rows are 12 bytes,
        // wider than the visible 5 chroma samples.
        let (stride, slice, pitch) = (24_usize, 10_usize, 10_usize);
        let (width, height) = (10_u32, 8_u32);
        let visible_h = usize::try_from(height).unwrap_or(usize::MAX);
        let visible_w = usize::try_from(width).unwrap_or(usize::MAX);
        let chroma_stride = stride / 2;
        let plane_rows = slice / 2;
        let plane_bytes = plane_rows * chroma_stride;
        let luma = slice * stride;
        for format in [
            MediaCodecColorFormat::Yuv420Planar,
            MediaCodecColorFormat::Yuv420PackedPlanar,
        ] {
            let mut src = vec![0_u8; luma + 2 * plane_bytes];
            write_plane(&mut src, 0, stride, visible_h, visible_w, 1);
            let (u_base, v_base) = match format {
                MediaCodecColorFormat::Yuv420Planar | MediaCodecColorFormat::Yuv420PackedPlanar => {
                    (luma, luma + plane_bytes)
                }
                _ => (0, 0),
            };
            write_plane(
                &mut src,
                u_base,
                chroma_stride,
                plane_rows,
                chroma_stride,
                101,
            );
            write_plane(
                &mut src,
                v_base,
                chroma_stride,
                plane_rows,
                chroma_stride,
                201,
            );
            let mut dst = vec![0_u8; pitch * (visible_h + visible_h / 2)];
            pack_yuv_buffer_to_nv12(
                &src,
                &mut dst,
                pitch,
                width,
                height,
                format,
                stride,
                slice,
                MediaCodecCropRect::full(width, height),
            )?;
            for row in 0..visible_h / 2 {
                for col in 0..visible_w {
                    let expected = if col % 2 == 0 {
                        src[u_base + row * chroma_stride + col / 2]
                    } else {
                        src[v_base + row * chroma_stride + col / 2]
                    };
                    assert_eq!(
                        dst[(visible_h + row) * pitch + col],
                        expected,
                        "{format:?} chroma {row},{col}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packer_rejects_odd_planar_stride() {
        let src = vec![0_u8; 9 * 8 + 2 * (4 * 4)];
        let mut dst = vec![0_u8; 8 * 12];
        // Width 8 fits an odd 9-byte stride, so only the planar half-stride
        // check can reject this buffer.
        assert!(matches!(
            pack_yuv_buffer_to_nv12(
                &src,
                &mut dst,
                8,
                8,
                8,
                MediaCodecColorFormat::Yuv420Planar,
                9,
                8,
                MediaCodecCropRect::full(8, 8),
            ),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
    }

    #[test]
    fn packer_rejects_invalid_geometry_and_short_buffers() {
        let format = MediaCodecColorFormat::Yuv420SemiPlanar;
        let (src, _, _) = packer_source(format);
        let mut dst = vec![0_u8; 8 * 9];
        let full = MediaCodecCropRect::full(8, 6);
        assert!(matches!(
            pack_yuv_buffer_to_nv12(
                &src,
                &mut dst,
                8,
                8,
                6,
                MediaCodecColorFormat::Surface,
                16,
                8,
                full
            ),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
        assert!(matches!(
            pack_yuv_buffer_to_nv12(
                &src,
                &mut dst,
                8,
                8,
                6,
                format,
                16,
                8,
                MediaCodecCropRect { left: 1, ..full }
            ),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
        assert!(matches!(
            pack_yuv_buffer_to_nv12(
                &src,
                &mut dst,
                8,
                8,
                6,
                format,
                16,
                8,
                MediaCodecCropRect { right: 10, ..full }
            ),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
        assert!(matches!(
            pack_yuv_buffer_to_nv12(&src, &mut dst, 8, 8, 6, format, 4, 8, full),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
        assert!(matches!(
            pack_yuv_buffer_to_nv12(&src, &mut dst, 4, 8, 6, format, 16, 8, full),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
        let mut short_dst = vec![0_u8; 8];
        assert!(matches!(
            pack_yuv_buffer_to_nv12(&src, &mut short_dst, 8, 8, 6, format, 16, 8, full),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
        let short_src = [0_u8; 8];
        assert!(matches!(
            pack_yuv_buffer_to_nv12(&short_src, &mut dst, 8, 8, 6, format, 16, 8, full),
            Err(PipelineError::GpuBackendFailed { .. })
        ));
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
        assert!(!mediacodec_video_output_supported());
        assert_eq!(probe_hardware_encode_codecs(), [] as [&str; 0]);
        assert!(matches!(
            backend_error(),
            PipelineError::BackendNotImplemented(HardwareBackend::Gpu(GpuBackend::MediaCodec))
        ));
        let track = sample_track(VideoCodec::H264);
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
                encode_video_mediacodec_surface_streaming(
                    Path::new("in.mp4"),
                    &track,
                    &[],
                    mode,
                    0,
                    1 << 20,
                    || Ok(()),
                    &|| false,
                ),
                Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
                    GpuBackend::MediaCodec
                )))
            ));
            assert!(matches!(
                encode_video_mediacodec_cpu_decode_streaming(
                    Path::new("in.mp4"),
                    &track,
                    &[],
                    mode,
                    0,
                    0,
                    &NoopSpatialFilter,
                    &NoopTemporalFilter,
                    1 << 20,
                    1 << 20,
                    || Ok(()),
                    &|| false,
                ),
                Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
                    GpuBackend::MediaCodec
                )))
            ));
        }
    }

    fn sample_track(codec: VideoCodec) -> ContainerTrack {
        ContainerTrack {
            codec,
            width: Some(320),
            height: Some(240),
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        }
    }

    fn source_packet(pts: i64, duration: u64) -> ContainerPacket {
        ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration,
            keyframe: true,
            data: vec![0xAA],
        }
    }

    fn h264_key_annex_b() -> Vec<u8> {
        vec![
            0, 0, 1, 0x67, 0x42, 0x00, 0x1E, 0, 0, 1, 0x68, 0xCE, 0, 0, 1, 0x65, 0x88, 0x84,
        ]
    }

    fn h264_p_annex_b(tag: u8) -> Vec<u8> {
        vec![0, 0, 1, 0x41, 0x9A, 0x22, tag]
    }

    fn hevc_key_annex_b() -> Vec<u8> {
        vec![
            0, 0, 1, 0x40, 0x01, 0x0C, 0x01, 0, 0, 1, 0x42, 0x01, 0x01, 0x01, 0, 0, 1, 0x44, 0x01,
            0xC0, 0, 0, 1, 0x26, 0x01, 0x02,
        ]
    }

    fn hevc_p_annex_b() -> Vec<u8> {
        vec![0, 0, 1, 0x02, 0x01, 0x03]
    }

    fn av1_seq_obu() -> Vec<u8> {
        // Sequence-header OBU (kind 1) with profile 2 / level 10.
        vec![0x0A, 0x04, 0x40, 0x00, 0x00, 0x54]
    }

    fn av1_key_obu() -> Vec<u8> {
        // Frame-header OBU (kind 3) carrying KEY_FRAME.
        vec![0x1A, 0x01, 0x00]
    }

    fn av1_p_obu() -> Vec<u8> {
        // Frame-header OBU carrying INTER_FRAME.
        vec![0x1A, 0x01, 0x40]
    }

    fn test_assembler(
        codec: VideoCodec,
        source: &[ContainerPacket],
        max_stream: usize,
        max_packet: usize,
        max_frames: usize,
    ) -> Result<MediaCodecPacketAssembler, PipelineError> {
        MediaCodecPacketAssembler::new(
            codec, 0, 320, 240, 30, source, max_stream, max_packet, max_frames,
        )
    }

    #[test]
    fn assembler_builds_h264_stream_and_propagates_keyframe_flag() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333), source_packet(33_333, 33_333)];
        let mut assembler = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assert!(assembler.push_output(&h264_key_annex_b(), 0, 0)?);
        // The KEY_FRAME hint wins even though the bitstream slice is not IDR.
        assert!(assembler.push_output(&h264_p_annex_b(7), 33_333, BUFFER_FLAG_KEY_FRAME)?);
        let stream = assembler.finish()?;
        assert_eq!(stream.track.codec, VideoCodec::H264);
        assert_eq!(stream.track.width, Some(320));
        assert_eq!(stream.track.height, Some(240));
        assert!(!stream.track.config.is_empty(), "avcC must be extracted");
        assert_eq!(stream.packets.len(), 2);
        assert!(stream.packets[0].keyframe);
        assert!(stream.packets[1].keyframe, "flag hint must propagate");
        assert_eq!(stream.packets[0].duration, 33_333);
        Ok(())
    }

    #[test]
    fn assembler_repairs_b_frame_reorder_timestamps() -> Result<(), PipelineError> {
        let source: Vec<ContainerPacket> = [0, 75_000, 25_000, 50_000]
            .iter()
            .map(|&pts| source_packet(pts, 25_000))
            .collect();
        let mut assembler = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assembler.push_output(&h264_key_annex_b(), 0, 0)?;
        for (index, &pts) in [75_000_i64, 25_000, 50_000].iter().enumerate() {
            assembler.push_output(
                &h264_p_annex_b(u8::try_from(index + 1).unwrap_or(9)),
                pts,
                0,
            )?;
        }
        let stream = assembler.finish()?;
        let pts: Vec<i64> = stream.packets.iter().map(|p| p.pts).collect();
        assert_eq!(pts, vec![0, 75_000, 25_000, 50_000], "PTS preserved");
        for window in stream.packets.windows(2) {
            assert!(
                window[0].dts < window[1].dts,
                "DTS must be strictly increasing"
            );
        }
        for packet in &stream.packets {
            assert!(packet.dts <= packet.pts, "DTS must not exceed PTS");
            assert!(packet.duration > 0);
        }
        Ok(())
    }

    #[test]
    fn assembler_rejects_caps_and_missing_config() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333), source_packet(33_333, 33_333)];
        // Per-packet cap.
        let mut small_packet = test_assembler(VideoCodec::H264, &source, 1 << 20, 4, 100)?;
        assert!(small_packet.push_output(&h264_key_annex_b(), 0, 0).is_err());
        // Cumulative stream cap (packet cap itself passes).
        let mut small_stream = test_assembler(VideoCodec::H264, &source, 8, 1 << 20, 100)?;
        assert!(small_stream.push_output(&h264_key_annex_b(), 0, 0).is_err());
        // Frame-count cap is enforced before the overflowing frame is retained.
        let mut small_frames = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 1)?;
        small_frames.push_output(&h264_key_annex_b(), 0, 0)?;
        assert!(
            small_frames
                .push_output(&h264_p_annex_b(1), 33_333, 0)
                .is_err()
        );
        // CSD cap is checked before retention.
        let mut csd = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assert!(csd.absorb_csd(&vec![0xAA_u8; (1024 * 1024) + 1]).is_err());
        // Zero frames cannot finish.
        let empty = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assert!(empty.finish().is_err());
        // A stream without any SPS/PPS config cannot finish.
        let mut no_config = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        no_config.push_output(&h264_p_annex_b(3), 0, 0)?;
        assert!(no_config.finish().is_err());
        // Non-encodable codecs and zero caps are rejected at construction.
        assert!(test_assembler(VideoCodec::Vp9, &source, 1 << 20, 1 << 20, 100).is_err());
        assert!(test_assembler(VideoCodec::H264, &source, 0, 1 << 20, 100).is_err());
        Ok(())
    }

    #[test]
    fn assembler_extracts_hevc_and_av1_configs() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333), source_packet(33_333, 33_333)];
        // HEVC: hvcC from the keyframe Annex-B, IDR flagged by the bitstream.
        let mut hevc = test_assembler(VideoCodec::Hevc, &source, 1 << 20, 1 << 20, 100)?;
        hevc.push_output(&hevc_key_annex_b(), 0, 0)?;
        hevc.push_output(&hevc_p_annex_b(), 33_333, 0)?;
        let hevc_stream = hevc.finish()?;
        assert_eq!(hevc_stream.track.codec, VideoCodec::Hevc);
        assert!(
            !hevc_stream.track.config.is_empty(),
            "hvcC must be extracted"
        );
        assert!(hevc_stream.packets[0].keyframe);
        assert!(!hevc_stream.packets[1].keyframe);

        // AV1: av1C synthesized from the sequence-header OBU.
        let mut av1 = test_assembler(VideoCodec::Av1, &source, 1 << 20, 1 << 20, 100)?;
        av1.push_output(&av1_seq_obu(), 0, BUFFER_FLAG_KEY_FRAME)?;
        av1.push_output(&av1_key_obu(), 33_333, 0)?;
        let av1_stream = av1.finish()?;
        assert_eq!(av1_stream.track.config.first(), Some(&0x81));
        assert_eq!(
            av1_stream.packets.len(),
            1,
            "a sequence-header-only OBU is config, not a frame"
        );
        assert!(
            av1_stream.packets[0].keyframe,
            "OBU KEY_FRAME must be detected"
        );

        // AV1: a pre-formatted 0x81 av1C record arriving as csd-0 is kept verbatim.
        let record = vec![0x81_u8, 0x00, 0x0C, 0x00, 9, 9];
        let mut av1_csd = test_assembler(VideoCodec::Av1, &source, 1 << 20, 1 << 20, 100)?;
        av1_csd.absorb_csd(&record)?;
        av1_csd.push_output(&av1_p_obu(), 0, 0)?;
        let csd_stream = av1_csd.finish()?;
        assert_eq!(csd_stream.track.config, record);
        Ok(())
    }

    #[test]
    fn assembler_extracts_config_from_parameter_set_only_buffer() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333), source_packet(33_333, 33_333)];
        // SPS + PPS only, no slice, and no BUFFER_FLAG_CODEC_CONFIG.
        let parameter_sets = vec![0, 0, 1, 0x67, 0x42, 0x00, 0x1E, 0, 0, 1, 0x68, 0xCE];
        let mut assembler = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assembler.push_output(&parameter_sets, 0, 0)?;
        // A P-frame carries no parameter sets, so avcC can only come from above.
        assembler.push_output(&h264_p_annex_b(3), 33_333, 0)?;
        assert!(
            !assembler.finish()?.track.config.is_empty(),
            "parameter-set-only buffer must populate avcC"
        );

        // A parameter-set-only buffer is not a video frame: it yields no
        // packet, keeps the extracted avcC, and does not count toward the cap.
        let mut capped = test_assembler(VideoCodec::H264, &source, 1, 1 << 20, 100)?;
        assert!(!capped.push_output(&parameter_sets, 0, 0)?);
        assert!(
            !capped.config.is_empty(),
            "avcC must be extracted from a config-only buffer"
        );
        assert!(
            capped.packets.is_empty(),
            "a config-only buffer must not retain a frame"
        );

        // The frame cap rejects coded pictures only: at the limit, trailing
        // parameter sets still extract config and add no frame.
        let mut frames = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 1)?;
        assert!(frames.push_output(&h264_key_annex_b(), 0, 0)?);
        assert!(!frames.push_output(&parameter_sets, 33_333, 0)?);
        assert!(frames.push_output(&h264_p_annex_b(1), 66_666, 0).is_err());
        Ok(())
    }

    #[test]
    fn assembler_rejects_malformed_av1_csd_eagerly() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333)];
        let mut assembler = test_assembler(VideoCodec::Av1, &source, 1 << 20, 1 << 20, 100)?;
        // A 0x81 av1C record shorter than its 4-byte header.
        assert!(assembler.absorb_csd(&[0x81, 0x00]).is_err());
        // Neither an av1C record nor a sequence-header OBU.
        assert!(assembler.absorb_csd(&[0x00, 0x01]).is_err());
        Ok(())
    }

    #[test]
    fn assembler_csd_cap_stays_cumulative_after_config_extraction() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333)];
        let mut assembler = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        // Extracts avcC and clears the pending blobs.
        assembler.absorb_csd(&h264_key_annex_b())?;
        let half = (1024 * 1024) / 2;
        assembler.absorb_csd(&vec![0xAA_u8; half])?;
        // With a reset counter this second half would fit exactly; cumulative
        // accounting keeps the cap honest.
        assert!(assembler.absorb_csd(&vec![0xAA_u8; half]).is_err());
        Ok(())
    }

    #[test]
    fn assembler_stream_cap_boundary_is_exact() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333)];
        let mut probe = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        probe.push_output(&h264_key_annex_b(), 0, 0)?;
        let exact = probe.finish()?.packets[0].data.len();
        assert!(exact > 0);

        // Retained bytes exactly at the cap pass.
        let mut at_cap = test_assembler(VideoCodec::H264, &source, exact, 1 << 20, 100)?;
        at_cap.push_output(&h264_key_annex_b(), 0, 0)?;
        // One more retained byte fails.
        assert!(at_cap.push_output(&h264_p_annex_b(3), 33_333, 0).is_err());

        // A cap one byte below the sample size fails immediately.
        let mut over_cap = test_assembler(VideoCodec::H264, &source, exact - 1, 1 << 20, 100)?;
        assert!(over_cap.push_output(&h264_key_annex_b(), 0, 0).is_err());
        Ok(())
    }

    #[test]
    fn assembler_rejects_packet_growth_after_live_budget_shrinks() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333), source_packet(33_333, 33_333)];
        let mut assembler = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assembler.push_output(&h264_key_annex_b(), 0, 0)?;
        let retained = assembler.retained_bytes();
        assert!(retained > 0);
        // A live frame buffer shrinks the packet budget: growth past it fails.
        assembler.set_stream_budget(retained + 1);
        assert!(
            assembler
                .push_output(&h264_p_annex_b(3), 33_333, 0)
                .is_err()
        );
        // Packets already retained are not dropped by the shrink.
        assert_eq!(assembler.retained_bytes(), retained);
        Ok(())
    }

    #[test]
    fn shared_cap_counts_retained_packets_and_live_buffers_together() -> Result<(), PipelineError> {
        let source = vec![source_packet(0, 33_333)];
        let mut assembler = test_assembler(VideoCodec::H264, &source, 1 << 20, 1 << 20, 100)?;
        assembler.push_output(&h264_key_annex_b(), 0, 0)?;
        let retained = assembler.retained_bytes();
        assert!(retained > 0);
        // Exactly the room left after the retained packet is admitted.
        let cap = retained + 1_000;
        let mut max_live = 0_usize;
        charge_live_buffers(&mut assembler, 400, 300, 300, cap, 1 << 20, &mut max_live)?;
        assert_eq!(max_live, 1_000);
        // The packet budget was narrowed to the remainder, so growing a packet
        // while the frame buffers stay live is rejected.
        assert!(
            assembler
                .push_output(&h264_p_annex_b(3), 33_333, 0)
                .is_err()
        );
        // One extra live byte is rejected before the budget changes.
        assert!(
            charge_live_buffers(&mut assembler, 400, 300, 301, cap, 1 << 20, &mut max_live)
                .is_err()
        );
        assert_eq!(max_live, 1_000);
        Ok(())
    }

    fn encoded_sample(
        codec: VideoCodec,
    ) -> Result<crate::video_codecs::EncodedVideoStream, PipelineError> {
        let source = vec![source_packet(0, 33_333), source_packet(33_333, 33_333)];
        let mut assembler = test_assembler(codec, &source, 1 << 20, 1 << 20, 100)?;
        match codec {
            VideoCodec::H264 => {
                assembler.push_output(&h264_key_annex_b(), 0, 0)?;
                assembler.push_output(&h264_p_annex_b(5), 33_333, 0)?;
            }
            VideoCodec::Hevc => {
                assembler.push_output(&hevc_key_annex_b(), 0, 0)?;
                assembler.push_output(&hevc_p_annex_b(), 33_333, 0)?;
            }
            VideoCodec::Av1 => {
                // One access unit: sequence header OBU followed by the key
                // frame-header OBU, as an encoder emits on a keyframe with CSD.
                let mut keyframe_au = av1_seq_obu();
                keyframe_au.extend_from_slice(&av1_key_obu());
                assembler.push_output(&keyframe_au, 0, 0)?;
                assembler.push_output(&av1_p_obu(), 33_333, 0)?;
            }
            _ => {
                return Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::MediaCodec,
                    reason: "unsupported test codec".to_owned(),
                });
            }
        }
        assembler.finish()
    }

    fn mux_roundtrip(
        codec: VideoCodec,
        format: VideoContainerFormat,
    ) -> Result<crate::video_container::ContainerMedia, String> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let stream = encoded_sample(codec).map_err(|err| err.to_string())?;
        let media = crate::video_container::ContainerMedia {
            tracks: vec![stream.track],
            packets: stream.packets,
        };
        let extension = match format {
            VideoContainerFormat::Mp4 => "mp4",
            VideoContainerFormat::Mov => "mov",
            VideoContainerFormat::Mkv | VideoContainerFormat::Webm => "mkv",
            VideoContainerFormat::Avi => "avi",
            VideoContainerFormat::Ts => "ts",
            _ => "bin",
        };
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fastconv-mediacodec-{}-{:?}-{}-{unique}.{extension}",
            codec.label(),
            format,
            std::process::id()
        ));
        let file = std::fs::File::create(&path).map_err(|err| err.to_string())?;
        crate::video_container::mux_video(&file, &path, format, &media)
            .map_err(|err| err.to_string())?;
        drop(file);
        let reopened =
            crate::video_container::demux_video(&path, format).map_err(|err| err.to_string())?;
        let _removed = std::fs::remove_file(&path);
        Ok(reopened)
    }

    #[test]
    fn assembled_streams_mux_roundtrip_all_containers() -> Result<(), String> {
        let mut combos: Vec<(VideoCodec, VideoContainerFormat)> = vec![
            (VideoCodec::H264, VideoContainerFormat::Mp4),
            (VideoCodec::H264, VideoContainerFormat::Mov),
            (VideoCodec::H264, VideoContainerFormat::Mkv),
            (VideoCodec::Hevc, VideoContainerFormat::Mp4),
            (VideoCodec::Hevc, VideoContainerFormat::Mkv),
            (VideoCodec::Av1, VideoContainerFormat::Mp4),
            (VideoCodec::Av1, VideoContainerFormat::Mkv),
            (VideoCodec::Av1, VideoContainerFormat::Webm),
        ];
        #[cfg(feature = "container-avi")]
        combos.extend([
            (VideoCodec::H264, VideoContainerFormat::Avi),
            (VideoCodec::Hevc, VideoContainerFormat::Avi),
            (VideoCodec::Av1, VideoContainerFormat::Avi),
        ]);
        #[cfg(feature = "container-mpegts")]
        combos.extend([
            (VideoCodec::H264, VideoContainerFormat::Ts),
            (VideoCodec::Hevc, VideoContainerFormat::Ts),
            (VideoCodec::Av1, VideoContainerFormat::Ts),
        ]);
        for (codec, format) in combos {
            let reopened = mux_roundtrip(codec, format)?;
            assert_eq!(
                reopened.tracks.len(),
                1,
                "{codec:?} in {format:?} must keep one track"
            );
            assert_eq!(
                reopened.tracks[0].codec, codec,
                "{codec:?} in {format:?} must keep its codec"
            );
            assert_eq!(
                reopened.packets.len(),
                2,
                "{codec:?} in {format:?} must keep both packets"
            );
            let mut by_dts: Vec<&ContainerPacket> = reopened.packets.iter().collect();
            by_dts.sort_by_key(|packet| packet.dts);
            assert!(
                by_dts[0].dts < by_dts[1].dts,
                "{codec:?} in {format:?} DTS order"
            );
            assert!(
                by_dts.iter().any(|packet| packet.keyframe),
                "{codec:?} in {format:?} must keep a keyframe"
            );
        }
        Ok(())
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

    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::Path;
    use std::sync::OnceLock;

    use fastconv_domain::{
        GpuBackend, ImageBatchPlan, ImageConversionReport, ImageQuality, VideoCodec,
        VideoEncodeMode, VideoRateControl, YuvColor, YuvMatrix, YuvRange,
    };
    use libloading::Library;

    use super::{
        DEFAULT_MAX_FRAMES, DEFAULT_MAX_PACKET_BYTES, MediaCodecBitrateConfig,
        MediaCodecColorFormat, MediaCodecCropRect, MediaCodecMime, MediaCodecPacketAssembler,
        MediaCodecProfileLevel, charge_live_buffers, crop_rect_from_platform,
        pack_yuv_buffer_to_nv12,
    };
    use crate::PipelineError;
    use crate::filter_hook::{
        Nv12Destination, Nv12Source, RationalFps, SpatialFilter, VideoTemporalFilter,
        estimate_source_rational_fps,
    };
    use crate::observer::{ExecutionContext, ExecutionObserver};
    use crate::video_bitstream::{avcc_to_annex_b, hvcc_to_annex_b};
    use crate::video_codecs::{
        CpuVideoStreamEncoder, DecodedFrameInfo, EncodedVideoStream,
        decode_video_track_streaming_with_cancel, nv12_buffer_len,
    };
    use crate::video_container::{ContainerPacket, ContainerTrack};
    use crate::video_transcode::{
        presentation_edit_frame_time, select_packets_for_presentation_edit, temporal_clock_pts,
    };

    type AMediaCodec = c_void;
    type AMediaFormat = c_void;
    type ANativeWindow = c_void;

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
    type FormatGetI32Fn = unsafe extern "C" fn(*mut AMediaFormat, *const c_char, *mut i32) -> bool;
    // NDK: bool AMediaFormat_getBuffer(AMediaFormat*, const char*,
    // void** data, size_t* size). Available since API 21.
    type FormatGetBufferFn = unsafe extern "C" fn(
        *mut AMediaFormat,
        *const c_char,
        *mut *mut c_void,
        *mut usize,
    ) -> bool;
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
    // Returns an owned AMediaFormat that the caller must delete.
    type CodecGetOutputFormatFn = unsafe extern "C" fn(*mut AMediaCodec) -> *mut AMediaFormat;
    type CodecReleaseOutputBufferFn = unsafe extern "C" fn(*mut AMediaCodec, usize, bool) -> c_int;
    type NativeWindowReleaseFn = unsafe extern "C" fn(*mut ANativeWindow);

    const FLAG_ENCODE: u32 = 1;
    /// `BUFFER_FLAG_CODEC_CONFIG`: the input buffer carries parameter sets,
    /// not a decodable access unit.
    const BUFFER_FLAG_CODEC_CONFIG: u32 = 2;
    const FLAG_END_OF_STREAM: u32 = 4;
    const INFO_TRY_AGAIN_LATER: isize = -1;
    const INFO_OUTPUT_FORMAT_CHANGED: isize = -2;
    const INFO_OUTPUT_BUFFERS_CHANGED: isize = -3;
    const BUFFER_TIMEOUT_US: i64 = 10_000;
    /// Bound on consecutive iterations where neither pool made progress.
    // 2000 iterations x 10 ms poll timeout = 20 s of idle budget, enough for
    // slow emulator decoders to finish a large GOP without being declared stuck.
    const MAX_IDLE_ITERATIONS: usize = 2000;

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

    pub(super) struct NdkApi {
        _library: Library,
        _android_lib: Library,
        format_new: FormatNewFn,
        format_delete: FormatDeleteFn,
        format_set_i32: FormatSetI32Fn,
        #[allow(
            dead_code,
            reason = "read by the MediaCodec byte-buffer decode path, reachable only in builds without the CPU decoders"
        )]
        format_get_i32: FormatGetI32Fn,
        format_get_buffer: FormatGetBufferFn,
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
        codec_get_output_format: CodecGetOutputFormatFn,
        codec_release_output_buffer: CodecReleaseOutputBufferFn,
        native_window_release: NativeWindowReleaseFn,
    }

    /// Resolves one exported symbol with its exact NDK C signature.
    ///
    /// # Safety
    ///
    /// The caller must pass a function-pointer type matching the NDK header.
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
                format_get_i32: symbol(&library, b"AMediaFormat_getInt32\0")?,
                format_get_buffer: symbol(&library, b"AMediaFormat_getBuffer\0")?,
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
                codec_get_output_format: symbol(&library, b"AMediaCodec_getOutputFormat\0")?,
                codec_release_output_buffer: symbol(
                    &library,
                    b"AMediaCodec_releaseOutputBuffer\0",
                )?,
                native_window_release: symbol(&android_lib, b"ANativeWindow_release\0")?,
                _android_lib: android_lib,
                _library: library,
            })
        }
    }

    static NDK_API: OnceLock<Result<NdkApi, String>> = OnceLock::new();

    pub(super) fn api() -> Result<&'static NdkApi, PipelineError> {
        NDK_API
            .get_or_init(NdkApi::load)
            .as_ref()
            .map_err(|reason| PipelineError::GpuBackendFailed {
                backend: GpuBackend::MediaCodec,
                reason: reason.clone(),
            })
    }

    /// Probes one hardware encoder, returning its verified component name.
    pub(super) fn probe_hardware_encoder(
        api: &NdkApi,
        mime: MediaCodecMime,
    ) -> Result<String, PipelineError> {
        let handle = MediaCodecHandle::new(api, mime, true)?;
        Ok(handle
            .component_name()
            .unwrap_or_else(|| mime.as_str())
            .to_owned())
    }

    fn backend_error(reason: impl Into<String>) -> PipelineError {
        PipelineError::GpuBackendFailed {
            backend: GpuBackend::MediaCodec,
            reason: reason.into(),
        }
    }

    fn decode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
        PipelineError::DecodeFailed {
            path: path.to_path_buf(),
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
        /// Takes ownership of a format returned by the NDK (for example by
        /// `AMediaCodec_getOutputFormat`); it is deleted exactly once on drop.
        fn from_raw(api: &'a NdkApi, raw: *mut AMediaFormat) -> Result<Self, PipelineError> {
            if raw.is_null() {
                return Err(backend_error("NDK returned a null AMediaFormat"));
            }
            Ok(Self { api, raw })
        }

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

        /// Reads an integer key, returning `None` when the codec does not
        /// report it instead of inventing a platform default here.
        #[allow(
            unsafe_code,
            reason = "AMediaFormat_getInt32 reads a key from the live format owned by this handle into a stack int32"
        )]
        #[allow(
            dead_code,
            reason = "read by the MediaCodec byte-buffer decode path, reachable only in builds without the CPU decoders"
        )]
        fn get_i32(&self, key: &CStr) -> Option<i32> {
            let mut value = 0_i32;
            // SAFETY: `self.raw` is live for this borrow, `key` is
            // NUL-terminated and `value` is a valid int32_t destination.
            let found =
                unsafe { (self.api.format_get_i32)(self.raw, key.as_ptr(), &raw mut value) };
            found.then_some(value)
        }

        /// Copies one `AMediaFormat_getBuffer` blob (`csd-0`/`csd-1`), or
        /// `None` when the format carries no such key.
        #[allow(
            unsafe_code,
            reason = "AMediaFormat_getBuffer exposes format-owned bytes; they are copied out and capped before retention"
        )]
        fn get_buffer(
            &self,
            key: &CStr,
            max_bytes: usize,
        ) -> Result<Option<Vec<u8>>, PipelineError> {
            let mut ptr = std::ptr::null_mut::<c_void>();
            let mut size = 0usize;
            // SAFETY: `self.raw` is live for this borrow, `key` is
            // NUL-terminated, and `ptr`/`size` are valid destinations.
            let found = unsafe {
                (self.api.format_get_buffer)(self.raw, key.as_ptr(), &raw mut ptr, &raw mut size)
            };
            if !found {
                return Ok(None);
            }
            if size > max_bytes {
                return Err(backend_error(format!(
                    "MediaCodec format buffer exceeds the {max_bytes}-byte cap"
                )));
            }
            if ptr.is_null() {
                return Ok(Some(Vec::new()));
            }
            // SAFETY: `ptr`/`size` were just reported by the NDK as the
            // format-owned blob and stay valid for this borrow; copy out.
            let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size) };
            Ok(Some(bytes.to_vec()))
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

    struct MediaCodecHandle<'a> {
        api: &'a NdkApi,
        raw: *mut AMediaCodec,
        is_encoder: bool,
        configured: bool,
        component_name: Option<String>,
    }

    impl<'a> MediaCodecHandle<'a> {
        fn component_name(&self) -> Option<&str> {
            self.component_name.as_deref()
        }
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
            let mut handle = Self {
                api,
                raw,
                is_encoder: encoder,
                configured: false,
                component_name: None,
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
            handle.component_name = Some(component);
            Ok(handle)
        }

        /// Opens Android's platform decoder for CPU-filtered transcodes and
        /// frame extraction when no fastconv hardware decoder is compiled in.
        ///
        /// Unlike [`Self::new`], software platform components
        /// (`c2.android.*`/`OMX.google.*`) are accepted: on real devices
        /// Android still prefers hardware decoders, while emulators and
        /// devices without a hardware decoder only expose the software one.
        /// API < 28 has no `AMediaCodec_getName`, which is fine here because
        /// this path makes no hardware claim that would need verifying.
        #[allow(
            unsafe_code,
            reason = "the NDK create-by-type function returns an owned AMediaCodec selected by the exact MIME type"
        )]
        #[allow(
            dead_code,
            reason = "the byte-buffer decode path that used this constructor is reachable only in builds without the CPU decoders"
        )]
        fn new_platform_decoder(
            api: &'a NdkApi,
            mime: MediaCodecMime,
        ) -> Result<Self, PipelineError> {
            let name = CString::new(mime.as_str())
                .map_err(|source| backend_error(format!("invalid MIME name: {source}")))?;
            // SAFETY: `name` stays alive for the call; the returned decoder is
            // owned by this handle.
            let raw = unsafe { (api.codec_decoder_by_type)(name.as_ptr()) };
            if raw.is_null() {
                return Err(backend_error(format!(
                    "no MediaCodec decoder for {}",
                    mime.as_str()
                )));
            }
            Ok(Self {
                api,
                raw,
                is_encoder: false,
                configured: false,
                component_name: None,
            })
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
        fn try_dequeue_input(&self) -> Result<Option<usize>, PipelineError> {
            // SAFETY: `self.raw` is a started codec; a negative index is the
            // documented "no buffer yet" signal, not an error.
            let index =
                unsafe { (self.api.codec_dequeue_input_buffer)(self.raw, BUFFER_TIMEOUT_US) };
            if index == INFO_TRY_AGAIN_LATER {
                return Ok(None);
            }
            buffer_index(index, "AMediaCodec_dequeueInputBuffer").map(Some)
        }

        /// Copies one access unit into a dequeued input slot and submits it.
        fn queue_input_at(
            &self,
            index: usize,
            data: &[u8],
            pts_us: u64,
            flags: u32,
        ) -> Result<(), PipelineError> {
            self.queue_input_chunks_at(index, &[data], pts_us, flags)
        }

        /// Copies one access unit given as consecutive plane chunks into a
        /// dequeued input slot and submits it, so tight NV12 planes can be
        /// queued without first allocating an interleaved copy.
        #[allow(
            unsafe_code,
            reason = "AMediaCodec_getInputBuffer exposes the writable byte buffer for one dequeued input index"
        )]
        fn queue_input_chunks_at(
            &self,
            index: usize,
            chunks: &[&[u8]],
            pts_us: u64,
            flags: u32,
        ) -> Result<(), PipelineError> {
            let mut capacity = 0usize;
            // SAFETY: `index` is a live input index and `capacity` is written by NDK.
            let buffer =
                unsafe { (self.api.codec_get_input_buffer)(self.raw, index, &raw mut capacity) };
            if buffer.is_null() {
                return Err(backend_error("AMediaCodec_getInputBuffer returned null"));
            }
            let total = chunks
                .iter()
                .try_fold(0usize, |acc, chunk| acc.checked_add(chunk.len()))
                .ok_or_else(|| backend_error("input frame size overflow"))?;
            if total > capacity {
                return Err(backend_error(format!(
                    "input frame of {total} bytes exceeds codec buffer of {capacity} bytes"
                )));
            }
            let mut offset = 0usize;
            for chunk in chunks {
                if chunk.is_empty() {
                    continue;
                }
                // SAFETY: `buffer` is valid for `capacity` bytes, `offset +
                // chunk.len()` stays within `total <= capacity`, and each chunk
                // is a distinct Rust slice, so the ranges cannot overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), buffer.add(offset), chunk.len());
                }
                offset = offset.saturating_add(chunk.len());
            }
            self.queue_input(index, total, pts_us, flags)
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

        /// Current output format. The NDK returns an owned format, wrapped here
        /// in [`MediaFormatHandle`] so every early return still deletes it.
        #[allow(
            unsafe_code,
            reason = "AMediaCodec_getOutputFormat returns an owned AMediaFormat that the RAII handle deletes exactly once"
        )]
        fn output_format(&self) -> Result<MediaFormatHandle<'a>, PipelineError> {
            // SAFETY: `self.raw` is a started codec; ownership of the returned
            // format transfers to the handle, which rejects null.
            let raw = unsafe { (self.api.codec_get_output_format)(self.raw) };
            MediaFormatHandle::from_raw(self.api, raw)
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
            if size > out_size {
                return Err(backend_error(format!(
                    "AMediaCodecBufferInfo size {size} exceeds output buffer capacity {out_size}"
                )));
            }
            // `AMediaCodec_getOutputBuffer` returns the payload start:
            // `AMediaCodecBufferInfo.offset` is documented as invalid and
            // ignorable at or before API 35 and always 0 after it, so applying
            // it here would shift the slice into the payload.
            // SAFETY: `ptr` points at the access unit start and `info.size`
            // bytes are valid until `release_output(index)`.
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
        // Android's KEY_I_FRAME_INTERVAL is in seconds, but the bitrate policy
        // stores a frame count (fps * 2): convert here, rounding up so a
        // two-second GOP at 30 fps stays two seconds.
        let i_frame_seconds = bitrate.i_frame_interval.div_ceil(fps.max(1)).max(1);
        format.set_i32(
            c"i-frame-interval",
            i32::try_from(i_frame_seconds).unwrap_or(2),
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

    /// Byte layout of one decoder output stream, as reported by
    /// `AMediaCodec_getOutputFormat`.
    #[derive(Debug, Clone, Copy)]
    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this layout is reachable only in builds without the CPU decoders"
    )]
    struct YuvOutputLayout {
        width: u32,
        height: u32,
        stride: usize,
        slice_height: usize,
        color_format: MediaCodecColorFormat,
        crop: MediaCodecCropRect,
        color: YuvColor,
    }

    /// Maps the decoder output's `color-standard`/`color-range` keys to the
    /// pipeline colour description. Absent or unknown keys stay unsignalled so
    /// the container's own colour description still wins downstream.
    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this helper is reachable only in builds without the CPU decoders"
    )]
    fn output_color(format: &MediaFormatHandle<'_>) -> YuvColor {
        let matrix = match format.get_i32(c"color-standard") {
            // 1 = BT709, 2/4 = BT601 PAL/NTSC, 6 = BT2020.
            Some(1) => YuvMatrix::Bt709,
            Some(2 | 4) => YuvMatrix::Bt601,
            Some(6) => YuvMatrix::Bt2020,
            _ => return YuvColor::default(),
        };
        let range = match format.get_i32(c"color-range") {
            Some(1) => YuvRange::Full,
            Some(2) => YuvRange::Limited,
            _ => return YuvColor::default(),
        };
        YuvColor::specified(matrix, range)
    }

    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this helper is reachable only in builds without the CPU decoders"
    )]
    fn format_i32(
        format: &MediaFormatHandle<'_>,
        key: &CStr,
        name: &str,
    ) -> Result<i32, PipelineError> {
        format
            .get_i32(key)
            .ok_or_else(|| backend_error(format!("output format is missing '{name}'")))
    }

    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this helper is reachable only in builds without the CPU decoders"
    )]
    fn optional_u32(
        format: &MediaFormatHandle<'_>,
        key: &CStr,
        name: &str,
    ) -> Result<Option<u32>, PipelineError> {
        match format.get_i32(key) {
            None => Ok(None),
            Some(value) => u32::try_from(value)
                .map(Some)
                .map_err(|_| backend_error(format!("output format '{name}' is negative: {value}"))),
        }
    }

    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this helper is reachable only in builds without the CPU decoders"
    )]
    fn optional_usize(
        format: &MediaFormatHandle<'_>,
        key: &CStr,
        name: &str,
    ) -> Result<Option<usize>, PipelineError> {
        match format.get_i32(key) {
            None => Ok(None),
            Some(value) => usize::try_from(value)
                .map(Some)
                .map_err(|_| backend_error(format!("output format '{name}' is negative: {value}"))),
        }
    }

    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this helper is reachable only in builds without the CPU decoders"
    )]
    fn read_output_layout(codec: &MediaCodecHandle<'_>) -> Result<YuvOutputLayout, PipelineError> {
        // RAII: every `?` below still deletes the format returned by the NDK.
        let format = codec.output_format()?;
        let width = u32::try_from(format_i32(&format, c"width", "width")?)
            .map_err(|_| backend_error("output width is negative"))?;
        let height = u32::try_from(format_i32(&format, c"height", "height")?)
            .map_err(|_| backend_error("output height is negative"))?;
        let stride = optional_usize(&format, c"stride", "stride")?
            .unwrap_or(usize::try_from(width).unwrap_or(usize::MAX));
        let slice_height = optional_usize(&format, c"slice-height", "slice-height")?
            .unwrap_or(usize::try_from(height).unwrap_or(usize::MAX));
        let color_value = format_i32(&format, c"color-format", "color-format")?;
        let color_format = MediaCodecColorFormat::from_value(color_value).ok_or_else(|| {
            backend_error(format!(
                "unknown MediaCodec output colour format {color_value}"
            ))
        })?;
        let crop_left = optional_u32(&format, c"crop-left", "crop-left")?;
        let crop_top = optional_u32(&format, c"crop-top", "crop-top")?;
        let crop_right = optional_u32(&format, c"crop-right", "crop-right")?;
        let crop_bottom = optional_u32(&format, c"crop-bottom", "crop-bottom")?;
        let crop =
            crop_rect_from_platform(width, height, crop_left, crop_top, crop_right, crop_bottom)
                .map_err(backend_error)?;
        Ok(YuvOutputLayout {
            width,
            height,
            stride,
            slice_height,
            color_format,
            crop,
            color: output_color(&format),
        })
    }

    /// PTS-to-duration lookup plus the median duration fallback.
    #[allow(
        dead_code,
        reason = "the byte-buffer decode path that used this helper is reachable only in builds without the CPU decoders"
    )]
    fn duration_index(packets: &[ContainerPacket]) -> (HashMap<i64, u64>, u64) {
        let mut by_pts = HashMap::with_capacity(packets.len());
        let mut durations: Vec<u64> = Vec::with_capacity(packets.len());
        for packet in packets {
            by_pts.entry(packet.pts).or_insert(packet.duration);
            if packet.duration > 0 {
                durations.push(packet.duration);
            }
        }
        durations.sort_unstable();
        let fallback = if durations.is_empty() {
            1_000_000 / 30
        } else {
            let mid = durations.len() / 2;
            if durations.len().is_multiple_of(2) {
                durations[mid.saturating_sub(1)].saturating_add(durations[mid]) / 2
            } else {
                durations[mid]
            }
        };
        (by_pts, fallback)
    }

    /// Decodes one track through `MediaCodec` byte buffers and streams every
    /// frame straight into the caller's NV12 buffer.
    ///
    /// Input and output pools are serviced in one interleaved loop, so a
    /// decoder that needs its output drained before accepting more input can
    /// never deadlock. Every dequeued output slot is released before this
    /// function returns, including on callback early-stop and on errors.
    #[allow(
        clippy::too_many_lines,
        dead_code,
        reason = "the interleaved input/output state machine is clearer as one linear loop; the entry point is reachable only in builds without the CPU decoders"
    )]
    pub(super) fn decode_video_track_mediacodec_streaming<F>(
        path: &Path,
        track: &ContainerTrack,
        ordered: &[&ContainerPacket],
        packets: &[ContainerPacket],
        on_frame: &mut F,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let api = api()?;
        let mime = MediaCodecMime::from_codec(track.codec)
            .ok_or_else(|| backend_error(format!("MediaCodec cannot decode {}", track.codec)))?;
        let format = MediaFormatHandle::new(api, mime)?;
        if let Some(width) = track.width {
            format.set_i32(c"width", i32::from(width))?;
        }
        if let Some(height) = track.height {
            format.set_i32(c"height", i32::from(height))?;
        }
        // This is Android's platform decoder for CPU-filtered transcodes and
        // frame extraction, so software components are allowed here.
        let mut codec = MediaCodecHandle::new_platform_decoder(api, mime)?;
        codec.configure(&format, None)?;
        codec.start()?;

        // Parameter sets are queued once as a CODEC_CONFIG buffer; per-access
        // unit conversion below also re-prepends them for the first packet and
        // for keyframes, which is what decoders expect after seeks.
        let config = match track.codec {
            VideoCodec::H264 => avcc_to_annex_b(&track.config, &[], true)
                .map_err(|reason| decode_error(path, reason))?,
            VideoCodec::Hevc => hvcc_to_annex_b(&track.config, &[], true)
                .map_err(|reason| decode_error(path, reason))?,
            _ => Vec::new(),
        };
        let (durations, fallback_duration) = duration_index(packets);
        let mut config_pending = !config.is_empty();
        let mut next_packet = 0usize;
        let mut eos_queued = false;
        let mut eos_seen = false;
        let mut layout: Option<YuvOutputLayout> = None;
        let mut idle = 0usize;
        while !eos_seen {
            // Checked between buffers, when no output slot is held: a cancel
            // is honoured even while the decoder keeps returning frames.
            if cancel() {
                return Err(PipelineError::Cancelled);
            }
            if !eos_queued && let Some(index) = codec.try_dequeue_input()? {
                idle = 0;
                if config_pending {
                    config_pending = false;
                    codec.queue_input_at(index, &config, 0, BUFFER_FLAG_CODEC_CONFIG)?;
                } else if let Some(packet) = ordered.get(next_packet) {
                    // The NDK timestamp argument is a 64-bit value and the
                    // decoder returns it unchanged: pass the raw bits so a
                    // negative edit-list preroll PTS round-trips instead
                    // of collapsing onto 0 and colliding with the first
                    // visible frame.
                    let pts = packet.pts.cast_unsigned();
                    // Decoders need parameter sets at stream start and
                    // after a seek, which always lands on a keyframe;
                    // re-prepending them to every access unit is wasted
                    // work (and some decoders dislike repeated in-band
                    // sets mid-stream).
                    let prepend_config = next_packet == 0 || packet.keyframe;
                    match track.codec {
                        VideoCodec::H264 => {
                            let annex_b =
                                avcc_to_annex_b(&track.config, &packet.data, prepend_config)
                                    .map_err(|reason| decode_error(path, reason))?;
                            codec.queue_input_at(index, &annex_b, pts, 0)?;
                        }
                        VideoCodec::Hevc => {
                            let annex_b =
                                hvcc_to_annex_b(&track.config, &packet.data, prepend_config)
                                    .map_err(|reason| decode_error(path, reason))?;
                            codec.queue_input_at(index, &annex_b, pts, 0)?;
                        }
                        _ => codec.queue_input_at(index, &packet.data, pts, 0)?,
                    }
                    next_packet = next_packet.saturating_add(1);
                } else {
                    codec.queue_input(index, 0, 0, FLAG_END_OF_STREAM)?;
                    eos_queued = true;
                }
            }

            match codec.dequeue_output()? {
                OutputEvent::Buffer(index, buffer_info) => {
                    idle = 0;
                    let end_of_stream = buffer_info.flags & FLAG_END_OF_STREAM != 0;
                    let codec_config = buffer_info.flags & BUFFER_FLAG_CODEC_CONFIG != 0;
                    let processed = (|| -> Result<(), PipelineError> {
                        // Parameter-set and empty EOS buffers carry no pixels.
                        if codec_config || buffer_info.size <= 0 {
                            return Ok(());
                        }
                        if layout.is_none() {
                            layout = Some(read_output_layout(&codec)?);
                        }
                        let frame_layout = layout
                            .as_ref()
                            .ok_or_else(|| backend_error("output layout is missing"))?;
                        let bytes = codec.output_bytes(index, &buffer_info)?;
                        let info = DecodedFrameInfo {
                            width: frame_layout.crop.width(),
                            height: frame_layout.crop.height(),
                            pts_us: buffer_info.presentation_time_us,
                            duration_us: durations
                                .get(&buffer_info.presentation_time_us)
                                .copied()
                                .unwrap_or(fallback_duration),
                            color: frame_layout.color,
                        };
                        let mut pack = |dst: &mut [u8], pitch: usize| {
                            pack_yuv_buffer_to_nv12(
                                bytes,
                                dst,
                                pitch,
                                frame_layout.width,
                                frame_layout.height,
                                frame_layout.color_format,
                                frame_layout.stride,
                                frame_layout.slice_height,
                                frame_layout.crop,
                            )
                        };
                        on_frame(info, &mut pack)
                    })();
                    // Release exactly once on every path, before propagating an
                    // early-stop or decode error from the callback.
                    let released = codec.release_output(index, false);
                    processed?;
                    released?;
                    if end_of_stream {
                        eos_seen = true;
                    }
                }
                OutputEvent::FormatChanged => {
                    idle = 0;
                    layout = Some(read_output_layout(&codec)?);
                }
                OutputEvent::BuffersChanged => {
                    idle = 0;
                }
                OutputEvent::TryAgainLater => {
                    idle = idle.saturating_add(1);
                    if idle > MAX_IDLE_ITERATIONS {
                        return Err(backend_error(
                            "MediaCodec decoder made no progress while draining",
                        ));
                    }
                }
            }
        }
        Ok(())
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
    /// Integer encoder frame rate derived from source packet durations.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "packet durations are positive container microseconds and the rounded rate is clamped to the encoder range"
    )]
    fn encoder_fps(packets: &[ContainerPacket]) -> u32 {
        let (num, den) = CpuVideoStreamEncoder::fps_from_packets(packets);
        let fps = (f64::from(num) / f64::from(den.max(1))).round();
        u32::try_from(fps as u64).unwrap_or(240).clamp(1, 240)
    }

    fn track_dimensions(track: &ContainerTrack) -> Result<(u32, u32), PipelineError> {
        match (track.width, track.height) {
            (Some(width), Some(height)) if width > 0 && height > 0 => {
                Ok((u32::from(width), u32::from(height)))
            }
            _ => Err(backend_error(format!(
                "MediaCodec encode needs known non-zero dimensions, got {:?}x{:?}",
                track.width, track.height
            ))),
        }
    }

    fn ordered_packets(packets: &[ContainerPacket]) -> Vec<&ContainerPacket> {
        let mut ordered: Vec<&ContainerPacket> = packets.iter().collect();
        ordered.sort_by_key(|packet| (packet.dts, packet.pts));
        ordered
    }

    fn absorb_output_format_csd(
        encoder: &MediaCodecHandle<'_>,
        assembler: &mut MediaCodecPacketAssembler,
    ) -> Result<(), PipelineError> {
        let format = encoder.output_format()?;
        for key in [c"csd-0", c"csd-1"] {
            if let Some(bytes) = format.get_buffer(key, super::MAX_CSD_BYTES)? {
                assembler.absorb_csd(&bytes)?;
            }
        }
        Ok(())
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DrainOutcome {
        Progress,
        Idle,
        Eos,
    }

    /// Drains at most one encoder output buffer into the assembler.
    fn drain_encoder_once<F>(
        encoder: &MediaCodecHandle<'_>,
        assembler: &mut MediaCodecPacketAssembler,
        on_frame_encoded: &mut F,
        frames_encoded: &mut u64,
    ) -> Result<DrainOutcome, PipelineError>
    where
        F: FnMut() -> Result<(), PipelineError>,
    {
        match encoder.dequeue_output()? {
            OutputEvent::Buffer(index, info) => {
                let end_of_stream = info.flags & FLAG_END_OF_STREAM != 0;
                let processed = (|| -> Result<bool, PipelineError> {
                    if info.size <= 0 {
                        return Ok(false);
                    }
                    let bytes = encoder.output_bytes(index, &info)?;
                    assembler.push_output(bytes, info.presentation_time_us, info.flags)
                })();
                let released = encoder.release_output(index, false);
                let pushed = processed?;
                released?;
                if pushed {
                    *frames_encoded = frames_encoded.saturating_add(1);
                    on_frame_encoded()?;
                }
                Ok(if end_of_stream {
                    DrainOutcome::Eos
                } else {
                    DrainOutcome::Progress
                })
            }
            OutputEvent::FormatChanged => {
                absorb_output_format_csd(encoder, assembler)?;
                Ok(DrainOutcome::Progress)
            }
            OutputEvent::BuffersChanged => Ok(DrainOutcome::Progress),
            OutputEvent::TryAgainLater => Ok(DrainOutcome::Idle),
        }
    }

    /// Queues one packed frame, draining encoder output while waiting for an
    /// input buffer so a full encoder can never deadlock the producer.
    fn queue_encoder_frame<F>(
        encoder: &MediaCodecHandle<'_>,
        assembler: &mut MediaCodecPacketAssembler,
        on_frame_encoded: &mut F,
        frames_encoded: &mut u64,
        chunks: &[&[u8]],
        pts_us: i64,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), PipelineError>
    where
        F: FnMut() -> Result<(), PipelineError>,
    {
        let mut idle = 0usize;
        loop {
            if cancel() {
                return Err(PipelineError::Cancelled);
            }
            if let Some(index) = encoder.try_dequeue_input()? {
                encoder.queue_input_chunks_at(index, chunks, pts_us.cast_unsigned(), 0)?;
                return Ok(());
            }
            match drain_encoder_once(encoder, assembler, on_frame_encoded, frames_encoded)? {
                DrainOutcome::Progress => idle = 0,
                DrainOutcome::Eos => {
                    return Err(backend_error(
                        "MediaCodec encoder ended its stream before accepting input",
                    ));
                }
                DrainOutcome::Idle => {
                    idle = idle.saturating_add(1);
                    if idle > MAX_IDLE_ITERATIONS {
                        return Err(backend_error(
                            "MediaCodec encoder made no progress while accepting input",
                        ));
                    }
                }
            }
        }
    }

    /// Queues end-of-stream, draining already-submitted output while the
    /// encoder has no free input slot (a full pool must not fail EOS).
    fn queue_encoder_eos<F>(
        encoder: &MediaCodecHandle<'_>,
        assembler: &mut MediaCodecPacketAssembler,
        on_frame_encoded: &mut F,
        frames_encoded: &mut u64,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), PipelineError>
    where
        F: FnMut() -> Result<(), PipelineError>,
    {
        let mut idle = 0usize;
        loop {
            if cancel() {
                return Err(PipelineError::Cancelled);
            }
            if let Some(index) = encoder.try_dequeue_input()? {
                return encoder.queue_input(index, 0, 0, FLAG_END_OF_STREAM);
            }
            match drain_encoder_once(encoder, assembler, on_frame_encoded, frames_encoded)? {
                DrainOutcome::Progress => idle = 0,
                DrainOutcome::Eos => {
                    return Err(backend_error(
                        "MediaCodec encoder ended its stream before end of input",
                    ));
                }
                DrainOutcome::Idle => {
                    idle = idle.saturating_add(1);
                    if idle > MAX_IDLE_ITERATIONS {
                        return Err(backend_error(
                            "MediaCodec encoder made no progress while queueing end of stream",
                        ));
                    }
                }
            }
        }
    }

    /// Drains encoder output until the end-of-stream output buffer arrives, so
    /// no trailing frame is lost after EOS was queued.
    fn drain_encoder_to_eos<F>(
        encoder: &MediaCodecHandle<'_>,
        assembler: &mut MediaCodecPacketAssembler,
        on_frame_encoded: &mut F,
        frames_encoded: &mut u64,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), PipelineError>
    where
        F: FnMut() -> Result<(), PipelineError>,
    {
        let mut idle = 0usize;
        loop {
            if cancel() {
                return Err(PipelineError::Cancelled);
            }
            match drain_encoder_once(encoder, assembler, on_frame_encoded, frames_encoded)? {
                DrainOutcome::Eos => return Ok(()),
                DrainOutcome::Progress => idle = 0,
                DrainOutcome::Idle => {
                    idle = idle.saturating_add(1);
                    if idle > MAX_IDLE_ITERATIONS {
                        return Err(backend_error(
                            "MediaCodec encoder did not signal end of stream while draining output",
                        ));
                    }
                }
            }
        }
    }

    /// Surface zero-copy encode: the hardware decoder renders directly into
    /// the hardware encoder's input surface while the same bounded loop queues
    /// decoder input and drains encoder output, so neither pool can deadlock.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the interleaved decoder/encoder pump is clearer as one linear loop with explicit RAII drop order"
    )]
    pub(super) fn encode_video_mediacodec_surface_streaming<F>(
        path: &Path,
        source_track: &ContainerTrack,
        track_packets: &[ContainerPacket],
        mode: VideoEncodeMode,
        track_index: usize,
        max_stream_bytes: usize,
        mut on_frame_encoded: F,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(EncodedVideoStream, u64, String), PipelineError>
    where
        F: FnMut() -> Result<(), PipelineError>,
    {
        let api = api()?;
        let encoder_codec = mode.codec().as_video_codec();
        let encoder_mime = MediaCodecMime::from_codec(encoder_codec)
            .ok_or_else(|| backend_error(format!("MediaCodec cannot encode {encoder_codec}")))?;
        let decoder_mime = MediaCodecMime::from_codec(source_track.codec).ok_or_else(|| {
            backend_error(format!("MediaCodec cannot decode {}", source_track.codec))
        })?;
        let (width, height) = track_dimensions(source_track)?;
        let fps = encoder_fps(track_packets);

        // Declaration order is drop order: decoder, decoder format, encoder
        // surface, encoder, encoder format.
        let encoder_format = MediaFormatHandle::new(api, encoder_mime)?;
        configure_format(
            &encoder_format,
            encoder_mime,
            width,
            height,
            fps,
            mode.rate_control(),
            MediaCodecColorFormat::Surface,
            false,
        )?;
        let mut encoder = MediaCodecHandle::new(api, encoder_mime, true)?;
        encoder.configure(&encoder_format, None)?;
        let encoder_window = encoder.create_input_surface()?;
        encoder.start()?;

        // The decoder format carries only decoder keys (mime, width, height).
        let decoder_format = MediaFormatHandle::new(api, decoder_mime)?;
        decoder_format.set_i32(c"width", i32::try_from(width).unwrap_or(i32::MAX))?;
        decoder_format.set_i32(c"height", i32::try_from(height).unwrap_or(i32::MAX))?;
        let mut decoder = MediaCodecHandle::new(api, decoder_mime, false)?;
        decoder.configure(&decoder_format, Some(encoder_window.raw))?;
        decoder.start()?;

        let mut assembler = MediaCodecPacketAssembler::new(
            encoder_codec,
            track_index,
            width,
            height,
            fps,
            track_packets,
            max_stream_bytes,
            DEFAULT_MAX_PACKET_BYTES,
            DEFAULT_MAX_FRAMES,
        )?;
        let config = match source_track.codec {
            VideoCodec::H264 => avcc_to_annex_b(&source_track.config, &[], true)
                .map_err(|reason| decode_error(path, reason))?,
            VideoCodec::Hevc => hvcc_to_annex_b(&source_track.config, &[], true)
                .map_err(|reason| decode_error(path, reason))?,
            _ => Vec::new(),
        };
        let ordered = ordered_packets(track_packets);
        let mut config_pending = !config.is_empty();
        let mut next_packet = 0usize;
        let mut decoder_eos_queued = false;
        let mut encoder_eos_signalled = false;
        let mut encoder_eos_seen = false;
        let mut frames_encoded = 0_u64;
        let mut decoder_pictures = 0_u64;
        let mut idle = 0usize;
        while !encoder_eos_seen {
            if cancel() {
                return Err(PipelineError::Cancelled);
            }
            let mut progress = false;
            if !decoder_eos_queued && let Some(index) = decoder.try_dequeue_input()? {
                progress = true;
                if config_pending {
                    config_pending = false;
                    decoder.queue_input_at(index, &config, 0, BUFFER_FLAG_CODEC_CONFIG)?;
                } else if let Some(packet) = ordered.get(next_packet) {
                    let pts = packet.pts.cast_unsigned();
                    let prepend_config = next_packet == 0 || packet.keyframe;
                    match source_track.codec {
                        VideoCodec::H264 => {
                            let annex_b =
                                avcc_to_annex_b(&source_track.config, &packet.data, prepend_config)
                                    .map_err(|reason| decode_error(path, reason))?;
                            decoder.queue_input_at(index, &annex_b, pts, 0)?;
                        }
                        VideoCodec::Hevc => {
                            let annex_b =
                                hvcc_to_annex_b(&source_track.config, &packet.data, prepend_config)
                                    .map_err(|reason| decode_error(path, reason))?;
                            decoder.queue_input_at(index, &annex_b, pts, 0)?;
                        }
                        _ => decoder.queue_input_at(index, &packet.data, pts, 0)?,
                    }
                    next_packet = next_packet.saturating_add(1);
                } else {
                    decoder.queue_input(index, 0, 0, FLAG_END_OF_STREAM)?;
                    decoder_eos_queued = true;
                }
            }
            match decoder.dequeue_output()? {
                OutputEvent::Buffer(index, info) => {
                    progress = true;
                    let end_of_stream = info.flags & FLAG_END_OF_STREAM != 0;
                    let render = info.size > 0 && (info.flags & BUFFER_FLAG_CODEC_CONFIG) == 0;
                    decoder.release_output(index, render)?;
                    if render {
                        decoder_pictures = decoder_pictures.saturating_add(1);
                    }
                    if end_of_stream && !encoder_eos_signalled {
                        encoder.signal_end_of_input_stream()?;
                        encoder_eos_signalled = true;
                    }
                }
                OutputEvent::FormatChanged => {
                    progress = true;
                    let _format = decoder.output_format()?;
                }
                OutputEvent::BuffersChanged => {
                    progress = true;
                }
                OutputEvent::TryAgainLater => {}
            }
            match drain_encoder_once(
                &encoder,
                &mut assembler,
                &mut on_frame_encoded,
                &mut frames_encoded,
            )? {
                DrainOutcome::Progress => progress = true,
                DrainOutcome::Eos => {
                    progress = true;
                    encoder_eos_seen = true;
                }
                DrainOutcome::Idle => {}
            }
            if progress {
                idle = 0;
            } else {
                idle = idle.saturating_add(1);
                if idle > MAX_IDLE_ITERATIONS {
                    return Err(backend_error(
                        "MediaCodec Surface transcode made no progress",
                    ));
                }
            }
        }
        // A non-View Surface may silently drop frames the encoder cannot keep
        // up with. Never write a truncated track: fail when the encoder
        // produced fewer packets than the decoder rendered.
        if frames_encoded != decoder_pictures {
            return Err(backend_error(format!(
                "MediaCodec Surface dropped {} decoded frames ({decoder_pictures} rendered, {frames_encoded} encoded); refusing to write a truncated track",
                decoder_pictures.saturating_sub(frames_encoded)
            )));
        }
        let device = format!(
            "MediaCodec ({})",
            encoder
                .component_name()
                .unwrap_or_else(|| encoder_mime.as_str())
        );
        let stream = assembler.finish()?;
        Ok((stream, frames_encoded, device))
    }

    /// CPU-decode encode: decoded (and optionally filtered) frames are packed
    /// for the byte-buffer encoder, which is drained on every input frame.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the NVENC streaming signature; decode, temporal decision, filter and queue share one producer closure"
    )]
    pub(super) fn encode_video_mediacodec_cpu_decode_streaming<F, S, T>(
        path: &Path,
        source_track: &ContainerTrack,
        track_packets: &[ContainerPacket],
        mode: VideoEncodeMode,
        track_index: usize,
        timeline_origin_us: i64,
        filter: &S,
        temporal: &T,
        max_scratch_bytes: usize,
        frame_pool_cap: u64,
        mut on_frame_encoded: F,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(EncodedVideoStream, u64, String), PipelineError>
    where
        F: FnMut() -> Result<(), PipelineError>,
        S: SpatialFilter,
        T: VideoTemporalFilter,
    {
        let api = api()?;
        let encoder_codec = mode.codec().as_video_codec();
        let encoder_mime = MediaCodecMime::from_codec(encoder_codec)
            .ok_or_else(|| backend_error(format!("MediaCodec cannot encode {encoder_codec}")))?;
        let (src_width, src_height) = track_dimensions(source_track)?;
        let decode_packets = if temporal.is_active() {
            select_packets_for_presentation_edit(source_track.presentation_edit, track_packets)
        } else {
            track_packets
        };
        let src_fps = if temporal.is_active() {
            estimate_source_rational_fps(decode_packets)
        } else {
            RationalFps::new(30, 1)?
        };
        let fps = if temporal.is_active() {
            let out_fps = temporal.output_fps(src_fps)?;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "output fps is bounded by the validated target range and clamped below"
            )]
            let rounded = u32::try_from(out_fps.as_f64().round() as u64)
                .unwrap_or(240)
                .clamp(1, 240);
            rounded
        } else {
            encoder_fps(track_packets)
        };
        let (width, height) = if filter.is_active() {
            filter.target_dimensions(src_width, src_height)?
        } else {
            (src_width, src_height)
        };

        let encoder_format = MediaFormatHandle::new(api, encoder_mime)?;
        configure_format(
            &encoder_format,
            encoder_mime,
            width,
            height,
            fps,
            mode.rate_control(),
            MediaCodecColorFormat::Yuv420SemiPlanar,
            false,
        )?;
        let mut encoder = MediaCodecHandle::new(api, encoder_mime, true)?;
        encoder.configure(&encoder_format, None)?;
        encoder.start()?;

        // One memory cap covers live frame buffers and retained packets: the
        // worst-case source + filter-destination + workspace bytes are reserved
        // up front, so the assembler may only fill the remainder.
        let src_width_us = usize::try_from(src_width)
            .map_err(|_| backend_error("MediaCodec source width exceeds usize"))?;
        let source_frame_bytes = nv12_buffer_len(src_width, src_height, src_width_us)?;
        let (destination_frame_bytes, filter_workspace) = if filter.is_active() {
            let (dst_w, dst_h) = filter.target_dimensions(src_width, src_height)?;
            let dst_w_us = usize::try_from(dst_w)
                .map_err(|_| backend_error("MediaCodec filter width exceeds usize"))?;
            (
                nv12_buffer_len(dst_w, dst_h, dst_w_us)?,
                usize::try_from(filter.workspace_bytes(src_width, src_height, dst_w, dst_h))
                    .map_err(|_| backend_error("MediaCodec filter workspace exceeds usize"))?,
            )
        } else {
            (0, 0)
        };
        let live_reserve = source_frame_bytes
            .checked_add(destination_frame_bytes)
            .and_then(|bytes| bytes.checked_add(filter_workspace))
            .ok_or_else(|| backend_error("MediaCodec live buffer size overflow"))?;
        let stream_cap = usize::try_from(frame_pool_cap).unwrap_or(usize::MAX);
        let packet_cap = stream_cap.checked_sub(live_reserve).ok_or_else(|| {
            backend_error(format!(
                "MediaCodec live frame buffers need {live_reserve} bytes, exceeding the {stream_cap} byte budget"
            ))
        })?;
        let mut assembler = MediaCodecPacketAssembler::new(
            encoder_codec,
            track_index,
            width,
            height,
            fps,
            track_packets,
            packet_cap,
            DEFAULT_MAX_PACKET_BYTES.min(packet_cap.max(1)),
            DEFAULT_MAX_FRAMES,
        )?;
        let mut filter_state = filter.new_state_with_max_bytes(max_scratch_bytes);
        let mut temporal_state = temporal.new_state_for_fps(src_fps)?;
        let mut source_nv12: Vec<u8> = Vec::new();
        let mut destination = Nv12Destination::default();
        let mut frames_encoded = 0_u64;
        let mut emitted_frames = 0_u64;
        // Largest live frame allocation seen so far; the packet budget only
        // shrinks while a frame buffer stays alive for the whole track.
        let mut max_live = 0usize;
        let scratch_cap = u64::try_from(max_scratch_bytes).unwrap_or(u64::MAX);
        let frame_cap = frame_pool_cap.min(scratch_cap);
        decode_video_track_streaming_with_cancel(
            path,
            source_track,
            decode_packets,
            |info, pack| {
                // Check cancellation before temporal drops so a cancelled run
                // stops even when every remaining frame would be dropped.
                if cancel() {
                    return Err(PipelineError::Cancelled);
                }
                let emissions: Vec<(i64, u64)> = if temporal.is_active() {
                    let Some((_, duration_us)) = presentation_edit_frame_time(
                        source_track.presentation_edit,
                        info.pts_us,
                        info.duration_us,
                    ) else {
                        return Ok(());
                    };
                    let timeline_pts = temporal_clock_pts(info.pts_us, timeline_origin_us, true);
                    let emission =
                        temporal.next_frame(&mut temporal_state, timeline_pts, duration_us)?;
                    if emission.is_dropped() {
                        return Ok(());
                    }
                    emitted_frames = emitted_frames.saturating_add(u64::from(emission.count()));
                    emission
                        .iter()
                        .map(|timing| (timing.pts_us, timing.duration_us))
                        .collect()
                } else {
                    vec![(info.pts_us, info.duration_us.max(1))]
                };
                let width_us = usize::try_from(info.width)
                    .map_err(|_| backend_error("MediaCodec frame width exceeds usize"))?;
                let length = nv12_buffer_len(info.width, info.height, width_us)?;
                let destination_len = if filter.is_active() {
                    let (dst_w, dst_h) = filter.target_dimensions(info.width, info.height)?;
                    let dst_w_us = usize::try_from(dst_w)
                        .map_err(|_| backend_error("MediaCodec filter width exceeds usize"))?;
                    nv12_buffer_len(dst_w, dst_h, dst_w_us)?
                } else {
                    0
                };
                // Charge every live frame buffer (source plus filter
                // destination) against the selected cap before allocating.
                let combined = length.checked_add(destination_len).ok_or_else(|| {
                    backend_error("MediaCodec frame and destination size overflow")
                })?;
                if u64::try_from(combined).unwrap_or(u64::MAX) > frame_cap {
                    return Err(backend_error(format!(
                        "MediaCodec frame needs {combined} bytes for source+destination, exceeding the {frame_cap} byte budget"
                    )));
                }
                // Bound growth before `resize`: reserve exactly the logical
                // length instead of the amortized doubling `resize` can trigger.
                if source_nv12.capacity() < length {
                    source_nv12
                        .try_reserve_exact(length.saturating_sub(source_nv12.len()))
                        .map_err(|_| backend_error("MediaCodec source frame allocation failed"))?;
                }
                // Charge the real capacities - the source reservation, the
                // destination planes retained from earlier frames and the
                // filter scratch the worker actually holds - against the shared
                // cap before filtering grows anything.
                let mut destination_capacity = destination
                    .y
                    .capacity()
                    .checked_add(destination.uv.capacity())
                    .ok_or_else(|| backend_error("MediaCodec destination capacity overflow"))?;
                charge_live_buffers(
                    &mut assembler,
                    source_nv12.capacity(),
                    destination_capacity,
                    filter.retained_scratch_bytes(&filter_state),
                    stream_cap,
                    packet_cap,
                    &mut max_live,
                )?;
                source_nv12.resize(length, 0_u8);
                pack(&mut source_nv12, width_us)?;
                if filter.is_active() {
                    // The filter may grow both its scratch and the destination
                    // internally; give it exactly the room left after the source
                    // frame and the retained packets so those growths are
                    // checked against the shared cap before allocating.
                    let remaining = stream_cap
                        .checked_sub(assembler.retained_bytes())
                        .and_then(|room| room.checked_sub(source_nv12.capacity()))
                        .ok_or_else(|| {
                            backend_error(format!(
                                "MediaCodec live frame plus retained packets need {} bytes, exceeding the {stream_cap} byte budget",
                                assembler
                                    .retained_bytes()
                                    .saturating_add(source_nv12.capacity())
                            ))
                        })?;
                    let height_us = usize::try_from(info.height)
                        .map_err(|_| backend_error("MediaCodec frame height exceeds usize"))?;
                    let luma_len = width_us
                        .checked_mul(height_us)
                        .ok_or_else(|| backend_error("MediaCodec frame luma size overflow"))?;
                    let (src_y, src_uv) = source_nv12.split_at(luma_len);
                    filter.filter_nv12_within(
                        &mut filter_state,
                        &mut destination,
                        Nv12Source {
                            y: src_y,
                            uv: src_uv,
                            width: info.width,
                            height: info.height,
                            y_pitch: width_us,
                            uv_pitch: width_us,
                            color: info.color,
                        },
                        remaining,
                    )?;
                    let emitted = destination
                        .y
                        .len()
                        .checked_add(destination.uv.len())
                        .ok_or_else(|| backend_error("MediaCodec filter output size overflow"))?;
                    if emitted != destination_len {
                        return Err(backend_error(format!(
                            "MediaCodec filter produced {emitted} bytes, expected {destination_len}"
                        )));
                    }
                }
                // Filtering can grow the destination planes and the scratch:
                // charge their real retained capacities again before packets
                // are queued. The budget never grows back while these buffers
                // are reused.
                destination_capacity = destination
                    .y
                    .capacity()
                    .checked_add(destination.uv.capacity())
                    .ok_or_else(|| backend_error("MediaCodec destination capacity overflow"))?;
                charge_live_buffers(
                    &mut assembler,
                    source_nv12.capacity(),
                    destination_capacity,
                    filter.retained_scratch_bytes(&filter_state),
                    stream_cap,
                    packet_cap,
                    &mut max_live,
                )?;
                for (pts_us, duration_us) in emissions {
                    assembler.record_duration(pts_us, duration_us);
                    if filter.is_active() {
                        queue_encoder_frame(
                            &encoder,
                            &mut assembler,
                            &mut on_frame_encoded,
                            &mut frames_encoded,
                            &[destination.y.as_slice(), destination.uv.as_slice()],
                            pts_us,
                            cancel,
                        )?;
                    } else {
                        queue_encoder_frame(
                            &encoder,
                            &mut assembler,
                            &mut on_frame_encoded,
                            &mut frames_encoded,
                            &[source_nv12.as_slice()],
                            pts_us,
                            cancel,
                        )?;
                    }
                }
                Ok(())
            },
            cancel,
        )?;
        if emitted_frames == 0
            && let Some(trim) = temporal.trim()
        {
            return Err(PipelineError::TemporalFilterFailed {
                reason: format!("trim {trim} selects no video frames from this track"),
            });
        }
        queue_encoder_eos(
            &encoder,
            &mut assembler,
            &mut on_frame_encoded,
            &mut frames_encoded,
            cancel,
        )?;
        drain_encoder_to_eos(
            &encoder,
            &mut assembler,
            &mut on_frame_encoded,
            &mut frames_encoded,
            cancel,
        )?;

        let device = format!(
            "MediaCodec ({})",
            encoder
                .component_name()
                .unwrap_or_else(|| encoder_mime.as_str())
        );
        let stream = assembler.finish()?;
        Ok((stream, frames_encoded, device))
    }
}
