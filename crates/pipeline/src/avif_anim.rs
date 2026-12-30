//! Streaming decode and encode of animated AVIF (`avis`) image sequences.
//!
//! The decoder keeps one `fc-av1-dec` context for the colour track and, when the
//! file carries an `auxl` alpha track, a second one for alpha. All conversion
//! scratch lives in one reusable buffer set, so a long animation does not
//! allocate a fresh RGB image per frame. The encoder uses one `fc-av1-enc` context
//! for the whole sequence (plus a monochrome context for alpha) and muxes the
//! compressed packets through the shared ISOBMFF sequence writer.

#[cfg(feature = "img-avif-enc")]
use std::fs::File;
#[cfg(feature = "img-avif-dec")]
use std::ops::ControlFlow;
use std::path::Path;

#[cfg(feature = "img-avif-dec")]
use fastconv_domain::VideoCodec;
#[cfg(feature = "img-avif-enc")]
use fastconv_domain::{AnimationLoop, ResourceBudget, VideoQuality};
#[cfg(feature = "img-avif-dec")]
use fc_av1_dec::managed::{
    ColorRange as Rav1dRange, Decoder as Rav1dDecoder, Frame as Rav1dFrame,
    MatrixCoefficients as Rav1dMatrix, PixelLayout, Planes as Rav1dPlanes,
    Settings as Rav1dSettings,
};
#[cfg(feature = "img-avif-enc")]
use fc_av1_enc::color::{
    ColorDescription, ColorPrimaries, MatrixCoefficients, PixelRange, TransferCharacteristics,
};
#[cfg(feature = "img-avif-enc")]
use fc_av1_enc::prelude::{
    ChromaSampling, Config, EncoderConfig, SceneDetectionSpeed, SpeedSettings, Tune,
};
#[cfg(feature = "img-avif-enc")]
use fc_yuv::{BufferStoreMut, YuvConversionMode, YuvPlanarImageMut, rgb_to_yuv420, rgba_to_yuv420};
#[cfg(feature = "img-avif-dec")]
use fc_yuv::{
    YuvGrayImage, YuvPlanarImage, gbr_to_rgb, gbr_to_rgba, yuv400_to_rgb, yuv420_to_rgb,
    yuv422_to_rgb, yuv444_to_rgb,
};
use fc_yuv::{YuvRange as SimdRange, YuvStandardMatrix};

use crate::PipelineError;
#[cfg(feature = "img-avif-enc")]
use crate::isobmff_seq::{ImageSequence, SeqCodecConfig, SeqSample, write_image_sequence};
#[cfg(feature = "img-avif-dec")]
use crate::isobmff_seq::{primary_coded_dimensions, primary_dimensions};
use crate::video_anim::{ANIM_MEMORY_LIMIT, AnimFrameInfo, byte_len, even_dim};
#[cfg(feature = "img-avif-dec")]
use crate::video_anim::{
    AnimPixelMode, FRAMES_EARLY_STOP, MAX_ANIM_FRAMES, animation_media,
    read_bounded_animation_file, rgb_to_rgba, rgba_to_rgb, write_pixels_nv12,
};
#[cfg(all(test, feature = "img-avif-dec"))]
use crate::video_codecs::Yuv420Frame;
#[cfg(feature = "img-avif-dec")]
use crate::video_container::ContainerMedia;

#[cfg(feature = "img-avif-dec")]
fn decode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::DecodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

/// rav1e thread count for one animation: the historical
/// `clamp(1, MAX_ANIM_WORKERS)` for every desktop budget, tightened to at most
/// `2` (never zero) only when a mobile budget encodes a 4K-class frame.
#[cfg(feature = "img-avif-enc")]
#[must_use]
pub(crate) fn mobile_4k_animation_threads(
    worker_threads: usize,
    budget: &ResourceBudget,
    width: u32,
    height: u32,
) -> usize {
    let pixels = u64::from(width) * u64::from(height);
    crate::cpu::heavy_worker_cap(
        budget,
        pixels,
        worker_threads.clamp(1, crate::video_anim::MAX_ANIM_WORKERS),
    )
}

#[cfg(feature = "img-avif-enc")]
fn encode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

#[cfg(feature = "img-avif-dec")]
fn parse_config() -> fc_avif_parse::DecodeConfig {
    fc_avif_parse::DecodeConfig::default()
        .lenient(true)
        .with_peak_memory_limit(ANIM_MEMORY_LIMIT)
        .with_total_megapixels_limit(128)
}

#[cfg(feature = "img-avif-dec")]
fn decoder_settings(
    width: u32,
    height: u32,
    frame_memory_limit: u64,
    memory_limit_bytes: u64,
) -> Rav1dSettings {
    let max_pixels = frame_memory_limit
        .min(ANIM_MEMORY_LIMIT)
        .min(128 * 1024 * 1024);
    // AV1 encoders pad coded frame dimensions up to a multiple of the
    // macroblock/superblock size while ISOBMFF `ispe` records the cropped
    // display size, so allow one 128-px superblock of padding without
    // reopening the full 128M-pixel bomb window for tiny containers.
    let padded_w = u64::from(width.saturating_add(127) & !127);
    let padded_h = u64::from(height.saturating_add(127) & !127);
    let padded_pixels = padded_w.saturating_mul(padded_h).max(1);
    let limit = padded_pixels.min(max_pixels);
    Rav1dSettings {
        threads: 1,
        max_frame_delay: 1,
        frame_size_limit: u32::try_from(limit).unwrap_or(128 * 1024 * 1024),
        memory_limit_bytes,
    }
}

/// Lightweight metadata scan. No AV1 frame is decoded: only the box table and
/// the sample durations are read, so RAM use stays bounded by the file size.
#[cfg(feature = "img-avif-dec")]
pub(crate) fn demux_avif_metadata(path: &Path) -> Result<ContainerMedia, PipelineError> {
    let bytes = read_bounded_animation_file(path, ANIM_MEMORY_LIMIT)?;
    let parser = fc_avif_parse::AvifParser::from_bytes_with_config(&bytes, &parse_config())
        .map_err(|err| decode_error(path, format!("invalid AVIF container: {err}")))?;
    let (width, height) = primary_dimensions(&bytes).unwrap_or_else(|| {
        if let Some(grid) = parser.grid_config() {
            (grid.output_width, grid.output_height)
        } else {
            match parser.primary_metadata() {
                Ok(meta) => (meta.max_frame_width.get(), meta.max_frame_height.get()),
                Err(_) => (0, 0),
            }
        }
    });
    if width == 0 || height == 0 {
        return Err(decode_error(path, "AVIF canvas has a zero width or height"));
    }
    let (durations, _has_alpha) = match parser.animation_info() {
        Some(info) => {
            if info.frame_count == 0 {
                return Err(decode_error(path, "animated AVIF declares zero frames"));
            }
            if u64::try_from(info.frame_count).unwrap_or(u64::MAX) > MAX_ANIM_FRAMES as u64 {
                return Err(decode_error(
                    path,
                    "animated AVIF declares too many frames to buffer safely",
                ));
            }
            let mut durations = Vec::with_capacity(info.frame_count);
            for frame in parser.frames() {
                let frame = frame
                    .map_err(|err| decode_error(path, format!("invalid AVIF frame: {err}")))?;
                let ms = if frame.duration_ms == 0 {
                    100
                } else {
                    frame.duration_ms
                };
                durations.push(u64::from(ms) * 1_000);
            }
            (durations, info.has_alpha)
        }
        None if parser.has_animation_track() => {
            return Err(decode_error(
                path,
                "animated AVIF timing table could not be resolved",
            ));
        }
        None => (
            vec![100_000_u64],
            parser
                .has_alpha_item()
                .map_err(|err| decode_error(path, format!("invalid AVIF alpha item: {err}")))?,
        ),
    };
    Ok(animation_media(width, height, VideoCodec::Avif, &durations))
}

/// Reusable, SIMD-friendly scratch used by the AVIF frame converter. Every
/// plane and the packed RGB output share one row stride and one allocation set
/// across the whole animation.
#[derive(Default)]
#[cfg(feature = "img-avif-dec")]
struct PlaneScratch {
    stride: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    alpha: Vec<u8>,
    rgb: Vec<u8>,
}

#[cfg(feature = "img-avif-dec")]
impl PlaneScratch {
    fn ensure(
        &mut self,
        width: usize,
        height: usize,
        channels: usize,
        external_bytes: u64,
    ) -> Result<usize, PipelineError> {
        // The stride must cover a full packed output row, and the 64-byte
        // floor keeps small frames on the same aligned layout as large ones.
        let stride = width
            .checked_mul(channels)
            .ok_or_else(|| decode_error(Path::new("avif-decoder"), "AVIF stride overflow"))?
            .max(64)
            .next_multiple_of(8);
        let plane_len = stride
            .checked_mul(height)
            .ok_or_else(|| decode_error(Path::new("avif-decoder"), "AVIF plane length overflow"))?;
        // `stride` is already a byte stride for the packed RGB output, so the
        // RGB buffer needs `stride * height` bytes, not `plane_len * channels`
        // (the latter over-allocates 3-4x and is the sole reason this routine
        // could blow past the memory cap on modest frames).
        let rgb_len = plane_len;
        let plane_bytes = u64::try_from(plane_len).unwrap_or(u64::MAX);
        let rgb_bytes = u64::try_from(rgb_len).unwrap_or(u64::MAX);
        // Four strided planes (Y/U/V/alpha) plus the packed RGB output plus the
        // caller's pixel buffer must all fit under the single animation cap.
        let scratch_bytes = plane_bytes
            .checked_mul(4)
            .and_then(|total| total.checked_add(rgb_bytes))
            .ok_or_else(|| {
                decode_error(Path::new("avif-decoder"), "AVIF scratch budget overflow")
            })?;
        let total = scratch_bytes.checked_add(external_bytes).ok_or_else(|| {
            decode_error(Path::new("avif-decoder"), "AVIF scratch budget overflow")
        })?;
        if total > ANIM_MEMORY_LIMIT {
            return Err(decode_error(
                Path::new("avif-decoder"),
                "AVIF conversion scratch exceeds the memory limit",
            ));
        }
        for (plane, needed) in [
            (&mut self.y, plane_len),
            (&mut self.u, plane_len),
            (&mut self.v, plane_len),
            (&mut self.alpha, plane_len),
            (&mut self.rgb, rgb_len),
        ] {
            if plane.len() < needed {
                plane.try_reserve_exact(needed - plane.len()).map_err(|_| {
                    decode_error(Path::new("avif-decoder"), "AVIF scratch allocation failed")
                })?;
                plane.resize(needed, 0);
            }
        }
        self.stride = stride;
        Ok(stride)
    }
}

/// How a decoded frame's planes become RGB. Identity-matrix (CICP 0) 4:4:4
/// frames already hold G/B/R components and must not pass through a YUV matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(feature = "img-avif-dec")]
pub(crate) enum ColorConversion {
    Gbr(SimdRange),
    Yuv(SimdRange, YuvStandardMatrix),
}

#[cfg(feature = "img-avif-dec")]
pub(crate) fn color_params(
    matrix: Rav1dMatrix,
    range: Rav1dRange,
) -> Result<ColorConversion, PipelineError> {
    let path = Path::new("avif-decoder");
    if matrix == Rav1dMatrix::Identity {
        // CICP 0 requires full range and unsampled chroma; the decoder rejects
        // subsampled identity streams. A limited-range identity signal
        // has no defined GBR expansion, so reject it instead of guessing.
        if range != Rav1dRange::Full {
            return Err(decode_error(
                path,
                "AVIF identity matrix requires full range",
            ));
        }
        return Ok(ColorConversion::Gbr(SimdRange::Full));
    }
    let range = match range {
        Rav1dRange::Full => SimdRange::Full,
        Rav1dRange::Limited => SimdRange::Limited,
    };
    // Only matrices `fc-yuv` can implement are mapped. BT.470BG shares the
    // BT.601 matrix (H.273 table 4). Unspecified keeps the conventional
    // BT.601 fallback used elsewhere in the pipeline.
    let matrix = match matrix {
        Rav1dMatrix::BT709 => YuvStandardMatrix::Bt709,
        Rav1dMatrix::BT2020NCL => YuvStandardMatrix::Bt2020,
        Rav1dMatrix::SMPTE240 => YuvStandardMatrix::Smpte240,
        Rav1dMatrix::FCC => YuvStandardMatrix::Fcc,
        Rav1dMatrix::BT470BG | Rav1dMatrix::BT601 | Rav1dMatrix::Unspecified => {
            YuvStandardMatrix::Bt601
        }
        Rav1dMatrix::Identity
        | Rav1dMatrix::Reserved
        | Rav1dMatrix::YCgCo
        | Rav1dMatrix::BT2020CL
        | Rav1dMatrix::SMPTE2085
        | Rav1dMatrix::ChromaDerivedNCL
        | Rav1dMatrix::ChromaDerivedCL
        | Rav1dMatrix::ICtCp => {
            return Err(decode_error(
                path,
                format!("AVIF colour matrix {matrix:?} is not supported"),
            ));
        }
    };
    Ok(ColorConversion::Yuv(range, matrix))
}

#[cfg(feature = "img-avif-dec")]
pub(crate) fn downshift(value: u16, bit_depth: u8) -> u8 {
    let shift = bit_depth.saturating_sub(8);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the shifted sample is provably <= 255 after downshifting to 8 bits"
    )]
    let result = (value >> shift) as u8;
    result
}

/// Copies a decoded 8-bit plane into strided scratch, cropping to the display
/// dimensions and ignoring the decoder's coded padding.
#[cfg(feature = "img-avif-dec")]
pub(crate) fn fill_plane8(
    src: &fc_av1_dec::managed::PlaneView8<'_>,
    width: usize,
    rows: usize,
    stride: usize,
    into: &mut [u8],
) {
    for (y, row) in src.rows().take(rows).enumerate() {
        let start = y.saturating_mul(stride);
        if let (Some(src_row), Some(out)) = (
            row.get(..width),
            into.get_mut(start..start.saturating_add(width)),
        ) {
            out.copy_from_slice(src_row);
        }
    }
}

/// Copies a decoded 10/12-bit plane into strided 8-bit scratch.
#[cfg(feature = "img-avif-dec")]
pub(crate) fn fill_plane16(
    src: &fc_av1_dec::managed::PlaneView16<'_>,
    width: usize,
    rows: usize,
    stride: usize,
    bit_depth: u8,
    into: &mut [u8],
) {
    for (y, row) in src.rows().take(rows).enumerate() {
        let start = y.saturating_mul(stride);
        if let Some(out) = into.get_mut(start..start.saturating_add(width)) {
            for (value, dst) in row.iter().take(width).zip(out.iter_mut()) {
                *dst = downshift(*value, bit_depth);
            }
        }
    }
}

// Conversion, alpha compositing and the final stride-aware copy share one pass
// over the reusable scratch buffers.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "colour conversion, alpha compositing and stride-aware output copy share one scratch pass"
)]
#[cfg(feature = "img-avif-dec")]
fn convert_frame(
    path: &Path,
    frame: &Rav1dFrame,
    alpha_frame: Option<&Rav1dFrame>,
    scratch: &mut PlaneScratch,
    channels: usize,
    out_width: u32,
    out_height: u32,
    dst: &mut [u8],
) -> Result<(), PipelineError> {
    let out_w = usize::try_from(out_width)
        .map_err(|_| decode_error(path, "AVIF display width overflows usize"))?;
    let out_h = usize::try_from(out_height)
        .map_err(|_| decode_error(path, "AVIF display height overflows usize"))?;
    if frame.width() < out_width || frame.height() < out_height {
        return Err(decode_error(
            path,
            format!(
                "AVIF coded dimensions {}x{} are smaller than container {}x{}",
                frame.width(),
                frame.height(),
                out_width,
                out_height
            ),
        ));
    }
    if let Some(alpha) = alpha_frame
        && (alpha.width() < out_width || alpha.height() < out_height)
    {
        return Err(decode_error(
            path,
            format!(
                "AVIF alpha dimensions {}x{} are smaller than container {}x{}",
                alpha.width(),
                alpha.height(),
                out_width,
                out_height
            ),
        ));
    }
    let needed = byte_len(out_width, out_height, channels)?;
    if dst.len() < needed {
        return Err(decode_error(path, "AVIF output buffer is too small"));
    }
    let bit_depth = frame.bit_depth();
    let layout = frame.pixel_layout();
    let color = frame.color_info();
    let conversion = color_params(color.matrix_coefficients, color.color_range)?;
    let (cw, ch) = match layout {
        PixelLayout::I400 => (0_usize, 0_usize),
        PixelLayout::I420 => (
            out_width.div_ceil(2) as usize,
            out_height.div_ceil(2) as usize,
        ),
        PixelLayout::I422 => (out_width.div_ceil(2) as usize, out_h),
        PixelLayout::I444 => (out_w, out_h),
    };
    let external_bytes = u64::try_from(dst.len()).unwrap_or(u64::MAX);
    let stride = scratch.ensure(out_w, out_h, channels, external_bytes)?;
    let plane_stride =
        u32::try_from(stride).map_err(|_| decode_error(path, "AVIF stride overflow"))?;
    match frame.planes() {
        Rav1dPlanes::Depth8(planes) => {
            fill_plane8(&planes.y(), out_w, out_h, stride, &mut scratch.y);
            if let Some(plane) = planes.u() {
                fill_plane8(&plane, cw, ch, stride, &mut scratch.u);
            } else {
                for row in scratch.u.chunks_mut(stride).take(ch) {
                    row[..cw].fill(128);
                }
            }
            if let Some(plane) = planes.v() {
                fill_plane8(&plane, cw, ch, stride, &mut scratch.v);
            } else {
                for row in scratch.v.chunks_mut(stride).take(ch) {
                    row[..cw].fill(128);
                }
            }
        }
        Rav1dPlanes::Depth16(planes) => {
            fill_plane16(&planes.y(), out_w, out_h, stride, bit_depth, &mut scratch.y);
            if let Some(plane) = planes.u() {
                fill_plane16(&plane, cw, ch, stride, bit_depth, &mut scratch.u);
            } else {
                for row in scratch.u.chunks_mut(stride).take(ch) {
                    row[..cw].fill(128);
                }
            }
            if let Some(plane) = planes.v() {
                fill_plane16(&plane, cw, ch, stride, bit_depth, &mut scratch.v);
            } else {
                for row in scratch.v.chunks_mut(stride).take(ch) {
                    row[..cw].fill(128);
                }
            }
        }
    }
    let y_len = stride * out_h;
    // `stride` is a byte stride for every plane, including the packed RGB
    // output; multiplying it by the channel count again would skip rows.
    let rgb_len = y_len;
    let converted = match conversion {
        ColorConversion::Gbr(range) => {
            if layout != PixelLayout::I444 {
                return Err(decode_error(
                    path,
                    "AVIF identity matrix requires 4:4:4 chroma sampling",
                ));
            }
            // Identity-matrix planes are G/B/R, not Y/U/V: feed them to the
            // GBR converter so no luma/chroma matrix is applied to RGB data.
            let image = YuvPlanarImage {
                y_plane: &scratch.y[..y_len],
                y_stride: plane_stride,
                u_plane: &scratch.u[..y_len],
                u_stride: plane_stride,
                v_plane: &scratch.v[..y_len],
                v_stride: plane_stride,
                width: out_width,
                height: out_height,
            };
            if channels == 4 {
                gbr_to_rgba(&image, &mut scratch.rgb[..rgb_len], plane_stride, range)
            } else {
                gbr_to_rgb(&image, &mut scratch.rgb[..rgb_len], plane_stride, range)
            }
        }
        ColorConversion::Yuv(range, matrix) => match layout {
            PixelLayout::I400 => {
                let gray = YuvGrayImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: plane_stride,
                    width: out_width,
                    height: out_height,
                };
                if channels == 4 {
                    fc_yuv::yuv400_to_rgba(
                        &gray,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                } else {
                    yuv400_to_rgb(
                        &gray,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                }
            }
            PixelLayout::I420 => {
                let image = YuvPlanarImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: plane_stride,
                    u_plane: &scratch.u[..y_len],
                    u_stride: plane_stride,
                    v_plane: &scratch.v[..y_len],
                    v_stride: plane_stride,
                    width: out_width,
                    height: out_height,
                };
                if channels == 4 {
                    fc_yuv::yuv420_to_rgba(
                        &image,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                } else {
                    yuv420_to_rgb(
                        &image,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                }
            }
            PixelLayout::I422 => {
                let image = YuvPlanarImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: plane_stride,
                    u_plane: &scratch.u[..y_len],
                    u_stride: plane_stride,
                    v_plane: &scratch.v[..y_len],
                    v_stride: plane_stride,
                    width: out_width,
                    height: out_height,
                };
                if channels == 4 {
                    fc_yuv::yuv422_to_rgba(
                        &image,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                } else {
                    yuv422_to_rgb(
                        &image,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                }
            }
            PixelLayout::I444 => {
                let image = YuvPlanarImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: plane_stride,
                    u_plane: &scratch.u[..y_len],
                    u_stride: plane_stride,
                    v_plane: &scratch.v[..y_len],
                    v_stride: plane_stride,
                    width: out_width,
                    height: out_height,
                };
                if channels == 4 {
                    fc_yuv::yuv444_to_rgba(
                        &image,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                } else {
                    yuv444_to_rgb(
                        &image,
                        &mut scratch.rgb[..rgb_len],
                        plane_stride,
                        range,
                        matrix,
                    )
                }
            }
        },
    };
    converted.map_err(|err| decode_error(path, format!("AVIF colour conversion failed: {err}")))?;
    if let Some(alpha) = alpha_frame
        && channels == 4
    {
        match alpha.planes() {
            Rav1dPlanes::Depth8(planes) => {
                fill_plane8(&planes.y(), out_w, out_h, stride, &mut scratch.alpha);
            }
            Rav1dPlanes::Depth16(planes) => fill_plane16(
                &planes.y(),
                out_w,
                out_h,
                stride,
                alpha.bit_depth(),
                &mut scratch.alpha,
            ),
        }
        for y in 0..out_h {
            for x in 0..out_w {
                let value = scratch.alpha[y * stride + x];
                let index = y * stride + x * channels + 3;
                if let Some(slot) = scratch.rgb.get_mut(index) {
                    *slot = value;
                }
            }
        }
    } else if channels == 4 {
        for y in 0..out_h {
            for x in 0..out_w {
                let index = y * stride + x * channels + 3;
                if let Some(slot) = scratch.rgb.get_mut(index) {
                    *slot = u8::MAX;
                }
            }
        }
    }
    let row_bytes = out_w * channels;
    for y in 0..out_h {
        let src = y.saturating_mul(stride);
        let dst_start = y.saturating_mul(row_bytes);
        if let (Some(src_row), Some(dst_row)) = (
            scratch.rgb.get(src..src.saturating_add(row_bytes)),
            dst.get_mut(dst_start..dst_start.saturating_add(row_bytes)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
    Ok(())
}

#[cfg(feature = "img-avif-dec")]
fn next_frame(
    decoder: &mut Rav1dDecoder,
    path: &Path,
) -> Result<Option<Rav1dFrame>, PipelineError> {
    decoder
        .get_frame()
        .map_err(|err| decode_error(path, format!("AV1 decode failed: {err}")))
}

/// The AVIF streaming state machine: box parse, two persistent decoders and
/// one reusable conversion scratch are shared by every output variant.
// Box parse, persistent decoders and frame emission are one borrow-sensitive
// state machine; splitting them would duplicate the decoder setup.
#[allow(
    clippy::too_many_lines,
    reason = "box parse, persistent decoders and frame emission share one state machine"
)]
#[cfg(feature = "img-avif-dec")]
fn avif_streaming_impl<F>(
    path: &Path,
    mode: AnimPixelMode,
    frame_memory_limit: u64,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let bytes = read_bounded_animation_file(path, ANIM_MEMORY_LIMIT)?;
    let parser = fc_avif_parse::AvifParser::from_bytes_with_config(&bytes, &parse_config())
        .map_err(|err| decode_error(path, format!("invalid AVIF container: {err}")))?;
    let animated = parser.animation_info().is_some();
    if !animated && parser.has_animation_track() {
        return Err(decode_error(
            path,
            "animated AVIF timing table could not be resolved",
        ));
    }
    let (width, height, has_alpha) = if animated {
        let info = parser
            .animation_info()
            .ok_or_else(|| decode_error(path, "missing AVIF animation info"))?;
        {
            let (width, height) = primary_dimensions(&bytes)
                .unwrap_or((info_frame_width(&parser)?, info_frame_height(&parser)?));
            (width, height, info.has_alpha)
        }
    } else {
        let (width, height) = primary_dimensions(&bytes)
            .ok_or_else(|| decode_error(path, "still AVIF has no readable image dimensions"))?;
        let alpha = parser
            .has_alpha_item()
            .map_err(|err| decode_error(path, format!("invalid AVIF alpha item: {err}")))?;
        (width, height, alpha)
    };
    if width == 0 || height == 0 {
        return Err(decode_error(path, "AVIF canvas has a zero width or height"));
    }
    let out_channels = match mode {
        AnimPixelMode::FlattenedRgb => 3_usize,
        AnimPixelMode::AlwaysRgba => 4,
        AnimPixelMode::Native => {
            if has_alpha {
                4
            } else {
                3
            }
        }
    };
    let needed = byte_len(width, height, out_channels)?;
    if u64::try_from(needed).unwrap_or(u64::MAX) > frame_memory_limit.min(ANIM_MEMORY_LIMIT) {
        return Err(decode_error(path, "AVIF frame exceeds the memory limit"));
    }
    let mut pixel_buf = Vec::new();
    pixel_buf
        .try_reserve_exact(needed)
        .map_err(|_| decode_error(path, "AVIF pixel buffer allocation failed"))?;
    pixel_buf.resize(needed, 0);
    let (coded_w, coded_h) = primary_coded_dimensions(&bytes).unwrap_or((width, height));
    let mut scratch = PlaneScratch::default();
    // Keep packed-frame admission (`frame_memory_limit`, e.g. 128 MiB in frame
    // extraction) separate from the aggregate AVIF working-set cap.
    let total_cap = ANIM_MEMORY_LIMIT;
    let scratch_stride = (width as usize)
        .checked_mul(out_channels)
        .ok_or_else(|| decode_error(path, "AVIF stride overflow"))?
        .max(64)
        .next_multiple_of(8);
    let scratch_estimate = u64::try_from(scratch_stride)
        .unwrap_or(u64::MAX)
        .checked_mul(u64::from(height))
        .and_then(|v| v.checked_mul(5))
        .ok_or_else(|| decode_error(path, "AVIF scratch budget overflow"))?;
    let reserved_bytes = u64::try_from(bytes.len())
        .unwrap_or(u64::MAX)
        .checked_add(u64::try_from(pixel_buf.capacity()).unwrap_or(u64::MAX))
        .and_then(|v| v.checked_add(scratch_estimate))
        .ok_or_else(|| decode_error(path, "AVIF memory budget overflow"))?;
    let remaining_bytes = total_cap.checked_sub(reserved_bytes).ok_or_else(|| {
        decode_error(
            path,
            "AVIF input, output, and scratch buffers exceed the memory limit",
        )
    })?;
    let per_decoder_budget = if has_alpha {
        remaining_bytes / 2
    } else {
        remaining_bytes
    };
    if per_decoder_budget == 0 {
        return Err(decode_error(
            path,
            "no memory budget remains for AV1 decoder",
        ));
    }
    let settings = decoder_settings(
        coded_w.max(width),
        coded_h.max(height),
        frame_memory_limit,
        per_decoder_budget,
    );
    let mut color_decoder = Rav1dDecoder::with_settings(settings.clone())
        .map_err(|err| decode_error(path, format!("failed to create AV1 decoder: {err}")))?;
    let mut alpha_decoder = if has_alpha {
        Some(Rav1dDecoder::with_settings(settings).map_err(|err| {
            decode_error(path, format!("failed to create AV1 alpha decoder: {err}"))
        })?)
    } else {
        None
    };
    let mut pts_us = 0_i64;
    let mut emitted = 0_u64;
    let mut total_decoded = 0_u64;
    if animated {
        for frame in parser.frames() {
            let frame =
                frame.map_err(|err| decode_error(path, format!("invalid AVIF frame: {err}")))?;
            total_decoded =
                total_decoded.saturating_add(u64::try_from(frame.data.len()).unwrap_or(u64::MAX));
            if total_decoded > ANIM_MEMORY_LIMIT {
                return Err(decode_error(
                    path,
                    "animated AVIF exceeds the decoded byte budget",
                ));
            }
            let primary = match color_decoder
                .decode(frame.data)
                .map_err(|err| decode_error(path, format!("AV1 frame decode failed: {err}")))?
            {
                Some(frame) => frame,
                None => next_frame(&mut color_decoder, path)?
                    .ok_or_else(|| decode_error(path, "AV1 decoder produced no frame"))?,
            };
            let alpha = match (&mut alpha_decoder, &frame.alpha_data) {
                (Some(decoder), Some(data)) => Some(
                    match decoder.decode(data).map_err(|err| {
                        decode_error(path, format!("AV1 alpha decode failed: {err}"))
                    })? {
                        Some(frame) => frame,
                        None => next_frame(decoder, path)?.ok_or_else(|| {
                            decode_error(path, "AV1 alpha decoder produced no frame")
                        })?,
                    },
                ),
                _ => None,
            };
            convert_frame(
                path,
                &primary,
                alpha.as_ref(),
                &mut scratch,
                out_channels,
                width,
                height,
                &mut pixel_buf,
            )?;
            let duration_us = if frame.duration_ms == 0 {
                100_000_u64
            } else {
                u64::from(frame.duration_ms).saturating_mul(1_000)
            };
            emit_frame(
                mode,
                path,
                width,
                height,
                pts_us,
                duration_us,
                out_channels,
                &pixel_buf,
                &mut on_frame,
            )?;
            pts_us = pts_us.saturating_add(i64::try_from(duration_us).unwrap_or(i64::MAX));
            emitted = emitted.saturating_add(1);
        }
    } else {
        let data = parser
            .primary_data()
            .map_err(|err| decode_error(path, format!("invalid AVIF primary item: {err}")))?;
        let alpha_data = parser
            .alpha_data()
            .map_err(|err| decode_error(path, format!("invalid AVIF alpha item: {err}")))?;
        let primary = match color_decoder
            .decode(data)
            .map_err(|err| decode_error(path, format!("AV1 decode failed: {err}")))?
        {
            Some(frame) => frame,
            None => next_frame(&mut color_decoder, path)?
                .ok_or_else(|| decode_error(path, "AV1 decoder produced no still frame"))?,
        };
        let alpha = match (&mut alpha_decoder, alpha_data.as_ref()) {
            (Some(decoder), Some(data)) => Some(
                match decoder
                    .decode(data)
                    .map_err(|err| decode_error(path, format!("AV1 alpha decode failed: {err}")))?
                {
                    Some(frame) => frame,
                    None => next_frame(decoder, path)?
                        .ok_or_else(|| decode_error(path, "AV1 alpha decoder produced no frame"))?,
                },
            ),
            _ => None,
        };
        convert_frame(
            path,
            &primary,
            alpha.as_ref(),
            &mut scratch,
            out_channels,
            width,
            height,
            &mut pixel_buf,
        )?;
        emit_frame(
            mode,
            path,
            width,
            height,
            0,
            100_000,
            out_channels,
            &pixel_buf,
            &mut on_frame,
        )?;
        emitted = 1;
    }
    if emitted == 0 {
        return Err(decode_error(path, "AVIF decoder produced no frames"));
    }
    Ok(())
}

#[cfg(feature = "img-avif-dec")]
fn info_frame_width(parser: &fc_avif_parse::AvifParser<'_>) -> Result<u32, PipelineError> {
    if let Some(grid) = parser.grid_config() {
        return Ok(grid.output_width);
    }
    parser
        .primary_metadata()
        .map(|meta| meta.max_frame_width.get())
        .map_err(|err| {
            decode_error(
                Path::new("avif-decoder"),
                format!("invalid AVIF metadata: {err}"),
            )
        })
}

#[cfg(feature = "img-avif-dec")]
fn info_frame_height(parser: &fc_avif_parse::AvifParser<'_>) -> Result<u32, PipelineError> {
    if let Some(grid) = parser.grid_config() {
        return Ok(grid.output_height);
    }
    parser
        .primary_metadata()
        .map(|meta| meta.max_frame_height.get())
        .map_err(|err| {
            decode_error(
                Path::new("avif-decoder"),
                format!("invalid AVIF metadata: {err}"),
            )
        })
}

#[allow(
    clippy::too_many_arguments,
    reason = "pixel mode, path, geometry, timing, layout and sink are one explicit emission call"
)]
#[cfg(feature = "img-avif-dec")]
fn emit_frame<F>(
    mode: AnimPixelMode,
    path: &Path,
    width: u32,
    height: u32,
    pts_us: i64,
    duration_us: u64,
    channels: usize,
    pixel_buf: &[u8],
    on_frame: &mut F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let needed = byte_len(width, height, channels)?;
    let info = AnimFrameInfo {
        width,
        height,
        pts_us,
        duration_us,
        channels: u8::try_from(channels).unwrap_or(4),
    };
    match mode {
        AnimPixelMode::Native => on_frame(info, &pixel_buf[..needed]),
        AnimPixelMode::AlwaysRgba => {
            if channels == 4 {
                on_frame(info, &pixel_buf[..needed])
            } else {
                let rgba = rgb_to_rgba(&pixel_buf[..needed], width, height)?;
                on_frame(info, &rgba)
            }
        }
        AnimPixelMode::FlattenedRgb => {
            if channels == 3 {
                on_frame(info, &pixel_buf[..needed])
            } else {
                let rgb = rgba_to_rgb(&pixel_buf[..needed], channels, width, height)?;
                on_frame(info, &rgb)
            }
        }
    }
    .map_err(|err| {
        if let PipelineError::DecodeFailed { .. } = &err {
            err
        } else {
            decode_error(path, err.to_string())
        }
    })
}

#[cfg(all(test, feature = "img-avif-dec"))]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
pub(crate) fn decode_avif_frames_streaming_rgb<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    avif_streaming_impl(
        path,
        AnimPixelMode::FlattenedRgb,
        ANIM_MEMORY_LIMIT,
        on_frame,
    )
}

#[cfg(feature = "img-avif-dec")]
pub(crate) fn decode_avif_frames_streaming_pixels<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    avif_streaming_impl(path, AnimPixelMode::AlwaysRgba, ANIM_MEMORY_LIMIT, on_frame)
}

#[cfg(feature = "img-avif-dec")]
pub(crate) fn decode_avif_frames_streaming_pixels_ctrl<F>(
    path: &Path,
    max_frame_bytes: usize,
    mut on_frame: F,
) -> Result<ControlFlow<()>, PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<ControlFlow<()>, PipelineError>,
{
    let mut stopped = false;
    let wrapped = |info: AnimFrameInfo, pixels: &[u8]| -> Result<(), PipelineError> {
        match on_frame(info, pixels)? {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(()) => {
                stopped = true;
                Err(decode_error(path, FRAMES_EARLY_STOP))
            }
        }
    };
    let limit = u64::try_from(max_frame_bytes)
        .unwrap_or(u64::MAX)
        .min(ANIM_MEMORY_LIMIT);
    match avif_streaming_impl(path, AnimPixelMode::Native, limit, wrapped) {
        Ok(()) => Ok(ControlFlow::Continue(())),
        Err(PipelineError::DecodeFailed { reason, .. })
            if stopped && reason == FRAMES_EARLY_STOP =>
        {
            Ok(ControlFlow::Break(()))
        }
        Err(err) => Err(err),
    }
}

#[cfg(feature = "img-avif-dec")]
pub(crate) fn decode_avif_frames_streaming_nv12<F>(
    path: &Path,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(
        AnimFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    avif_streaming_impl(
        path,
        AnimPixelMode::Native,
        ANIM_MEMORY_LIMIT,
        |info, pixels| {
            let padded_width =
                even_dim(info.width).ok_or_else(|| decode_error(path, "AVIF width overflow"))?;
            let padded_height =
                even_dim(info.height).ok_or_else(|| decode_error(path, "AVIF height overflow"))?;
            let nv12_info = AnimFrameInfo {
                width: padded_width,
                height: padded_height,
                ..info
            };
            let mut pack = |dst: &mut [u8], pitch: usize| {
                write_pixels_nv12(
                    pixels,
                    info.width,
                    info.height,
                    dst,
                    pitch,
                    usize::from(info.channels),
                )
            };
            on_frame(nv12_info, &mut pack)
        },
    )
}

#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(all(test, feature = "img-avif-dec"))]
pub(crate) fn decode_avif_frames_yuv420(
    path: &Path,
    max_decoded_bytes: u64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let mut frames = Vec::new();
    let mut used = 0_u64;
    avif_streaming_impl(
        path,
        AnimPixelMode::AlwaysRgba,
        ANIM_MEMORY_LIMIT,
        |info, pixels| {
            let frame =
                crate::video_anim::pixels_to_yuv420(info, pixels, usize::from(info.channels))?;
            used = used.saturating_add(
                u64::try_from(
                    frame
                        .y
                        .len()
                        .saturating_add(frame.u.len())
                        .saturating_add(frame.v.len()),
                )
                .unwrap_or(u64::MAX),
            );
            if used > max_decoded_bytes {
                return Err(decode_error(
                    path,
                    "decoded AVIF exceeds the decoded byte budget",
                ));
            }
            frames.push(frame);
            Ok(())
        },
    )?;
    Ok(frames)
}

/// Encodes an RGB/RGBA frame stream into an animated AVIF file.
// Frame admission, two sequence encoders and packet/metadata assembly are one
// pass so every buffered frame is charged before the encoders see it.
/// Historical entry point: encodes under the desktop budget, so the mobile
/// 4K cap in [`mobile_4k_animation_threads`] never engages. Production
/// callers go through [`encode_avif_animation_stream_with_budget`].
#[cfg(all(test, feature = "img-avif-enc"))]
pub(crate) fn encode_avif_animation_stream<P>(
    quality: VideoQuality,
    worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    max_inflight_bytes: u64,
    produce: P,
) -> Result<u64, PipelineError>
where
    P: FnOnce(
        &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    let desktop = ResourceBudget::desktop_default();
    encode_avif_animation_stream_with_budget(
        quality,
        worker_threads,
        loop_count,
        file,
        max_inflight_bytes,
        &desktop,
        produce,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "frame admission, colour+alpha encoders and packet assembly share one pass"
)]
#[cfg(feature = "img-avif-enc")]
pub(crate) fn encode_avif_animation_stream_with_budget<P>(
    quality: VideoQuality,
    worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    max_inflight_bytes: u64,
    resource_budget: &ResourceBudget,
    produce: P,
) -> Result<u64, PipelineError>
where
    P: FnOnce(
        &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    let path = Path::new("avif-animation-encoder");
    let budget = ANIM_MEMORY_LIMIT.min(crate::video_anim::ANIM_DECODED_BUDGET);
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut infos: Vec<AnimFrameInfo> = Vec::new();
    let mut used = 0_u64;
    {
        let mut push = |info: AnimFrameInfo, pixels: &[u8]| -> Result<(), PipelineError> {
            if info.width == 0 || info.height == 0 || !matches!(info.channels, 3 | 4) {
                return Err(encode_error(path, "invalid AVIF animation frame layout"));
            }
            let expected = byte_len(info.width, info.height, usize::from(info.channels))?;
            if pixels.len() != expected {
                return Err(encode_error(
                    path,
                    "AVIF animation frame has the wrong length",
                ));
            }
            if let Some(first) = infos.first()
                && (first.width, first.height, first.channels)
                    != (info.width, info.height, info.channels)
            {
                return Err(encode_error(
                    path,
                    "AVIF animation frames must share dimensions",
                ));
            }
            let next = used.saturating_add(u64::try_from(expected).unwrap_or(u64::MAX));
            if next > budget || (max_inflight_bytes != u64::MAX && next > max_inflight_bytes) {
                return Err(encode_error(
                    path,
                    "AVIF animation exceeds the memory budget",
                ));
            }
            used = next;
            frames.push(pixels.to_vec());
            infos.push(info);
            Ok(())
        };
        produce(&mut push)?;
    }
    let first = infos
        .first()
        .ok_or_else(|| encode_error(path, "AVIF animation source produced no frames"))?;
    let (width, height, channels) = (first.width, first.height, usize::from(first.channels));
    // rav1e refuses coded pictures smaller than 16x16, so small frames are
    // padded (edge replication) up to that size; `meta/ispe` keeps the display
    // dimensions and the decoder crops back to them.
    let padded_w = even_dim(width)
        .and_then(|value| value.checked_add(15))
        .map(|value| value & !15)
        .ok_or_else(|| encode_error(path, "AVIF width overflow"))?;
    let padded_h = even_dim(height)
        .and_then(|value| value.checked_add(15))
        .map(|value| value & !15)
        .ok_or_else(|| encode_error(path, "AVIF height overflow"))?;
    let quantizer = crate::avif::quality_to_quantizer(quality.get());
    let threads = mobile_4k_animation_threads(worker_threads, resource_budget, width, height);
    let has_alpha = channels == 4
        && frames.iter().any(|frame| {
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| pixel[3] != u8::MAX)
        });
    // One counter charges every buffer that is live at a given moment: buffered
    // raw frames, the padded codec picture, colour conversion scratch and
    // retained packets. Each used to have its own ANIM_MEMORY_LIMIT check, so
    // they could coexist above the single cap. Transient buffers release their
    // charge when dropped, so a long sequence is checked against the real
    // simultaneous working set rather than the sum of every transient buffer.
    let mut live_bytes = used;
    let (color, color_config) = encode_av1_sequence(
        path,
        width,
        height,
        padded_w,
        padded_h,
        quantizer,
        threads,
        &frames,
        channels,
        false,
        &mut live_bytes,
    )?;
    let (alpha, alpha_header) = if has_alpha {
        let (packets, header) = encode_av1_sequence(
            path,
            width,
            height,
            padded_w,
            padded_h,
            quantizer,
            threads,
            &frames,
            channels,
            true,
            &mut live_bytes,
        )?;
        (Some(packets), Some(header))
    } else {
        (None, None)
    };
    let mut samples = Vec::with_capacity(color.len());
    for packet in color {
        let duration = infos
            .get(packet.index)
            .or_else(|| infos.last())
            .map_or(100_000_u64, |info| info.duration_us.max(1_000));
        let duration_ms = u32::try_from(duration.saturating_add(500) / 1_000)
            .unwrap_or(u32::MAX)
            .max(1);
        samples.push(SeqSample {
            data: packet.data,
            duration_ms,
            keyframe: packet.keyframe,
        });
    }
    if samples.is_empty() || !samples[0].keyframe {
        return Err(encode_error(
            path,
            "AVIF encoder produced no initial keyframe",
        ));
    }
    samples[0].keyframe = true;
    let mut alpha_samples = Vec::new();
    if let Some(packets) = alpha {
        for packet in packets {
            let duration = infos
                .get(packet.index)
                .or_else(|| infos.last())
                .map_or(100_000_u64, |info| info.duration_us.max(1_000));
            let duration_ms = u32::try_from(duration.saturating_add(500) / 1_000)
                .unwrap_or(u32::MAX)
                .max(1);
            alpha_samples.push(SeqSample {
                data: packet.data,
                duration_ms,
                keyframe: packet.keyframe,
            });
        }
        if let Some(sample) = alpha_samples.first_mut() {
            sample.keyframe = true;
        }
    }
    let config = SeqCodecConfig::Avif(color_config);
    let alpha_codec = alpha_header.map(SeqCodecConfig::Avif);
    let sequence = ImageSequence {
        width,
        height,
        codec: &config,
        alpha_codec,
        color: &samples,
        alpha: &alpha_samples,
        loop_count,
    };
    write_image_sequence(file, path, &sequence)?;
    Ok(u64::try_from(samples.len()).unwrap_or(u64::MAX))
}

#[cfg(feature = "img-avif-enc")]
struct EncodedPacket {
    data: Vec<u8>,
    keyframe: bool,
    index: usize,
}

#[cfg(feature = "img-avif-enc")]
fn encoder_config(
    width: u32,
    height: u32,
    quantizer: usize,
    threads: usize,
    monochrome: bool,
) -> EncoderConfig {
    let mut enc = EncoderConfig::with_speed_preset(9);
    enc.width = usize::try_from(width).unwrap_or(usize::MAX);
    enc.height = usize::try_from(height).unwrap_or(usize::MAX);
    enc.bit_depth = 8;
    enc.chroma_sampling = if monochrome {
        ChromaSampling::Cs400
    } else {
        ChromaSampling::Cs420
    };
    enc.pixel_range = PixelRange::Full;
    enc.color_description = if monochrome {
        None
    } else {
        Some(ColorDescription {
            color_primaries: ColorPrimaries::BT709,
            transfer_characteristics: TransferCharacteristics::SRGB,
            matrix_coefficients: MatrixCoefficients::BT601,
        })
    };
    enc.still_picture = false;
    enc.low_latency = true;
    enc.bitrate = 0;
    enc.min_key_frame_interval = 0;
    enc.max_key_frame_interval = 60;
    enc.enable_timing_info = false;
    enc.quantizer = quantizer;
    enc.min_quantizer = u8::try_from(quantizer).unwrap_or(u8::MAX);
    enc.tune = Tune::Psnr;
    enc.speed_settings = SpeedSettings::from_preset(9);
    enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
    enc.tiles = if threads > 1 && width >= 256 && height >= 256 {
        threads.next_power_of_two().clamp(4, 16)
    } else {
        0
    };
    enc
}

/// Charges one more simultaneously-live working buffer to the shared encoder
/// budget, rejecting before allocation when the combined working set would
/// exceed `ANIM_MEMORY_LIMIT`.
#[cfg(feature = "img-avif-enc")]
fn charge_avif_memory(path: &Path, live_bytes: &mut u64, bytes: u64) -> Result<(), PipelineError> {
    let next = live_bytes
        .checked_add(bytes)
        .ok_or_else(|| encode_error(path, "AVIF encoder budget overflow"))?;
    if next > ANIM_MEMORY_LIMIT {
        return Err(encode_error(
            path,
            "AVIF encoder working buffers exceed the memory limit",
        ));
    }
    *live_bytes = next;
    Ok(())
}

/// Releases a charge once its buffer is dropped. Charge/release pairs in this
/// module are balanced; saturating subtraction is a defensive guard against a
/// future bookkeeping mistake so the counter can never underflow or panic.
#[cfg(feature = "img-avif-enc")]
fn release_avif_memory(live_bytes: &mut u64, bytes: u64) {
    *live_bytes = live_bytes.saturating_sub(bytes);
}

#[allow(
    clippy::too_many_arguments,
    reason = "source/coded geometry, quality, threads, frames, layout, alpha mode and shared live-byte budget are one encoder pass"
)]
#[cfg(feature = "img-avif-enc")]
fn encode_av1_sequence(
    path: &Path,
    src_width: u32,
    src_height: u32,
    coded_width: u32,
    coded_height: u32,
    quantizer: usize,
    threads: usize,
    frames: &[Vec<u8>],
    channels: usize,
    alpha: bool,
    live_bytes: &mut u64,
) -> Result<(Vec<EncodedPacket>, Vec<u8>), PipelineError> {
    let cfg = Config::new()
        .with_encoder_config(encoder_config(
            coded_width,
            coded_height,
            quantizer,
            threads,
            alpha,
        ))
        .with_threads(threads.max(1));
    let mut ctx = cfg
        .new_context::<u8>()
        .map_err(|err| encode_error(path, format!("failed to create AV1 encoder: {err}")))?;
    let config = ctx.container_sequence_header();
    let cw = usize::try_from(coded_width).unwrap_or(usize::MAX);
    let ch = usize::try_from(coded_height).unwrap_or(usize::MAX);
    let padded_len = cw
        .checked_mul(ch)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| encode_error(path, "AVIF padded frame length overflow"))?;
    let padded_bytes = u64::try_from(padded_len).unwrap_or(u64::MAX);
    charge_avif_memory(path, live_bytes, padded_bytes)?;
    let mut padded = vec![0_u8; padded_len];
    let mut packets = Vec::new();
    for pixels in frames {
        pad_pixels(
            pixels,
            src_width,
            src_height,
            coded_width,
            coded_height,
            channels,
            &mut padded,
        )?;
        let mut frame = ctx.new_frame();
        if alpha {
            let [y, _, _] = &mut frame.planes;
            for (row_index, row) in y.rows_iter_mut().take(ch).enumerate() {
                for x in 0..cw.min(row.len()) {
                    let index = row_index
                        .saturating_mul(cw)
                        .saturating_add(x)
                        .saturating_mul(channels)
                        .saturating_add(channels - 1);
                    row[x] = padded.get(index).copied().unwrap_or(u8::MAX);
                }
            }
        } else {
            fill_color_plane(
                path,
                &mut frame,
                &padded,
                coded_width,
                coded_height,
                channels,
                live_bytes,
            )?;
        }
        ctx.send_frame(frame)
            .map_err(|err| encode_error(path, format!("failed to send AV1 frame: {err}")))?;
        // rav1e retains each submitted padded frame until it is encoded. Drain
        // ready packets per frame so a long stack of narrow frames cannot pile
        // up one padded picture per input; packet order is unchanged.
        drain_packets(path, &mut ctx, &mut packets, live_bytes)?;
    }
    ctx.flush();
    drain_packets(path, &mut ctx, &mut packets, live_bytes)?;
    // `padded` is dropped at return. Release its charge so a second (alpha)
    // pass charges only its own picture, not a stale copy of this one.
    release_avif_memory(live_bytes, padded_bytes);
    Ok((packets, config))
}

/// Expands a display-sized frame into the coded dimensions by replicating edge
/// pixels. The same buffer is reused for every frame of the sequence.
#[allow(
    clippy::too_many_arguments,
    reason = "source/destination geometry, layout and the reusable padded buffer are one explicit copy"
)]
#[cfg(feature = "img-avif-enc")]
fn pad_pixels(
    src: &[u8],
    src_width: u32,
    src_height: u32,
    coded_width: u32,
    coded_height: u32,
    channels: usize,
    dst: &mut [u8],
) -> Result<(), PipelineError> {
    let sw = usize::try_from(src_width).unwrap_or(usize::MAX);
    let sh = usize::try_from(src_height).unwrap_or(usize::MAX);
    let cw = usize::try_from(coded_width).unwrap_or(usize::MAX);
    let ch = usize::try_from(coded_height).unwrap_or(usize::MAX);
    let expected = sw.saturating_mul(sh).saturating_mul(channels);
    if src.len() != expected {
        return Err(encode_error(
            Path::new("avif-animation-encoder"),
            "frame has the wrong length",
        ));
    }
    for y in 0..ch {
        let sy = y.min(sh.saturating_sub(1));
        for x in 0..cw {
            let sx = x.min(sw.saturating_sub(1));
            let src_index = sy
                .saturating_mul(sw)
                .saturating_add(sx)
                .saturating_mul(channels);
            let dst_index = y
                .saturating_mul(cw)
                .saturating_add(x)
                .saturating_mul(channels);
            let Some(pixel) = src.get(src_index..src_index.saturating_add(channels)) else {
                continue;
            };
            if let Some(out) = dst.get_mut(dst_index..dst_index.saturating_add(channels)) {
                out.copy_from_slice(pixel);
            }
        }
    }
    Ok(())
}

#[allow(
    clippy::many_single_char_names,
    reason = "w/h/y/u/v are canonical geometry and plane names"
)]
#[cfg(feature = "img-avif-enc")]
fn fill_color_plane(
    path: &Path,
    frame: &mut fc_av1_enc::prelude::Frame<u8>,
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    live_bytes: &mut u64,
) -> Result<(), PipelineError> {
    let w = usize::try_from(width).unwrap_or(usize::MAX);
    let h = usize::try_from(height).unwrap_or(usize::MAX);
    let expected = byte_len(width, height, channels)?;
    if pixels.len() != expected {
        return Err(encode_error(path, "AVIF frame has the wrong length"));
    }
    let src_stride = u32::try_from(
        w.checked_mul(channels)
            .ok_or_else(|| encode_error(path, "AVIF source stride overflow"))?,
    )
    .map_err(|_| encode_error(path, "AVIF source stride exceeds u32"))?;

    // Animated AVIF signals `PixelRange::Full` + full-range BT.601 `colr`, so
    // the RGB->YUV420 conversion must match still AVIF exactly: limited-range
    // conversion would crush near-black and wash out near-white on decode.
    let pw =
        usize::try_from(even_dim(width).ok_or_else(|| encode_error(path, "AVIF width overflow"))?)
            .unwrap_or(usize::MAX);
    let ph = usize::try_from(
        even_dim(height).ok_or_else(|| encode_error(path, "AVIF height overflow"))?,
    )
    .unwrap_or(usize::MAX);
    let cw = pw / 2;
    let ch = ph / 2;
    let luma_len = pw
        .checked_mul(ph)
        .ok_or_else(|| encode_error(path, "AVIF luma plane overflow"))?;
    let chroma_len = cw
        .checked_mul(ch)
        .ok_or_else(|| encode_error(path, "AVIF chroma plane overflow"))?;
    let total = luma_len
        .checked_add(chroma_len)
        .and_then(|sum| sum.checked_add(chroma_len))
        .ok_or_else(|| encode_error(path, "AVIF YUV scratch overflow"))?;
    let scratch_bytes = u64::try_from(total).unwrap_or(u64::MAX);
    charge_avif_memory(path, live_bytes, scratch_bytes)?;
    let mut converted_y = vec![0_u8; luma_len];
    let mut converted_u = vec![0_u8; chroma_len];
    let mut converted_v = vec![0_u8; chroma_len];
    {
        let mut image = YuvPlanarImageMut {
            y_plane: BufferStoreMut::Borrowed(&mut converted_y),
            y_stride: u32::try_from(pw)
                .map_err(|_| encode_error(path, "AVIF luma stride exceeds u32"))?,
            u_plane: BufferStoreMut::Borrowed(&mut converted_u),
            u_stride: u32::try_from(cw)
                .map_err(|_| encode_error(path, "AVIF chroma stride exceeds u32"))?,
            v_plane: BufferStoreMut::Borrowed(&mut converted_v),
            v_stride: u32::try_from(cw)
                .map_err(|_| encode_error(path, "AVIF chroma stride exceeds u32"))?,
            width,
            height,
        };
        let converted = if channels == 4 {
            rgba_to_yuv420(
                &mut image,
                pixels,
                src_stride,
                SimdRange::Full,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
        } else {
            rgb_to_yuv420(
                &mut image,
                pixels,
                src_stride,
                SimdRange::Full,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
        };
        converted.map_err(|err| {
            encode_error(path, format!("AVIF full-range RGB to YUV420 failed: {err}"))
        })?;
    }
    let [y, u, v] = &mut frame.planes;
    for (row_index, row) in y.rows_iter_mut().take(h).enumerate() {
        let src = converted_y
            .get(row_index.saturating_mul(pw)..row_index.saturating_mul(pw).saturating_add(w))
            .ok_or_else(|| encode_error(path, "short AVIF luma row"))?;
        let take = w.min(row.len());
        row[..take].copy_from_slice(&src[..take]);
    }
    for (row_index, row) in u.rows_iter_mut().take(ch).enumerate() {
        let src = converted_u
            .get(row_index.saturating_mul(cw)..row_index.saturating_mul(cw).saturating_add(cw))
            .ok_or_else(|| encode_error(path, "short AVIF chroma row"))?;
        let take = cw.min(row.len());
        row[..take].copy_from_slice(&src[..take]);
    }
    for (row_index, row) in v.rows_iter_mut().take(ch).enumerate() {
        let src = converted_v
            .get(row_index.saturating_mul(cw)..row_index.saturating_mul(cw).saturating_add(cw))
            .ok_or_else(|| encode_error(path, "short AVIF chroma row"))?;
        let take = cw.min(row.len());
        row[..take].copy_from_slice(&src[..take]);
    }
    // The three conversion planes are dropped on return. Keep their charge only
    // while they are actually live so 60 frames do not accumulate 60 charges.
    release_avif_memory(live_bytes, scratch_bytes);
    Ok(())
}

#[cfg(feature = "img-avif-enc")]
fn drain_packets(
    path: &Path,
    ctx: &mut fc_av1_enc::Context<u8>,
    out: &mut Vec<EncodedPacket>,
    encoded_bytes: &mut u64,
) -> Result<(), PipelineError> {
    loop {
        match ctx.receive_packet() {
            Ok(packet) => {
                let next = encoded_bytes
                    .checked_add(u64::try_from(packet.data.len()).unwrap_or(u64::MAX))
                    .ok_or_else(|| encode_error(path, "AV1 packet byte count overflow"))?;
                if next > ANIM_MEMORY_LIMIT {
                    return Err(encode_error(
                        path,
                        "AVIF encoder working buffers exceed the memory limit",
                    ));
                }
                *encoded_bytes = next;
                out.push(EncodedPacket {
                    data: packet.data,
                    keyframe: matches!(
                        packet.frame_type,
                        fc_av1_enc::prelude::FrameType::KEY
                            | fc_av1_enc::prelude::FrameType::INTRA_ONLY
                    ),
                    index: usize::try_from(packet.input_frameno).unwrap_or(usize::MAX),
                });
            }
            Err(fc_av1_enc::EncoderStatus::Encoded) => {}
            Err(
                fc_av1_enc::EncoderStatus::NeedMoreData | fc_av1_enc::EncoderStatus::LimitReached,
            ) => break,
            Err(err) => return Err(encode_error(path, format!("AV1 packet failed: {err}"))),
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "img-avif-enc", feature = "img-avif-dec"))]
#[path = "avif_anim_test.rs"]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests;
