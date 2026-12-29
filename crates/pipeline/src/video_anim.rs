//! Animated GIF, animated WebP, APNG and animated JPEG XL decoding/encoding
//! with BT.601 colour math.
//!
//! Everything in this module is safe Rust. Animation frames are composited in
//! RGB space (never through 4:2:0) on the decode-to-encode path, and encoded
//! with bounded parallel worker pools that preserve strict display order.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::num::NonZeroU64;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use fastconv_domain::{AnimationLoop, ResourceBudget, VideoContainerFormat, VideoQuality};
#[cfg(feature = "img-jxl")]
use fc_jxl_dec::api::{
    Event as JxlEvent, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
    JxlPixelFormat,
};
#[cfg(feature = "img-jxl")]
use fc_jxl_enc::{
    AnimationFrame as JxlEncoderFrame, AnimationParams as JxlAnimationParams,
    EncodeConfig as JxlEncodeConfig, PixelFormat as JxlEncPixelFormat, Speed as JxlSpeed,
    animation_min_working_bytes as jxl_animation_min_working_bytes,
    api::DEFAULT_MAX_WORKING_BYTES as JXL_MAX_WORKING_BYTES,
    distance_from_quality as jxl_distance_from_quality, encode_animation as jxl_encode_animation,
};
use fc_png::{
    BitDepth as PngBitDepth, BlendOp as PngBlendOp, ColorType as PngColorType,
    Compression as PngCompression, DecodeOptions as PngDecodeOptions, Decoder as PngDecoder,
    DisposeOp as PngDisposeOp, Encoder as PngEncoder, Limits as PngLimits,
    Transformations as PngTransformations, Writer as PngWriter,
};
use fc_yuv::{
    BufferStoreMut, YuvBiPlanarImage, YuvBiPlanarImageMut, YuvConversionMode, YuvPlanarImageMut,
    YuvRange as SimdYuvRange, YuvStandardMatrix,
};

use crate::PipelineError;
use crate::filter_hook::{RationalFps, TemporalEmission, TemporalFrameTiming};
use crate::observer::ExecutionObserver;
#[cfg(test)]
use crate::observer::NoopObserver;
use crate::video_codecs::{Yuv420Frame, YuvColor, YuvMatrix, YuvRange};
use crate::video_container::{ContainerMedia, ContainerPacket, ContainerTrack, US_TIMESCALE};

/// Decoder memory ceiling for both animation codecs (512 MiB).
pub(crate) const ANIM_MEMORY_LIMIT: u64 = 512 * 1024 * 1024;
/// Total decoded bytes one animation track may retain during a full decode.
pub(crate) const ANIM_DECODED_BUDGET: u64 = 1_073_741_824;
/// Upper bound on parallel per-frame quantisation/encoding workers.
pub(crate) const MAX_ANIM_WORKERS: usize = 8;

/// Animation worker ceiling derived from the caller's validated budget.
///
/// The historical 8-worker constant is only an upper bound; a mobile budget
/// always wins so no animation encoder can spin up more workers than allowed.
#[must_use]
pub(crate) fn animation_worker_limit(budget: &ResourceBudget) -> usize {
    MAX_ANIM_WORKERS.min(budget.max_animation_workers().get())
}

/// [`animation_worker_limit`] tightened for one frame: a mobile budget with a
/// 4K-class frame is pinned to [`crate::cpu::MOBILE_4K_MAX_WORKERS`] (never 0,
/// never "all cores"); desktop budgets keep the limit exactly.
///
/// Only the JPEG XL encoder re-clamps per frame, so codec-less builds omit it.
#[cfg(any(feature = "img-jxl", test))]
#[must_use]
pub(crate) fn animation_worker_limit_for_frame(
    budget: &ResourceBudget,
    width: u32,
    height: u32,
) -> usize {
    let pixels = u64::from(width) * u64::from(height);
    crate::cpu::heavy_worker_cap(budget, pixels, animation_worker_limit(budget))
}

/// Animation decoder scratch ceiling derived from the caller's budget.
#[must_use]
pub(crate) fn animation_memory_limit(budget: &ResourceBudget) -> u64 {
    ANIM_MEMORY_LIMIT.min(budget.max_scratch_bytes().get())
}

/// Decoded-frame ceiling derived from the caller's budget. Two scratch sets
/// (source planes plus a filter destination) can be live at once, so the
/// historical 1 GiB decoded budget is the absolute upper bound. Only the exact
/// desktop default keeps its legacy 4x frame-pool allowance (which reaches
/// that 1 GiB ceiling); every mobile or custom budget is bounded by the frame
/// pool it actually configured, still capped by the 1 GiB ceiling and twice
/// the scratch allowance.
#[must_use]
pub(crate) fn animation_decoded_budget(budget: &ResourceBudget) -> u64 {
    let frame_pool = budget.max_decoded_video_frame_pool_bytes().get();
    let frame_cap = if *budget == ResourceBudget::desktop_default() {
        frame_pool.saturating_mul(4)
    } else {
        frame_pool
    };
    ANIM_DECODED_BUDGET
        .min(budget.max_scratch_bytes().get().saturating_mul(2))
        .min(frame_cap)
}
/// Upper bound on buffered animation frames. Attacker-declared frame counts must
/// never drive unbounded `Vec<u64>`/`Vec<EncodedFrame>` allocations: one million
/// eight-byte durations is still only 8 MiB.
pub(crate) const MAX_ANIM_FRAMES: usize = 1_000_000;
/// Private sentinel used to translate a `ControlFlow::Break` from a streaming
/// callback through the older `Result`-based decoder plumbing. It never leaves
/// the extraction pipeline as a user-visible error.
pub(crate) const FRAMES_EARLY_STOP: &str = "\u{0}fastconv-frames-early-stop";

fn decode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::DecodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn encode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn io_error(path: &Path, source: std::io::Error) -> PipelineError {
    PipelineError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn clamp_u8(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

/// Rounds a dimension up to the even value required by 4:2:0 chroma.
pub(crate) fn even_dim(value: u32) -> Option<u32> {
    value.checked_add(value & 1)
}

pub(crate) fn byte_len(width: u32, height: u32, bpp: usize) -> Result<usize, PipelineError> {
    let path = Path::new("animation-frame");
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| decode_error(path, "animation frame dimensions overflow usize"))?;
    pixels
        .checked_mul(bpp)
        .ok_or_else(|| decode_error(path, "animation frame buffer overflows usize"))
}

/// Geometry, exact timing and pixel layout of one decoded animation frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AnimFrameInfo {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pts_us: i64,
    pub(crate) duration_us: u64,
    /// 3 for flattened RGB, 4 when transparency is preserved.
    pub(crate) channels: u8,
}

// ---------------------------------------------------------------------------
// BT.601 limited-range integer colour conversion
// ---------------------------------------------------------------------------

fn rgb_to_yuv_block(red: i32, green: i32, blue: i32) -> (u8, u8, u8) {
    let luma = (((66 * red + 129 * green + 25 * blue + 128) >> 8) + 16).clamp(16, 235);
    let chroma_u = (((-38 * red - 74 * green + 112 * blue + 128) >> 8) + 128).clamp(16, 240);
    let chroma_v = (((112 * red - 94 * green - 18 * blue + 128) >> 8) + 128).clamp(16, 240);
    (
        u8::try_from(luma).unwrap_or(235),
        u8::try_from(chroma_u).unwrap_or(128),
        u8::try_from(chroma_v).unwrap_or(128),
    )
}

/// SIMD conversions use BT.601 limited range — the same colour description the
/// scalar path and the downstream H.264/NV12 encoders assume.
const SIMD_RANGE: SimdYuvRange = SimdYuvRange::Limited;
const SIMD_MATRIX: YuvStandardMatrix = YuvStandardMatrix::Bt601;
const SIMD_MODE: YuvConversionMode = YuvConversionMode::Balanced;

/// True when every pixel of an RGBA frame is fully opaque. Such frames can skip
/// the premultiplication/flattening copy and feed `rgba_to_yuv*` directly.
fn rgba_is_opaque(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255)
}

fn packed_stride(width: usize, channels: usize, path: &Path) -> Result<u32, PipelineError> {
    let stride = width
        .checked_mul(channels)
        .ok_or_else(|| decode_error(path, "animation row stride overflow"))?;
    u32::try_from(stride).map_err(|_| decode_error(path, "animation row stride exceeds u32"))
}

fn even_geometry(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(u32, u32, usize, usize), PipelineError> {
    let even_width = even_dim(width).ok_or_else(|| decode_error(path, "width overflow"))?;
    let even_height = even_dim(height).ok_or_else(|| decode_error(path, "height overflow"))?;
    if even_width == 0 || even_height == 0 {
        return Err(decode_error(path, "zero-sized animation frame"));
    }
    let padded_w =
        usize::try_from(even_width).map_err(|_| decode_error(path, "padded width overflow"))?;
    let padded_h =
        usize::try_from(even_height).map_err(|_| decode_error(path, "padded height overflow"))?;
    Ok((even_width, even_height, padded_w, padded_h))
}

/// SIMD conversion of an even-dimension, tightly packed frame. `channels` is
/// 3 for RGB8 and 4 for RGBA8.
fn yuv420_simd_frame(
    info: AnimFrameInfo,
    pixels: &[u8],
    channels: usize,
    padded_w: usize,
    padded_h: usize,
) -> Result<Yuv420Frame, PipelineError> {
    let path = Path::new("animation-yuv420-simd");
    let chroma_w = padded_w / 2;
    let chroma_h = padded_h / 2;
    let mut y_plane = vec![0_u8; padded_w * padded_h];
    let mut u_plane = vec![0_u8; chroma_w * chroma_h];
    let mut v_plane = vec![0_u8; chroma_w * chroma_h];
    let stride = packed_stride(padded_w, channels, path)?;
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y_plane),
        y_stride: u32::try_from(padded_w)
            .map_err(|_| decode_error(path, "padded width exceeds u32"))?,
        u_plane: BufferStoreMut::Borrowed(&mut u_plane),
        u_stride: u32::try_from(chroma_w)
            .map_err(|_| decode_error(path, "chroma width exceeds u32"))?,
        v_plane: BufferStoreMut::Borrowed(&mut v_plane),
        v_stride: u32::try_from(chroma_w)
            .map_err(|_| decode_error(path, "chroma width exceeds u32"))?,
        width: info.width,
        height: info.height,
    };
    let converted = if channels == 4 {
        fc_yuv::rgba_to_yuv420(
            &mut image,
            pixels,
            stride,
            SIMD_RANGE,
            SIMD_MATRIX,
            SIMD_MODE,
        )
    } else {
        fc_yuv::rgb_to_yuv420(
            &mut image,
            pixels,
            stride,
            SIMD_RANGE,
            SIMD_MATRIX,
            SIMD_MODE,
        )
    };
    converted.map_err(|err| decode_error(path, format!("SIMD YUV420 conversion failed: {err}")))?;
    Ok(Yuv420Frame {
        width: info.width,
        height: info.height,
        y: y_plane,
        u: u_plane,
        v: v_plane,
        pts_us: info.pts_us,
        duration_us: info.duration_us,
        color: YuvColor::default(),
    })
}

/// Converts tightly packed RGB8 into planar YUV420, padding odd dimensions by
/// replicating the rightmost column and bottommost row. Even dimensions use
/// the SIMD converter; odd dimensions keep the exact scalar fallback.
pub(crate) fn rgb_to_yuv420(info: AnimFrameInfo, rgb: &[u8]) -> Result<Yuv420Frame, PipelineError> {
    let path = Path::new("animation-rgb-to-yuv420");
    if rgb.len() != byte_len(info.width, info.height, 3)? {
        return Err(decode_error(
            path,
            format!(
                "RGB frame buffer is {} bytes, expected {}",
                rgb.len(),
                byte_len(info.width, info.height, 3)?
            ),
        ));
    }
    let (even_width, even_height, padded_w, padded_h) =
        even_geometry(path, info.width, info.height)?;
    if info.width == even_width && info.height == even_height {
        return yuv420_simd_frame(info, rgb, 3, padded_w, padded_h);
    }

    let source_w = usize::try_from(info.width).map_err(|_| decode_error(path, "width overflow"))?;
    let source_h =
        usize::try_from(info.height).map_err(|_| decode_error(path, "height overflow"))?;
    let right = source_w.saturating_sub(1);
    let bottom = source_h.saturating_sub(1);
    let pixel = |sample_x: usize, sample_y: usize| -> (i32, i32, i32) {
        let idx = (sample_y.min(bottom) * source_w + sample_x.min(right)) * 3;
        (
            i32::from(rgb[idx]),
            i32::from(rgb[idx + 1]),
            i32::from(rgb[idx + 2]),
        )
    };
    let chroma_w = padded_w / 2;
    let chroma_h = padded_h / 2;
    let mut y_plane = vec![0_u8; padded_w * padded_h];
    for (row_y, out) in y_plane.chunks_exact_mut(padded_w).enumerate() {
        for (sample_x, dst) in out.iter_mut().enumerate() {
            let (red, green, blue) = pixel(sample_x, row_y);
            *dst = rgb_to_yuv_block(red, green, blue).0;
        }
    }
    let mut u_plane = vec![0_u8; chroma_w * chroma_h];
    let mut v_plane = vec![0_u8; chroma_w * chroma_h];
    for chroma_y in 0..chroma_h {
        for chroma_x in 0..chroma_w {
            let mut sum_red = 0_i32;
            let mut sum_green = 0_i32;
            let mut sum_blue = 0_i32;
            for block_y in 0..2 {
                for block_x in 0..2 {
                    let (red, green, blue) = pixel(chroma_x * 2 + block_x, chroma_y * 2 + block_y);
                    sum_red = sum_red.saturating_add(red);
                    sum_green = sum_green.saturating_add(green);
                    sum_blue = sum_blue.saturating_add(blue);
                }
            }
            let (_, chroma_u, chroma_v) =
                rgb_to_yuv_block(sum_red / 4, sum_green / 4, sum_blue / 4);
            u_plane[chroma_y * chroma_w + chroma_x] = chroma_u;
            v_plane[chroma_y * chroma_w + chroma_x] = chroma_v;
        }
    }
    Ok(Yuv420Frame {
        width: even_width,
        height: even_height,
        y: y_plane,
        u: u_plane,
        v: v_plane,
        pts_us: info.pts_us,
        duration_us: info.duration_us,
        color: YuvColor::default(),
    })
}

/// RGBA-aware entry point used by the animation decoders. Fully opaque RGBA
/// frames go straight to the SIMD RGBA converter (no flattening copy); frames
/// with transparency are premultiplied onto black exactly as before.
pub(crate) fn pixels_to_yuv420(
    info: AnimFrameInfo,
    pixels: &[u8],
    channels: usize,
) -> Result<Yuv420Frame, PipelineError> {
    let path = Path::new("animation-pixels-to-yuv420");
    match channels {
        3 => rgb_to_yuv420(info, pixels),
        4 => {
            if pixels.len() != byte_len(info.width, info.height, 4)? {
                return Err(decode_error(path, "RGBA frame buffer has the wrong length"));
            }
            let (even_width, even_height, padded_w, padded_h) =
                even_geometry(path, info.width, info.height)?;
            if info.width == even_width && info.height == even_height && rgba_is_opaque(pixels) {
                return yuv420_simd_frame(info, pixels, 4, padded_w, padded_h);
            }
            let flat = rgba_to_rgb(pixels, 4, info.width, info.height)?;
            rgb_to_yuv420(info, &flat)
        }
        other => Err(decode_error(
            path,
            format!("unsupported animation pixel layout: {other} channels"),
        )),
    }
}

fn nv12_validate_dst(
    path: &Path,
    width: u32,
    height: u32,
    dst: &[u8],
    pitch: usize,
) -> Result<(u32, u32, usize, usize), PipelineError> {
    let (even_width, even_height, padded_w, padded_h) = even_geometry(path, width, height)?;
    if pitch < padded_w {
        return Err(decode_error(
            path,
            format!("NV12 pitch {pitch} is smaller than padded width {padded_w}"),
        ));
    }
    let rows = padded_h
        .checked_add(padded_h / 2)
        .ok_or_else(|| decode_error(path, "NV12 row count overflow"))?;
    let needed = pitch
        .checked_mul(rows)
        .ok_or_else(|| decode_error(path, "NV12 buffer length overflow"))?;
    if dst.len() < needed {
        return Err(decode_error(
            path,
            format!("NV12 buffer is {} bytes, needs {needed}", dst.len()),
        ));
    }
    Ok((even_width, even_height, padded_w, padded_h))
}

/// SIMD conversion of an even-dimension, tightly packed frame into a pitched
/// NV12 destination. `channels` is 3 for RGB8 and 4 for RGBA8.
#[allow(
    clippy::too_many_arguments,
    reason = "source, destination, geometry, pitch and layout are one explicit converter signature"
)]
fn nv12_simd_write(
    path: &Path,
    pixels: &[u8],
    width: u32,
    height: u32,
    dst: &mut [u8],
    pitch: usize,
    channels: usize,
    padded_w: usize,
    padded_h: usize,
) -> Result<(), PipelineError> {
    let uv_base = padded_h
        .checked_mul(pitch)
        .ok_or_else(|| decode_error(path, "NV12 UV offset overflow"))?;
    let y_len = pitch
        .checked_mul(padded_h)
        .ok_or_else(|| decode_error(path, "NV12 luma region overflow"))?;
    let uv_len = pitch
        .checked_mul(padded_h / 2)
        .ok_or_else(|| decode_error(path, "NV12 chroma region overflow"))?;
    let (y_region, uv_region) = dst.split_at_mut(uv_base);
    let mut image = YuvBiPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y_region[..y_len]),
        y_stride: u32::try_from(pitch).map_err(|_| decode_error(path, "NV12 pitch exceeds u32"))?,
        uv_plane: BufferStoreMut::Borrowed(&mut uv_region[..uv_len]),
        uv_stride: u32::try_from(pitch)
            .map_err(|_| decode_error(path, "NV12 pitch exceeds u32"))?,
        width,
        height,
    };
    let stride = packed_stride(padded_w, channels, path)?;
    let converted = if channels == 4 {
        fc_yuv::rgba_to_yuv_nv12(
            &mut image,
            pixels,
            stride,
            SIMD_RANGE,
            SIMD_MATRIX,
            SIMD_MODE,
        )
    } else {
        fc_yuv::rgb_to_yuv_nv12(
            &mut image,
            pixels,
            stride,
            SIMD_RANGE,
            SIMD_MATRIX,
            SIMD_MODE,
        )
    };
    converted.map_err(|err| decode_error(path, format!("SIMD NV12 conversion failed: {err}")))
}

/// Writes tightly packed RGB8 as pitched NV12, padding odd dimensions by
/// replicating edge pixels. Rows beyond `width` are left untouched.
pub(crate) fn write_nv12(
    rgb: &[u8],
    width: u32,
    height: u32,
    dst: &mut [u8],
    pitch: usize,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-write-nv12");
    if rgb.len() != byte_len(width, height, 3)? {
        return Err(decode_error(path, "RGB frame buffer has the wrong length"));
    }
    let (even_width, even_height, padded_w, padded_h) =
        nv12_validate_dst(path, width, height, dst, pitch)?;
    if width == even_width && height == even_height {
        return nv12_simd_write(path, rgb, width, height, dst, pitch, 3, padded_w, padded_h);
    }

    let source_w = usize::try_from(width).map_err(|_| decode_error(path, "width overflow"))?;
    let source_h = usize::try_from(height).map_err(|_| decode_error(path, "height overflow"))?;
    let right = source_w.saturating_sub(1);
    let bottom = source_h.saturating_sub(1);
    let pixel = |sample_x: usize, sample_y: usize| -> (i32, i32, i32) {
        let idx = (sample_y.min(bottom) * source_w + sample_x.min(right)) * 3;
        (
            i32::from(rgb[idx]),
            i32::from(rgb[idx + 1]),
            i32::from(rgb[idx + 2]),
        )
    };
    for row_y in 0..padded_h {
        let base = row_y * pitch;
        for (sample_x, dst_byte) in dst[base..base + padded_w].iter_mut().enumerate() {
            let (red, green, blue) = pixel(sample_x, row_y);
            *dst_byte = rgb_to_yuv_block(red, green, blue).0;
        }
    }
    let uv_base = padded_h * pitch;
    for chroma_y in 0..padded_h / 2 {
        for chroma_x in 0..padded_w / 2 {
            let mut sum_red = 0_i32;
            let mut sum_green = 0_i32;
            let mut sum_blue = 0_i32;
            for block_y in 0..2 {
                for block_x in 0..2 {
                    let (red, green, blue) = pixel(chroma_x * 2 + block_x, chroma_y * 2 + block_y);
                    sum_red = sum_red.saturating_add(red);
                    sum_green = sum_green.saturating_add(green);
                    sum_blue = sum_blue.saturating_add(blue);
                }
            }
            let (_, chroma_u, chroma_v) =
                rgb_to_yuv_block(sum_red / 4, sum_green / 4, sum_blue / 4);
            dst[uv_base + chroma_y * pitch + chroma_x * 2] = chroma_u;
            dst[uv_base + chroma_y * pitch + chroma_x * 2 + 1] = chroma_v;
        }
    }
    Ok(())
}

/// RGBA-aware NV12 entry point used by the animation decoders. Opaque RGBA
/// frames avoid the flattening copy entirely.
pub(crate) fn write_pixels_nv12(
    pixels: &[u8],
    width: u32,
    height: u32,
    dst: &mut [u8],
    pitch: usize,
    channels: usize,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-write-nv12");
    match channels {
        3 => write_nv12(pixels, width, height, dst, pitch),
        4 => {
            if pixels.len() != byte_len(width, height, 4)? {
                return Err(decode_error(path, "RGBA frame buffer has the wrong length"));
            }
            let (even_width, even_height, padded_w, padded_h) =
                nv12_validate_dst(path, width, height, dst, pitch)?;
            if width == even_width && height == even_height && rgba_is_opaque(pixels) {
                return nv12_simd_write(
                    path, pixels, width, height, dst, pitch, 4, padded_w, padded_h,
                );
            }
            let flat = rgba_to_rgb(pixels, 4, width, height)?;
            write_nv12(&flat, width, height, dst, pitch)
        }
        other => Err(decode_error(
            path,
            format!("unsupported animation pixel layout: {other} channels"),
        )),
    }
}

/// Maps the signalled source colour description onto the SIMD converter.
/// Unsupported matrices stay a hard error at the RGB boundary: they are legal
/// on video-to-video paths that never invert the matrix, but cannot be
/// converted to RGB without guessing coefficients.
fn simd_color(color: YuvColor) -> Result<(SimdYuvRange, YuvStandardMatrix), PipelineError> {
    let range = match color.range {
        YuvRange::Limited => SimdYuvRange::Limited,
        YuvRange::Full => SimdYuvRange::Full,
    };
    let matrix = match color.matrix {
        YuvMatrix::Bt601 => YuvStandardMatrix::Bt601,
        YuvMatrix::Bt709 => YuvStandardMatrix::Bt709,
        YuvMatrix::Bt2020 => YuvStandardMatrix::Bt2020,
        YuvMatrix::Unsupported(code) => {
            return Err(decode_error(
                Path::new("animation-nv12-to-rgb8"),
                format!("YUV→RGB conversion for matrix coefficient {code} is not supported"),
            ));
        }
    };
    Ok((range, matrix))
}

/// Inverse conversion of pitched NV12 into packed RGB8 using the source's
/// signalled colour matrix and range into a caller-owned buffer. The buffer is
/// reused across frames so extraction never allocates a fresh RGB image per
/// decoded frame.
pub(crate) fn nv12_to_rgb8_into(
    nv12: &[u8],
    dst: &mut [u8],
    pitch: usize,
    width: u32,
    height: u32,
    color: YuvColor,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-nv12-to-rgb8");
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(decode_error(
            path,
            format!("NV12 requires even, non-zero dimensions; got {width}x{height}"),
        ));
    }
    let frame_w = usize::try_from(width).map_err(|_| decode_error(path, "width overflow"))?;
    let frame_h = usize::try_from(height).map_err(|_| decode_error(path, "height overflow"))?;
    if pitch < frame_w {
        return Err(decode_error(
            path,
            format!("NV12 pitch {pitch} is smaller than width {frame_w}"),
        ));
    }
    let uv_base = frame_h
        .checked_mul(pitch)
        .ok_or_else(|| decode_error(path, "NV12 offset overflow"))?;
    let needed = uv_base
        .checked_add((frame_h / 2) * pitch)
        .ok_or_else(|| decode_error(path, "NV12 buffer length overflow"))?;
    if nv12.len() < needed {
        return Err(decode_error(
            path,
            format!("NV12 buffer is {} bytes, needs {needed}", nv12.len()),
        ));
    }
    let rgb_len = byte_len(width, height, 3)?;
    if dst.len() < rgb_len {
        return Err(decode_error(
            path,
            format!("RGB buffer is {} bytes, needs {rgb_len}", dst.len()),
        ));
    }
    let (range, matrix) = simd_color(color)?;
    let stride = u32::try_from(pitch).map_err(|_| decode_error(path, "NV12 pitch exceeds u32"))?;
    let rgb_stride = u32::try_from(frame_w.saturating_mul(3))
        .map_err(|_| decode_error(path, "RGB row stride exceeds u32"))?;
    let image = YuvBiPlanarImage {
        y_plane: &nv12[..uv_base],
        y_stride: stride,
        uv_plane: &nv12[uv_base..],
        uv_stride: stride,
        width,
        height,
    };
    fc_yuv::yuv_nv12_to_rgb(
        &image,
        &mut dst[..rgb_len],
        rgb_stride,
        range,
        matrix,
        SIMD_MODE,
    )
    .map_err(|err| decode_error(path, format!("SIMD NV12 → RGB conversion failed: {err}")))
}

/// Inverse conversion of pitched NV12 into a freshly allocated packed RGB8.
/// Prefer [`nv12_to_rgb8_into`] on hot paths that can recycle a buffer.
pub(crate) fn nv12_to_rgb8(
    nv12: &[u8],
    pitch: usize,
    width: u32,
    height: u32,
    color: YuvColor,
) -> Result<Vec<u8>, PipelineError> {
    let mut rgb = vec![0_u8; byte_len(width, height, 3)?];
    nv12_to_rgb8_into(nv12, &mut rgb, pitch, width, height, color)?;
    Ok(rgb)
}

// ---------------------------------------------------------------------------
// Metadata demuxers (lightweight packets, no pixel data)
// ---------------------------------------------------------------------------

/// Fast metadata scan of an animated GIF: one track and one packet per frame.
pub(crate) fn demux_gif_metadata(path: &Path) -> Result<ContainerMedia, PipelineError> {
    let mut options = fc_gif::DecodeOptions::new();
    options.skip_frame_decoding(true);
    options.set_memory_limit(fc_gif::MemoryLimit::Bytes(
        NonZeroU64::new(ANIM_MEMORY_LIMIT).unwrap_or(NonZeroU64::MIN),
    ));
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    let mut decoder = options.read_info(BufReader::new(file)).map_err(|err| {
        decode_error(
            path,
            format!("GIF header or frame metadata is invalid: {err}"),
        )
    })?;
    let width = u32::from(decoder.width());
    let height = u32::from(decoder.height());
    if width == 0 || height == 0 {
        return Err(decode_error(path, "GIF canvas has a zero width or height"));
    }
    let even_w = u16::try_from(even_dim(width).unwrap_or(u32::from(u16::MAX))).unwrap_or(u16::MAX);
    let even_h = u16::try_from(even_dim(height).unwrap_or(u32::from(u16::MAX))).unwrap_or(u16::MAX);

    let mut pts_us = 0_i64;
    let mut packets = Vec::new();
    while let Some(info) = decoder
        .next_frame_info()
        .map_err(|err| decode_error(path, format!("GIF frame metadata is invalid: {err}")))?
    {
        // One `ContainerPacket` per frame is retained; without a cap a hostile
        // or pathological file could exhaust memory before decoding starts.
        if packets.len() >= MAX_ANIM_FRAMES {
            return Err(decode_error(
                path,
                "GIF declares more than 1,000,000 frames to buffer safely",
            ));
        }
        let duration = if info.delay == 0 {
            100_000_u64
        } else {
            u64::from(info.delay) * 10_000
        };
        packets.push(ContainerPacket {
            track: 0,
            pts: pts_us,
            dts: pts_us,
            duration,
            keyframe: true,
            data: Vec::new(),
        });
        pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));
    }
    if packets.is_empty() {
        return Err(decode_error(path, "GIF contains no frames"));
    }
    Ok(ContainerMedia {
        tracks: vec![ContainerTrack {
            codec: fastconv_domain::VideoCodec::Gif,
            width: Some(even_w),
            height: Some(even_h),
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        }],
        packets,
    })
}

fn le_u32_at(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?))
}

fn le_u24_at(bytes: &[u8]) -> Option<u32> {
    let raw = bytes.get(..3)?;
    Some(u32::from(raw[0]) | (u32::from(raw[1]) << 8) | (u32::from(raw[2]) << 16))
}

fn read_at(path: &Path, file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), PipelineError> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|source| io_error(path, source))?;
    file.read_exact(buf)
        .map_err(|source| io_error(path, source))?;
    Ok(())
}

#[derive(Default)]
struct WebpScan {
    still: Option<(u32, u32)>,
    extended: Option<(bool, u32, u32)>,
    animated: bool,
    durations: Vec<u64>,
}

/// Visits top-level RIFF chunks with only fixed-size reads and seeks.
fn scan_webp_chunks(
    path: &Path,
    file: &mut File,
    riff_end: u64,
) -> Result<WebpScan, PipelineError> {
    let mut scan = WebpScan::default();
    let mut pos = 12_u64;
    while pos.saturating_add(8) <= riff_end {
        let mut header = [0_u8; 8];
        read_at(path, file, pos, &mut header)?;
        let id = [header[0], header[1], header[2], header[3]];
        let size = u64::from(
            le_u32_at(&header[4..])
                .ok_or_else(|| decode_error(path, "WebP chunk size is truncated"))?,
        );
        let payload_start = pos.saturating_add(8);
        let payload_end = payload_start
            .checked_add(size)
            .ok_or_else(|| decode_error(path, "WebP chunk size overflows"))?;
        if payload_end > riff_end {
            return Err(decode_error(path, "WebP RIFF chunk is truncated"));
        }
        match &id {
            b"VP8 " if scan.still.is_none() => {
                let mut prefix = [0_u8; 10];
                if size < 10 {
                    return Err(decode_error(path, "WebP VP8 chunk is truncated"));
                }
                read_at(path, file, payload_start, &mut prefix)?;
                scan.still = Some(parse_vp8_dimensions(&prefix).ok_or_else(|| {
                    decode_error(path, "WebP VP8 bitstream has invalid dimensions")
                })?);
            }
            b"VP8L" if scan.still.is_none() => {
                let mut prefix = [0_u8; 5];
                if size < 5 {
                    return Err(decode_error(path, "WebP VP8L chunk is truncated"));
                }
                read_at(path, file, payload_start, &mut prefix)?;
                scan.still = Some(parse_vp8l_dimensions(&prefix).ok_or_else(|| {
                    decode_error(path, "WebP VP8L bitstream has invalid dimensions")
                })?);
            }
            b"VP8X" if scan.extended.is_none() => {
                let mut prefix = [0_u8; 10];
                if size < 10 {
                    return Err(decode_error(path, "WebP VP8X chunk is truncated"));
                }
                read_at(path, file, payload_start, &mut prefix)?;
                let width = le_u24_at(&prefix[4..7])
                    .ok_or_else(|| decode_error(path, "WebP VP8X width is truncated"))?
                    .saturating_add(1);
                let height = le_u24_at(&prefix[7..10])
                    .ok_or_else(|| decode_error(path, "WebP VP8X height is truncated"))?
                    .saturating_add(1);
                scan.extended = Some((prefix[0] & 0x02 != 0, width, height));
            }
            b"ANIM" => {
                if size < 6 {
                    return Err(decode_error(
                        path,
                        "WebP ANIM chunk is shorter than six bytes",
                    ));
                }
                scan.animated = true;
            }
            b"ANMF" => {
                let mut duration = [0_u8; 3];
                if size < 16 {
                    return Err(decode_error(path, "WebP ANMF chunk is too short"));
                }
                // Bound the retained frame metadata like the GIF and APNG paths.
                if scan.durations.len() >= MAX_ANIM_FRAMES {
                    return Err(decode_error(
                        path,
                        "WebP declares more than 1,000,000 frames to buffer safely",
                    ));
                }
                read_at(path, file, payload_start.saturating_add(12), &mut duration)?;
                let ms = le_u24_at(&duration)
                    .ok_or_else(|| decode_error(path, "WebP ANMF duration is truncated"))?;
                if !anmf_has_bitstream(path, file, payload_start, payload_end)? {
                    return Err(decode_error(
                        path,
                        "WebP ANMF has no nested VP8 or VP8L bitstream",
                    ));
                }
                // A 24-bit millisecond value overflows u32 when scaled to microseconds.
                let duration_us = if ms == 0 {
                    100_000
                } else {
                    u64::from(ms).saturating_mul(1_000)
                };
                scan.durations.push(duration_us);
            }
            _ => {}
        }
        let padded_end = payload_end.saturating_add(size & 1);
        if padded_end > riff_end {
            return Err(decode_error(path, "WebP RIFF chunk padding is truncated"));
        }
        pos = padded_end;
    }
    Ok(scan)
}

/// Mirrors the probe's RFC 9649 check so directly decoded files cannot smuggle
/// an ANMF without a nested image bitstream past the boundary validation.
fn anmf_has_bitstream(
    path: &Path,
    file: &mut File,
    payload_start: u64,
    payload_end: u64,
) -> Result<bool, PipelineError> {
    let mut pos = payload_start.saturating_add(16);
    while pos.saturating_add(8) <= payload_end {
        let mut header = [0_u8; 8];
        read_at(path, file, pos, &mut header)?;
        let id = [header[0], header[1], header[2], header[3]];
        let size = u64::from(
            le_u32_at(&header[4..])
                .ok_or_else(|| decode_error(path, "WebP ANMF subchunk size truncated"))?,
        );
        let start = pos.saturating_add(8);
        let end = start
            .checked_add(size)
            .ok_or_else(|| decode_error(path, "WebP ANMF subchunk size overflows"))?;
        if end > payload_end {
            return Err(decode_error(path, "WebP ANMF subchunk is truncated"));
        }
        let padded = end
            .checked_add(size & 1)
            .ok_or_else(|| decode_error(path, "WebP ANMF subchunk padding overflows"))?;
        if padded > payload_end {
            return Err(decode_error(
                path,
                "WebP ANMF subchunk padding is truncated",
            ));
        }
        if (id == *b"VP8 " || id == *b"VP8L") && size > 0 {
            return Ok(true);
        }
        pos = padded;
    }
    Ok(false)
}

/// Seek-based RIFF/WEBP walk: only fixed-size chunk headers are read and ANMF
/// payloads are skipped, so RAM use is O(1) for arbitrarily large animations.
pub(crate) fn demux_webp_metadata(path: &Path) -> Result<ContainerMedia, PipelineError> {
    let mut file = File::open(path).map_err(|source| io_error(path, source))?;
    let file_len = file
        .metadata()
        .map_err(|source| io_error(path, source))?
        .len();
    let mut signature = [0_u8; 12];
    read_at(path, &mut file, 0, &mut signature)?;
    if &signature[..4] != b"RIFF" || &signature[8..12] != b"WEBP" {
        return Err(decode_error(path, "truncated RIFF/WEBP header"));
    }
    let declared = u64::from(
        le_u32_at(&signature[4..8])
            .ok_or_else(|| decode_error(path, "WebP RIFF size is missing"))?,
    );
    let riff_end = 8_u64
        .checked_add(declared)
        .ok_or_else(|| decode_error(path, "WebP RIFF size overflows"))?;
    if declared < 4 || riff_end > file_len {
        return Err(decode_error(
            path,
            "WebP RIFF size extends past the end of the file",
        ));
    }

    let scan = scan_webp_chunks(path, &mut file, riff_end)?;
    let (width, height) = match scan.extended {
        Some((true, width, height)) => {
            if !scan.animated || scan.durations.is_empty() {
                return Err(decode_error(
                    path,
                    "animated WebP is missing ANIM or ANMF chunks",
                ));
            }
            (width, height)
        }
        Some((false, width, height)) => {
            if scan.still.is_none() {
                return Err(decode_error(
                    path,
                    "extended WebP has no VP8 or VP8L image chunk",
                ));
            }
            (width, height)
        }
        None => scan
            .still
            .ok_or_else(|| decode_error(path, "WebP has no VP8, VP8L, or VP8X chunk"))?,
    };
    if width == 0 || height == 0 {
        return Err(decode_error(path, "WebP canvas has a zero width or height"));
    }
    let even_w = u16::try_from(even_dim(width).unwrap_or(0xFFFF_FFFF)).unwrap_or(u16::MAX);
    let even_h = u16::try_from(even_dim(height).unwrap_or(0xFFFF_FFFF)).unwrap_or(u16::MAX);

    let mut durations = scan.durations;
    if durations.is_empty() {
        durations.push(100_000);
    }
    let mut packets = Vec::with_capacity(durations.len());
    let mut pts_us = 0_i64;
    for duration in durations {
        packets.push(ContainerPacket {
            track: 0,
            pts: pts_us,
            dts: pts_us,
            duration,
            keyframe: true,
            data: Vec::new(),
        });
        pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));
    }

    Ok(ContainerMedia {
        tracks: vec![ContainerTrack {
            codec: fastconv_domain::VideoCodec::Webp,
            width: Some(even_w),
            height: Some(even_h),
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        }],
        packets,
    })
}

/// Lightweight APNG metadata scan. `next_frame_info` advances over the
/// previous frame's `IDAT`/`fdAT` payload with no output buffer, so the `png`
/// decoder skips inflation instead of decompressing pixels twice (once here,
/// once in the real conversion pass). No full-frame scratch buffer is needed.
pub(crate) fn demux_apng_metadata(path: &Path) -> Result<ContainerMedia, PipelineError> {
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    // `png` silently drops ancillary chunks with a bad CRC by default, and
    // `fdAT` is ancillary. APNG durations must describe an intact chunk stream,
    // so require ancillary CRCs to match instead of tolerating corruption.
    let mut options = PngDecodeOptions::default();
    options.set_skip_ancillary_crc_failures(false);
    let mut decoder = PngDecoder::new_with_options(BufReader::new(file), options);
    decoder.set_transformations(PngTransformations::EXPAND | PngTransformations::STRIP_16);
    decoder.set_limits(png_limits());
    let mut reader = decoder
        .read_info()
        .map_err(|err| decode_error(path, format!("PNG header is invalid: {err}")))?;
    let width = reader.info().width;
    let height = reader.info().height;
    if width == 0 || height == 0 {
        return Err(decode_error(path, "PNG canvas has a zero width or height"));
    }
    let frame_len = reader
        .output_buffer_size()
        .ok_or_else(|| decode_error(path, "PNG frame buffer size overflows"))?;
    if u64::try_from(frame_len).unwrap_or(u64::MAX) > ANIM_MEMORY_LIMIT {
        return Err(decode_error(
            path,
            "PNG frame exceeds the animation memory limit",
        ));
    }
    let mut durations = Vec::new();
    if let Some(animation) = reader.info().animation_control().copied() {
        if animation.num_frames == 0 {
            return Err(decode_error(path, "APNG declares zero frames"));
        }
        let num_frames = usize::try_from(animation.num_frames).unwrap_or(usize::MAX);
        if num_frames > MAX_ANIM_FRAMES {
            return Err(decode_error(
                path,
                "APNG declares too many frames to buffer safely",
            ));
        }
        durations.reserve(num_frames);
        // Per W3C APNG, an `IDAT` without a preceding `fcTL` is a fallback
        // still image, not part of the animation. The first `next_frame_info`
        // skips its payload and returns the first animation frame's control;
        // a frame control read by `read_info` belongs to frame zero when an
        // `fcTL` precedes `IDAT`. The fallback never gets a duration entry.
        let first = reader.info().frame_control().is_some();
        for index in 0..num_frames {
            let control = if index == 0 && first {
                *reader
                    .info()
                    .frame_control()
                    .ok_or_else(|| decode_error(path, "APNG frame control is missing"))?
            } else {
                *reader.next_frame_info().map_err(|err| {
                    decode_error(path, format!("APNG frame control is invalid: {err}"))
                })?
            };
            durations.push(apng_duration_us(&control));
        }
    } else {
        durations.push(100_000);
    }
    // Walk to IEND so the skipped `IDAT`/`fdAT` payloads and the trailing IEND
    // are CRC-verified without inflating pixels. Strict ancillary CRC checking
    // was enabled above, so a bad `fdAT` CRC surfaces as `decode_error` during
    // the scan (from `finish()` for the final frame) instead of being silently
    // dropped while durations are collected.
    reader
        .finish()
        .map_err(|err| decode_error(path, format!("PNG frame is invalid: {err}")))?;
    if durations.is_empty() {
        return Err(decode_error(path, "PNG contains no frames"));
    }
    Ok(animation_media(
        width,
        height,
        fastconv_domain::VideoCodec::Apng,
        &durations,
    ))
}

/// Lightweight animated-JXL metadata scan. `scan_frames_only` parses frame
/// headers and never allocates decoded pixels.
#[cfg(feature = "img-jxl")]
pub(crate) fn demux_jxl_metadata(path: &Path) -> Result<ContainerMedia, PipelineError> {
    let bytes = read_bounded_animation_file(path, ANIM_MEMORY_LIMIT)?;
    let mut input = bytes.as_slice();
    let mut options = JxlDecoderOptions::default();
    options.sample_limit = Some(usize::try_from(ANIM_MEMORY_LIMIT).unwrap_or(usize::MAX));
    options.scan_frames_only = true;
    let mut decoder = JxlDecoder::new(options);
    let mut basic = None;
    loop {
        match decoder.process(&mut input, None, None) {
            Ok(JxlEvent::BasicInfo) => basic = decoder.basic_info().cloned(),
            Ok(JxlEvent::NeedMoreInput { .. }) => {
                if input.is_empty() {
                    return Err(decode_error(path, "truncated JPEG XL stream"));
                }
            }
            Ok(JxlEvent::Complete) => break,
            Ok(JxlEvent::FrameHeader | JxlEvent::FrameComplete { .. }) => {}
            Err(err) => {
                return Err(decode_error(path, format!("invalid JPEG XL stream: {err}")));
            }
        }
        // The scan retains one record per visible frame. Bound that retention
        // *during* the scan: checking only afterwards would already have kept
        // the records of an untrusted file with millions of small frames.
        if decoder.scanned_frames().len() > MAX_ANIM_FRAMES {
            return Err(decode_error(
                path,
                "animated JPEG XL declares more than 1,000,000 frames to buffer safely",
            ));
        }
    }
    let basic =
        basic.ok_or_else(|| decode_error(path, "JPEG XL has no basic image information"))?;
    let (raw_width, raw_height) = basic.size;
    if raw_width == 0 || raw_height == 0 {
        return Err(decode_error(
            path,
            "JPEG XL canvas has a zero width or height",
        ));
    }
    let width = u32::try_from(raw_width)
        .map_err(|_| decode_error(path, format!("JPEG XL width {raw_width} is too large")))?;
    let height = u32::try_from(raw_height)
        .map_err(|_| decode_error(path, format!("JPEG XL height {raw_height} is too large")))?;
    let mut durations = Vec::new();
    if basic.animation.is_some() {
        let frames = decoder.scanned_frames();
        if frames.is_empty() {
            return Err(decode_error(path, "animated JPEG XL has no visible frames"));
        }
        // The scan loop already rejected anything above MAX_ANIM_FRAMES.
        durations.reserve(frames.len());
        for frame in frames {
            durations.push(jxl_duration_us(frame.duration_ms));
        }
    } else {
        durations.push(100_000);
    }
    Ok(animation_media(
        width,
        height,
        fastconv_domain::VideoCodec::Jxl,
        &durations,
    ))
}

pub(crate) fn animation_media(
    width: u32,
    height: u32,
    codec: fastconv_domain::VideoCodec,
    durations: &[u64],
) -> ContainerMedia {
    let even_w = u16::try_from(even_dim(width).unwrap_or(0xFFFF_FFFF)).unwrap_or(u16::MAX);
    let even_h = u16::try_from(even_dim(height).unwrap_or(0xFFFF_FFFF)).unwrap_or(u16::MAX);
    let mut pts_us = 0_i64;
    let mut packets = Vec::with_capacity(durations.len());
    for &duration in durations {
        packets.push(ContainerPacket {
            track: 0,
            pts: pts_us,
            dts: pts_us,
            duration,
            keyframe: true,
            data: Vec::new(),
        });
        pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));
    }
    ContainerMedia {
        tracks: vec![ContainerTrack {
            codec,
            width: Some(even_w),
            height: Some(even_h),
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        }],
        packets,
    }
}

fn png_limits() -> PngLimits {
    PngLimits {
        bytes: usize::try_from(ANIM_MEMORY_LIMIT).unwrap_or(usize::MAX),
    }
}

/// W3C APNG delay: a zero denominator means hundredths of a second. A zero
/// numerator asks for the fastest possible display; like GIF/WebP we clamp it
/// to 100 ms so timing stays well defined.
fn apng_duration_us(control: &fc_png::FrameControl) -> u64 {
    let denominator = if control.delay_den == 0 {
        100_u64
    } else {
        u64::from(control.delay_den)
    };
    if control.delay_num == 0 {
        100_000_u64
    } else {
        (u64::from(control.delay_num) * 1_000_000 / denominator).max(1_000)
    }
}

/// libjxl frame durations are milliseconds (or None for still images). Clamp
/// non-finite and zero values to the same 100 ms default as GIF/WebP.
// libjxl hands us an f64; after the finite/range guard the cast is defined and
// far simpler than a fixed-point reimplementation of its tick conversion.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the finite/range guard makes the f64-to-u64 cast defined"
)]
#[cfg(feature = "img-jxl")]
fn jxl_duration_us(ms: f64) -> u64 {
    if !ms.is_finite() || ms <= 0.0 {
        return 100_000;
    }
    let us = ms.mul_add(1_000.0, 0.5);
    if us >= 18_446_744_073_709_551_616.0 {
        u64::MAX
    } else {
        (us as u64).max(1_000)
    }
}

fn parse_vp8_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.get(3..6)? != [0x9D, 0x01, 0x2A] {
        return None;
    }
    let width = u32::from(le_u16_at(payload.get(6..8)?)?) & 0x3FFF;
    let height = u32::from(le_u16_at(payload.get(8..10)?)?) & 0x3FFF;
    (width > 0 && height > 0).then_some((width, height))
}

fn parse_vp8l_dimensions(payload: &[u8]) -> Option<(u32, u32)> {
    if *payload.first()? != 0x2F {
        return None;
    }
    let packed = le_u32_at(payload.get(1..5)?)?;
    let width = (packed & 0x3FFF).saturating_add(1);
    let height = ((packed >> 14) & 0x3FFF).saturating_add(1);
    Some((width, height))
}

fn le_u16_at(bytes: &[u8]) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?))
}

// ---------------------------------------------------------------------------
// Animated GIF decoding
// ---------------------------------------------------------------------------

fn fill_rgba_to_rgb(
    src: &[u8],
    bpp: usize,
    width: u32,
    height: u32,
    out: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    if src.len() != byte_len(width, height, bpp)? {
        return Err(decode_error(
            Path::new("animation-rgba-to-rgb"),
            "decoded frame buffer has the wrong length",
        ));
    }
    let rgb_len = byte_len(width, height, 3)?;
    out.clear();
    out.resize(rgb_len, 0);
    if bpp == 3 {
        out.copy_from_slice(src);
        return Ok(());
    }
    for (dst, px) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<4>().0.iter())
    {
        let alpha = u32::from(px[3]);
        dst[0] = clamp_u8(i32::try_from((u32::from(px[0]) * alpha + 127) / 255).unwrap_or(255));
        dst[1] = clamp_u8(i32::try_from((u32::from(px[1]) * alpha + 127) / 255).unwrap_or(255));
        dst[2] = clamp_u8(i32::try_from((u32::from(px[2]) * alpha + 127) / 255).unwrap_or(255));
    }
    Ok(())
}

pub(crate) fn rgba_to_rgb(
    src: &[u8],
    bpp: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, PipelineError> {
    let rgb_len = byte_len(width, height, 3)?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(rgb_len).map_err(|_| {
        decode_error(
            Path::new("animation-rgba-to-rgb"),
            "RGB buffer allocation failed",
        )
    })?;
    fill_rgba_to_rgb(src, bpp, width, height, &mut rgb)?;
    Ok(rgb)
}

fn fill_rgb_to_rgba(
    src: &[u8],
    width: u32,
    height: u32,
    out: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    if src.len() != byte_len(width, height, 3)? {
        return Err(decode_error(
            Path::new("animation-rgb-to-rgba"),
            "decoded frame buffer has the wrong length",
        ));
    }
    let rgba_len = byte_len(width, height, 4)?;
    out.clear();
    out.resize(rgba_len, 0);
    for (dst, px) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<3>().0.iter())
    {
        dst[..3].copy_from_slice(px);
        dst[3] = 255;
    }
    Ok(())
}

/// Expands flattened RGB into RGBA with fully opaque alpha, so an animation
/// source without transparency still has a well-defined pixel layout.
pub(crate) fn rgb_to_rgba(src: &[u8], width: u32, height: u32) -> Result<Vec<u8>, PipelineError> {
    let rgba_len = byte_len(width, height, 4)?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(rgba_len).map_err(|_| {
        decode_error(
            Path::new("animation-rgb-to-rgba"),
            "RGBA buffer allocation failed",
        )
    })?;
    fill_rgb_to_rgba(src, width, height, &mut rgba)?;
    Ok(rgba)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnimPixelMode {
    FlattenedRgb,
    AlwaysRgba,
    /// Preserves the decoder's native channel count (RGB8 when opaque, RGBA8
    /// when alpha is present) without allocating a temporary expansion buffer.
    Native,
}

fn save_gif_previous_canvas(
    path: &Path,
    canvas: &[u8],
    canvas_memory_limit: u64,
    saved: &mut Option<Vec<u8>>,
) -> Result<(), PipelineError> {
    let two_canvases = u64::try_from(canvas.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(2);
    if two_canvases > canvas_memory_limit {
        return Err(decode_error(
            path,
            format!(
                "GIF previous-frame canvas backup ({two_canvases} bytes) exceeds the {canvas_memory_limit}-byte memory limit"
            ),
        ));
    }
    match saved {
        Some(buf) if buf.len() == canvas.len() => buf.copy_from_slice(canvas),
        slot => *slot = Some(canvas.to_vec()),
    }
    Ok(())
}

fn composite_gif_frame(
    canvas: &mut [u8],
    canvas_dims: (usize, usize),
    frame_buf: &[u8],
    rect: (usize, usize, usize, usize),
) {
    let (canvas_w, canvas_h) = canvas_dims;
    let (left, top, fw, fh) = rect;
    let x0 = left.min(canvas_w);
    let y0 = top.min(canvas_h);
    let x1 = left.saturating_add(fw).min(canvas_w);
    let y1 = top.saturating_add(fh).min(canvas_h);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    for y in y0..y1 {
        let sy = y - top;
        for x in x0..x1 {
            let sx = x - left;
            let src_idx = (sy * fw + sx) * 4;
            let Some(src) = frame_buf.get(src_idx..src_idx + 4) else {
                continue;
            };
            if src[3] == 0 {
                continue;
            }
            let dst_idx = (y * canvas_w + x) * 4;
            canvas[dst_idx..dst_idx + 4].copy_from_slice(src);
        }
    }
}

type GifFrameFill<'a> = dyn FnMut(&mut [u8]) -> Result<(), PipelineError> + 'a;

/// Composites every GIF frame onto an RGBA canvas and streams either packed
/// RGB8 (flattened) or RGBA8 (transparency preserved).
///
/// Decodes each sub-frame directly into a buffer supplied by `with_frame_buf`
/// via `next_frame_info` + `read_into_buffer`, so `fc_gif::Decoder` never retains
/// an unbudgeted internal `frame.buffer` allocation.
fn gif_streaming_pixels_impl<W, F>(
    path: &Path,
    mode: AnimPixelMode,
    canvas_memory_limit: u64,
    mut with_frame_buf: W,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    W: FnMut(usize, usize, bool, &mut GifFrameFill<'_>) -> Result<(), PipelineError>,
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let preserve_alpha = mode != AnimPixelMode::FlattenedRgb;
    let decoder_limit = ANIM_MEMORY_LIMIT.min(canvas_memory_limit.max(1));
    let mut options = fc_gif::DecodeOptions::new();
    options.set_color_output(fc_gif::ColorOutput::RGBA);
    options.set_memory_limit(fc_gif::MemoryLimit::Bytes(
        NonZeroU64::new(decoder_limit).unwrap_or(NonZeroU64::MIN),
    ));
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    let mut decoder = options
        .read_info(BufReader::new(file))
        .map_err(|err| decode_error(path, format!("GIF header is invalid: {err}")))?;
    let width = usize::from(decoder.width());
    let height = usize::from(decoder.height());
    let anim_w = u32::from(decoder.width());
    let anim_h = u32::from(decoder.height());
    if width == 0 || height == 0 {
        return Err(decode_error(path, "GIF canvas has a zero width or height"));
    }
    let canvas_len = byte_len(anim_w, anim_h, 4)?;
    // A hostile logical screen (e.g. 65535x65535) must fail before the RGBA
    // canvas is requested from the allocator.
    if u64::try_from(canvas_len).unwrap_or(u64::MAX) > canvas_memory_limit {
        return Err(decode_error(
            path,
            format!(
                "GIF canvas ({canvas_len} bytes) exceeds the {canvas_memory_limit}-byte memory limit"
            ),
        ));
    }
    let mut canvas = vec![0_u8; canvas_len];
    let mut pts_us = 0_i64;
    let mut saved: Option<Vec<u8>> = None;

    while let Some(frame_info) = decoder
        .next_frame_info()
        .map_err(|err| decode_error(path, format!("GIF frame is invalid: {err}")))?
    {
        let disposal = frame_info.dispose;
        let rect = (
            usize::from(frame_info.left),
            usize::from(frame_info.top),
            usize::from(frame_info.width),
            usize::from(frame_info.height),
        );
        let delay = frame_info.delay;
        let frame_buf_len = byte_len(u32::from(frame_info.width), u32::from(frame_info.height), 4)?;
        // `read_into_buffer_with_scratch` needs one index byte per pixel next
        // to the RGBA output; charge both to the pool so its aggregate budget
        // covers every decoder allocation for the frame.
        let index_buf_len = byte_len(u32::from(frame_info.width), u32::from(frame_info.height), 1)?;
        let pooled_frame_len = frame_buf_len.checked_add(index_buf_len).ok_or_else(|| {
            PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: "GIF frame buffer size overflows usize".to_owned(),
            }
        })?;

        // `needs_backup` tells the caller to charge a second canvas only for
        // `Previous` disposal, since only those frames retain a backup.
        with_frame_buf(
            canvas_len,
            pooled_frame_len,
            disposal == fc_gif::DisposalMethod::Previous,
            &mut |frame_buf| {
                // The backup is allocated only after the pool admitted the 2x
                // canvas hold for `Previous` frames, so it never escapes the
                // aggregate budget; it must still precede the composite.
                if disposal == fc_gif::DisposalMethod::Previous {
                    save_gif_previous_canvas(path, &canvas, canvas_memory_limit, &mut saved)?;
                }
                let (rgba, indices) = frame_buf.split_at_mut(frame_buf_len);
                decoder
                    .read_into_buffer_with_scratch(rgba, indices)
                    .map_err(|err| decode_error(path, format!("GIF frame is invalid: {err}")))?;
                composite_gif_frame(&mut canvas, (width, height), rgba, rect);
                Ok(())
            },
        )?;

        let duration = if delay == 0 {
            100_000_u64
        } else {
            u64::from(delay) * 10_000
        };
        if preserve_alpha {
            let info = AnimFrameInfo {
                width: anim_w,
                height: anim_h,
                pts_us,
                duration_us: duration,
                channels: 4,
            };
            on_frame(info, &canvas)?;
        } else {
            let rgb = rgba_to_rgb(&canvas, 4, anim_w, anim_h)?;
            let info = AnimFrameInfo {
                width: anim_w,
                height: anim_h,
                pts_us,
                duration_us: duration,
                channels: 3,
            };
            on_frame(info, &rgb)?;
        }
        pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));

        apply_gif_disposal(&mut canvas, width, rect, disposal, &mut saved);
    }
    Ok(())
}

fn apply_gif_disposal(
    canvas: &mut Vec<u8>,
    width: usize,
    rect: (usize, usize, usize, usize),
    disposal: fc_gif::DisposalMethod,
    saved: &mut Option<Vec<u8>>,
) {
    let (left, top, fw, fh) = rect;
    let height = canvas.len() / 4 / width;
    let x0 = left.min(width);
    let y0 = top.min(height);
    let x1 = left.saturating_add(fw).min(width);
    let y1 = top.saturating_add(fh).min(height);
    match disposal {
        fc_gif::DisposalMethod::Background => {
            for y in y0..y1 {
                let start = (y * width + x0) * 4;
                let end = (y * width + x1) * 4;
                canvas[start..end].fill(0);
            }
        }
        fc_gif::DisposalMethod::Previous => {
            if let Some(previous) = saved.take() {
                *canvas = previous;
            }
        }
        fc_gif::DisposalMethod::Keep | fc_gif::DisposalMethod::Any => {}
    }
}

fn default_gif_frame_buf(
    path: &Path,
) -> impl FnMut(usize, usize, bool, &mut GifFrameFill<'_>) -> Result<(), PipelineError> + '_ {
    let mut scratch = Vec::new();
    move |_canvas_len, frame_buf_len, _needs_backup, fill| {
        if u64::try_from(frame_buf_len).unwrap_or(u64::MAX) > ANIM_MEMORY_LIMIT {
            return Err(decode_error(
                path,
                format!(
                    "GIF frame buffer ({frame_buf_len} bytes) exceeds the {ANIM_MEMORY_LIMIT}-byte memory limit"
                ),
            ));
        }
        scratch.clear();
        if scratch.capacity() < frame_buf_len {
            scratch
                .try_reserve_exact(frame_buf_len)
                .map_err(|_| decode_error(path, "GIF frame buffer allocation failed"))?;
        }
        scratch.resize(frame_buf_len, 0);
        fill(scratch.as_mut_slice())
    }
}

/// Composites GIF frames and streams flattened RGB8 for non-animation outputs.
#[cfg(test)]
pub(crate) fn decode_gif_frames_streaming_rgb<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    gif_streaming_pixels_impl(
        path,
        AnimPixelMode::FlattenedRgb,
        ANIM_MEMORY_LIMIT,
        default_gif_frame_buf(path),
        on_frame,
    )
}

/// Composites GIF frames and streams RGBA8, preserving the one-bit GIF mask.
pub(crate) fn decode_gif_frames_streaming_pixels<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    gif_streaming_pixels_impl(
        path,
        AnimPixelMode::AlwaysRgba,
        ANIM_MEMORY_LIMIT,
        default_gif_frame_buf(path),
        on_frame,
    )
}

/// `ControlFlow`-returning GIF variant: `Break` stops compositing immediately.
/// `max_canvas_bytes` caps canvas allocations upfront, and `with_frame_buf`
/// supplies the temporary sub-frame decode buffer from the caller's pool so
/// every raw pixel allocation stays under one aggregate budget.
pub(crate) fn decode_gif_frames_streaming_pixels_ctrl<W, F>(
    path: &Path,
    max_canvas_bytes: usize,
    with_frame_buf: W,
    mut on_frame: F,
) -> Result<ControlFlow<()>, PipelineError>
where
    W: FnMut(usize, usize, bool, &mut GifFrameFill<'_>) -> Result<(), PipelineError>,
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
    let limit = u64::try_from(max_canvas_bytes)
        .unwrap_or(u64::MAX)
        .min(ANIM_MEMORY_LIMIT);
    match gif_streaming_pixels_impl(
        path,
        AnimPixelMode::AlwaysRgba,
        limit,
        with_frame_buf,
        wrapped,
    ) {
        Ok(()) => Ok(ControlFlow::Continue(())),
        Err(PipelineError::DecodeFailed { reason, .. })
            if stopped && reason == FRAMES_EARLY_STOP =>
        {
            Ok(ControlFlow::Break(()))
        }
        Err(err) => Err(err),
    }
}

/// Streams GIF frames directly into a caller-supplied pitched NV12 buffer.
pub(crate) fn decode_gif_frames_streaming_nv12<F>(
    path: &Path,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(
        AnimFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    decode_gif_frames_streaming_pixels(path, |info, pixels| {
        let padded_width =
            even_dim(info.width).ok_or_else(|| decode_error(path, "GIF width overflow"))?;
        let padded_height =
            even_dim(info.height).ok_or_else(|| decode_error(path, "GIF height overflow"))?;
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
    })
}

/// Decodes all GIF frames into display-ordered planar YUV420 frames.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn decode_gif_frames_yuv420(
    path: &Path,
    max_decoded_bytes: u64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let mut frames = Vec::new();
    let mut used = 0_u64;
    decode_gif_frames_streaming_pixels(path, |info, pixels| {
        let channels = usize::from(info.channels);
        let frame = pixels_to_yuv420(info, pixels, channels)?;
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
                format!("decoded GIF exceeds the {max_decoded_bytes}-byte budget"),
            ));
        }
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

// ---------------------------------------------------------------------------
// Animated WebP decoding
// ---------------------------------------------------------------------------

/// One bounded-growth pass for [`read_bounded_animation_file`].
fn read_animation_pass(
    file: &mut File,
    bytes: &mut Vec<u8>,
    max_read: usize,
    soft_hint: usize,
    path: &Path,
) -> Result<(), PipelineError> {
    const READ_STEP: usize = 8 * 1024;
    const GROWTH_CAP: usize = 1024 * 1024;
    let mut scratch = [0_u8; READ_STEP];
    while bytes.len() < max_read {
        let want = (max_read - bytes.len()).min(scratch.len());
        // `Read` may return `Interrupted`; retry it without touching the
        // buffer or counters, like the previous `read_to_end` path did.
        let read = loop {
            match file.read(&mut scratch[..want]) {
                Ok(n) => break n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(source) => return Err(io_error(path, source)),
            }
        };
        if read == 0 {
            break;
        }
        let new_len = bytes
            .len()
            .checked_add(read)
            .ok_or_else(|| decode_error(path, "animation input size overflow"))?;
        if new_len > bytes.capacity() {
            let grown = if bytes.capacity() < 64 * 1024 {
                64 * 1024
            } else if bytes.capacity() < GROWTH_CAP {
                bytes.capacity().saturating_mul(2)
            } else {
                bytes.capacity().saturating_add(GROWTH_CAP)
            };
            let target = if new_len <= soft_hint {
                new_len.max(grown.min(soft_hint))
            } else {
                new_len.max(grown)
            }
            .min(max_read);
            bytes
                .try_reserve_exact(target - bytes.len())
                .map_err(|_| decode_error(path, "animation input buffer allocation failed"))?;
            if bytes.capacity() > max_read {
                return Err(decode_error(
                    path,
                    "animation input buffer capacity exceeds the read limit",
                ));
            }
        }
        bytes.extend_from_slice(&scratch[..read]);
    }
    Ok(())
}

/// Reads a WebP from one open handle, capped at `limit + 1` bytes. Reading one
/// extra byte closes the metadata/read TOCTOU window: the decoder receives
/// exactly the bytes that were checked against the memory limit.
///
/// When the first pass used an inaccurate hint (zero or stale metadata), its
/// 1 MiB growth steps can leave unused capacity that would make caller
/// admission reject an input whose length plus working set fits. That slack
/// is eliminated here: if the file still matches the `(len, mtime)`
/// fingerprint captured at open, the slacked buffer is dropped and re-read
/// with the exact length as the terminal hint; a changed fingerprint keeps
/// the first-pass bytes, and a length change during the re-read is an error.
pub(crate) fn read_bounded_animation_file(
    path: &Path,
    limit: u64,
) -> Result<Vec<u8>, PipelineError> {
    read_bounded_animation_file_impl(path, limit, false)
}

/// [`read_bounded_animation_file`] with exact-capacity slack recovery: the
/// second, exact-length pass described there. Only the WebP streaming
/// admission charges retained capacity against a working set small enough
/// for growth slack to matter, so only it opts in; every other consumer
/// keeps the merge-base first-capture semantics.
pub(crate) fn read_bounded_animation_file_exact(
    path: &Path,
    limit: u64,
) -> Result<Vec<u8>, PipelineError> {
    read_bounded_animation_file_impl(path, limit, true)
}

fn read_bounded_animation_file_impl(
    path: &Path,
    limit: u64,
    recover_exact_capacity: bool,
) -> Result<Vec<u8>, PipelineError> {
    let mut file = File::open(path).map_err(|source| io_error(path, source))?;
    let fingerprint = file.metadata().map(|m| (m.len(), m.modified().ok())).ok();
    let file_len = fingerprint.as_ref().map_or(0, |(len, _)| *len);
    let max_read = usize::try_from(limit.saturating_add(1)).unwrap_or(usize::MAX);
    let soft_hint = if file_len > 0 {
        usize::try_from(file_len)
            .unwrap_or(usize::MAX)
            .min(max_read)
    } else {
        max_read
    };
    let mut bytes = Vec::new();
    read_animation_pass(&mut file, &mut bytes, max_read, soft_hint, path)?;
    if recover_exact_capacity && bytes.capacity() > bytes.len() {
        let unchanged = fingerprint.is_some_and(|fp| {
            file.metadata()
                .map(|m| (m.len(), m.modified().ok()))
                .is_ok_and(|now| now == fp)
        });
        if unchanged && file.seek(SeekFrom::Start(0)).is_ok() {
            let exact_len = bytes.len();
            bytes = Vec::new();
            bytes
                .try_reserve_exact(exact_len)
                .map_err(|_| decode_error(path, "animation input buffer allocation failed"))?;
            read_animation_pass(&mut file, &mut bytes, max_read, exact_len, path)?;
            if bytes.len() != exact_len {
                return Err(decode_error(
                    path,
                    "animation input changed size during re-read",
                ));
            }
            let unchanged_after = fingerprint.is_some_and(|fp| {
                file.metadata()
                    .map(|m| (m.len(), m.modified().ok()))
                    .is_ok_and(|now| now == fp)
            });
            if !unchanged_after {
                return Err(decode_error(path, "animation input changed during re-read"));
            }
        }
    }
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > limit {
        return Err(decode_error(
            path,
            format!("animation input exceeds the {limit}-byte memory limit"),
        ));
    }
    Ok(bytes)
}

fn emit_webp_frame<F>(
    mode: AnimPixelMode,
    bpp: usize,
    info: AnimFrameInfo,
    buf: &[u8],
    expansion: &mut Vec<u8>,
    on_frame: &mut F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    match mode {
        AnimPixelMode::Native => on_frame(info, buf),
        AnimPixelMode::AlwaysRgba => {
            if bpp == 4 {
                on_frame(
                    AnimFrameInfo {
                        channels: 4,
                        ..info
                    },
                    buf,
                )
            } else {
                fill_rgb_to_rgba(buf, info.width, info.height, expansion)?;
                on_frame(
                    AnimFrameInfo {
                        channels: 4,
                        ..info
                    },
                    expansion.as_slice(),
                )
            }
        }
        AnimPixelMode::FlattenedRgb => {
            if bpp == 3 {
                on_frame(info, buf)
            } else {
                fill_rgba_to_rgb(buf, bpp, info.width, info.height, expansion)?;
                on_frame(info, expansion.as_slice())
            }
        }
    }
}

/// Decodes a still or animated WebP file and streams packed RGB8 or RGBA8.
#[allow(
    clippy::too_many_lines,
    reason = "budget admission, decoder setup and frame streaming share one bounded WebP decode path"
)]
fn webp_streaming_pixels_impl<F>(
    path: &Path,
    mode: AnimPixelMode,
    frame_memory_limit: u64,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let bytes = read_bounded_animation_file_exact(path, ANIM_MEMORY_LIMIT)?;
    let metadata_budget = usize::try_from(
        ANIM_MEMORY_LIMIT.saturating_sub(u64::try_from(bytes.capacity()).unwrap_or(u64::MAX)),
    )
    .unwrap_or(0);
    let mut decoder = fc_webp::WebPDecoder::new_with_metadata_budget(&bytes, metadata_budget)
        .map_err(|err| decode_error(path, format!("WebP header is invalid: {err}")))?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(decode_error(path, "WebP canvas has a zero width or height"));
    }
    let bpp = if decoder.has_alpha() {
        4_usize
    } else {
        3_usize
    };
    let buf_len = decoder
        .output_buffer_size()
        .ok_or_else(|| decode_error(path, "WebP frame buffer size overflows"))?;
    if buf_len != byte_len(width, height, bpp)? {
        return Err(decode_error(
            path,
            "WebP decoder reported an inconsistent buffer size",
        ));
    }
    if u64::try_from(buf_len).unwrap_or(u64::MAX) > frame_memory_limit {
        return Err(decode_error(
            path,
            format!(
                "WebP frame buffer ({buf_len} bytes) exceeds the {frame_memory_limit}-byte memory limit"
            ),
        ));
    }
    // The compressed input, the packed output buffer and any RGBA/RGB
    // expansion buffer coexist with fc-webp's internal canvas/frame buffers.
    // Reserve the caller-side allocations from the one animation allowance
    // and hand only the remainder to the decoder.
    let expansion_len = match mode {
        AnimPixelMode::Native => 0_u64,
        AnimPixelMode::AlwaysRgba if bpp == 4 => 0_u64,
        AnimPixelMode::AlwaysRgba => u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|n| n.checked_mul(4))
            .unwrap_or(u64::MAX),
        AnimPixelMode::FlattenedRgb if bpp == 3 => 0_u64,
        AnimPixelMode::FlattenedRgb => u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|n| n.checked_mul(3))
            .unwrap_or(u64::MAX),
    };
    let compressed_cap = u64::try_from(bytes.capacity()).unwrap_or(u64::MAX);
    let pre_reserved = compressed_cap
        .checked_add(u64::try_from(buf_len).unwrap_or(u64::MAX))
        .and_then(|n| n.checked_add(expansion_len))
        .unwrap_or(u64::MAX);
    if pre_reserved > ANIM_MEMORY_LIMIT {
        return Err(decode_error(
            path,
            format!(
                "WebP decode working set ({pre_reserved} bytes) exceeds the {ANIM_MEMORY_LIMIT}-byte memory limit"
            ),
        ));
    }
    // Ask fc-webp whether the decoder's own peak fits the remaining
    // allowance *before* allocating the packed output or expansion buffer.
    decoder.set_memory_limit(usize::try_from(ANIM_MEMORY_LIMIT - pre_reserved).unwrap_or(0));
    decoder.check_memory_limit().map_err(|err| {
        decode_error(
            path,
            format!(
                "WebP decode working set exceeds the {ANIM_MEMORY_LIMIT}-byte memory limit: {err}"
            ),
        )
    })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(buf_len)
        .map_err(|_| decode_error(path, "WebP frame buffer allocation failed"))?;
    buf.resize(buf_len, 0);
    let mut expansion = Vec::new();
    if expansion_len > 0 {
        let expansion_len_usize = usize::try_from(expansion_len)
            .map_err(|_| decode_error(path, "WebP expansion buffer size overflows"))?;
        expansion
            .try_reserve_exact(expansion_len_usize)
            .map_err(|_| decode_error(path, "WebP expansion buffer allocation failed"))?;
    }
    // Re-check the real reserved capacities before decoding.
    let reserved = compressed_cap
        .checked_add(u64::try_from(buf.capacity()).unwrap_or(u64::MAX))
        .and_then(|n| n.checked_add(u64::try_from(expansion.capacity()).unwrap_or(u64::MAX)))
        .unwrap_or(u64::MAX);
    if reserved > ANIM_MEMORY_LIMIT {
        return Err(decode_error(
            path,
            format!(
                "WebP decode working set ({reserved} bytes) exceeds the {ANIM_MEMORY_LIMIT}-byte memory limit"
            ),
        ));
    }
    decoder.set_memory_limit(usize::try_from(ANIM_MEMORY_LIMIT - reserved).unwrap_or(0));
    decoder.check_memory_limit().map_err(|err| {
        decode_error(
            path,
            format!(
                "WebP decode working set exceeds the {ANIM_MEMORY_LIMIT}-byte memory limit: {err}"
            ),
        )
    })?;
    let mut pts_us = 0_i64;
    let out_channels: u8 = match mode {
        AnimPixelMode::FlattenedRgb => 3,
        AnimPixelMode::AlwaysRgba => 4,
        AnimPixelMode::Native => u8::try_from(bpp).unwrap_or(4),
    };

    if decoder.is_animated() {
        loop {
            let ms = match decoder.read_frame(&mut buf) {
                Ok(ms) => ms,
                Err(err) if matches!(err.error(), fc_webp::DecodeError::NoMoreFrames) => break,
                Err(err) => {
                    return Err(decode_error(
                        path,
                        format!("WebP frame decode failed: {err}"),
                    ));
                }
            };
            let duration = if ms == 0 {
                100_000_u64
            } else {
                u64::from(ms) * 1_000
            };
            let info = AnimFrameInfo {
                width,
                height,
                pts_us,
                duration_us: duration,
                channels: out_channels,
            };
            emit_webp_frame(mode, bpp, info, &buf, &mut expansion, &mut on_frame)?;
            pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));
        }
    } else {
        decoder
            .read_image(&mut buf)
            .map_err(|err| decode_error(path, format!("WebP decode failed: {err}")))?;
        let info = AnimFrameInfo {
            width,
            height,
            pts_us,
            duration_us: 100_000,
            channels: out_channels,
        };
        emit_webp_frame(mode, bpp, info, &buf, &mut expansion, &mut on_frame)?;
    }
    Ok(())
}

/// Streams flattened RGB8 frames from a still or animated WebP file.
#[cfg(test)]
pub(crate) fn decode_webp_frames_streaming_rgb<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    webp_streaming_pixels_impl(
        path,
        AnimPixelMode::FlattenedRgb,
        ANIM_MEMORY_LIMIT,
        on_frame,
    )
}

/// Streams WebP frames as RGBA8 so transparency survives animation re-encoding.
pub(crate) fn decode_webp_frames_streaming_pixels<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    webp_streaming_pixels_impl(path, AnimPixelMode::AlwaysRgba, ANIM_MEMORY_LIMIT, on_frame)
}

/// `ControlFlow`-returning WebP variant: `Break` stops frame decoding immediately.
/// Streams the decoder's native pixel format (RGB8 or RGBA8) with no extra
/// per-frame expansion copy and enforces `max_frame_bytes` before allocation.
pub(crate) fn decode_webp_frames_streaming_pixels_ctrl<F>(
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
    match webp_streaming_pixels_impl(path, AnimPixelMode::Native, limit, wrapped) {
        Ok(()) => Ok(ControlFlow::Continue(())),
        Err(PipelineError::DecodeFailed { reason, .. })
            if stopped && reason == FRAMES_EARLY_STOP =>
        {
            Ok(ControlFlow::Break(()))
        }
        Err(err) => Err(err),
    }
}

/// Streams WebP frames directly into a caller-supplied pitched NV12 buffer.
pub(crate) fn decode_webp_frames_streaming_nv12<F>(
    path: &Path,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(
        AnimFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    decode_webp_frames_streaming_pixels(path, |info, pixels| {
        let padded_width =
            even_dim(info.width).ok_or_else(|| decode_error(path, "WebP width overflow"))?;
        let padded_height =
            even_dim(info.height).ok_or_else(|| decode_error(path, "WebP height overflow"))?;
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
    })
}

/// Decodes all WebP frames into display-ordered planar YUV420 frames.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn decode_webp_frames_yuv420(
    path: &Path,
    max_decoded_bytes: u64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let mut frames = Vec::new();
    let mut used = 0_u64;
    decode_webp_frames_streaming_pixels(path, |info, pixels| {
        let channels = usize::from(info.channels);
        let frame = pixels_to_yuv420(info, pixels, channels)?;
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
                format!("decoded WebP exceeds the {max_decoded_bytes}-byte budget"),
            ));
        }
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

// ---------------------------------------------------------------------------
// Animated PNG (APNG) decoding
// ---------------------------------------------------------------------------

/// Samples per pixel after `EXPAND | STRIP_16`. Indexed colour is expanded by
/// the decoder, so only the four byte-aligned truecolour/gray layouts remain.
fn png_output_bpp(color: PngColorType, depth: PngBitDepth) -> Option<usize> {
    if depth != PngBitDepth::Eight {
        return None;
    }
    match color {
        PngColorType::Grayscale => Some(1),
        PngColorType::GrayscaleAlpha => Some(2),
        PngColorType::Rgb => Some(3),
        PngColorType::Rgba => Some(4),
        PngColorType::Indexed => None,
    }
}

/// Converts one decoded APNG sub-frame into tightly packed RGBA8 using a
/// caller-owned buffer so consecutive frames do not reallocate.
fn png_subframe_to_rgba(
    frame: &[u8],
    color: PngColorType,
    bpp: usize,
    width: usize,
    height: usize,
    rgba_buf: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-apng-subframe");
    let expected = byte_len(
        u32::try_from(width).unwrap_or(u32::MAX),
        u32::try_from(height).unwrap_or(u32::MAX),
        bpp,
    )?;
    if frame.len() != expected {
        return Err(decode_error(
            path,
            format!(
                "APNG sub-frame is {} bytes, expected {expected}",
                frame.len()
            ),
        ));
    }
    rgba_buf.clear();
    rgba_buf.resize(
        byte_len(
            u32::try_from(width).unwrap_or(u32::MAX),
            u32::try_from(height).unwrap_or(u32::MAX),
            4,
        )?,
        0,
    );
    for (dst, src) in rgba_buf
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(frame.chunks_exact(bpp))
    {
        match (color, bpp) {
            (PngColorType::Grayscale, 1) => {
                dst[0] = src[0];
                dst[1] = src[0];
                dst[2] = src[0];
                dst[3] = 255;
            }
            (PngColorType::GrayscaleAlpha, 2) => {
                dst[0] = src[0];
                dst[1] = src[0];
                dst[2] = src[0];
                dst[3] = src[1];
            }
            (PngColorType::Rgb, 3) => {
                dst[..3].copy_from_slice(&src[..3]);
                dst[3] = 255;
            }
            (PngColorType::Rgba, 4) => dst.copy_from_slice(&src[..4]),
            _ => {
                return Err(decode_error(
                    path,
                    format!("unsupported APNG pixel layout: {color:?} at {bpp} bytes per pixel"),
                ));
            }
        }
    }
    Ok(())
}

/// Composites a decoded sub-frame onto the RGBA canvas using the W3C APNG
/// blend rules. `BlendOp::Over` is exact integer Porter-Duff source-over on
/// unpremultiplied samples.
fn composite_apng_frame(
    canvas: &mut [u8],
    canvas_dims: (usize, usize),
    frame: &[u8],
    rect: (u32, u32, u32, u32),
    blend: PngBlendOp,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-apng-composite");
    let (canvas_w, canvas_h) = canvas_dims;
    let (x_offset, y_offset, width, height) = rect;
    let right = u64::from(x_offset)
        .checked_add(u64::from(width))
        .ok_or_else(|| decode_error(path, "APNG frame x offset overflows"))?;
    let bottom = u64::from(y_offset)
        .checked_add(u64::from(height))
        .ok_or_else(|| decode_error(path, "APNG frame y offset overflows"))?;
    if right > u64::try_from(canvas_w).unwrap_or(u64::MAX)
        || bottom > u64::try_from(canvas_h).unwrap_or(u64::MAX)
    {
        return Err(decode_error(
            path,
            "APNG frame rectangle does not fit the canvas",
        ));
    }
    let left =
        usize::try_from(x_offset).map_err(|_| decode_error(path, "APNG x offset overflows"))?;
    let top =
        usize::try_from(y_offset).map_err(|_| decode_error(path, "APNG y offset overflows"))?;
    let fw = usize::try_from(width).map_err(|_| decode_error(path, "APNG width overflows"))?;
    let fh = usize::try_from(height).map_err(|_| decode_error(path, "APNG height overflows"))?;
    for y in 0..fh {
        for x in 0..fw {
            let src_idx = (y * fw + x) * 4;
            let Some(src) = frame.get(src_idx..src_idx + 4) else {
                return Err(decode_error(path, "APNG sub-frame buffer is truncated"));
            };
            let dst_idx = ((top + y) * canvas_w + left + x) * 4;
            let Some(dst) = canvas.get_mut(dst_idx..dst_idx + 4) else {
                return Err(decode_error(
                    path,
                    "APNG frame rectangle escapes the canvas",
                ));
            };
            match blend {
                PngBlendOp::Source => dst.copy_from_slice(src),
                PngBlendOp::Over => {
                    let sa = u32::from(src[3]);
                    let da = u32::from(dst[3]);
                    let inv_sa = 255 - sa;
                    // `alpha_num` is out_a * 255, keeping the whole blend in
                    // integer arithmetic with a single rounded division.
                    let alpha_num = sa * 255 + da * inv_sa;
                    if alpha_num == 0 {
                        dst.fill(0);
                        continue;
                    }
                    let half = alpha_num / 2;
                    for channel in 0..3 {
                        let num = u32::from(src[channel]) * sa * 255
                            + u32::from(dst[channel]) * da * inv_sa;
                        dst[channel] = u8::try_from((num + half) / alpha_num).unwrap_or(255);
                    }
                    dst[3] = u8::try_from((alpha_num + 127) / 255).unwrap_or(255);
                }
            }
        }
    }
    Ok(())
}

/// Backs up the composited canvas for a `Previous` disposal. The caller's
/// single-canvas limit already pays for the live canvas and the decoder's
/// scratch buffer; the extra backup is charged to the aggregate animation
/// budget (and reserved from the extraction pool by the caller), so a disposal
/// does not fail merely because two canvases exceed the limit for one canvas.
fn save_apng_previous_canvas(
    path: &Path,
    canvas: &[u8],
    scratch_len: usize,
    saved: &mut Option<Vec<u8>>,
) -> Result<(), PipelineError> {
    let canvas_bytes = u64::try_from(canvas.len()).unwrap_or(u64::MAX);
    let scratch_bytes = u64::try_from(scratch_len).unwrap_or(u64::MAX);
    // Live canvas + backup + full-frame decoder scratch must fit the aggregate.
    let aggregate = canvas_bytes.saturating_mul(2).saturating_add(scratch_bytes);
    if aggregate > ANIM_MEMORY_LIMIT {
        return Err(decode_error(
            path,
            format!(
                "APNG previous-frame canvas backup ({aggregate} bytes with canvas and scratch) exceeds the animation memory limit"
            ),
        ));
    }
    match saved {
        Some(buf) if buf.len() == canvas.len() => buf.copy_from_slice(canvas),
        slot => *slot = Some(canvas.to_vec()),
    }
    Ok(())
}

fn apply_apng_disposal(
    canvas: &mut Vec<u8>,
    canvas_dims: (usize, usize),
    rect: (u32, u32, u32, u32),
    disposal: PngDisposeOp,
    saved: &mut Option<Vec<u8>>,
) {
    let (canvas_w, canvas_h) = canvas_dims;
    let (x_offset, y_offset, width, height) = rect;
    match disposal {
        PngDisposeOp::None => {}
        PngDisposeOp::Background => {
            let left = usize::try_from(x_offset)
                .unwrap_or(usize::MAX)
                .min(canvas_w);
            let top = usize::try_from(y_offset)
                .unwrap_or(usize::MAX)
                .min(canvas_h);
            let right = u64::from(x_offset)
                .checked_add(u64::from(width))
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(usize::MAX)
                .min(canvas_w);
            let bottom = u64::from(y_offset)
                .checked_add(u64::from(height))
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(usize::MAX)
                .min(canvas_h);
            for y in top..bottom {
                let start = (y * canvas_w + left) * 4;
                let end = (y * canvas_w + right) * 4;
                if let Some(row) = canvas.get_mut(start..end) {
                    row.fill(0);
                }
            }
        }
        PngDisposeOp::Previous => {
            if let Some(previous) = saved.take() {
                *canvas = previous;
            }
        }
    }
}

/// Decodes still or animated PNG into composited RGBA8 frames (or flattened
/// RGB8). The frame buffer is reused across frames; the PNG decoder's own row
/// buffers are bounded by [`PngLimits`].
// Canvas compositing, disposal and frame emission must share the same reader
// state; splitting them would need a second pass over the APNG chunk stream.
#[allow(
    clippy::too_many_lines,
    reason = "APNG compositing/disposal/emission must share one reader pass"
)]
fn apng_streaming_pixels_impl<F>(
    path: &Path,
    mode: AnimPixelMode,
    canvas_memory_limit: u64,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let preserve_alpha = mode != AnimPixelMode::FlattenedRgb;
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    let mut decoder = PngDecoder::new(BufReader::new(file));
    decoder.set_transformations(PngTransformations::EXPAND | PngTransformations::STRIP_16);
    decoder.set_limits(png_limits());
    let mut reader = decoder
        .read_info()
        .map_err(|err| decode_error(path, format!("PNG header is invalid: {err}")))?;
    let canvas_w = usize::try_from(reader.info().width)
        .map_err(|_| decode_error(path, "PNG width overflows usize"))?;
    let canvas_h = usize::try_from(reader.info().height)
        .map_err(|_| decode_error(path, "PNG height overflows usize"))?;
    let anim_w = reader.info().width;
    let anim_h = reader.info().height;
    if canvas_w == 0 || canvas_h == 0 {
        return Err(decode_error(path, "PNG canvas has a zero width or height"));
    }
    let canvas_len = byte_len(anim_w, anim_h, 4)?;
    let decoder_limit = ANIM_MEMORY_LIMIT.min(canvas_memory_limit.max(1));
    if u64::try_from(canvas_len).unwrap_or(u64::MAX) > decoder_limit {
        return Err(decode_error(
            path,
            format!("PNG canvas ({canvas_len} bytes) exceeds the animation memory limit"),
        ));
    }
    let (color, depth) = reader.output_color_type();
    let bpp = png_output_bpp(color, depth)
        .ok_or_else(|| decode_error(path, "unsupported APNG output colour layout"))?;
    let scratch_len = reader
        .output_buffer_size()
        .ok_or_else(|| decode_error(path, "PNG frame buffer size overflows"))?;
    let mut scratch = vec![0_u8; scratch_len];
    let mut canvas = vec![0_u8; canvas_len];
    // Reused for every sub-frame's RGBA8 expansion, including the still path.
    let mut rgba_buf = Vec::new();
    let mut pts_us = 0_i64;
    let mut saved: Option<Vec<u8>> = None;
    let animation = reader.info().animation_control().copied();
    let mut frame_index = 0_u32;

    let Some(animation) = animation else {
        // A still PNG has no `fcTL`, so `next_frame_info` cannot be used. Decode
        // the single `IDAT` directly and give it the same 100 ms default as the
        // other animation codecs.
        reader
            .next_frame(&mut scratch)
            .map_err(|err| decode_error(path, format!("PNG frame is invalid: {err}")))?;
        let still_len = byte_len(anim_w, anim_h, bpp)?;
        png_subframe_to_rgba(
            &scratch[..still_len],
            color,
            bpp,
            canvas_w,
            canvas_h,
            &mut rgba_buf,
        )?;
        canvas.copy_from_slice(&rgba_buf);
        let info = AnimFrameInfo {
            width: anim_w,
            height: anim_h,
            pts_us: 0,
            duration_us: 100_000,
            channels: if preserve_alpha { 4 } else { 3 },
        };
        if preserve_alpha {
            on_frame(info, &canvas)?;
        } else {
            let rgb = rgba_to_rgb(&canvas, 4, anim_w, anim_h)?;
            on_frame(info, &rgb)?;
        }
        return Ok(());
    };

    // For APNG where the default `IDAT` precedes the first `fcTL`, the default
    // image is not part of the animation: decode it into scratch and discard it.
    if reader.info().frame_control().is_none() {
        reader
            .next_frame(&mut scratch)
            .map_err(|err| decode_error(path, format!("PNG frame is invalid: {err}")))?;
    }
    // An `fcTL` before `IDAT` means the default image is animation frame zero.
    let mut use_current_frame = reader.info().frame_control().is_some();

    loop {
        let control = if use_current_frame {
            let Some(control) = reader.info().frame_control().copied() else {
                break;
            };
            control
        } else {
            match reader.next_frame_info() {
                Ok(control) => *control,
                Err(fc_png::DecodingError::Parameter(_)) => break,
                Err(err) => {
                    return Err(decode_error(
                        path,
                        format!("APNG frame control is invalid: {err}"),
                    ));
                }
            }
        };
        let rect = (
            control.x_offset,
            control.y_offset,
            control.width,
            control.height,
        );
        let fw = usize::try_from(control.width)
            .map_err(|_| decode_error(path, "APNG frame width overflows usize"))?;
        let fh = usize::try_from(control.height)
            .map_err(|_| decode_error(path, "APNG frame height overflows usize"))?;
        let sub_len = byte_len(control.width, control.height, bpp)?;
        if sub_len > scratch.len() {
            return Err(decode_error(
                path,
                "APNG sub-frame is larger than the decoder output buffer",
            ));
        }
        // Frame zero's `Previous` disposal is defined as `Background`.
        let disposal = if frame_index == 0 && control.dispose_op == PngDisposeOp::Previous {
            PngDisposeOp::Background
        } else {
            control.dispose_op
        };
        if disposal == PngDisposeOp::Previous {
            save_apng_previous_canvas(path, &canvas, scratch.len(), &mut saved)?;
        }
        let output = reader
            .next_frame(&mut scratch)
            .map_err(|err| decode_error(path, format!("APNG frame is invalid: {err}")))?;
        if usize::try_from(output.width).unwrap_or(0) != fw
            || usize::try_from(output.height).unwrap_or(0) != fh
            || output.line_size != fw * bpp
        {
            return Err(decode_error(
                path,
                "interlaced APNG sub-frames are not supported",
            ));
        }
        png_subframe_to_rgba(&scratch[..sub_len], color, bpp, fw, fh, &mut rgba_buf)?;
        composite_apng_frame(
            &mut canvas,
            (canvas_w, canvas_h),
            &rgba_buf,
            rect,
            control.blend_op,
        )?;

        let duration = apng_duration_us(&control);
        if preserve_alpha {
            let info = AnimFrameInfo {
                width: anim_w,
                height: anim_h,
                pts_us,
                duration_us: duration,
                channels: 4,
            };
            on_frame(info, &canvas)?;
        } else {
            let rgb = rgba_to_rgb(&canvas, 4, anim_w, anim_h)?;
            let info = AnimFrameInfo {
                width: anim_w,
                height: anim_h,
                pts_us,
                duration_us: duration,
                channels: 3,
            };
            on_frame(info, &rgb)?;
        }
        pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));
        apply_apng_disposal(
            &mut canvas,
            (canvas_w, canvas_h),
            rect,
            disposal,
            &mut saved,
        );
        frame_index = frame_index.saturating_add(1);
        use_current_frame = false;
        if frame_index >= animation.num_frames {
            break;
        }
    }
    if frame_index == 0 {
        return Err(decode_error(path, "PNG contains no frames"));
    }
    Ok(())
}

/// Composites APNG frames and streams flattened RGB8 for test/Opaque outputs.
#[cfg(test)]
pub(crate) fn decode_apng_frames_streaming_rgb<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    apng_streaming_pixels_impl(
        path,
        AnimPixelMode::FlattenedRgb,
        ANIM_MEMORY_LIMIT,
        on_frame,
    )
}

/// Composites APNG frames and streams RGBA8 so transparency survives animation
/// re-encoding.
pub(crate) fn decode_apng_frames_streaming_pixels<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    apng_streaming_pixels_impl(path, AnimPixelMode::AlwaysRgba, ANIM_MEMORY_LIMIT, on_frame)
}

/// `ControlFlow`-returning APNG variant: `Break` stops compositing immediately.
pub(crate) fn decode_apng_frames_streaming_pixels_ctrl<F>(
    path: &Path,
    max_canvas_bytes: usize,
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
    let limit = u64::try_from(max_canvas_bytes)
        .unwrap_or(u64::MAX)
        .min(ANIM_MEMORY_LIMIT);
    match apng_streaming_pixels_impl(path, AnimPixelMode::AlwaysRgba, limit, wrapped) {
        Ok(()) => Ok(ControlFlow::Continue(())),
        Err(PipelineError::DecodeFailed { reason, .. })
            if stopped && reason == FRAMES_EARLY_STOP =>
        {
            Ok(ControlFlow::Break(()))
        }
        Err(err) => Err(err),
    }
}

/// Streams APNG frames directly into a caller-supplied pitched NV12 buffer.
pub(crate) fn decode_apng_frames_streaming_nv12<F>(
    path: &Path,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(
        AnimFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    decode_apng_frames_streaming_pixels(path, |info, pixels| {
        let padded_width =
            even_dim(info.width).ok_or_else(|| decode_error(path, "APNG width overflow"))?;
        let padded_height =
            even_dim(info.height).ok_or_else(|| decode_error(path, "APNG height overflow"))?;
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
    })
}

/// Decodes all APNG frames into display-ordered planar YUV420 frames.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn decode_apng_frames_yuv420(
    path: &Path,
    max_decoded_bytes: u64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let mut frames = Vec::new();
    let mut used = 0_u64;
    decode_apng_frames_streaming_pixels(path, |info, pixels| {
        let channels = usize::from(info.channels);
        let frame = pixels_to_yuv420(info, pixels, channels)?;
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
                format!("decoded APNG exceeds the {max_decoded_bytes}-byte budget"),
            ));
        }
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

// ---------------------------------------------------------------------------
// Animated JPEG XL decoding
// ---------------------------------------------------------------------------

/// Decodes still or animated JPEG XL into packed RGB8/RGBA8 frames using one
/// reusable output buffer. `frame_memory_limit` caps that buffer before it is
/// allocated, so a hostile header cannot force an unbounded allocation.
// The libjxl event loop, output-buffer setup and frame emission are one state
// machine; splitting it would duplicate the decoder's borrow-sensitive setup.
#[allow(
    clippy::too_many_lines,
    reason = "libjxl decoder setup/event loop/emission are one borrow-sensitive state machine"
)]
#[cfg(feature = "img-jxl")]
fn jxl_streaming_pixels_impl<F>(
    path: &Path,
    mode: AnimPixelMode,
    frame_memory_limit: u64,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let bytes = read_bounded_animation_file(path, ANIM_MEMORY_LIMIT)?;
    let mut input = bytes.as_slice();
    let mut options = JxlDecoderOptions::default();
    options.sample_limit = Some(usize::try_from(ANIM_MEMORY_LIMIT).unwrap_or(usize::MAX));
    options.alpha_mode = fc_jxl_dec::api::AlphaMode::Unpremultiplied;
    let mut decoder = JxlDecoder::new(options);
    let mut buffers: Option<[JxlOutputBuffer<'_>; 1]> = None;
    let mut pixel_buf: Vec<u8> = Vec::new();
    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut bpp = 0_usize;
    let mut pts_us = 0_i64;
    let mut duration_us = 100_000_u64;
    let mut frames_emitted = 0_u64;

    loop {
        let out = buffers.as_mut().map(|bufs| &mut bufs[..]);
        let event = decoder
            .process(&mut input, out, None)
            .map_err(|err| decode_error(path, format!("invalid JPEG XL stream: {err}")))?;
        match event {
            JxlEvent::BasicInfo => {
                // Release the previous frame's output borrow before resizing.
                buffers = None;
                let info = decoder
                    .basic_info()
                    .ok_or_else(|| decode_error(path, "missing JPEG XL basic information"))?;
                let (raw_w, raw_h) = info.size;
                if raw_w == 0 || raw_h == 0 {
                    return Err(decode_error(
                        path,
                        "JPEG XL canvas has a zero width or height",
                    ));
                }
                width = u32::try_from(raw_w).map_err(|_| {
                    decode_error(path, format!("JPEG XL width {raw_w} is too large"))
                })?;
                height = u32::try_from(raw_h).map_err(|_| {
                    decode_error(path, format!("JPEG XL height {raw_h} is too large"))
                })?;
                let has_alpha = info
                    .extra_channels
                    .iter()
                    .any(|channel| channel.ec_type == fc_jxl_dec::api::ExtraChannel::Alpha)
                    || decoder
                        .current_pixel_format()
                        .is_some_and(|format| format.color_type.has_alpha());
                let color_type = if has_alpha {
                    JxlColorType::Rgba
                } else {
                    JxlColorType::Rgb
                };
                bpp = color_type.samples_per_pixel();
                let required = byte_len(width, height, bpp)?;
                if u64::try_from(required).unwrap_or(u64::MAX) > frame_memory_limit
                    || u64::try_from(required).unwrap_or(u64::MAX) > ANIM_MEMORY_LIMIT
                {
                    return Err(decode_error(
                        path,
                        format!("JPEG XL frame ({required} bytes) exceeds the memory limit"),
                    ));
                }
                pixel_buf
                    .try_reserve_exact(required)
                    .map_err(|_| decode_error(path, "JPEG XL frame buffer allocation failed"))?;
                pixel_buf.resize(required, 0);
                let pixel_format = JxlPixelFormat {
                    color_type,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![None; info.extra_channels.len()],
                };
                decoder.set_pixel_format(pixel_format).map_err(|err| {
                    decode_error(path, format!("failed to configure JPEG XL output: {err}"))
                })?;
            }
            JxlEvent::FrameHeader => {
                duration_us = decoder
                    .frame_header()
                    .and_then(|header| header.duration)
                    .map_or(100_000, jxl_duration_us);
                buffers = Some([JxlOutputBuffer::new(
                    pixel_buf.as_mut_slice(),
                    height as usize,
                    width as usize * bpp,
                )]);
            }
            JxlEvent::FrameComplete { has_more_frames } => {
                buffers = None;
                if width == 0 || height == 0 || bpp == 0 {
                    return Err(decode_error(path, "JPEG XL produced no image data"));
                }
                let needed = byte_len(width, height, bpp)?;
                if pixel_buf.len() < needed {
                    return Err(decode_error(
                        path,
                        "JPEG XL decoder produced a short frame buffer",
                    ));
                }
                let out_channels = match mode {
                    AnimPixelMode::FlattenedRgb => 3_u8,
                    AnimPixelMode::AlwaysRgba => 4_u8,
                    AnimPixelMode::Native => u8::try_from(bpp).unwrap_or(4),
                };
                let info = AnimFrameInfo {
                    width,
                    height,
                    pts_us,
                    duration_us,
                    channels: out_channels,
                };
                match mode {
                    AnimPixelMode::Native => on_frame(info, &pixel_buf[..needed])?,
                    AnimPixelMode::AlwaysRgba => {
                        if bpp == 4 {
                            on_frame(info, &pixel_buf[..needed])?;
                        } else {
                            let rgba = rgb_to_rgba(&pixel_buf[..needed], width, height)?;
                            on_frame(info, &rgba)?;
                        }
                    }
                    AnimPixelMode::FlattenedRgb => {
                        let rgb = rgba_to_rgb(&pixel_buf[..needed], bpp, width, height)?;
                        on_frame(info, &rgb)?;
                    }
                }
                pts_us = pts_us.saturating_add(i64::try_from(duration_us).unwrap_or(i64::MAX));
                frames_emitted = frames_emitted.saturating_add(1);
                if !has_more_frames {
                    break;
                }
            }
            JxlEvent::Complete => break,
            JxlEvent::NeedMoreInput { .. } => {
                if input.is_empty() {
                    return Err(decode_error(path, "truncated JPEG XL stream"));
                }
            }
        }
    }
    // Both still and animated JPEG XL emit at least one visible frame. A
    // decoder that never emitted `FrameComplete` produced no usable image.
    if frames_emitted == 0 {
        return Err(decode_error(path, "JPEG XL decoder produced no frames"));
    }
    Ok(())
}

/// Streams flattened RGB8 frames from a still or animated JPEG XL file.
#[cfg(test)]
#[cfg(feature = "img-jxl")]
pub(crate) fn decode_jxl_frames_streaming_rgb<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    jxl_streaming_pixels_impl(
        path,
        AnimPixelMode::FlattenedRgb,
        ANIM_MEMORY_LIMIT,
        on_frame,
    )
}

/// Streams JPEG XL frames as RGBA8 so transparency survives animation
/// re-encoding.
#[cfg(feature = "img-jxl")]
pub(crate) fn decode_jxl_frames_streaming_pixels<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    jxl_streaming_pixels_impl(path, AnimPixelMode::AlwaysRgba, ANIM_MEMORY_LIMIT, on_frame)
}

/// `ControlFlow`-returning JPEG XL variant used by frame extraction.
#[cfg(feature = "img-jxl")]
pub(crate) fn decode_jxl_frames_streaming_pixels_ctrl<F>(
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
    match jxl_streaming_pixels_impl(path, AnimPixelMode::Native, limit, wrapped) {
        Ok(()) => Ok(ControlFlow::Continue(())),
        Err(PipelineError::DecodeFailed { reason, .. })
            if stopped && reason == FRAMES_EARLY_STOP =>
        {
            Ok(ControlFlow::Break(()))
        }
        Err(err) => Err(err),
    }
}

/// Streams JPEG XL frames directly into a caller-supplied pitched NV12 buffer.
#[cfg(feature = "img-jxl")]
pub(crate) fn decode_jxl_frames_streaming_nv12<F>(
    path: &Path,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(
        AnimFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    decode_jxl_frames_streaming_pixels(path, |info, pixels| {
        let padded_width =
            even_dim(info.width).ok_or_else(|| decode_error(path, "JPEG XL width overflow"))?;
        let padded_height =
            even_dim(info.height).ok_or_else(|| decode_error(path, "JPEG XL height overflow"))?;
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
    })
}

/// Decodes all JPEG XL frames into display-ordered planar YUV420 frames.
#[cfg(all(test, feature = "img-jxl"))]
pub(crate) fn decode_jxl_frames_yuv420(
    path: &Path,
    max_decoded_bytes: u64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let mut frames = Vec::new();
    let mut used = 0_u64;
    decode_jxl_frames_streaming_pixels(path, |info, pixels| {
        let channels = usize::from(info.channels);
        let frame = pixels_to_yuv420(info, pixels, channels)?;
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
                format!("decoded JPEG XL exceeds the {max_decoded_bytes}-byte budget"),
            ));
        }
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

// ---------------------------------------------------------------------------
// Streaming parallel animation encoding
// ---------------------------------------------------------------------------

/// Maps `VideoQuality` onto the GIF quantiser speed (1 = best, 30 = fastest).
fn gif_speed(quality: VideoQuality) -> i32 {
    let q = u32::from(quality.get());
    if q >= 80 {
        1 + i32::try_from(((100 - q) * 9 + 10) / 20).unwrap_or(0)
    } else {
        10 + i32::try_from(((80 - q) * 20 + 40) / 80).unwrap_or(20)
    }
}

/// Extracts the nested image chunks (including even-padding bytes) for an
/// RFC 9649 `ANMF` frame and reports whether the parsed chunks carry alpha
/// (via an `ALPH` chunk or the `VP8L` bitstream alpha bit).
fn extract_inner_vp8_chunk(bytes: &[u8]) -> Result<(Vec<u8>, bool), PipelineError> {
    let path = Path::new("webp-encoder");
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err(encode_error(
            path,
            "encoder produced a malformed WebP image",
        ));
    }
    let mut pos = 12_usize;
    let mut inner = Vec::new();
    let mut has_alpha = false;
    while pos.saturating_add(8) <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = usize::try_from(le_u32_at(&bytes[pos + 4..pos + 8]).unwrap_or(0))
            .map_err(|_| encode_error(path, "WebP chunk size overflows usize"))?;
        let payload_start = pos.saturating_add(8);
        let payload_end = payload_start.saturating_add(size);
        if payload_end > bytes.len() {
            return Err(encode_error(path, "WebP chunk is truncated"));
        }
        let padded = size.saturating_add(size & 1);
        let end = payload_start.saturating_add(padded);
        if end > bytes.len() {
            return Err(encode_error(path, "WebP chunk padding is truncated"));
        }
        if id == b"ALPH" {
            has_alpha = true;
            inner.extend_from_slice(&bytes[pos..end]);
        } else if id == b"VP8 " || id == b"VP8L" {
            if id == b"VP8L"
                && size >= 5
                && bytes[payload_start] == 0x2F
                && le_u32_at(&bytes[payload_start + 1..payload_start + 5])
                    .is_some_and(|packed| (packed >> 28) & 1 != 0)
            {
                has_alpha = true;
            }
            inner.extend_from_slice(&bytes[pos..end]);
            return Ok((inner, has_alpha));
        }
        pos = payload_end.saturating_add(size & 1);
    }
    Err(encode_error(
        path,
        "encoder produced a WebP without a VP8 or VP8L chunk",
    ))
}

struct AnimJob {
    index: usize,
    info: AnimFrameInfo,
    rgb: Vec<u8>,
    delay: u32,
}

enum PreparedFrame {
    Gif(fc_gif::Frame<'static>),
    Webp {
        inner: Vec<u8>,
        delay_ms: u32,
        has_alpha: bool,
    },
    /// Raw RGB/RGBA pixels; the ordered writer performs the APNG streaming
    /// encode so no per-frame compressed allocation escapes its budget.
    Apng {
        pixels: Vec<u8>,
        compression: PngCompression,
    },
    Failed(String),
}

/// Maps `VideoQuality` onto PNG's DEFLATE presets. The default (80) keeps the
/// widely used Balanced preset: fast enough for animation stacks while staying
/// compact. Only the top of the range opts into the slower `High` preset.
fn apng_compression(quality: VideoQuality) -> PngCompression {
    match u32::from(quality.get()) {
        0..=40 => PngCompression::Fast,
        41..=85 => PngCompression::Balanced,
        _ => PngCompression::High,
    }
}

/// Converts a frame duration into APNG's `(delay_num, delay_den)` rational,
/// preferring millisecond precision and falling back to coarser units when the
/// numerator no longer fits in a `u16`.
fn apng_delay_rational(duration_us: u64) -> (u16, u16) {
    let millis = duration_us.saturating_add(500) / 1_000;
    if u16::try_from(millis).is_ok() {
        return (u16::try_from(millis).unwrap_or(1).max(1), 1_000);
    }
    let centis = duration_us.saturating_add(5_000) / 10_000;
    if u16::try_from(centis).is_ok() && centis > 0 {
        return (u16::try_from(centis).unwrap_or(1), 100);
    }
    let deciseconds = duration_us.saturating_add(50_000) / 100_000;
    if u16::try_from(deciseconds).is_ok() && deciseconds > 0 {
        return (u16::try_from(deciseconds).unwrap_or(1), 10);
    }
    // One second is 1,000,000 us; round to the nearest whole second as the
    // finer branches round to their respective units.
    (
        u16::try_from(duration_us.saturating_add(500_000) / 1_000_000)
            .unwrap_or(u16::MAX)
            .max(1),
        1,
    )
}

/// JXL animation ticks use a 1000 Hz clock: one tick is one millisecond.
#[cfg(feature = "img-jxl")]
fn jxl_duration_ticks(duration_us: u64) -> u32 {
    u32::try_from((duration_us.saturating_add(500) / 1_000).clamp(1, u64::from(u32::MAX)))
        .unwrap_or(u32::MAX)
}

fn prepare_frame(
    format: VideoContainerFormat,
    quality: VideoQuality,
    job: AnimJob,
) -> Result<PreparedFrame, PipelineError> {
    let w = u16::try_from(job.info.width).unwrap_or(u16::MAX);
    let h = u16::try_from(job.info.height).unwrap_or(u16::MAX);
    if format == VideoContainerFormat::Apng {
        return Ok(PreparedFrame::Apng {
            pixels: job.rgb,
            compression: apng_compression(quality),
        });
    }
    if format == VideoContainerFormat::Gif {
        let mut frame = if job.info.channels == 4 {
            // GIF stores a one-bit transparency mask; `from_rgba_speed`
            // selects a transparent palette index for zero-alpha pixels.
            let mut rgba = job.rgb;
            fc_gif::Frame::from_rgba_speed(w, h, &mut rgba, gif_speed(quality))
        } else {
            fc_gif::Frame::from_rgb_speed(w, h, &job.rgb, gif_speed(quality))
        };
        frame.delay = u16::try_from(job.delay).unwrap_or(u16::MAX);
        // Each RGBA frame is an independent full-canvas snapshot; clearing to
        // background prevents prior opaque pixels from showing through later
        // transparent pixels.
        frame.dispose = if job.info.channels == 4 {
            fc_gif::DisposalMethod::Background
        } else {
            fc_gif::DisposalMethod::Keep
        };
        Ok(PreparedFrame::Gif(frame))
    } else {
        let path = Path::new("webp-encoder");
        let layout = if job.info.channels == 4 {
            fc_webp::PixelLayout::Rgba8
        } else {
            fc_webp::PixelLayout::Rgb8
        };
        let config = fc_webp::LossyConfig::new()
            .with_quality(f32::from(quality.get()))
            .with_method(4);
        let webp_bytes = fc_webp::EncodeRequest::lossy(
            &config,
            &job.rgb,
            layout,
            job.info.width,
            job.info.height,
        )
        .encode()
        .map_err(|err| encode_error(path, format!("WebP encoding failed: {err}")))?;
        let (inner, has_alpha) = extract_inner_vp8_chunk(&webp_bytes)?;
        Ok(PreparedFrame::Webp {
            inner,
            delay_ms: job.delay,
            has_alpha,
        })
    }
}

fn write_webp_header<W: Write>(
    out: &mut W,
    width: u16,
    height: u16,
    loop_count: AnimationLoop,
    has_alpha: bool,
) -> Result<(), PipelineError> {
    let path = Path::new("webp-encoder");
    out.write_all(b"RIFF")
        .and_then(|()| out.write_all(&[0_u8; 4]))
        .and_then(|()| out.write_all(b"WEBP"))
        .map_err(|source| io_error(path, source))?;
    // VP8X stores canvas dimensions minus one as 24-bit little-endian values.
    let w = u32::from(width).saturating_sub(1).to_le_bytes();
    let h = u32::from(height).saturating_sub(1).to_le_bytes();
    // VP8X flags: animation (0x02) and, when present, the alpha hint (0x10)
    // that tells decoders to plan for an RGBA output buffer.
    let flags = 0x02 | if has_alpha { 0x10 } else { 0 };
    let vp8x = [
        b'V', b'P', b'8', b'X', 10, 0, 0, 0, flags, 0, 0, 0, w[0], w[1], w[2], h[0], h[1], h[2],
    ];
    out.write_all(&vp8x)
        .map_err(|source| io_error(path, source))?;
    // ANIM payload: four-byte background colour then the little-endian loop
    // count. Zero is RFC 9649's "loop forever".
    let iterations = match loop_count {
        AnimationLoop::Infinite => 0_u16,
        AnimationLoop::Times(times) => times.get(),
    };
    let [lo, hi] = iterations.to_le_bytes();
    out.write_all(&[b'A', b'N', b'I', b'M', 6, 0, 0, 0, 0, 0, 0, 0, lo, hi])
        .map_err(|source| io_error(path, source))?;
    Ok(())
}

fn spawn_animation_workers<'scope>(
    scope: &'scope thread::Scope<'scope, '_>,
    workers: usize,
    format: VideoContainerFormat,
    quality: VideoQuality,
    job_rx: Arc<Mutex<mpsc::Receiver<AnimJob>>>,
    ready_tx: mpsc::SyncSender<(usize, AnimFrameInfo, PreparedFrame)>,
) -> Result<Vec<thread::ScopedJoinHandle<'scope, Result<(), PipelineError>>>, PipelineError> {
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let job_rx = Arc::clone(&job_rx);
        let ready_tx = ready_tx.clone();
        handles.push(
            thread::Builder::new()
                .name("fastconv-anim-worker".to_owned())
                .spawn_scoped(scope, move || -> Result<(), PipelineError> {
                    loop {
                        let received = {
                            let guard = job_rx.lock().map_err(|_| PipelineError::WorkerPanicked)?;
                            guard.recv()
                        };
                        let Ok(job) = received else {
                            return Ok(());
                        };
                        let index = job.index;
                        let info = job.info;
                        let prepared =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                prepare_frame(format, quality, job)
                            })) {
                                Ok(Ok(frame)) => frame,
                                Ok(Err(err)) => PreparedFrame::Failed(err.to_string()),
                                Err(_) => PreparedFrame::Failed(
                                    "animation frame preparation panicked".to_owned(),
                                ),
                            };
                        if ready_tx.send((index, info, prepared)).is_err() {
                            // The writer is gone; intentionally keep draining jobs so a producer
                            // blocked on a full job channel can reach its next admission token
                            // and observe the failure instead of hanging.
                        }
                    }
                })
                .map_err(PipelineError::WorkerStartFailed)?,
        );
    }
    drop(job_rx);
    drop(ready_tx);
    Ok(handles)
}

#[cfg(feature = "img-jxl")]
fn jxl_vec_cap_bytes(path: &Path, cap: usize, elem_size: usize) -> Result<u64, PipelineError> {
    cap.checked_mul(elem_size)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| encode_error(path, "JXL animation buffer size overflow"))
}

#[cfg(feature = "img-jxl")]
fn jxl_checked_sum3(path: &Path, a: u64, b: u64, c: u64) -> Result<u64, PipelineError> {
    a.checked_add(b)
        .and_then(|n| n.checked_add(c))
        .ok_or_else(|| encode_error(path, "JXL animation buffer size overflow"))
}

#[cfg(feature = "img-jxl")]
fn jxl_reserve_slot<T>(
    path: &Path,
    vec: &mut Vec<T>,
    next_len: usize,
    base_bytes: u64,
    other_bytes: u64,
    limit: u64,
    label: &str,
) -> Result<u64, PipelineError> {
    let elem = std::mem::size_of::<T>();
    if vec.capacity() >= next_len {
        return jxl_vec_cap_bytes(path, vec.capacity(), elem);
    }
    let extra = next_len.saturating_sub(vec.len());
    let max_step = MAX_ANIM_FRAMES.saturating_sub(vec.len()).max(extra);
    let step = vec.capacity().clamp(16, 4_096).max(extra).min(max_step);
    let fits = |add: usize| -> Result<bool, PipelineError> {
        let proj_cap = vec
            .len()
            .checked_add(add)
            .ok_or_else(|| encode_error(path, "JXL animation buffer size overflow"))?;
        let bytes = jxl_vec_cap_bytes(path, proj_cap, elem)?;
        Ok(jxl_checked_sum3(path, base_bytes, other_bytes, bytes)? <= limit)
    };
    let chosen_add = if fits(step)? {
        step
    } else if fits(extra)? {
        extra
    } else {
        return Err(encode_error(
            path,
            format!("JXL animation {label} exceeds the shared scratch memory budget"),
        ));
    };
    vec.try_reserve_exact(chosen_add)
        .map_err(|_| encode_error(path, format!("JXL animation {label} allocation failed")))?;
    let actual_bytes = jxl_vec_cap_bytes(path, vec.capacity(), elem)?;
    if jxl_checked_sum3(path, base_bytes, other_bytes, actual_bytes)? > limit {
        return Err(encode_error(
            path,
            format!("JXL animation {label} exceeds the shared scratch memory budget"),
        ));
    }
    Ok(actual_bytes)
}

/// Encodes an animated JPEG XL stream. Unlike GIF/WebP/APNG, `fc-jxl-enc`
/// takes the whole animation slice at once, so frames are accumulated under an
/// explicit byte budget shared with the encoder before the single encode call.
/// The caller owns the staging file and commits it only after this function
/// returns successfully.
// Collection, budget accounting and the lossy/lossless encode setup stay in
// one pass so every buffered frame is charged before the encoder sees it.
#[allow(
    clippy::too_many_lines,
    reason = "frame collection, budget accounting and encode setup share one pass"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "JXL collects the whole animation, so quality, timing, worker cap, budgets, observer and writer are all explicit"
)]
#[cfg(feature = "img-jxl")]
fn encode_jxl_animation_stream<P, O: ExecutionObserver>(
    quality: VideoQuality,
    worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    max_inflight_bytes: u64,
    decoded_budget: u64,
    resource_budget: &ResourceBudget,
    observer: &O,
    produce: P,
) -> Result<u64, PipelineError>
where
    P: FnOnce(
        &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    let path = Path::new("animation-jxl-encoder");
    // Buffered frame pixels, outer Vec capacities, the `pending` slice table,
    // and the encoder's working set all stay live together during encoding, so
    // they share one scratch ceiling derived from the validated ResourceBudget.
    let scratch_cap = resource_budget.max_scratch_bytes().get();
    let effective_budget = decoded_budget.min(scratch_cap).min(max_inflight_bytes);
    let lossless = quality.get() == 100;
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut durations: Vec<u32> = Vec::new();
    let mut dimensions: Option<(u32, u32, u8)> = None;
    let mut encoder_headroom = 0_u64;
    let mut pixel_cap_bytes = 0_u64;
    {
        let mut push = |info: AnimFrameInfo, pixels: &[u8]| -> Result<(), PipelineError> {
            // Mid-animation cancellation must abort before another frame is
            // buffered; the caller's StagingTarget drops the temp file.
            if observer.is_cancelled() {
                return Err(PipelineError::Cancelled);
            }
            if frames.len() >= MAX_ANIM_FRAMES {
                return Err(encode_error(
                    path,
                    "JXL animation exceeds the 1,000,000-frame limit",
                ));
            }
            let dims = (info.width, info.height, info.channels);
            match dimensions {
                Some(expected) if expected != dims => {
                    return Err(encode_error(
                        path,
                        format!(
                            "JXL animation frames must share dimensions and pixel layout; expected {}x{} ({} ch), got {}x{} ({} ch)",
                            expected.0, expected.1, expected.2, dims.0, dims.1, dims.2
                        ),
                    ));
                }
                Some(_) => {}
                None => {
                    if info.width == 0
                        || info.height == 0
                        || info.width > u32::from(u16::MAX)
                        || info.height > u32::from(u16::MAX)
                    {
                        return Err(encode_error(
                            path,
                            format!("invalid JXL animation dimensions {}x{}", dims.0, dims.1),
                        ));
                    }
                    if !matches!(info.channels, 3 | 4) {
                        return Err(encode_error(
                            path,
                            format!("unsupported JXL pixel layout: {} channels", info.channels),
                        ));
                    }
                    let layout = if info.channels == 4 {
                        JxlEncPixelFormat::Rgba8
                    } else {
                        JxlEncPixelFormat::Rgb8
                    };
                    let min_work = jxl_animation_min_working_bytes(
                        info.width as usize,
                        info.height as usize,
                        layout,
                        lossless,
                    )
                    .map_err(|err| {
                        encode_error(path, format!("JXL animation working-size error: {err}"))
                    })?;
                    encoder_headroom = u64::try_from(min_work).unwrap_or(u64::MAX);
                    dimensions = Some(dims);
                }
            }
            let expected_len = byte_len(info.width, info.height, usize::from(info.channels))?;
            if pixels.len() != expected_len {
                return Err(encode_error(
                    path,
                    "JXL animation frame has the wrong pixel buffer length",
                ));
            }
            let next_len = frames
                .len()
                .checked_add(1)
                .ok_or_else(|| encode_error(path, "JXL animation frame count overflow"))?;
            let frame_bytes = u64::try_from(expected_len).unwrap_or(u64::MAX);
            let next_pixel_est = pixel_cap_bytes
                .checked_add(frame_bytes)
                .ok_or_else(|| encode_error(path, "JXL animation buffer size overflow"))?;
            let pending_est =
                jxl_vec_cap_bytes(path, next_len, std::mem::size_of::<JxlEncoderFrame<'_>>())?;
            // Reserve the chosen mode's real preflight working-memory need
            // while buffering so streams without enough encoder headroom fail
            // during admission rather than after buffering every frame.
            let base_est = jxl_checked_sum3(path, next_pixel_est, pending_est, encoder_headroom)?;
            let dur_cap_bytes =
                jxl_vec_cap_bytes(path, durations.capacity(), std::mem::size_of::<u32>())?;
            let frames_cap_bytes = jxl_reserve_slot(
                path,
                &mut frames,
                next_len,
                base_est,
                dur_cap_bytes,
                effective_budget,
                "frame table",
            )?;
            let dur_cap_bytes = jxl_reserve_slot(
                path,
                &mut durations,
                next_len,
                base_est,
                frames_cap_bytes,
                effective_budget,
                "duration table",
            )?;
            let mut copy = Vec::new();
            copy.try_reserve_exact(expected_len)
                .map_err(|_| encode_error(path, "JXL animation frame allocation failed"))?;
            let copy_cap = u64::try_from(copy.capacity()).unwrap_or(u64::MAX);
            let next_pixel_actual = pixel_cap_bytes
                .checked_add(copy_cap)
                .ok_or_else(|| encode_error(path, "JXL animation buffer size overflow"))?;
            let base_actual =
                jxl_checked_sum3(path, next_pixel_actual, pending_est, encoder_headroom)?;
            if jxl_checked_sum3(path, base_actual, frames_cap_bytes, dur_cap_bytes)?
                > effective_budget
            {
                return Err(encode_error(
                    path,
                    "JXL animation exceeds the shared scratch memory budget",
                ));
            }
            copy.extend_from_slice(pixels);
            pixel_cap_bytes = next_pixel_actual;
            frames.push(copy);
            durations.push(jxl_duration_ticks(info.duration_us));
            Ok(())
        };
        produce(&mut push)?;
    }
    let (width, height, channels) =
        dimensions.ok_or_else(|| encode_error(path, "JXL animation source produced no frames"))?;
    let frames_cap_bytes =
        jxl_vec_cap_bytes(path, frames.capacity(), std::mem::size_of::<Vec<u8>>())?;
    let durations_cap_bytes =
        jxl_vec_cap_bytes(path, durations.capacity(), std::mem::size_of::<u32>())?;
    let base_retained =
        jxl_checked_sum3(path, pixel_cap_bytes, frames_cap_bytes, durations_cap_bytes)?;
    let pending_est = jxl_vec_cap_bytes(
        path,
        frames.len(),
        std::mem::size_of::<JxlEncoderFrame<'_>>(),
    )?;
    if jxl_checked_sum3(path, base_retained, pending_est, encoder_headroom)? > effective_budget {
        return Err(encode_error(
            path,
            "JXL animation leaves insufficient scratch memory for the encoder",
        ));
    }
    let mut pending: Vec<JxlEncoderFrame<'_>> = Vec::new();
    pending
        .try_reserve_exact(frames.len())
        .map_err(|_| encode_error(path, "JXL animation pending-frame table allocation failed"))?;
    for (pixels, duration) in frames.iter().zip(durations.iter()) {
        pending.push(JxlEncoderFrame {
            pixels: pixels.as_slice(),
            duration: *duration,
        });
    }
    let pending_cap_bytes = jxl_vec_cap_bytes(
        path,
        pending.capacity(),
        std::mem::size_of::<JxlEncoderFrame<'_>>(),
    )?;
    let retained_bytes = base_retained
        .checked_add(pending_cap_bytes)
        .ok_or_else(|| encode_error(path, "JXL animation buffer size overflow"))?;
    let remaining_scratch = scratch_cap.checked_sub(retained_bytes).ok_or_else(|| {
        encode_error(
            path,
            "JXL animation exceeds the shared scratch memory budget",
        )
    })?;
    let remaining_for_encoder =
        JXL_MAX_WORKING_BYTES.min(usize::try_from(remaining_scratch).unwrap_or(usize::MAX));
    if u64::try_from(remaining_for_encoder).unwrap_or(u64::MAX) < encoder_headroom {
        return Err(encode_error(
            path,
            "JXL animation leaves insufficient scratch memory for the encoder",
        ));
    }
    let layout = if channels == 4 {
        JxlEncPixelFormat::Rgba8
    } else {
        JxlEncPixelFormat::Rgb8
    };
    let num_loops = match loop_count {
        AnimationLoop::Infinite => 0,
        AnimationLoop::Times(times) => u32::from(times.get()),
    };
    let animation = JxlAnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops,
    };
    // `worker_threads` is already clamped to `animation_worker_limit` by the
    // budget-aware caller. Re-clamp against the per-frame limit co-located
    // here so a mobile 4K-class frame pins JXL threads to at most 2 while
    // desktop budgets keep the caller cap exactly; never zero.
    let threads = worker_threads.clamp(
        1,
        animation_worker_limit_for_frame(resource_budget, width, height),
    );
    let config = JxlEncodeConfig {
        distance: if lossless {
            0.0
        } else {
            jxl_distance_from_quality(f32::from(quality.get()))
        },
        lossless,
        speed: JxlSpeed::Medium,
        num_threads: threads,
        max_output_bytes: JxlEncodeConfig::default()
            .max_output_bytes
            .min(remaining_for_encoder),
        max_working_bytes: remaining_for_encoder,
    };
    let encoded = jxl_encode_animation(
        &pending,
        width as usize,
        height as usize,
        layout,
        &animation,
        &config,
    )
    .map_err(|err| encode_error(path, format!("JXL animation encoding failed: {err}")))?;
    if encoded.is_empty() {
        return Err(encode_error(path, "JXL encoder produced no output"));
    }
    let mut out = BufWriter::new(file);
    out.write_all(&encoded)
        .map_err(|source| io_error(path, source))?;
    out.flush().map_err(|source| io_error(path, source))?;
    Ok(u64::try_from(frames.len()).unwrap_or(u64::MAX))
}

/// Rounds `index * scale / fps` with exact `u128` arithmetic, so a long stream
/// never accumulates the per-frame error of a floating-point clock.
fn rational_boundary_ticks(index: u64, scale: u128, fps: RationalFps) -> u128 {
    let numerator = u128::from(fps.numerator()).max(1);
    u128::from(index)
        .checked_mul(u128::from(fps.denominator()))
        .and_then(|ticks| ticks.checked_mul(scale))
        .and_then(|ticks| ticks.checked_add(numerator / 2))
        .unwrap_or(u128::MAX)
        / numerator
}

fn clock_pts_us(index: u64, fps: RationalFps) -> i64 {
    i64::try_from(rational_boundary_ticks(index, 1_000_000, fps)).unwrap_or(i64::MAX)
}

fn clock_duration_us(index: u64, fps: RationalFps) -> u64 {
    let start = clock_pts_us(index, fps);
    let end = clock_pts_us(index.saturating_add(1), fps);
    u64::try_from(end.saturating_sub(start))
        .unwrap_or(u64::MAX)
        .max(1)
}

/// APNG's delay rational, JXL's 1000 Hz ticks and AVIF/HEIC's millisecond
/// samples all quantise one frame's duration to whole milliseconds. Quantise
/// *cumulative boundaries* in that shared time base and derive each frame's
/// duration from adjacent boundaries, otherwise 24 fps emits `41_666/41_667` µs
/// that every container rounds up to 42 ms: 240 frames would play for 10.08 s.
fn container_boundary_ms(index: u64, fps: RationalFps) -> u64 {
    u64::try_from(rational_boundary_ticks(index, 1_000, fps)).unwrap_or(u64::MAX)
}

/// Emission timing rewritten onto the container's exact time base.
///
/// An emission with explicit timing carries the source's exact VFR timestamps
/// and must be passed through untouched. A clock-driven emission reproduces
/// its `pts_us` and `duration_us` exactly from `fps`, so that comparison safely
/// distinguishes the two without changing the public emission API.
fn container_timing(emission: TemporalEmission, offset: u32) -> TemporalFrameTiming {
    let timing = emission.timing(offset);
    let fps = emission.output_fps();
    if timing.pts_us != clock_pts_us(timing.index, fps)
        || timing.duration_us != clock_duration_us(timing.index, fps)
    {
        return timing;
    }
    let start = container_boundary_ms(timing.index, fps);
    let end = container_boundary_ms(timing.index.saturating_add(1), fps);
    TemporalFrameTiming {
        duration_us: end.saturating_sub(start).saturating_mul(1_000).max(1),
        ..timing
    }
}

/// Drives a bounded, ordered animation encode from a frame producer.
///
/// The producer pushes raw RGB frames; worker threads quantise/encode them in
/// parallel and a dedicated writer emits them in strict display order.
/// Animation encode where the producer has already made the temporal decision.
///
/// The producer passes `Some(Emission)` alongside each kept frame when a
/// temporal filter is active, or `None` when it is inactive. A dropped frame
/// never reaches the spatial filter or the encoder; a kept frame is resized
/// exactly once and emitted `count` times with distinct, drift-free timestamps.
/// With `None` the source frame is emitted exactly once with its original
/// presentation time and duration, so VFR source timing is never rewritten by
/// an inactive temporal filter.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as [`encode_animation_stream`].
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "the filter entry point carries the callback type, container/quality/timing, writer, budget and observer explicitly"
)]
pub(crate) fn encode_animation_stream_with_filters<F, P, O: ExecutionObserver>(
    format: VideoContainerFormat,
    quality: VideoQuality,
    worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    spatial: &F,
    budget: &ResourceBudget,
    observer: &O,
    produce: P,
) -> Result<u64, PipelineError>
where
    F: crate::filter_hook::SpatialFilter,
    P: FnOnce(
        &mut dyn FnMut(
            AnimFrameInfo,
            &[u8],
            Option<crate::filter_hook::TemporalEmission>,
        ) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    use crate::filter_hook::{PackedFormat, PackedSource};

    let mut spatial_state = spatial.new_state_with_max_bytes(budget.max_scratch_bytes_usize());
    let mut filtered = Vec::new();
    let wrapped = move |emit: &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>| {
        produce(&mut |info: AnimFrameInfo, pixels: &[u8], emission| {
            if emission.is_some_and(crate::filter_hook::TemporalEmission::is_dropped) {
                return Ok(());
            }
            let mut base = info;
            let mut out_pixels = pixels;
            if spatial.is_active() {
                // The frame-pool preflight bounds raw pixels, not the filter's
                // private workspace; charge that against the scratch ceiling
                // before creating or growing state for this geometry.
                let (dst_w, dst_h) = spatial.target_dimensions(info.width, info.height)?;
                let workspace = spatial.workspace_bytes(info.width, info.height, dst_w, dst_h);
                let scratch_cap = budget.max_scratch_bytes().get();
                if workspace > scratch_cap {
                    return Err(PipelineError::SpatialFilterFailed {
                        reason: format!(
                            "spatial filter needs {workspace} scratch bytes, exceeding the {scratch_cap}-byte budget"
                        ),
                    });
                }
                let packed = if info.channels == 4 {
                    PackedFormat::Rgba8
                } else {
                    PackedFormat::Rgb8
                };
                let result = spatial.filter_packed(
                    &mut spatial_state,
                    &mut filtered,
                    PackedSource {
                        pixels,
                        width: info.width,
                        height: info.height,
                        format: packed,
                    },
                )?;
                out_pixels =
                    filtered
                        .get(..result.byte_len)
                        .ok_or_else(|| PipelineError::EncodeFailed {
                            path: std::path::PathBuf::new(),
                            reason: "spatial filter output exceeded its reusable buffer".to_owned(),
                        })?;
                base.width = result.width;
                base.height = result.height;
                base.channels = if result.format == PackedFormat::Rgba8 {
                    4
                } else {
                    3
                };
            }
            if let Some(emission) = emission {
                for offset in 0..emission.count() {
                    let timing = container_timing(emission, offset);
                    base.pts_us = timing.pts_us;
                    base.duration_us = timing.duration_us;
                    emit(base, out_pixels)?;
                }
            } else {
                // Inactive temporal filter: keep the source's exact VFR timing.
                emit(base, out_pixels)?;
            }
            Ok(())
        })
    };
    // Every working-set ceiling comes from the run's validated budget, and the
    // observer is checked again after each frame is admitted to the encoder.
    encode_animation_stream_bounded(
        format,
        quality,
        worker_threads,
        loop_count,
        file,
        animation_memory_limit(budget),
        1,
        animation_decoded_budget(budget),
        animation_worker_limit(budget),
        #[cfg(any(
            feature = "img-jxl",
            feature = "img-avif-enc",
            feature = "img-heic-enc"
        ))]
        budget,
        observer,
        wrapped,
    )
}

/// Historical unobserved entry point, retained for synthetic fixtures.
#[cfg(test)]
pub(crate) fn encode_animation_stream<P>(
    format: VideoContainerFormat,
    quality: VideoQuality,
    worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    produce: P,
) -> Result<u64, PipelineError>
where
    P: FnOnce(
        &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    // Historical unobserved entry point: the desktop budget reproduces the old
    // constants exactly, so fixture and test callers keep their prior limits.
    let desktop = ResourceBudget::desktop_default();
    let observer = NoopObserver;
    encode_animation_stream_bounded(
        format,
        quality,
        worker_threads,
        loop_count,
        file,
        u64::MAX,
        1,
        animation_decoded_budget(&desktop),
        animation_worker_limit(&desktop),
        #[cfg(any(
            feature = "img-jxl",
            feature = "img-avif-enc",
            feature = "img-heic-enc"
        ))]
        &desktop,
        &observer,
        produce,
    )
}

/// Byte-weighted admission window for the ordered animation encoder.
///
/// `sync_channel` capacities count frames, so a two-slot-per-worker window can
/// still retain gigabytes once a filtered frame is large. This gate charges
/// the real pixel length of each admitted frame and releases it only after the
/// writer has committed that frame in display order. A frame larger than the
/// ceiling is admitted alone, so a single-frame animation stays encodable.
struct ByteAdmission {
    limit: u64,
    outstanding: Mutex<u64>,
    changed: Condvar,
}

impl ByteAdmission {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            outstanding: Mutex::new(0),
            changed: Condvar::new(),
        }
    }

    fn acquire<O: ExecutionObserver>(&self, bytes: u64, observer: &O) -> Result<(), PipelineError> {
        if self.limit == u64::MAX {
            return Ok(());
        }
        let mut used = self
            .outstanding
            .lock()
            .map_err(|_| PipelineError::WorkerPanicked)?;
        loop {
            if observer.is_cancelled() {
                return Err(PipelineError::Cancelled);
            }
            let next_used = used.saturating_add(bytes);
            if *used == 0 || next_used <= self.limit {
                *used = next_used;
                return Ok(());
            }
            // A failed writer aborts the gate and wakes us; the timeout also
            // keeps a cancellation request responsive while workers drain.
            let (next, _) = self
                .changed
                .wait_timeout(used, std::time::Duration::from_millis(50))
                .map_err(|_| PipelineError::WorkerPanicked)?;
            used = next;
        }
    }

    fn release(&self, bytes: u64) {
        let mut used = self
            .outstanding
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *used = used.saturating_sub(bytes);
        drop(used);
        self.changed.notify_all();
    }

    fn abort(&self) {
        let mut used = self
            .outstanding
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *used = 0;
        drop(used);
        self.changed.notify_all();
    }
}

/// Bounded variant used by frame stacks. `max_inflight_bytes` caps the total
/// raw pixels held by the admission queue, prepared jobs and pending writes;
/// `bytes_per_frame` scales that budget to the plan's actual frame size so an
/// 8K stack cannot multiply a small worker count into gigabytes of RAM. A
/// single frame larger than the budget is still encoded through one worker,
/// with memory bounded to that one frame. Slot counts alone cannot enforce the
/// ceiling when a filter changes frame size, so admission also charges every
/// frame's real pixel length until the writer commits it.
// The format branches, worker setup and ordered writer share one bounded
// admission protocol; splitting them would duplicate the slot accounting.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "flat budget knobs and per-format single-shot branches share one admission protocol"
)]
pub(crate) fn encode_animation_stream_bounded<P, O: ExecutionObserver>(
    format: VideoContainerFormat,
    quality: VideoQuality,
    worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    max_inflight_bytes: u64,
    bytes_per_frame: u64,
    #[cfg_attr(not(feature = "img-jxl"), allow(unused_variables))] decoded_budget: u64,
    worker_cap: usize,
    // Only the cfg-gated encoder backends consume the budget.
    #[cfg(any(
        feature = "img-jxl",
        feature = "img-avif-enc",
        feature = "img-heic-enc"
    ))]
    budget: &ResourceBudget,
    observer: &O,
    produce: P,
) -> Result<u64, PipelineError>
where
    P: FnOnce(
        &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    #[cfg(feature = "img-avif-enc")]
    if format == VideoContainerFormat::Avif {
        return crate::avif_anim::encode_avif_animation_stream_with_budget(
            quality,
            worker_threads.clamp(1, worker_cap),
            loop_count,
            file,
            max_inflight_bytes,
            budget,
            produce,
        );
    }
    #[cfg(not(feature = "img-avif-enc"))]
    if format == VideoContainerFormat::Avif {
        return Err(PipelineError::feature_disabled(
            std::path::Path::new(format.extension()),
            "AVIF animation encoding",
            "img-avif-enc",
        ));
    }
    #[cfg(feature = "img-heic-enc")]
    if format == VideoContainerFormat::Heic {
        return crate::heic_anim::encode_heic_animation_stream_with_budget(
            quality,
            worker_threads.clamp(1, worker_cap),
            loop_count,
            file,
            max_inflight_bytes,
            budget,
            produce,
        );
    }
    #[cfg(not(feature = "img-heic-enc"))]
    if format == VideoContainerFormat::Heic {
        return Err(PipelineError::feature_disabled(
            std::path::Path::new(format.extension()),
            "HEIC animation encoding",
            "img-heic-enc",
        ));
    }
    #[cfg(feature = "img-jxl")]
    if format == VideoContainerFormat::Jxl {
        return encode_jxl_animation_stream(
            quality,
            worker_threads.clamp(1, worker_cap),
            loop_count,
            file,
            max_inflight_bytes,
            decoded_budget,
            budget,
            observer,
            produce,
        );
    }
    #[cfg(not(feature = "img-jxl"))]
    if format == VideoContainerFormat::Jxl {
        return Err(PipelineError::feature_disabled(
            std::path::Path::new(format.extension()),
            "JPEG XL animation encoding",
            "img-jxl",
        ));
    }
    let workers = worker_threads.clamp(1, worker_cap);
    // Two admission slots per worker (one queued, one being prepared) plus one
    // reserved for the ordered writer. Every slot costs one raw frame.
    let mut capacity = workers.saturating_mul(2).max(1);
    if max_inflight_bytes != u64::MAX {
        let frame_bytes = bytes_per_frame.max(1);
        let slot_budget = max_inflight_bytes / frame_bytes.saturating_mul(2);
        let slot_budget = usize::try_from(slot_budget).unwrap_or(usize::MAX).max(1);
        capacity = capacity.min(slot_budget);
    }
    let workers = workers.min(capacity).max(1);
    let admission = Arc::new(ByteAdmission::new(max_inflight_bytes));
    thread::scope(|scope| -> Result<u64, PipelineError> {
        let (job_tx, job_rx) = mpsc::sync_channel::<AnimJob>(capacity);
        let (ready_tx, ready_rx) =
            mpsc::sync_channel::<(usize, AnimFrameInfo, PreparedFrame)>(capacity);
        // One admission token per outstanding frame, carrying its real byte
        // length. Tokens are consumed only after an ordered write, so
        // out-of-order arrivals cannot accumulate an unbounded pending map and
        // the byte gate cannot overcount frames still in flight. Dropping the
        // writer closes this channel and immediately wakes a blocked producer.
        let (slot_tx, slot_rx) = mpsc::sync_channel::<usize>(capacity);
        let job_rx = Arc::new(Mutex::new(job_rx));

        let workers_handles =
            spawn_animation_workers(scope, workers, format, quality, job_rx, ready_tx)?;

        let writer_admission = Arc::clone(&admission);
        let writer = thread::Builder::new()
            .name("fastconv-anim-writer".to_owned())
            .spawn_scoped(scope, move || -> Result<u64, PipelineError> {
                let result = write_animation_frames(
                    format,
                    loop_count,
                    file,
                    ready_rx,
                    slot_rx,
                    &writer_admission,
                );
                // A failed writer must wake a producer blocked on the byte gate.
                writer_admission.abort();
                result
            })
            .map_err(PipelineError::WorkerStartFailed)?;

        let mut cumulative_us = 0_u64;
        let mut emitted_delay = 0_u64;
        let mut expected_dims: Option<(u32, u32, u8)> = None;
        let mut index = 0_usize;
        let produced = {
            let mut push = |info: AnimFrameInfo, rgb: &[u8]| -> Result<(), PipelineError> {
                // Check before admission: a cancelled run stops after the
                // current frame instead of filling the bounded queue.
                if observer.is_cancelled() {
                    return Err(PipelineError::Cancelled);
                }
                push_animation_frame(
                    format,
                    info,
                    rgb,
                    &mut cumulative_us,
                    &mut emitted_delay,
                    &mut expected_dims,
                    index,
                    &job_tx,
                    &slot_tx,
                    admission.as_ref(),
                    observer,
                )?;
                index = index.saturating_add(1);
                Ok(())
            };
            produce(&mut push)
        };
        drop(job_tx);

        let mut worker_error = None;
        for handle in workers_handles {
            match handle.join() {
                Ok(Err(err)) => {
                    if worker_error.is_none() {
                        worker_error = Some(err);
                    }
                }
                Ok(Ok(())) => {}
                Err(_) => {
                    if worker_error.is_none() {
                        worker_error = Some(PipelineError::WorkerPanicked);
                    }
                }
            }
        }
        let written = match writer.join() {
            Ok(result) => result,
            Err(_) => Err(PipelineError::WorkerPanicked),
        };
        if let Some(err) = worker_error {
            return Err(err);
        }
        match produced {
            Ok(()) => written,
            Err(PipelineError::WorkerPanicked) => match written {
                Err(err) => Err(err),
                Ok(_) => Err(PipelineError::WorkerPanicked),
            },
            Err(err) => Err(err),
        }
    })
}

// `push_animation_frame` keeps the mutable timing state in one place so the
// producer closure itself stays tiny.
#[allow(
    clippy::too_many_arguments,
    reason = "format, timing, pixel data, both admission gates and index are one explicit hand-off"
)]
fn push_animation_frame<O: ExecutionObserver>(
    format: VideoContainerFormat,
    info: AnimFrameInfo,
    rgb: &[u8],
    cumulative_us: &mut u64,
    emitted_delay: &mut u64,
    expected_dims: &mut Option<(u32, u32, u8)>,
    index: usize,
    job_tx: &mpsc::SyncSender<AnimJob>,
    slot_tx: &mpsc::SyncSender<usize>,
    admission: &ByteAdmission,
    observer: &O,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-encoder");
    let dims = (info.width, info.height, info.channels);
    match expected_dims {
        Some(expected) if *expected != dims => {
            return Err(encode_error(
                path,
                format!(
                    "animation frames must share dimensions and pixel layout; expected {}x{} ({} ch), got {}x{} ({} ch)",
                    expected.0, expected.1, expected.2, dims.0, dims.1, dims.2
                ),
            ));
        }
        Some(_) => {}
        None => {
            let (max_w, max_h) = match format {
                VideoContainerFormat::Gif
                | VideoContainerFormat::Apng
                | VideoContainerFormat::Jxl
                | VideoContainerFormat::Avif
                | VideoContainerFormat::Heic => (u32::from(u16::MAX), u32::from(u16::MAX)),
                VideoContainerFormat::Webp => (16_383, 16_383),
                _ => return Err(encode_error(path, "unsupported animation output")),
            };
            if info.width == 0 || info.height == 0 || info.width > max_w || info.height > max_h {
                return Err(encode_error(
                    path,
                    format!("invalid animation dimensions {}x{}", dims.0, dims.1),
                ));
            }
            *expected_dims = Some((info.width, info.height, info.channels));
        }
    }
    let channels = match info.channels {
        3 | 4 => usize::from(info.channels),
        other => {
            return Err(encode_error(
                path,
                format!("unsupported animation pixel layout: {other} channels"),
            ));
        }
    };
    if rgb.len() != byte_len(info.width, info.height, channels)? {
        return Err(encode_error(
            path,
            "animation frame has the wrong pixel buffer length",
        ));
    }
    // Charge the real frame length, then wait for a frame slot. The writer
    // releases the charged bytes only after committing this frame in order.
    let frame_bytes = u64::try_from(rgb.len()).unwrap_or(u64::MAX);
    admission.acquire(frame_bytes, observer)?;
    // A failed writer closes the channel (and aborts the byte gate) so this
    // send fails instead of deadlocking.
    slot_tx
        .send(rgb.len())
        .map_err(|_| PipelineError::WorkerPanicked)?;
    *cumulative_us = cumulative_us.saturating_add(info.duration_us);
    let target = if format == VideoContainerFormat::Gif {
        cumulative_us.saturating_add(5_000) / 10_000
    } else {
        cumulative_us.saturating_add(500) / 1_000
    };
    let max_delay = if format == VideoContainerFormat::Gif {
        u64::from(u16::MAX)
    } else {
        0x00FF_FFFF_u64
    };
    let raw_delay = target.saturating_sub(*emitted_delay);
    let delay = raw_delay.clamp(1, max_delay);
    // Even when the requested delay exceeds the container maximum, the next
    // frame must start after the delay actually written, not the ideal target.
    *emitted_delay = emitted_delay.saturating_add(delay);
    job_tx
        .send(AnimJob {
            index,
            info,
            rgb: rgb.to_vec(),
            delay: u32::try_from(delay).unwrap_or(u32::MAX),
        })
        .map_err(|_| PipelineError::WorkerPanicked)
}

/// Emits one RFC 9649 `ANMF` chunk with a nested VP8/VP8L frame and returns its
/// total on-disk size (including the eight-byte chunk header).
fn write_webp_frame(
    out: &mut BufWriter<&File>,
    info: AnimFrameInfo,
    inner: &[u8],
    delay_ms: u32,
) -> Result<u64, PipelineError> {
    let path = Path::new("webp-encoder");
    let size = 16_u64
        .checked_add(u64::try_from(inner.len()).unwrap_or(u64::MAX))
        .ok_or_else(|| encode_error(path, "ANMF size overflow"))?;
    let width_minus_1 = info.width.saturating_sub(1).to_le_bytes();
    let height_minus_1 = info.height.saturating_sub(1).to_le_bytes();
    let delay = delay_ms.to_le_bytes();
    let mut header = [0_u8; 24];
    header[0..4].copy_from_slice(b"ANMF");
    header[4..8].copy_from_slice(&u32::try_from(size).unwrap_or(u32::MAX).to_le_bytes());
    // x=0, y=0 as two 24-bit little-endian fields (bytes 8..14 remain zero).
    header[14..17].copy_from_slice(&width_minus_1[..3]);
    header[17..20].copy_from_slice(&height_minus_1[..3]);
    header[20..23].copy_from_slice(&delay[..3]);
    header[23] = 0x02;
    out.write_all(&header)
        .map_err(|source| io_error(path, source))?;
    out.write_all(inner)
        .map_err(|source| io_error(path, source))?;
    size.checked_add(8)
        .ok_or_else(|| encode_error(path, "ANMF chunk size overflow"))
}

/// Writes one APNG frame. Every frame is a full-canvas snapshot with `Source`
/// blending and `None` disposal, so compositing is deterministic and independent
/// of the source format's disposal semantics.
fn write_apng_frame(
    writer: &mut PngWriter<BufWriter<&File>>,
    info: AnimFrameInfo,
    pixels: &[u8],
) -> Result<(), PipelineError> {
    let path = Path::new("animation-apng-encoder");
    let (num, den) = apng_delay_rational(info.duration_us);
    writer
        .set_frame_delay(num, den)
        .map_err(|err| encode_error(path, format!("APNG frame delay failed: {err}")))?;
    writer
        .set_dispose_op(PngDisposeOp::None)
        .map_err(|err| encode_error(path, format!("APNG dispose op failed: {err}")))?;
    writer
        .set_blend_op(PngBlendOp::Source)
        .map_err(|err| encode_error(path, format!("APNG blend op failed: {err}")))?;
    writer
        .write_image_data(pixels)
        .map_err(|err| encode_error(path, format!("APNG frame encode failed: {err}")))
}

/// IEEE CRC-32 (the PNG chunk checksum) computed bit by bit; no extra
/// dependency is needed just to patch the `acTL` frame count at finish time.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// The encoder is told `u32::MAX` frames up front so it never stops emitting
/// `fcTL` early. At finish we patch `num_frames` (and refresh its CRC) with the
/// real count. Layout is fixed: 8-byte signature + 25-byte IHDR + 8-byte acTL
/// header, because no optional chunks are added to the encoder.
fn patch_apng_frame_count(
    path: &Path,
    mut file: &File,
    num_frames: u32,
    num_plays: u32,
) -> Result<(), PipelineError> {
    const ACTL_START: usize = 33;
    const ACTL_DATA: usize = ACTL_START + 8;
    const ACTL_END: usize = ACTL_DATA + 8;
    if num_frames == 0 {
        return Err(encode_error(path, "APNG source produced no frames"));
    }
    let mut prefix = [0_u8; ACTL_END + 4];
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.read_exact(&mut prefix))
        .map_err(|source| io_error(path, source))?;
    if prefix[..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        || prefix[8..12] != 13_u32.to_be_bytes()
        || prefix[12..16] != *b"IHDR"
        || prefix[33..37] != 8_u32.to_be_bytes()
        || prefix[37..41] != *b"acTL"
    {
        return Err(encode_error(path, "APNG header layout is unexpected"));
    }
    prefix[ACTL_DATA..ACTL_DATA + 4].copy_from_slice(&num_frames.to_be_bytes());
    prefix[ACTL_DATA + 4..ACTL_END].copy_from_slice(&num_plays.to_be_bytes());
    let checksum = crc32(&prefix[ACTL_START + 4..ACTL_END]);
    prefix[ACTL_END..ACTL_END + 4].copy_from_slice(&checksum.to_be_bytes());
    let offset = u64::try_from(ACTL_DATA).unwrap_or(0);
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.write_all(&prefix[ACTL_DATA..ACTL_END]))
        .and_then(|()| file.write_all(&prefix[ACTL_END..ACTL_END + 4]))
        .map_err(|source| io_error(path, source))
}

struct AnimationWriters<'a> {
    gif: Option<fc_gif::Encoder<BufWriter<&'a File>>>,
    webp: Option<BufWriter<&'a File>>,
    apng: Option<PngWriter<BufWriter<&'a File>>>,
    apng_frames: u64,
    apng_num_plays: u32,
    riff_len: u64,
    webp_has_alpha: bool,
}

impl AnimationWriters<'_> {
    fn new() -> Self {
        Self {
            gif: None,
            webp: None,
            apng: None,
            apng_frames: 0,
            apng_num_plays: 0,
            riff_len: 0,
            webp_has_alpha: false,
        }
    }

    fn is_empty(&self) -> bool {
        self.gif.is_none() && self.webp.is_none() && self.apng.is_none()
    }
}

fn init_animation_writer<'a>(
    format: VideoContainerFormat,
    loop_count: AnimationLoop,
    file: &'a File,
    info: AnimFrameInfo,
    prepared: &PreparedFrame,
) -> Result<AnimationWriters<'a>, PipelineError> {
    let path = Path::new("animation-encoder");
    let width = u16::try_from(info.width).unwrap_or(u16::MAX);
    let height = u16::try_from(info.height).unwrap_or(u16::MAX);
    match (format, prepared) {
        (VideoContainerFormat::Gif, PreparedFrame::Gif(_)) => {
            let mut encoder = fc_gif::Encoder::new(BufWriter::new(file), width, height, &[])
                .map_err(|err| encode_error(path, format!("GIF encoder failed: {err}")))?;
            // `Times` counts total plays; the GIF repeat extension counts
            // replays after the first one (`Finite(0)` means play once).
            let repeat = match loop_count {
                AnimationLoop::Infinite => fc_gif::Repeat::Infinite,
                AnimationLoop::Times(times) => {
                    fc_gif::Repeat::Finite(times.get().saturating_sub(1))
                }
            };
            encoder
                .set_repeat(repeat)
                .map_err(|err| encode_error(path, format!("GIF encoder failed: {err}")))?;
            Ok(AnimationWriters {
                gif: Some(encoder),
                webp: None,
                apng: None,
                apng_frames: 0,
                apng_num_plays: 0,
                riff_len: 0,
                webp_has_alpha: false,
            })
        }
        (VideoContainerFormat::Webp, PreparedFrame::Webp { has_alpha, .. }) => {
            let mut out = BufWriter::new(file);
            write_webp_header(&mut out, width, height, loop_count, *has_alpha)?;
            // 12-byte RIFF/WEBP prefix + 18-byte VP8X + 14-byte ANIM.
            Ok(AnimationWriters {
                gif: None,
                webp: Some(out),
                apng: None,
                apng_frames: 0,
                apng_num_plays: 0,
                riff_len: 44_u64,
                webp_has_alpha: *has_alpha,
            })
        }
        (VideoContainerFormat::Apng, PreparedFrame::Apng { compression, .. }) => {
            let num_plays = match loop_count {
                AnimationLoop::Infinite => 0,
                AnimationLoop::Times(times) => u32::from(times.get()),
            };
            let mut encoder = PngEncoder::new(BufWriter::new(file), info.width, info.height);
            encoder.set_color(if info.channels == 4 {
                PngColorType::Rgba
            } else {
                PngColorType::Rgb
            });
            encoder.set_depth(PngBitDepth::Eight);
            encoder.set_compression(*compression);
            // The real frame count is only known at finish; patch `acTL` then.
            encoder
                .set_animated(u32::MAX, num_plays)
                .map_err(|err| encode_error(path, format!("APNG setup failed: {err}")))?;
            let writer = encoder
                .write_header()
                .map_err(|err| encode_error(path, format!("APNG header failed: {err}")))?;
            Ok(AnimationWriters {
                gif: None,
                webp: None,
                apng: Some(writer),
                apng_frames: 0,
                apng_num_plays: num_plays,
                riff_len: 0,
                webp_has_alpha: false,
            })
        }
        _ => Err(encode_error(path, "animation encoder/format mismatch")),
    }
}

fn finish_animation_writer(
    writers: AnimationWriters<'_>,
    mut file: &File,
) -> Result<(), PipelineError> {
    let path = Path::new("animation-encoder");
    if let Some(encoder) = writers.gif {
        let mut buffered = encoder
            .into_inner()
            .map_err(|err| encode_error(path, format!("GIF encoder failed: {err}")))?;
        buffered.flush().map_err(|source| io_error(path, source))?;
    }
    if let Some(writer) = writers.apng {
        writer
            .finish()
            .map_err(|err| encode_error(path, format!("APNG finish failed: {err}")))?;
        let frames = u32::try_from(writers.apng_frames)
            .map_err(|_| encode_error(path, "APNG frame count exceeds u32"))?;
        patch_apng_frame_count(path, file, frames, writers.apng_num_plays)?;
    }
    if let Some(mut out) = writers.webp {
        out.flush().map_err(|source| io_error(path, source))?;
        if writers.riff_len > u64::from(u32::MAX).saturating_add(8) {
            return Err(encode_error(
                path,
                "animated WebP exceeds the 4 GiB RIFF limit",
            ));
        }
        let size = u32::try_from(writers.riff_len.saturating_sub(8))
            .unwrap_or(u32::MAX)
            .to_le_bytes();
        file.seek(SeekFrom::Start(4))
            .map_err(|source| io_error(path, source))?;
        file.write_all(&size)
            .map_err(|source| io_error(path, source))?;
        // RFC 9649: VP8X flags live at byte 20 (12-byte RIFF/WEBP + 8-byte VP8X header).
        // Patch the alpha bit from all written frames so later alpha frames are signalled.
        let vp8x_flags = [0x02 | if writers.webp_has_alpha { 0x10 } else { 0 }];
        file.seek(SeekFrom::Start(20))
            .map_err(|source| io_error(path, source))?;
        file.write_all(&vp8x_flags)
            .map_err(|source| io_error(path, source))?;
        file.flush().map_err(|source| io_error(path, source))?;
    }
    Ok(())
}

fn write_animation_frames(
    format: VideoContainerFormat,
    loop_count: AnimationLoop,
    file: &File,
    ready_rx: mpsc::Receiver<(usize, AnimFrameInfo, PreparedFrame)>,
    slot_rx: mpsc::Receiver<usize>,
    admission: &ByteAdmission,
) -> Result<u64, PipelineError> {
    let path = Path::new("animation-encoder");
    let mut pending: HashMap<usize, (AnimFrameInfo, PreparedFrame)> = HashMap::new();
    let mut next = 0_usize;
    let mut written = 0_u64;
    let mut writers = AnimationWriters::new();

    for (index, info, frame) in ready_rx {
        pending.insert(index, (info, frame));
        while let Some((frame_info, prepared)) = pending.remove(&next) {
            if let PreparedFrame::Failed(reason) = &prepared {
                return Err(encode_error(path, reason.clone()));
            }
            if writers.is_empty() {
                writers = init_animation_writer(format, loop_count, file, frame_info, &prepared)?;
            }
            if format == VideoContainerFormat::Apng {
                writers.apng_frames = writers.apng_frames.saturating_add(1);
            }
            let mut webp_bytes = 0_u64;
            match (
                &mut writers.gif,
                &mut writers.webp,
                &mut writers.apng,
                prepared,
            ) {
                (Some(encoder), _, _, PreparedFrame::Gif(frame)) => {
                    encoder
                        .write_frame(&frame)
                        .map_err(|err| encode_error(path, format!("GIF encode failed: {err}")))?;
                }
                (
                    _,
                    Some(out),
                    _,
                    PreparedFrame::Webp {
                        inner,
                        delay_ms,
                        has_alpha,
                    },
                ) => {
                    writers.webp_has_alpha |= has_alpha;
                    webp_bytes = write_webp_frame(out, frame_info, &inner, delay_ms)?;
                }
                (
                    _,
                    _,
                    Some(apng),
                    PreparedFrame::Apng {
                        pixels,
                        compression: _,
                    },
                ) => {
                    write_apng_frame(apng, frame_info, &pixels)?;
                }
                (_, _, _, PreparedFrame::Failed(reason)) => {
                    return Err(encode_error(path, reason));
                }
                _ => return Err(encode_error(path, "animation encoder/format mismatch")),
            }
            writers.riff_len = writers.riff_len.saturating_add(webp_bytes);
            next = next.saturating_add(1);
            written = written.saturating_add(1);
            // Release the slot only after the frame has been written in order;
            // receiving alone would let the pending map grow without bound.
            // The token also carries the bytes charged at admission.
            let frame_bytes = slot_rx.recv().map_err(|_| PipelineError::WorkerPanicked)?;
            admission.release(u64::try_from(frame_bytes).unwrap_or(u64::MAX));
        }
    }
    finish_animation_writer(writers, file)?;
    if !pending.is_empty() {
        return Err(encode_error(
            path,
            "animation frames were dropped out of order",
        ));
    }
    if written == 0 {
        return Err(encode_error(path, "animation source produced no frames"));
    }
    drop(slot_rx);
    Ok(written)
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;
    use std::fs;
    use std::num::NonZeroU16;

    /// Animation encoders patch chunk headers in place, so test files must be
    /// opened read-write just like `StagingTarget`'s reserved handles.
    fn create_rw(path: &Path) -> std::io::Result<File> {
        let mut options = fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(true);
        options.open(path)
    }

    fn info(w: u32, h: u32) -> AnimFrameInfo {
        AnimFrameInfo {
            width: w,
            height: h,
            pts_us: 0,
            duration_us: 100_000,
            channels: 3,
        }
    }

    #[test]
    fn mobile_4k_animation_cap_limits_only_mobile_4k_frames() {
        use std::num::{NonZeroU64, NonZeroUsize};
        // 8+ GiB mobile preset allows 4 animation workers in general.
        let mobile = ResourceBudget::mobile_preset(
            NonZeroU64::new(12 * 1024 * 1024 * 1024),
            NonZeroUsize::new(8),
        );
        assert!(mobile.prefer_performance_cores());
        assert_eq!(animation_worker_limit(&mobile), 4);
        // 4K-class frames (3840x2160 = 8,294,400 px) pin the cap to <= 2.
        assert_eq!(animation_worker_limit_for_frame(&mobile, 3840, 2160), 2);
        assert_eq!(
            animation_worker_limit_for_frame(&mobile, 4000, 2000),
            2,
            "exactly at the 8,000,000-pixel threshold is 4K-class"
        );
        // Smaller mobile frames keep the budget cap exactly.
        assert_eq!(animation_worker_limit_for_frame(&mobile, 1920, 1080), 4);
        assert_eq!(animation_worker_limit_for_frame(&mobile, 3999, 2000), 4);
        // Desktop budgets are 100% unchanged at every size.
        let desktop = ResourceBudget::desktop_default();
        assert_eq!(animation_worker_limit_for_frame(&desktop, 3840, 2160), 8);
        assert_eq!(animation_worker_limit_for_frame(&desktop, 1920, 1080), 8);
        assert!(animation_worker_limit_for_frame(&mobile, 3840, 2160) >= 1);
    }

    #[test]
    fn bt601_forward_and_inverse_roundtrip() {
        let colors: [(u8, u8, u8); 5] = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
            (16, 32, 48),
        ];
        for (red, green, blue) in colors {
            let (luma, chroma_u, chroma_v) =
                rgb_to_yuv_block(i32::from(red), i32::from(green), i32::from(blue));
            let luma_delta = i32::from(luma) - 16;
            let u_delta = i32::from(chroma_u) - 128;
            let v_delta = i32::from(chroma_v) - 128;
            let back = (
                clamp_u8((298 * luma_delta + 409 * v_delta + 128) >> 8),
                clamp_u8((298 * luma_delta - 100 * u_delta - 208 * v_delta + 128) >> 8),
                clamp_u8((298 * luma_delta + 516 * u_delta + 128) >> 8),
            );
            assert!(
                i32::from(back.0).abs_diff(i32::from(red)) <= 3,
                "red mismatch {red} -> {back:?}"
            );
            assert!(
                i32::from(back.1).abs_diff(i32::from(green)) <= 3,
                "green mismatch {green} -> {back:?}"
            );
            assert!(
                i32::from(back.2).abs_diff(i32::from(blue)) <= 3,
                "blue mismatch {blue} -> {back:?}"
            );
        }
        assert_eq!(rgb_to_yuv_block(255, 0, 0), (82, 90, 240));
    }

    #[test]
    fn apng_delay_rational_preserves_whole_seconds() {
        // 0.0001 fps means 10,000 s per frame; the old 2,000,000 divisor
        // reported 5,000 s instead.
        assert_eq!(apng_delay_rational(10_000_000_000), (10_000, 1));
        assert_eq!(apng_delay_rational(6_600_000_000), (6_600, 1));
        assert_eq!(apng_delay_rational(65_535_000_000), (u16::MAX, 1));
        assert_eq!(apng_delay_rational(65_536_000_000), (u16::MAX, 1));
        // Finer branches keep their millisecond/centisecond/decisecond units.
        assert_eq!(apng_delay_rational(100_000), (100, 1_000));
        assert_eq!(apng_delay_rational(65_535_000), (65_535, 1_000));
    }

    #[test]
    fn rgb_to_yuv420_pads_odd_dimensions() -> Result<(), PipelineError> {
        let mut rgb = vec![0_u8; 3 * 3 * 3];
        rgb[0..3].copy_from_slice(&[255, 0, 0]);
        rgb[3..6].copy_from_slice(&[0, 255, 0]);
        rgb[6..9].copy_from_slice(&[0, 0, 255]);
        rgb[18..21].copy_from_slice(&[255, 255, 255]);
        let frame = rgb_to_yuv420(info(3, 3), &rgb)?;
        assert_eq!((frame.width, frame.height), (4, 4));
        assert_eq!(frame.y.len(), 16);
        assert_eq!(frame.u.len(), 4);
        assert_eq!(frame.v.len(), 4);
        assert_eq!(frame.y[3], frame.y[2], "rightmost column replicated");
        assert_eq!(frame.y[12], frame.y[8], "bottom row replicated");
        assert_eq!(frame.y[15], frame.y[14], "bottom-right corner replicated");
        Ok(())
    }

    #[test]
    fn simd_rgb_to_yuv420_even_dimensions() -> Result<(), PipelineError> {
        let colors: [[u8; 3]; 8] = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [16, 32, 48],
            [180, 96, 40],
            [10, 200, 90],
            [90, 10, 200],
        ];
        let rgb: Vec<u8> = colors.iter().flatten().copied().collect();
        let frame = rgb_to_yuv420(info(4, 2), &rgb)?;
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!((frame.y.len(), frame.u.len(), frame.v.len()), (8, 2, 2));
        for (idx, color) in colors.iter().enumerate() {
            let want = rgb_to_yuv_block(
                i32::from(color[0]),
                i32::from(color[1]),
                i32::from(color[2]),
            )
            .0;
            assert!(
                frame.y[idx].abs_diff(want) <= 2,
                "SIMD luma for {color:?}: {} vs scalar {want}",
                frame.y[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn simd_opaque_rgba_matches_rgb_without_flattening() -> Result<(), PipelineError> {
        let colors: [[u8; 3]; 8] = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [16, 32, 48],
            [180, 96, 40],
            [10, 200, 90],
            [90, 10, 200],
        ];
        let rgb: Vec<u8> = colors.iter().flatten().copied().collect();
        let rgba: Vec<u8> = colors
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect();
        let from_rgb = rgb_to_yuv420(info(4, 2), &rgb)?;
        let from_rgba = pixels_to_yuv420(info(4, 2), &rgba, 4)?;
        assert_eq!(from_rgb.y, from_rgba.y, "opaque alpha must be ignored");
        assert_eq!(from_rgb.u, from_rgba.u);
        assert_eq!(from_rgb.v, from_rgba.v);
        Ok(())
    }

    #[test]
    fn transparent_rgba_composites_onto_black() -> Result<(), PipelineError> {
        let rgba = vec![
            255, 0, 0, 0, // fully transparent -> limited-range black
            255, 0, 0, 255, // fully opaque red
            0, 255, 0, 128, // half-transparent green
            0, 0, 255, 255, // fully opaque blue
        ];
        let frame = pixels_to_yuv420(info(2, 2), &rgba, 4)?;
        assert_eq!(frame.y[0], 16, "transparent pixel must become black luma");
        assert!(
            frame.y[1].abs_diff(rgb_to_yuv_block(255, 0, 0).0) <= 2,
            "opaque red luma drift: {}",
            frame.y[1]
        );
        assert!(frame.y[2] > 16, "half-transparent green must be visible");
        assert!(
            frame.y[3].abs_diff(rgb_to_yuv_block(0, 0, 255).0) <= 2,
            "opaque blue luma drift: {}",
            frame.y[3]
        );
        Ok(())
    }

    #[test]
    fn odd_dimension_rgba_yuv420_matches_scalar_flatten() -> Result<(), PipelineError> {
        let mut rgba = Vec::new();
        for index in 0..15_u32 {
            let alpha = if index == 5 { 0 } else { 255 };
            rgba.extend_from_slice(&[
                u8::try_from(index * 13).unwrap_or(255),
                u8::try_from(255 - index * 7).unwrap_or(0),
                u8::try_from(index * 11).unwrap_or(255),
                alpha,
            ]);
        }
        let flat = rgba_to_rgb(&rgba, 4, 5, 3)?;
        let expected = rgb_to_yuv420(info(5, 3), &flat)?;
        let actual = pixels_to_yuv420(info(5, 3), &rgba, 4)?;
        assert_eq!(actual, expected, "odd transparent RGBA must be bit-exact");
        assert_eq!((actual.width, actual.height), (6, 4));
        assert_eq!(actual.y[5], actual.y[4], "rightmost column replicated");
        assert_eq!(actual.y[18], actual.y[12], "bottom row replicated");
        Ok(())
    }

    #[test]
    fn simd_nv12_opaque_rgba_matches_rgb() -> Result<(), PipelineError> {
        let colors: [[u8; 3]; 8] = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [16, 32, 48],
            [180, 96, 40],
            [10, 200, 90],
            [90, 10, 200],
        ];
        let rgb: Vec<u8> = colors.iter().flatten().copied().collect();
        let rgba: Vec<u8> = colors
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect();
        let mut from_rgb = vec![0xAA_u8; 4 * 6];
        let mut from_rgba = vec![0xAA_u8; 4 * 6];
        write_nv12(&rgb, 4, 2, &mut from_rgb, 4)?;
        write_pixels_nv12(&rgba, 4, 2, &mut from_rgba, 4, 4)?;
        assert_eq!(from_rgb, from_rgba, "NV12 RGBA fast path must match RGB");
        for (row, color_row) in colors.as_chunks::<4>().0.iter().enumerate() {
            for (col, color) in color_row.iter().enumerate() {
                let got = from_rgba[row * 4 + col];
                let want = rgb_to_yuv_block(
                    i32::from(color[0]),
                    i32::from(color[1]),
                    i32::from(color[2]),
                )
                .0;
                assert!(
                    got.abs_diff(want) <= 2,
                    "NV12 luma at ({row},{col}): {got} vs scalar {want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn odd_dimension_nv12_rgba_matches_scalar_flatten() -> Result<(), PipelineError> {
        let rgba: Vec<u8> = (0..9_u32)
            .flat_map(|i| {
                [
                    u8::try_from(i * 20).unwrap_or(255),
                    u8::try_from(255 - i * 10).unwrap_or(0),
                    64_u8,
                    255,
                ]
            })
            .collect();
        let flat = rgba_to_rgb(&rgba, 4, 3, 3)?;
        let mut from_rgb = vec![0xAA_u8; 4 * 6];
        let mut from_rgba = vec![0xAA_u8; 4 * 6];
        write_nv12(&flat, 3, 3, &mut from_rgb, 4)?;
        write_pixels_nv12(&rgba, 3, 3, &mut from_rgba, 4, 4)?;
        assert_eq!(
            from_rgb, from_rgba,
            "odd NV12 RGBA must match scalar flatten"
        );
        Ok(())
    }

    #[test]
    fn nv12_write_and_inverse_preserves_pitch() -> Result<(), PipelineError> {
        // A uniform colour keeps 4:2:0 chroma averaging exact, so only the
        // integer BT.601 rounding is under test here.
        let rgb: Vec<u8> = [180_u8, 96, 40].repeat(4);
        let mut buf = vec![0xAA_u8; 2 * 6 + 4];
        write_nv12(&rgb, 2, 2, &mut buf, 4)?;
        assert_eq!(buf[2], 0xAA, "row padding untouched");
        let decoded = nv12_to_rgb8(&buf, 4, 2, 2, YuvColor::default())?;
        assert_eq!(decoded.len(), 12);
        for (got, want) in decoded.iter().zip(&rgb) {
            assert!(got.abs_diff(*want) <= 4, "NV12 roundtrip drift");
        }
        Ok(())
    }

    #[test]
    fn gif_subrect_transparency_and_disposal() -> Result<(), PipelineError> {
        let dir = std::env::temp_dir().join(format!("fastconv-anim-gif-{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        let path = dir.join("sub.gif");
        {
            let mut file = create_rw(&path).map_err(|source| io_error(&path, source))?;
            let mut encoder = fc_gif::Encoder::new(&mut file, 5, 5, &[])
                .map_err(|err| encode_error(&path, format!("{err}")))?;
            let mut put = |rgba: [u8; 4],
                           left: u16,
                           top: u16,
                           delay: u16,
                           dispose: fc_gif::DisposalMethod| {
                let mut pixels = rgba.to_vec();
                let mut frame = fc_gif::Frame::from_rgba_speed(1, 1, &mut pixels, 1);
                frame.left = left;
                frame.top = top;
                frame.delay = delay;
                frame.dispose = dispose;
                encoder
                    .write_frame(&frame)
                    .map_err(|err| encode_error(&path, format!("{err}")))
            };
            // Opaque red sub-rect, transparent frame with background disposal,
            // then an opaque green sub-rect that must survive a `Previous` frame.
            put([255, 0, 0, 255], 1, 1, 0, fc_gif::DisposalMethod::Keep)?;
            put([0, 0, 0, 0], 1, 1, 2, fc_gif::DisposalMethod::Background)?;
            put([0, 255, 0, 255], 3, 3, 3, fc_gif::DisposalMethod::Keep)?;
            put([0, 0, 0, 0], 3, 3, 1, fc_gif::DisposalMethod::Previous)?;
            put([0, 0, 0, 0], 0, 0, 1, fc_gif::DisposalMethod::Keep)?;
        }
        let mut frames = Vec::new();
        decode_gif_frames_streaming_rgb(&path, |frame, rgb| {
            frames.push((frame, rgb.to_vec()));
            Ok(())
        })?;
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        assert_eq!(frames.len(), 5);
        let durations: Vec<u64> = frames.iter().map(|f| f.0.duration_us).collect();
        assert_eq!(durations, [100_000, 20_000, 30_000, 10_000, 10_000]);
        assert_eq!(frames[0].1[18], 255, "opaque red at (1,1)");
        assert_eq!(frames[0].1[0], 0, "canvas starts black");
        assert_eq!(frames[1].1[18], 255, "transparent pixel does not overwrite");
        assert_eq!(frames[2].1[18], 0, "background disposal clears (1,1)");
        assert_eq!(frames[2].1[55], 255, "opaque green at (3,3)");
        assert_eq!(frames[4].1[55], 255, "previous disposal restored (3,3)");
        Ok(())
    }

    #[test]
    fn animation_webp_rfc9649_roundtrip() -> Result<(), PipelineError> {
        let dir = std::env::temp_dir().join(format!("fastconv-anim-webp-{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        let path = dir.join("anim.webp");
        let quality = VideoQuality::new(80).map_err(|_| encode_error(&path, "quality"))?;
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let written = encode_animation_stream(
            VideoContainerFormat::Webp,
            quality,
            2,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                for i in 0..3_u32 {
                    let rgb = vec![u8::try_from(i * 40).unwrap_or(0); 3_usize * 5 * 5];
                    sink(info(5, 5), &rgb)?;
                }
                Ok(())
            },
        )?;
        assert_eq!(written, 3);
        drop(file);

        let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
        let mut decoder = fc_webp::WebPDecoder::new(&bytes)
            .map_err(|err| decode_error(&path, format!("{err}")))?;
        assert!(decoder.is_animated());
        assert_eq!(decoder.loop_count(), fc_webp::decoder::LoopCount::Forever);
        assert_eq!(decoder.dimensions(), (5, 5));
        let mut count = 0_u32;
        let mut buf = vec![0_u8; decoder.output_buffer_size().unwrap_or(0)];
        loop {
            match decoder.read_frame(&mut buf) {
                Ok(ms) => {
                    assert_eq!(ms, 100, "100 ms per frame");
                    count = count.saturating_add(1);
                }
                Err(err) if matches!(err.error(), fc_webp::DecodeError::NoMoreFrames) => break,
                Err(err) => return Err(decode_error(&path, format!("{err}"))),
            }
        }
        assert_eq!(count, 3);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn webp_metadata_handles_large_anmf_duration() -> Result<(), PipelineError> {
        let dir =
            std::env::temp_dir().join(format!("fastconv-anim-duration-{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        let path = dir.join("long.webp");
        let ms = 5_000_000_u32.to_le_bytes();
        let w = 4_u32.to_le_bytes();
        let h = 4_u32.to_le_bytes();
        let mut frame = vec![0_u8; 12];
        frame.extend_from_slice(&ms[..3]);
        frame.push(0x02);
        let mut bitstream = vec![0x2F];
        bitstream.extend_from_slice(&3_u32.to_le_bytes());
        frame.extend_from_slice(b"VP8L");
        frame.extend_from_slice(&5_u32.to_le_bytes());
        frame.extend_from_slice(&bitstream);
        frame.push(0); // RIFF pad for the odd-sized nested chunk
        let mut body = b"WEBP".to_vec();
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&10_u32.to_le_bytes());
        body.extend_from_slice(&[0x02, 0, 0, 0, w[0], w[1], w[2], h[0], h[1], h[2]]);
        body.extend_from_slice(b"ANIM");
        body.extend_from_slice(&6_u32.to_le_bytes());
        body.extend_from_slice(&[0; 6]);
        body.extend_from_slice(b"ANMF");
        body.extend_from_slice(&u32::try_from(frame.len()).unwrap_or(0).to_le_bytes());
        body.extend_from_slice(&frame);
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&u32::try_from(body.len()).unwrap_or(0).to_le_bytes());
        bytes.extend_from_slice(&body);
        fs::write(&path, &bytes).map_err(|source| io_error(&path, source))?;

        let media = demux_webp_metadata(&path)?;
        assert_eq!(media.packets.len(), 1);
        assert_eq!(media.packets[0].duration, 5_000_000_000);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn webp_encoder_handles_odd_chunk_sizes() -> Result<(), PipelineError> {
        let dir = std::env::temp_dir().join(format!("fastconv-anim-odd-{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        let path = dir.join("odd.webp");
        let quality = VideoQuality::new(80).map_err(|_| encode_error(&path, "quality"))?;
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        encode_animation_stream(
            VideoContainerFormat::Webp,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                let rgb = vec![128_u8; 3_usize * 7 * 3];
                sink(info(7, 3), &rgb)?;
                Ok(())
            },
        )?;
        drop(file);
        let mut decoded = Vec::new();
        decode_webp_frames_streaming_rgb(&path, |frame, rgb| {
            decoded.push((frame, rgb.to_vec()));
            Ok(())
        })?;
        assert_eq!(decoded.len(), 1);
        assert_eq!((decoded[0].0.width, decoded[0].0.height), (7, 3));
        assert_eq!(decoded[0].1.len(), 7 * 3 * 3);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn gif_speed_maps_quality_range() {
        let q = |v| VideoQuality::new(v).unwrap_or(VideoQuality::DEFAULT);
        assert_eq!(gif_speed(q(100)), 1);
        assert_eq!(gif_speed(q(80)), 10);
        assert_eq!(gif_speed(q(0)), 30);
        assert!((1..=30).contains(&gif_speed(q(50))));
    }

    #[test]
    fn nv12_uses_signalled_source_color_matrix() -> Result<(), PipelineError> {
        // A mid-tone colour encoded with BT.709 limited-range coefficients.
        let nv12 = [117_u8, 117, 117, 117, 96, 178, 96, 178];
        let bt709 = nv12_to_rgb8(
            &nv12,
            2,
            2,
            2,
            YuvColor::specified(YuvMatrix::Bt709, YuvRange::Limited),
        )?;
        let bt601 = nv12_to_rgb8(&nv12, 2, 2, 2, YuvColor::default())?;
        assert!(bt709[0].abs_diff(208) <= 3, "BT.709 red: {}", bt709[0]);
        assert!(
            i32::from(bt709[0]) - i32::from(bt601[0]) >= 8,
            "source matrix must change the decoded colour: {bt601:?} vs {bt709:?}"
        );
        let full = nv12_to_rgb8(
            &nv12,
            2,
            2,
            2,
            YuvColor::specified(YuvMatrix::Bt709, YuvRange::Full),
        )?;
        assert_ne!(full, bt709, "range must be honoured as well as matrix");
        Ok(())
    }

    #[test]
    fn nv12_rejects_unsupported_rgb_matrix_at_the_conversion_boundary() {
        let nv12 = [117_u8, 117, 117, 117, 96, 178, 96, 178];
        for code in [4_u8, 7, 10, 14] {
            let result = nv12_to_rgb8(
                &nv12,
                2,
                2,
                2,
                YuvColor::specified(YuvMatrix::Unsupported(code), YuvRange::Limited),
            );
            assert!(
                matches!(result, Err(PipelineError::DecodeFailed { .. })),
                "matrix coefficient {code} must be rejected only where RGB is produced"
            );
        }
    }

    fn temp_anim_dir(label: &str) -> Result<std::path::PathBuf, PipelineError> {
        let dir =
            std::env::temp_dir().join(format!("fastconv-anim-{label}-{}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(dir)
    }

    #[test]
    fn animation_alpha_survives_gif_and_webp_roundtrip() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("alpha")?;
        let quality = VideoQuality::new(90).map_err(|_| encode_error(&dir, "quality"))?;
        let mut rgba = vec![255_u8; 4 * 2 * 2];
        rgba[0..4].copy_from_slice(&[0, 0, 0, 0]); // transparent top-left
        rgba[4..8].copy_from_slice(&[220, 24, 24, 255]);
        rgba[8..12].copy_from_slice(&[24, 220, 24, 255]);
        rgba[12..16].copy_from_slice(&[24, 24, 220, 255]);
        let mut info = info(2, 2);
        info.channels = 4;

        for format in [VideoContainerFormat::Gif, VideoContainerFormat::Webp] {
            let path = dir.join(format!("alpha.{}", format.extension()));
            let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
            encode_animation_stream(format, quality, 1, AnimationLoop::Infinite, &file, |sink| {
                sink(info, &rgba)?;
                Ok(())
            })?;
            drop(file);
            let mut decoded = Vec::new();
            let decode = |frame: AnimFrameInfo, pixels: &[u8]| {
                decoded.push((frame.channels, pixels.to_vec()));
                Ok(())
            };
            if format == VideoContainerFormat::Gif {
                decode_gif_frames_streaming_pixels(&path, decode)?;
            } else {
                decode_webp_frames_streaming_pixels(&path, decode)?;
            }
            assert_eq!(decoded.len(), 1);
            let (channels, pixels) = &decoded[0];
            assert_eq!(*channels, 4, "alpha must not be flattened");
            assert_eq!(pixels.len(), 4 * 2 * 2);
            assert_eq!(pixels[3], 0, "{format} transparent pixel");
            assert_eq!(pixels[15], 255, "{format} opaque pixel");
        }
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn gif_canvas_is_bounded_before_allocation() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("huge-gif")?;
        let path = dir.join("huge.gif");
        let mut bytes = b"GIF89a".to_vec();
        bytes.extend_from_slice(&u16::MAX.to_le_bytes());
        bytes.extend_from_slice(&u16::MAX.to_le_bytes());
        bytes.extend_from_slice(&[0x80, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF]);
        bytes.extend_from_slice(&[0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 1, 0, 0]);
        bytes.push(0x3B);
        fs::write(&path, &bytes).map_err(|source| io_error(&path, source))?;
        assert!(matches!(
            decode_gif_frames_streaming_rgb(&path, |_, _| Ok(())),
            Err(PipelineError::DecodeFailed { .. })
        ));
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn webp_read_is_bounded_by_one_handle() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("bounded-read")?;
        let path = dir.join("small.webp");
        let quality = VideoQuality::new(80).map_err(|_| encode_error(&path, "quality"))?;
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        encode_animation_stream(
            VideoContainerFormat::Webp,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(info(2, 2), &[128_u8; 12])?;
                Ok(())
            },
        )?;
        drop(file);
        assert!(read_bounded_animation_file(&path, 4).is_err());
        assert_ne!(read_bounded_animation_file(&path, 1_000_000)?, Vec::new());
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn finite_loop_count_reaches_both_animation_headers() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("loop")?;
        let quality = VideoQuality::new(80).map_err(|_| encode_error(&dir, "quality"))?;
        let times = std::num::NonZeroU16::new(3).unwrap_or(std::num::NonZeroU16::MIN);
        let webp = dir.join("loop.webp");
        let file = create_rw(&webp).map_err(|source| io_error(&webp, source))?;
        encode_animation_stream(
            VideoContainerFormat::Webp,
            quality,
            1,
            AnimationLoop::Times(times),
            &file,
            |sink| {
                sink(info(2, 2), &[90_u8; 12])?;
                Ok(())
            },
        )?;
        drop(file);
        let bytes = fs::read(&webp).map_err(|source| io_error(&webp, source))?;
        let decoder = fc_webp::WebPDecoder::new(&bytes)
            .map_err(|err| decode_error(&webp, format!("{err}")))?;
        assert_eq!(
            decoder.loop_count(),
            fc_webp::decoder::LoopCount::Times(times)
        );

        let gif = dir.join("loop.gif");
        let file = create_rw(&gif).map_err(|source| io_error(&gif, source))?;
        encode_animation_stream(
            VideoContainerFormat::Gif,
            quality,
            1,
            AnimationLoop::Times(times),
            &file,
            |sink| {
                sink(info(2, 2), &[90_u8; 12])?;
                Ok(())
            },
        )?;
        drop(file);
        let bytes = fs::read(&gif).map_err(|source| io_error(&gif, source))?;
        assert!(
            bytes.windows(11).any(|w| w == b"NETSCAPE2.0"),
            "GIF must carry a Netscape loop extension"
        );
        assert!(
            bytes.windows(2).any(|w| w == [2, 0]),
            "GIF repeat count must be total plays minus one"
        );
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn capped_gif_delay_advances_only_by_written_delay() -> Result<(), PipelineError> {
        let (job_tx, job_rx) = mpsc::sync_channel::<AnimJob>(4);
        let (slot_tx, _slot_rx) = mpsc::sync_channel::<usize>(4);
        let admission = ByteAdmission::new(u64::MAX);
        let observer = NoopObserver;
        let mut cumulative = 0_u64;
        let mut emitted = 0_u64;
        let mut dims = None;
        push_animation_frame(
            VideoContainerFormat::Gif,
            AnimFrameInfo { ..info(2, 2) },
            &[128_u8; 12],
            &mut cumulative,
            &mut emitted,
            &mut dims,
            0,
            &job_tx,
            &slot_tx,
            &admission,
            &observer,
        )?;
        let mut long = info(2, 2);
        long.duration_us = 700_000_000; // 700 s exceeds GIF's 65535 cs limit
        push_animation_frame(
            VideoContainerFormat::Gif,
            long,
            &[128_u8; 12],
            &mut cumulative,
            &mut emitted,
            &mut dims,
            1,
            &job_tx,
            &slot_tx,
            &admission,
            &observer,
        )?;
        let first = job_rx.recv().map_err(|_| PipelineError::WorkerPanicked)?;
        assert_eq!(first.delay, 10);
        let second = job_rx.recv().map_err(|_| PipelineError::WorkerPanicked)?;
        assert_eq!(second.delay, u32::from(u16::MAX));
        push_animation_frame(
            VideoContainerFormat::Gif,
            info(2, 2),
            &[128_u8; 12],
            &mut cumulative,
            &mut emitted,
            &mut dims,
            2,
            &job_tx,
            &slot_tx,
            &admission,
            &observer,
        )?;
        let third = job_rx.recv().map_err(|_| PipelineError::WorkerPanicked)?;
        assert!(
            third.delay > 1_000,
            "the next frame must wait for the real 65535 cs hold, got {}",
            third.delay
        );
        Ok(())
    }

    #[test]
    fn admission_slots_release_after_ordered_writes() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("slot-release")?;
        let path = dir.join("slots.gif");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let (ready_tx, ready_rx) = mpsc::sync_channel(8);
        let (slot_tx, slot_rx) = mpsc::sync_channel::<usize>(2);
        // Two tokens for four frames: receiving frames must not free slots.
        slot_tx
            .send(12)
            .map_err(|_| PipelineError::WorkerPanicked)?;
        slot_tx
            .send(12)
            .map_err(|_| PipelineError::WorkerPanicked)?;
        let (done_tx, done_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let admission = ByteAdmission::new(u64::MAX);
            let result = write_animation_frames(
                VideoContainerFormat::Gif,
                AnimationLoop::Infinite,
                &file,
                ready_rx,
                slot_rx,
                &admission,
            );
            done_tx.send(result).ok();
        });
        let frame = || PreparedFrame::Gif(fc_gif::Frame::from_rgb_speed(2, 2, &[0_u8; 12], 1));
        for index in [2_usize, 3, 0, 1] {
            ready_tx
                .send((index, info(2, 2), frame()))
                .map_err(|_| PipelineError::WorkerPanicked)?;
        }
        drop(ready_tx);
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "writer must block once the admission window is exhausted"
        );
        slot_tx
            .send(12)
            .map_err(|_| PipelineError::WorkerPanicked)?;
        slot_tx
            .send(12)
            .map_err(|_| PipelineError::WorkerPanicked)?;
        let written = done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|_| encode_error(&path, "writer stayed blocked after slot release"))?
            .map_err(|err| encode_error(&path, format!("writer failed: {err}")))?;
        assert_eq!(written, 4);
        handle.join().map_err(|_| PipelineError::WorkerPanicked)?;
        drop(slot_tx);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn writer_failure_closes_admission_window() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("writer-failure")?;
        let path = dir.join("readonly.webp");
        fs::write(&path, b"seed").map_err(|source| io_error(&path, source))?;
        let quality = VideoQuality::new(80).map_err(|_| encode_error(&path, "quality"))?;
        // A read-only handle cannot receive frames; the writer exits and must
        // wake the producer instead of leaving it blocked on a full window.
        let file = File::open(&path).map_err(|source| io_error(&path, source))?;
        let (result_tx, result_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let result = encode_animation_stream(
                VideoContainerFormat::Webp,
                quality,
                1,
                AnimationLoop::Infinite,
                &file,
                |sink| {
                    for index in 0..64_u32 {
                        let mut frame = info(2, 2);
                        frame.pts_us = i64::from(index) * 100_000;
                        sink(frame, &[128_u8; 12])?;
                    }
                    Ok(())
                },
            );
            result_tx.send(result.is_err()).ok();
        });
        let failed = result_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .map_err(|_| encode_error(&path, "producer was not woken by writer failure"))?;
        handle.join().map_err(|_| PipelineError::WorkerPanicked)?;
        assert!(failed, "a read-only output must fail the encode");
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn gif_rgba_clears_canvas_between_independent_frames() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("gif-dispose")?;
        let path = dir.join("opaque-to-transparent.gif");
        let quality = VideoQuality::new(90).map_err(|_| encode_error(&path, "quality"))?;
        let mut frame0 = vec![0_u8; 4 * 2 * 2];
        for px in frame0.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[220, 20, 20, 255]);
        }
        let mut frame1 = vec![0_u8; 4 * 2 * 2];
        frame1[0..4].copy_from_slice(&[0, 0, 0, 0]);
        frame1[4..8].copy_from_slice(&[20, 220, 20, 255]);
        frame1[8..12].copy_from_slice(&[20, 20, 220, 255]);
        frame1[12..16].copy_from_slice(&[220, 220, 20, 255]);
        let mut frame_info = info(2, 2);
        frame_info.channels = 4;

        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        encode_animation_stream(
            VideoContainerFormat::Gif,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(frame_info, &frame0)?;
                let mut second = frame_info;
                second.pts_us = 100_000;
                sink(second, &frame1)?;
                Ok(())
            },
        )?;
        drop(file);

        let mut decoded = Vec::new();
        decode_gif_frames_streaming_pixels(&path, |_, pixels| {
            decoded.push(pixels.to_vec());
            Ok(())
        })?;
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0][3], 255, "frame 0 top-left must be opaque");
        assert_eq!(
            decoded[1][3], 0,
            "frame 1 top-left must be cleared to transparent, not retain frame 0 red"
        );
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn webp_vp8x_alpha_tracks_all_frames_by_chunk_boundaries() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("webp-late-alpha")?;
        let quality = VideoQuality::new(90).map_err(|_| encode_error(&dir, "quality"))?;

        // Frame 0 is fully opaque; frame 1 introduces transparency. VP8X alpha must be set.
        let mut frame0 = vec![0_u8; 4 * 4 * 4];
        for px in frame0.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[200, 80, 40, 255]);
        }
        let mut frame1 = frame0.clone();
        frame1[0..4].copy_from_slice(&[0, 0, 0, 0]);
        let mut frame_info = info(4, 4);
        frame_info.channels = 4;

        let late_alpha = dir.join("late-alpha.webp");
        let file = create_rw(&late_alpha).map_err(|source| io_error(&late_alpha, source))?;
        encode_animation_stream(
            VideoContainerFormat::Webp,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(frame_info, &frame0)?;
                let mut second = frame_info;
                second.pts_us = 100_000;
                sink(second, &frame1)?;
                Ok(())
            },
        )?;
        drop(file);
        let bytes = fs::read(&late_alpha).map_err(|source| io_error(&late_alpha, source))?;
        assert_ne!(
            bytes[20] & 0x10,
            0,
            "VP8X alpha bit must be set when a later frame has alpha"
        );
        let mut decoded = Vec::new();
        decode_webp_frames_streaming_pixels(&late_alpha, |_, pixels| {
            decoded.push(pixels.to_vec());
            Ok(())
        })?;
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[1][3], 0, "frame 1 transparent pixel must survive");

        // Opaque RGB animation must leave the VP8X alpha bit clear.
        let opaque = dir.join("opaque.webp");
        let file = create_rw(&opaque).map_err(|source| io_error(&opaque, source))?;
        encode_animation_stream(
            VideoContainerFormat::Webp,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(info(4, 4), &[120_u8; 3 * 4 * 4])?;
                let mut second = info(4, 4);
                second.pts_us = 100_000;
                sink(second, &[140_u8; 3 * 4 * 4])?;
                Ok(())
            },
        )?;
        drop(file);
        let bytes = fs::read(&opaque).map_err(|source| io_error(&opaque, source))?;
        assert_eq!(
            bytes[20] & 0x10,
            0,
            "opaque WebP must leave VP8X alpha bit clear"
        );

        // Literal "ALPH" bytes inside a VP8 payload must not trigger alpha detection.
        let mut fake_vp8 = b"RIFF".to_vec();
        let vp8_payload = b"xxALPHxx";
        let riff_size = u32::try_from(4 + 8 + vp8_payload.len()).unwrap_or(0);
        fake_vp8.extend_from_slice(&riff_size.to_le_bytes());
        fake_vp8.extend_from_slice(b"WEBP");
        fake_vp8.extend_from_slice(b"VP8 ");
        fake_vp8.extend_from_slice(&u32::try_from(vp8_payload.len()).unwrap_or(0).to_le_bytes());
        fake_vp8.extend_from_slice(vp8_payload);
        let (_, has_alpha) = extract_inner_vp8_chunk(&fake_vp8)?;
        assert!(
            !has_alpha,
            "ALPH bytes inside VP8 payload must not be treated as an ALPH chunk"
        );

        // VP8L bit 28 signals lossless alpha without a separate ALPH chunk.
        let mut vp8l_alpha = b"RIFF".to_vec();
        vp8l_alpha.extend_from_slice(&(4_u32 + 8 + 6).to_le_bytes());
        vp8l_alpha.extend_from_slice(b"WEBP");
        vp8l_alpha.extend_from_slice(b"VP8L");
        vp8l_alpha.extend_from_slice(&5_u32.to_le_bytes());
        vp8l_alpha.push(0x2F);
        vp8l_alpha.extend_from_slice(&(1_u32 << 28).to_le_bytes());
        vp8l_alpha.push(0); // odd-chunk pad
        let (_, has_alpha) = extract_inner_vp8_chunk(&vp8l_alpha)?;
        assert!(has_alpha, "VP8L alpha_is_used bit must be detected");

        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn anmf_demux_rejects_unpadded_odd_subchunk() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("anmf-unpadded")?;
        let path = dir.join("unpadded.webp");
        let mut frame = vec![0_u8; 16];
        frame[6..9].copy_from_slice(&[1, 0, 0]);
        frame[9..12].copy_from_slice(&[1, 0, 0]);
        frame[12..15].copy_from_slice(&[20, 0, 0]);
        // Odd 5-byte VP8L subchunk with NO pad byte inside ANMF payload.
        frame.extend_from_slice(b"VP8L");
        frame.extend_from_slice(&5_u32.to_le_bytes());
        frame.extend_from_slice(&[0x2F, 0, 0, 0, 0]);
        let mut body = b"WEBP".to_vec();
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&10_u32.to_le_bytes());
        body.extend_from_slice(&[0x02, 0, 0, 0, 1, 0, 0, 1, 0, 0]);
        body.extend_from_slice(b"ANIM");
        body.extend_from_slice(&6_u32.to_le_bytes());
        body.extend_from_slice(&[0; 6]);
        body.extend_from_slice(b"ANMF");
        body.extend_from_slice(&u32::try_from(frame.len()).unwrap_or(0).to_le_bytes());
        body.extend_from_slice(&frame);
        body.push(0); // outer ANMF pad byte (ANMF payload length is odd: 16 + 8 + 5 = 29)
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&u32::try_from(body.len()).unwrap_or(0).to_le_bytes());
        bytes.extend_from_slice(&body);
        fs::write(&path, &bytes).map_err(|source| io_error(&path, source))?;
        match demux_webp_metadata(&path) {
            Err(PipelineError::DecodeFailed { reason, .. }) => {
                assert!(reason.contains("padding"), "unexpected reason: {reason}");
            }
            other => {
                return Err(decode_error(
                    &path,
                    format!("expected padding error, got {other:?}"),
                ));
            }
        }
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    fn anim_info(w: u32, h: u32, duration_us: u64, channels: u8) -> AnimFrameInfo {
        AnimFrameInfo {
            width: w,
            height: h,
            pts_us: 0,
            duration_us,
            channels,
        }
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn temporal_clock_24fps_240_frames_preserves_container_duration() -> Result<(), PipelineError> {
        let path = Path::new("animation-temporal-test");
        let fps = RationalFps::new(24, 1)
            .map_err(|_| encode_error(path, "24 fps must be representable"))?;
        let mut raw_ms = 0_u64;
        let mut apng_ms = 0_u64;
        let mut jxl_ms = 0_u64;
        for index in 0..240_u64 {
            let emission = TemporalEmission::new(index, 1, fps);
            let raw = emission.timing(0);
            let quantized = container_timing(emission, 0);
            assert_eq!(
                quantized.pts_us, raw.pts_us,
                "cumulative timing must not move presentation times"
            );
            let (num, den) = apng_delay_rational(raw.duration_us);
            raw_ms += u64::from(num).saturating_mul(1_000) / u64::from(den);
            let (num, den) = apng_delay_rational(quantized.duration_us);
            apng_ms += u64::from(num).saturating_mul(1_000) / u64::from(den);
            jxl_ms += u64::from(jxl_duration_ticks(quantized.duration_us));
        }
        assert_eq!(
            raw_ms, 10_080,
            "per-frame rounding is the drift being fixed"
        );
        assert_eq!(apng_ms, 10_000, "APNG: 240 frames at 24 fps must last 10 s");
        assert_eq!(jxl_ms, 10_000, "JXL: 240 frames at 24 fps must last 10 s");

        // Explicit (unfiltered/VFR) timing is not a clock emission and must
        // pass through byte-for-byte.
        let explicit = TemporalEmission::with_explicit(0, 1, fps, 7_777, 33_333);
        let preserved = container_timing(explicit, 0);
        assert_eq!((preserved.pts_us, preserved.duration_us), (7_777, 33_333));
        Ok(())
    }

    fn solid_frame(width: u32, height: u32, channels: u8, color: [u8; 4]) -> Vec<u8> {
        let mut pixels =
            Vec::with_capacity(byte_len(width, height, usize::from(channels)).unwrap_or(0));
        for _ in 0..width.saturating_mul(height) {
            pixels.extend_from_slice(&color[..usize::from(channels)]);
        }
        pixels
    }

    #[test]
    fn apng_roundtrip_rgb_rgba_loops_and_variable_delays() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-roundtrip")?;
        let delays = [100_000_u64, 250_000, 40_000];
        let cases = [
            (3_u8, AnimationLoop::Infinite, 0_u32, 80_u8),
            (
                4,
                AnimationLoop::Times(NonZeroU16::new(3).unwrap_or(NonZeroU16::MIN)),
                3,
                100,
            ),
        ];
        for (channels, loop_count, expected_plays, quality_value) in cases {
            let path = dir.join(format!("anim-{channels}-{expected_plays}.png"));
            let quality =
                VideoQuality::new(quality_value).map_err(|_| encode_error(&path, "quality"))?;
            let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
            let written = encode_animation_stream(
                VideoContainerFormat::Apng,
                quality,
                2,
                loop_count,
                &file,
                |sink| {
                    for (index, &duration) in delays.iter().enumerate() {
                        let color = [u8::try_from(index * 60).unwrap_or(180), 90, 30, 255];
                        let pixels = solid_frame(5, 4, channels, color);
                        sink(anim_info(5, 4, duration, channels), &pixels)?;
                    }
                    Ok(())
                },
            )?;
            assert_eq!(written, 3);
            drop(file);

            let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
            assert_eq!(
                &bytes[..8],
                &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
            );
            assert_eq!(&bytes[12..16], b"IHDR");
            assert_eq!(&bytes[37..41], b"acTL");
            let num_frames = u32::from_be_bytes([bytes[41], bytes[42], bytes[43], bytes[44]]);
            let num_plays = u32::from_be_bytes([bytes[45], bytes[46], bytes[47], bytes[48]]);
            assert_eq!(num_frames, 3, "acTL num_frames must be patched");
            assert_eq!(num_plays, expected_plays);
            assert_eq!(
                crc32(&bytes[37..49]),
                u32::from_be_bytes([bytes[49], bytes[50], bytes[51], bytes[52]]),
                "acTL CRC must be recomputed after patching"
            );

            let media = demux_apng_metadata(&path)?;
            assert_eq!(media.tracks[0].codec, fastconv_domain::VideoCodec::Apng);
            let media_delays: Vec<u64> =
                media.packets.iter().map(|packet| packet.duration).collect();
            assert_eq!(media_delays, delays);

            let mut decoded = Vec::new();
            decode_apng_frames_streaming_rgb(&path, |info, rgb| {
                assert_eq!((info.width, info.height), (5, 4));
                assert_eq!(rgb.len(), 5 * 4 * 3);
                decoded.push(info.duration_us);
                Ok(())
            })?;
            assert_eq!(decoded, delays);
        }
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_alpha_survives_roundtrip() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-alpha")?;
        let path = dir.join("alpha.png");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        encode_animation_stream(
            VideoContainerFormat::Apng,
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                let mut pixels = solid_frame(2, 2, 4, [255, 0, 0, 255]);
                for pixel in pixels.as_chunks_mut::<4>().0 {
                    pixel[3] = 96;
                }
                sink(anim_info(2, 2, 100_000, 4), &pixels)
            },
        )?;
        drop(file);
        let mut seen = 0_usize;
        decode_apng_frames_streaming_pixels(&path, |info, pixels| {
            assert_eq!(info.channels, 4);
            assert_eq!(pixels.len(), 2 * 2 * 4);
            assert_eq!(pixels[3], 96, "alpha must not be flattened");
            seen += 1;
            Ok(())
        })?;
        assert_eq!(seen, 1);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    struct TestApngFrame {
        pixels: Vec<u8>,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        delay_num: u16,
        delay_den: u16,
        dispose: PngDisposeOp,
        blend: PngBlendOp,
    }

    fn write_test_apng(
        path: &Path,
        width: u32,
        height: u32,
        frames: &[TestApngFrame],
        separate_default: bool,
    ) -> Result<(), PipelineError> {
        let file = create_rw(path).map_err(|source| io_error(path, source))?;
        let mut encoder = PngEncoder::new(BufWriter::new(file), width, height);
        encoder.set_color(PngColorType::Rgba);
        encoder.set_depth(PngBitDepth::Eight);
        encoder
            .set_animated(u32::try_from(frames.len()).unwrap_or(u32::MAX), 0)
            .map_err(|err| encode_error(path, format!("APNG setup failed: {err}")))?;
        if separate_default {
            encoder
                .set_sep_def_img(true)
                .map_err(|err| encode_error(path, format!("APNG setup failed: {err}")))?;
        }
        let mut writer = encoder
            .write_header()
            .map_err(|err| encode_error(path, format!("APNG header failed: {err}")))?;
        if separate_default {
            writer
                .write_image_data(&solid_frame(width, height, 4, [0, 0, 0, 255]))
                .map_err(|err| encode_error(path, format!("APNG default image failed: {err}")))?;
        }
        for frame in frames {
            writer
                .set_frame_dimension(frame.w, frame.h)
                .and_then(|()| writer.set_frame_position(frame.x, frame.y))
                .and_then(|()| writer.set_frame_delay(frame.delay_num, frame.delay_den))
                .and_then(|()| writer.set_dispose_op(frame.dispose))
                .and_then(|()| writer.set_blend_op(frame.blend))
                .map_err(|err| encode_error(path, format!("APNG frame setup failed: {err}")))?;
            writer
                .write_image_data(&frame.pixels)
                .map_err(|err| encode_error(path, format!("APNG frame failed: {err}")))?;
        }
        writer
            .finish()
            .map_err(|err| encode_error(path, format!("APNG finish failed: {err}")))
    }

    fn test_frame(
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        color: [u8; 4],
        dispose: PngDisposeOp,
        blend: PngBlendOp,
    ) -> TestApngFrame {
        TestApngFrame {
            pixels: solid_frame(w, h, 4, color),
            x,
            y,
            w,
            h,
            delay_num: 1,
            delay_den: 10,
            dispose,
            blend,
        }
    }

    fn decode_apng_canvases(path: &Path) -> Result<Vec<Vec<u8>>, PipelineError> {
        let mut canvases = Vec::new();
        decode_apng_frames_streaming_pixels(path, |_info, pixels| {
            canvases.push(pixels.to_vec());
            Ok(())
        })?;
        Ok(canvases)
    }

    #[test]
    fn apng_compositor_disposal_blend_and_offsets() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-composite")?;
        let path = dir.join("composite.png");
        let frames = vec![
            // Full opaque red canvas.
            test_frame(
                0,
                0,
                3,
                3,
                [255, 0, 0, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
            // Sub-rect with `Over`, 50% green: expected RGB (128, 128, 0) over red.
            test_frame(
                1,
                1,
                1,
                1,
                [0, 255, 0, 128],
                PngDisposeOp::None,
                PngBlendOp::Over,
            ),
            // Previous must restore the canvas as it was before this frame.
            test_frame(
                1,
                1,
                1,
                1,
                [0, 0, 255, 255],
                PngDisposeOp::Previous,
                PngBlendOp::Source,
            ),
            // Background clears the (1,1) pixel *after* this frame is emitted.
            test_frame(
                1,
                1,
                1,
                1,
                [0, 0, 0, 255],
                PngDisposeOp::Background,
                PngBlendOp::Source,
            ),
            // A later frame reveals the cleared pixel.
            test_frame(
                2,
                2,
                1,
                1,
                [9, 9, 9, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
        ];
        write_test_apng(&path, 3, 3, &frames, false)?;
        let canvases = decode_apng_canvases(&path)?;
        assert_eq!(canvases.len(), 5);
        let pixel = |canvas: &Vec<u8>, x: usize, y: usize| {
            let idx = (y * 3 + x) * 4;
            [
                canvas[idx],
                canvas[idx + 1],
                canvas[idx + 2],
                canvas[idx + 3],
            ]
        };
        assert_eq!(pixel(&canvases[0], 1, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&canvases[1], 1, 1), [127, 128, 0, 255]);
        assert_eq!(pixel(&canvases[1], 0, 0), [255, 0, 0, 255], "sub-rect only");
        assert_eq!(
            pixel(&canvases[2], 1, 1),
            [0, 0, 255, 255],
            "frame 2 shows blue before previous restore"
        );
        assert_eq!(
            pixel(&canvases[3], 1, 1),
            [0, 0, 0, 255],
            "background disposal runs after emission"
        );
        assert_eq!(
            pixel(&canvases[4], 1, 1),
            [0, 0, 0, 0],
            "background cleared the sub-rect"
        );
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_frame_zero_previous_is_background() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-first-previous")?;
        let path = dir.join("first-previous.png");
        let frames = vec![
            test_frame(
                0,
                0,
                2,
                2,
                [10, 20, 30, 255],
                PngDisposeOp::Previous,
                PngBlendOp::Source,
            ),
            test_frame(
                0,
                0,
                2,
                2,
                [40, 50, 60, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
        ];
        write_test_apng(&path, 2, 2, &frames, false)?;
        let canvases = decode_apng_canvases(&path)?;
        assert_eq!(canvases.len(), 2);
        // Frame zero's `Previous` disposal must not poison the second frame:
        // the full-canvas frame overwrites everything regardless, so verify
        // that the decoder did not fail while applying it.
        assert_eq!(canvases[1][0..4], [40, 50, 60, 255]);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_skips_default_idat_not_part_of_animation() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-default-idat")?;
        let path = dir.join("separate.png");
        let frames = vec![
            test_frame(
                0,
                0,
                2,
                2,
                [0, 0, 0, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
            test_frame(
                0,
                0,
                2,
                2,
                [200, 100, 50, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
        ];
        write_test_apng(&path, 2, 2, &frames, true)?;
        let media = demux_apng_metadata(&path)?;
        assert_eq!(media.packets.len(), 2, "fallback IDAT must not be emitted");
        let durations: Vec<u64> = media.packets.iter().map(|p| p.duration).collect();
        assert_eq!(durations, vec![100_000_u64, 100_000]);
        let canvases = decode_apng_canvases(&path)?;
        assert_eq!(canvases.len(), 2);
        assert_eq!(canvases[0][0..4], [0, 0, 0, 255]);
        assert_eq!(canvases[1][0..4], [200, 100, 50, 255]);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_previous_backup_uses_aggregate_budget() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-previous-budget")?;
        let path = dir.join("previous-budget.png");
        let frames = vec![
            test_frame(
                0,
                0,
                3,
                3,
                [255, 0, 0, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
            test_frame(
                1,
                1,
                1,
                1,
                [0, 0, 255, 255],
                PngDisposeOp::Previous,
                PngBlendOp::Source,
            ),
        ];
        write_test_apng(&path, 3, 3, &frames, false)?;
        // The caller reserves one canvas (36 bytes); a `Previous` backup must
        // be charged to the aggregate budget instead of failing at 2x that
        // single-canvas limit.
        let mut count = 0;
        let flow = decode_apng_frames_streaming_pixels_ctrl(&path, 3 * 3 * 4, |_, _| {
            count += 1;
            Ok(ControlFlow::Continue(()))
        })?;
        assert!(matches!(flow, ControlFlow::Continue(())));
        assert_eq!(count, 2);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn still_png_decodes_as_one_100ms_frame() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-still")?;
        let path = dir.join("still.png");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let mut encoder = PngEncoder::new(BufWriter::new(file), 2, 2);
        encoder.set_color(PngColorType::Rgb);
        encoder.set_depth(PngBitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| encode_error(&path, format!("PNG header failed: {err}")))?;
        writer
            .write_image_data(&solid_frame(2, 2, 3, [12, 34, 56, 255]))
            .map_err(|err| encode_error(&path, format!("PNG frame failed: {err}")))?;
        writer
            .finish()
            .map_err(|err| encode_error(&path, format!("PNG finish failed: {err}")))?;
        let media = demux_apng_metadata(&path)?;
        assert_eq!(media.packets.len(), 1);
        assert_eq!(media.packets[0].duration, 100_000);
        let mut count = 0;
        decode_apng_frames_streaming_rgb(&path, |info, rgb| {
            assert_eq!(info.duration_us, 100_000);
            assert_eq!(rgb.len(), 2 * 2 * 3);
            count += 1;
            Ok(())
        })?;
        assert_eq!(count, 1);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_truncated_input_is_rejected() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-truncated")?;
        let path = dir.join("truncated.png");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        encode_animation_stream(
            VideoContainerFormat::Apng,
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(
                    anim_info(2, 2, 100_000, 3),
                    &solid_frame(2, 2, 3, [1, 2, 3, 255]),
                )
            },
        )?;
        drop(file);
        let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
        fs::write(&path, &bytes[..bytes.len().saturating_sub(6)])
            .map_err(|source| io_error(&path, source))?;
        assert!(decode_apng_frames_streaming_pixels(&path, |_, _| Ok(())).is_err());
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_corrupt_fdat_crc_is_rejected_by_metadata_scan() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-bad-fdat-crc")?;
        let path = dir.join("bad-crc.png");
        let frames = vec![
            test_frame(
                0,
                0,
                2,
                2,
                [255, 0, 0, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
            test_frame(
                0,
                0,
                2,
                2,
                [0, 0, 255, 255],
                PngDisposeOp::None,
                PngBlendOp::Source,
            ),
        ];
        write_test_apng(&path, 2, 2, &frames, false)?;
        let mut bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
        // Walk the chunk stream (skipping the 8-byte signature) and flip a bit
        // in the first `fdAT` chunk's trailing CRC.
        let mut offset = 8_usize;
        let mut crc_offset = None;
        while let Some(header) = bytes.get(offset..offset.saturating_add(8)) {
            let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
            let length = usize::try_from(length).unwrap_or(usize::MAX);
            let Some(chunk_end) = offset
                .checked_add(12)
                .and_then(|end| end.checked_add(length))
            else {
                break;
            };
            if chunk_end > bytes.len() {
                break;
            }
            if &header[4..8] == b"fdAT" {
                crc_offset = Some(chunk_end.saturating_sub(4));
                break;
            }
            offset = chunk_end;
        }
        let crc_offset =
            crc_offset.ok_or_else(|| encode_error(&path, "test APNG has no fdAT chunk"))?;
        bytes[crc_offset] ^= 0x01;
        fs::write(&path, &bytes).map_err(|source| io_error(&path, source))?;

        let result = demux_apng_metadata(&path);
        let reason = match result {
            Err(PipelineError::DecodeFailed { reason, .. }) => reason,
            other => {
                return Err(encode_error(
                    &path,
                    format!("expected CRC decode error, got {other:?}"),
                ));
            }
        };
        assert!(reason.contains("CRC"), "unexpected reason: {reason}");
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[test]
    fn apng_decode_memory_budget_is_enforced() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("apng-budget")?;
        let path = dir.join("budget.png");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        encode_animation_stream(
            VideoContainerFormat::Apng,
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(
                    anim_info(8, 8, 100_000, 3),
                    &solid_frame(8, 8, 3, [1, 2, 3, 255]),
                )
            },
        )?;
        drop(file);
        let result = decode_apng_frames_streaming_pixels_ctrl(&path, 32, |_, _| {
            Ok(ControlFlow::Continue(()))
        });
        assert!(matches!(result, Err(PipelineError::DecodeFailed { .. })));
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_roundtrip_rgb_rgba_lossy_lossless_loops_and_delays() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("jxl-roundtrip")?;
        let delays = [100_000_u64, 250_000, 40_000];
        let cases = [
            (3_u8, AnimationLoop::Infinite, 80_u8),
            (
                4,
                AnimationLoop::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN)),
                100,
            ),
        ];
        for (channels, loop_count, quality_value) in cases {
            let path = dir.join(format!("anim-{channels}-{quality_value}.jxl"));
            let quality =
                VideoQuality::new(quality_value).map_err(|_| encode_error(&path, "quality"))?;
            let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
            let written = encode_animation_stream(
                VideoContainerFormat::Jxl,
                quality,
                2,
                loop_count,
                &file,
                |sink| {
                    for (index, &duration) in delays.iter().enumerate() {
                        let color = [u8::try_from(index * 70).unwrap_or(140), 80, 20, 255];
                        let pixels = solid_frame(8, 6, channels, color);
                        sink(anim_info(8, 6, duration, channels), &pixels)?;
                    }
                    Ok(())
                },
            )?;
            assert_eq!(written, 3);
            drop(file);

            let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
            assert!(bytes.len() > 16, "JXL output must not be empty");
            let media = demux_jxl_metadata(&path)?;
            assert_eq!(media.tracks[0].codec, fastconv_domain::VideoCodec::Jxl);
            assert_eq!(media.packets.len(), 3);
            let media_delays: Vec<u64> =
                media.packets.iter().map(|packet| packet.duration).collect();
            assert_eq!(
                media_delays, delays,
                "JXL tick conversion must preserve delays"
            );

            let mut decoded = Vec::new();
            decode_jxl_frames_streaming_rgb(&path, |info, rgb| {
                assert_eq!((info.width, info.height), (8, 6));
                assert_eq!(rgb.len(), 8 * 6 * 3);
                decoded.push(info.duration_us);
                Ok(())
            })?;
            assert_eq!(decoded, delays);
        }
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_alpha_survives_lossless_roundtrip() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("jxl-alpha")?;
        let path = dir.join("alpha.jxl");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let quality = VideoQuality::new(100).map_err(|_| encode_error(&path, "quality"))?;
        encode_animation_stream(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                let mut pixels = solid_frame(4, 4, 4, [10, 20, 30, 255]);
                for pixel in pixels.as_chunks_mut::<4>().0 {
                    pixel[3] = 77;
                }
                sink(anim_info(4, 4, 100_000, 4), &pixels)
            },
        )?;
        drop(file);
        let mut seen = 0;
        decode_jxl_frames_streaming_pixels(&path, |info, pixels| {
            assert_eq!(info.channels, 4);
            assert_eq!(pixels.len(), 4 * 4 * 4);
            assert_eq!(pixels[3], 77, "lossless alpha must roundtrip exactly");
            seen += 1;
            Ok(())
        })?;
        assert_eq!(seen, 1);
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_invalid_and_truncated_inputs_are_rejected() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("jxl-invalid")?;
        let path = dir.join("broken.jxl");
        fs::write(&path, b"not a jpeg xl stream").map_err(|source| io_error(&path, source))?;
        assert!(demux_jxl_metadata(&path).is_err());
        assert!(decode_jxl_frames_streaming_pixels(&path, |_, _| Ok(())).is_err());

        let good = dir.join("good.jxl");
        let file = create_rw(&good).map_err(|source| io_error(&good, source))?;
        let quality = VideoQuality::new(100).map_err(|_| encode_error(&good, "quality"))?;
        encode_animation_stream(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                sink(
                    anim_info(4, 4, 100_000, 3),
                    &solid_frame(4, 4, 3, [1, 2, 3, 255]),
                )
            },
        )?;
        drop(file);
        let bytes = fs::read(&good).map_err(|source| io_error(&good, source))?;
        fs::write(&good, &bytes[..bytes.len().saturating_sub(8)])
            .map_err(|source| io_error(&good, source))?;
        assert!(decode_jxl_frames_streaming_pixels(&good, |_, _| Ok(())).is_err());
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_encode_rejects_empty_stream_and_budget_overrun() -> Result<(), PipelineError> {
        let dir = temp_anim_dir("jxl-budget")?;
        let path = dir.join("budget.jxl");
        let quality = VideoQuality::DEFAULT;
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let empty = encode_animation_stream(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            |_| Ok(()),
        );
        assert!(matches!(empty, Err(PipelineError::EncodeFailed { .. })));

        let desktop = ResourceBudget::desktop_default();
        let observer = NoopObserver;
        let result = encode_animation_stream_bounded(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            32,
            1,
            animation_decoded_budget(&desktop),
            animation_worker_limit(&desktop),
            #[cfg(any(
                feature = "img-jxl",
                feature = "img-avif-enc",
                feature = "img-heic-enc"
            ))]
            &desktop,
            &observer,
            |sink| {
                sink(
                    anim_info(8, 8, 100_000, 3),
                    &solid_frame(8, 8, 3, [1, 2, 3, 255]),
                )?;
                sink(
                    anim_info(8, 8, 100_000, 3),
                    &solid_frame(8, 8, 3, [4, 5, 6, 255]),
                )
            },
        );
        assert!(matches!(result, Err(PipelineError::EncodeFailed { .. })));
        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_animation_shares_scratch_budget_between_frames_and_encoder() -> Result<(), PipelineError>
    {
        let dir = temp_anim_dir("jxl-shared-scratch")?;
        let path = dir.join("shared.jxl");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let quality = VideoQuality::new(100).map_err(|_| encode_error(&path, "quality"))?;
        let budget = ResourceBudget::desktop_default()
            .with_max_scratch_bytes(512 * 1024)
            .map_err(|err| encode_error(&path, err.to_string()))?;
        let observer = NoopObserver;
        // 10 frames * 48 KiB = 480 KiB fits inside 512 KiB alone, but leaves
        // less than one frame of encoder headroom plus outer Vec capacities.
        let frame_pixels = solid_frame(128, 128, 3, [12, 34, 56, 255]);
        let mut admitted = 0usize;
        let overrun = encode_animation_stream_bounded(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            1,
            u64::MAX,
            1,
            &budget,
            &observer,
            |sink| {
                for _ in 0..10 {
                    sink(anim_info(128, 128, 100_000, 3), &frame_pixels)?;
                    admitted += 1;
                }
                Ok(())
            },
        );
        assert!(matches!(overrun, Err(PipelineError::EncodeFailed { .. })));
        assert!(
            admitted < 10,
            "shared scratch budget must reject before buffering all 10 frames (admitted {admitted})"
        );

        // Outer Vec capacity accounting: tiny 1x1 RGB frames (3 bytes pixel payload each)
        // must still be rejected by a tight 1 KiB scratch cap before buffering 50 frames.
        let tiny_budget = ResourceBudget::desktop_default()
            .with_max_scratch_bytes(1024)
            .map_err(|err| encode_error(&path, err.to_string()))?;
        let tiny_pixels = [10u8, 20, 30];
        let mut tiny_admitted = 0usize;
        let tiny_overrun = encode_animation_stream_bounded(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            1,
            u64::MAX,
            1,
            &tiny_budget,
            &observer,
            |sink| {
                for _ in 0..50 {
                    sink(anim_info(1, 1, 100_000, 3), &tiny_pixels)?;
                    tiny_admitted += 1;
                }
                Ok(())
            },
        );
        assert!(matches!(
            tiny_overrun,
            Err(PipelineError::EncodeFailed { .. })
        ));
        assert!(
            tiny_admitted < 50,
            "outer Vec capacities must bound tiny-frame buffering (admitted {tiny_admitted})"
        );

        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_animation_reserves_mode_preflight_headroom_during_admission() -> Result<(), PipelineError>
    {
        let dir = temp_anim_dir("jxl-mode-headroom")?;
        let path = dir.join("mode.jxl");
        let file = create_rw(&path).map_err(|source| io_error(&path, source))?;
        let quality = VideoQuality::new(100).map_err(|_| encode_error(&path, "quality"))?;
        let observer = NoopObserver;
        // Budget allows real encoder preflight + ~20 KiB, so a 64x64 RGB stream
        // (12 KiB/frame) must reject during admission before buffering 10 frames.
        let min_work = jxl_animation_min_working_bytes(64, 64, JxlEncPixelFormat::Rgb8, true)
            .map_err(|err| encode_error(&path, err.to_string()))?;
        let mode_budget = ResourceBudget::desktop_default()
            .with_max_scratch_bytes(
                u64::try_from(min_work)
                    .unwrap_or(u64::MAX)
                    .saturating_add(20_000),
            )
            .map_err(|err| encode_error(&path, err.to_string()))?;
        let mode_pixels = solid_frame(64, 64, 3, [20, 40, 60, 255]);
        let mut mode_admitted = 0usize;
        let mode_overrun = encode_animation_stream_bounded(
            VideoContainerFormat::Jxl,
            quality,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            1,
            u64::MAX,
            1,
            &mode_budget,
            &observer,
            |sink| {
                for _ in 0..10 {
                    sink(anim_info(64, 64, 100_000, 3), &mode_pixels)?;
                    mode_admitted += 1;
                }
                Ok(())
            },
        );
        assert!(matches!(
            mode_overrun,
            Err(PipelineError::EncodeFailed { .. })
        ));
        assert!(
            mode_admitted <= 2,
            "mode working-memory headroom must reject early (admitted {mode_admitted})"
        );

        fs::remove_dir_all(&dir).map_err(|source| io_error(&dir, source))?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn apng_jxl_delay_rational_and_tick_conversion() {
        assert_eq!(apng_delay_rational(100_000), (100, 1_000));
        assert_eq!(apng_delay_rational(0), (1, 1_000));
        assert_eq!(apng_delay_rational(70_000_000), (7_000, 100));
        assert_eq!(apng_delay_rational(700_000_000), (7000, 10));
        assert_eq!(jxl_duration_ticks(0), 1);
        assert_eq!(jxl_duration_ticks(250_000), 250);
        assert_eq!(jxl_duration_ticks(u64::MAX), u32::MAX);
    }
}
