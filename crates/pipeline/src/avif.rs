//! Direct 8-bit AVIF encoding via fc-av1-enc + fc-avif-mux.
//!
//! Decoded pixels are converted once into full-range BT.601 YUV 4:2:0 and
//! written straight into a still AV1 frame, avoiding the `ravif` RGBA8 -> u8
//! -> RGBA8 round trip. An auxiliary monochrome frame is encoded only when the
//! source really has transparency.

use std::path::Path;

use fastconv_domain::{ChromaSubsampling, CompressionLevel, ImageQuality};
#[cfg(feature = "img-avif-enc")]
use fc_av1_enc::color::{
    ColorDescription, ColorPrimaries, MatrixCoefficients, PixelRange, TransferCharacteristics,
};
#[cfg(feature = "img-avif-enc")]
use fc_av1_enc::prelude::{
    BlockSize, ChromaSampling, Config, EncoderConfig, Frame, PartitionRange, SceneDetectionSpeed,
    SegmentationLevel, SpeedSettings, Tune,
};
#[cfg(feature = "img-avif-enc")]
use fc_avif_mux::Aviffy;
#[cfg(feature = "img-avif-enc")]
use fc_yuv::{
    BufferStoreMut, YuvConversionMode, YuvPlanarImageMut, YuvRange, YuvStandardMatrix,
    rgb_to_yuv420, rgb_to_yuv444, rgba_to_yuv420, rgba_to_yuv444,
};

use crate::PipelineError;
use crate::decode::DecodedFrameMeta;
#[cfg(any(feature = "img-avif-dec", feature = "img-avif-enc"))]
use crate::decode::DecodedPixelFormat;

#[cfg(feature = "img-avif-enc")]
/// 1..=100 quality to AV1 quantizer. Matches ravif 0.13's transfer curve so
/// high-quality settings keep the same encoder quality as the previous backend.
pub(crate) fn quality_to_quantizer(quality: u8) -> usize {
    let q = f64::from(quality.clamp(1, 100)) / 100.0;
    let x = if q >= 0.82 {
        (1.0 - q) * 2.6
    } else if q > 0.25 {
        q.mul_add(-0.5, 0.875)
    } else {
        1.0 - q
    };
    let clamped = (x * 255.0).round().clamp(0.0, 255.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let result = clamped as usize;
    result
}

#[cfg(feature = "img-avif-enc")]
#[allow(clippy::too_many_arguments)] // All fields configure one still AV1 frame.
fn encode_av1_frame(
    target: &Path,
    width: usize,
    height: usize,
    chroma: ChromaSampling,
    monochrome: bool,
    quantizer: usize,
    level: CompressionLevel,
    threads: usize,
    fill_planes: impl FnOnce(&mut Frame<u8>) -> Result<(), PipelineError>,
) -> Result<Vec<u8>, PipelineError> {
    // Presets 10/8/6 keep the still-frame invariants below while trading encode
    // effort for compression. Preset 10 additionally disables tools that only
    // matter for the fastest path and pins 64x64 partitions on large images.
    let preset = match level {
        CompressionLevel::Fast => 10,
        CompressionLevel::Balanced => 8,
        CompressionLevel::Best => 6,
    };
    let mut enc = EncoderConfig::with_speed_preset(preset);
    enc.width = width;
    enc.height = height;
    enc.bit_depth = 8;
    enc.chroma_sampling = chroma;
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
    enc.still_picture = true;
    enc.low_latency = true;
    enc.bitrate = 0;
    enc.min_key_frame_interval = 0;
    enc.max_key_frame_interval = 1;
    enc.enable_timing_info = false;
    enc.error_resilient = false;
    enc.quantizer = quantizer;
    enc.min_quantizer = u8::try_from(quantizer).unwrap_or(u8::MAX);
    // Tune::Psnr enables TX-domain distortion (ignored under Psychovisual) and
    // avoids pixel-domain psy distortion passes on every intra candidate.
    enc.tune = Tune::Psnr;

    // Multi-reference, lookahead and scene detection cannot help a still frame.
    enc.speed_settings = SpeedSettings::from_preset(preset);
    enc.speed_settings.multiref = false;
    enc.speed_settings.rdo_lookahead_frames = 1;
    enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
    if level == CompressionLevel::Fast {
        // Preset 10 fixes partitions to 32x32 and skips CDEF/fine directional
        // intra, eliminating the 8x8/16x16 partition search bottleneck on 4K.
        enc.speed_settings.lrf = false;
        enc.speed_settings.cdef = false;
        enc.speed_settings.segmentation = SegmentationLevel::Disabled;
        enc.speed_settings.transform.rdo_tx_decision = false;
        enc.speed_settings.transform.reduced_tx_set = true;
        enc.speed_settings.transform.tx_domain_distortion = true;
        enc.speed_settings.transform.tx_domain_rate = true;
        enc.speed_settings.prediction.fine_directional_intra = false;
        if width >= 1024 && height >= 1024 {
            enc.speed_settings.partition.partition_range =
                PartitionRange::new(BlockSize::BLOCK_64X64, BlockSize::BLOCK_64X64);
        }
    }
    enc.tiles = if threads > 1 && width >= 256 && height >= 256 {
        threads.next_power_of_two().clamp(4, 16)
    } else {
        0
    };

    let cfg = Config::new()
        .with_encoder_config(enc)
        .with_threads(threads.max(1));
    let mut ctx = cfg
        .new_context::<u8>()
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: format!("failed to create AV1 encoder context: {err}"),
        })?;

    let mut frame = ctx.new_frame();
    fill_planes(&mut frame)?;
    ctx.send_frame(frame)
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: format!("failed to send AV1 frame: {err}"),
        })?;
    ctx.flush();

    let mut packet_data = Vec::new();
    loop {
        match ctx.receive_packet() {
            Ok(packet) => {
                if packet_data.is_empty() {
                    packet_data = packet.data;
                }
            }
            Err(fc_av1_enc::EncoderStatus::Encoded) => {}
            Err(
                fc_av1_enc::EncoderStatus::NeedMoreData | fc_av1_enc::EncoderStatus::LimitReached,
            ) => break,
            Err(err) => {
                return Err(PipelineError::EncodeFailed {
                    path: target.to_path_buf(),
                    reason: format!("failed to receive AV1 packet: {err}"),
                });
            }
        }
    }
    if packet_data.is_empty() {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }
    Ok(packet_data)
}

#[cfg(feature = "img-avif-enc")]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Explicitly clamped to 0..=255.
const fn clamp_u8(value: i32) -> u8 {
    if value < 0 {
        0
    } else if value > 255 {
        255
    } else {
        value as u8
    }
}

#[cfg(feature = "img-avif-enc")]
#[allow(clippy::many_single_char_names)] // r/g/b are canonical color-component names.
const fn luma_bt601(r: i32, g: i32, b: i32) -> u8 {
    clamp_u8((19_595 * r + 38_470 * g + 7_471 * b + 32_768) >> 16)
}

#[cfg(feature = "img-avif-enc")]
#[allow(clippy::many_single_char_names)] // r/g/b are canonical color-component names.
const fn chroma_bt601(r: i32, g: i32, b: i32) -> (u8, u8) {
    let cb = 128 + ((-11_058 * r - 21_710 * g + 32_768 * b + 32_768) >> 16);
    let cr = 128 + ((32_768 * r - 27_439 * g - 5_329 * b + 32_768) >> 16);
    (clamp_u8(cb), clamp_u8(cr))
}

#[allow(clippy::many_single_char_names)] // r/g/b are canonical color-component names.
#[inline]
#[cfg(feature = "img-avif-enc")]
fn chroma_from_opaque_block(r_sum: i32, g_sum: i32, b_sum: i32) -> (u8, u8) {
    // Four opaque pixels: (sum * 255 + 510) / 1020 == (sum + 2) / 4.
    chroma_bt601((r_sum + 2) / 4, (g_sum + 2) / 4, (b_sum + 2) / 4)
}

/// Fused two-row luma + chroma pass for opaque RGB8: no alpha weighting or
/// division, and independent row slices let LLVM auto-vectorize the luma loop.
#[allow(clippy::many_single_char_names)]
#[cfg(feature = "img-avif-enc")]
fn fill_yuv420_rgb(frame: &mut Frame<u8>, pixels: &[u8], width: usize, height: usize) {
    let cw = width.div_ceil(2);
    let [y_plane, u_plane, v_plane] = &mut frame.planes;
    let mut y_rows = y_plane.rows_iter_mut();
    let mut u_rows = u_plane.rows_iter_mut();
    let mut v_rows = v_plane.rows_iter_mut();
    let row_bytes = width * 3;

    for y0 in (0..height).step_by(2) {
        let Some(y_dst0) = y_rows.next() else {
            break;
        };
        let y1 = (y0 + 1).min(height.saturating_sub(1));
        let y_dst1 = if y1 == y0 { None } else { y_rows.next() };
        let row0 = &pixels[y0 * row_bytes..(y0 + 1) * row_bytes];
        let row1 = &pixels[y1 * row_bytes..(y1 + 1) * row_bytes];

        for (x, dst) in y_dst0.iter_mut().take(width).enumerate() {
            let i = x * 3;
            *dst = luma_bt601(
                i32::from(row0[i]),
                i32::from(row0[i + 1]),
                i32::from(row0[i + 2]),
            );
        }
        if let Some(dst1) = y_dst1 {
            for (x, dst) in dst1.iter_mut().take(width).enumerate() {
                let i = x * 3;
                *dst = luma_bt601(
                    i32::from(row1[i]),
                    i32::from(row1[i + 1]),
                    i32::from(row1[i + 2]),
                );
            }
        }

        let (Some(u_dst), Some(v_dst)) = (u_rows.next(), v_rows.next()) else {
            break;
        };
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(width.saturating_sub(1));
            let i0 = x0 * 3;
            let i1 = x1 * 3;
            let (cb, cr) = chroma_from_opaque_block(
                i32::from(row0[i0])
                    + i32::from(row0[i1])
                    + i32::from(row1[i0])
                    + i32::from(row1[i1]),
                i32::from(row0[i0 + 1])
                    + i32::from(row0[i1 + 1])
                    + i32::from(row1[i0 + 1])
                    + i32::from(row1[i1 + 1]),
                i32::from(row0[i0 + 2])
                    + i32::from(row0[i1 + 2])
                    + i32::from(row1[i0 + 2])
                    + i32::from(row1[i1 + 2]),
            );
            u_dst[cx] = cb;
            v_dst[cx] = cr;
        }
    }
}

/// Same fused pass for RGBA8; a fully opaque 2x2 block takes the division-free
/// path, while partially transparent blocks keep alpha-weighted chroma.
#[allow(clippy::many_single_char_names)]
#[cfg(feature = "img-avif-enc")]
fn fill_yuv420_rgba(frame: &mut Frame<u8>, pixels: &[u8], width: usize, height: usize) {
    let cw = width.div_ceil(2);
    let [y_plane, u_plane, v_plane] = &mut frame.planes;
    let mut y_rows = y_plane.rows_iter_mut();
    let mut u_rows = u_plane.rows_iter_mut();
    let mut v_rows = v_plane.rows_iter_mut();
    let row_bytes = width * 4;

    for y0 in (0..height).step_by(2) {
        let Some(y_dst0) = y_rows.next() else {
            break;
        };
        let y1 = (y0 + 1).min(height.saturating_sub(1));
        let y_dst1 = if y1 == y0 { None } else { y_rows.next() };
        let row0 = &pixels[y0 * row_bytes..(y0 + 1) * row_bytes];
        let row1 = &pixels[y1 * row_bytes..(y1 + 1) * row_bytes];

        for (x, dst) in y_dst0.iter_mut().take(width).enumerate() {
            let i = x * 4;
            *dst = luma_bt601(
                i32::from(row0[i]),
                i32::from(row0[i + 1]),
                i32::from(row0[i + 2]),
            );
        }
        if let Some(dst1) = y_dst1 {
            for (x, dst) in dst1.iter_mut().take(width).enumerate() {
                let i = x * 4;
                *dst = luma_bt601(
                    i32::from(row1[i]),
                    i32::from(row1[i + 1]),
                    i32::from(row1[i + 2]),
                );
            }
        }

        let (Some(u_dst), Some(v_dst)) = (u_rows.next(), v_rows.next()) else {
            break;
        };
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(width.saturating_sub(1));
            let i0 = x0 * 4;
            let i1 = x1 * 4;
            let [r0, g0, b0, a0] = [row0[i0], row0[i0 + 1], row0[i0 + 2], row0[i0 + 3]];
            let [r1, g1, b1, a1] = [row0[i1], row0[i1 + 1], row0[i1 + 2], row0[i1 + 3]];
            let [r2, g2, b2, a2] = [row1[i0], row1[i0 + 1], row1[i0 + 2], row1[i0 + 3]];
            let [r3, g3, b3, a3] = [row1[i1], row1[i1 + 1], row1[i1 + 2], row1[i1 + 3]];

            let (cb, cr) = if a0 & a1 & a2 & a3 == u8::MAX {
                chroma_from_opaque_block(
                    i32::from(r0) + i32::from(r1) + i32::from(r2) + i32::from(r3),
                    i32::from(g0) + i32::from(g1) + i32::from(g2) + i32::from(g3),
                    i32::from(b0) + i32::from(b1) + i32::from(b2) + i32::from(b3),
                )
            } else {
                // Fully transparent pixels carry invisible RGB that must not shift
                // the chroma shared with opaque neighbours in this block.
                let a0 = i32::from(a0);
                let a1 = i32::from(a1);
                let a2 = i32::from(a2);
                let a3 = i32::from(a3);
                let r_sum = i32::from(r0) * a0
                    + i32::from(r1) * a1
                    + i32::from(r2) * a2
                    + i32::from(r3) * a3;
                let g_sum = i32::from(g0) * a0
                    + i32::from(g1) * a1
                    + i32::from(g2) * a2
                    + i32::from(g3) * a3;
                let b_sum = i32::from(b0) * a0
                    + i32::from(b1) * a1
                    + i32::from(b2) * a2
                    + i32::from(b3) * a3;
                let a_sum = a0 + a1 + a2 + a3;
                if a_sum == 0 {
                    (128, 128)
                } else {
                    let half = a_sum / 2;
                    chroma_bt601(
                        (r_sum + half) / a_sum,
                        (g_sum + half) / a_sum,
                        (b_sum + half) / a_sum,
                    )
                }
            };
            u_dst[cx] = cb;
            v_dst[cx] = cr;
        }
    }
}

#[allow(clippy::many_single_char_names)] // x/y and r/g/b are canonical image coordinates/components.
#[cfg(feature = "img-avif-enc")]
fn fill_yuv420(
    frame: &mut Frame<u8>,
    pixels: &[u8],
    width: usize,
    height: usize,
    format: DecodedPixelFormat,
) {
    match format {
        DecodedPixelFormat::L8 | DecodedPixelFormat::La8 => {
            let cw = width.div_ceil(2);
            let ch = height.div_ceil(2);
            let [y_plane, u_plane, v_plane] = &mut frame.planes;
            let bpp = if format == DecodedPixelFormat::L8 {
                1
            } else {
                2
            };
            for (y, row) in y_plane.rows_iter_mut().take(height).enumerate() {
                let row_offset = y * width * bpp;
                for (x, dst) in row.iter_mut().take(width).enumerate() {
                    *dst = pixels[row_offset + x * bpp];
                }
            }
            for row in u_plane.rows_iter_mut().take(ch) {
                row[..cw].fill(128);
            }
            for row in v_plane.rows_iter_mut().take(ch) {
                row[..cw].fill(128);
            }
        }
        DecodedPixelFormat::Rgb8 => fill_yuv420_rgb(frame, pixels, width, height),
        DecodedPixelFormat::Rgba8 => fill_yuv420_rgba(frame, pixels, width, height),
    }
}

/// Full-resolution luma/chroma planes for 4:4:4. Transparent RGB samples keep
/// their luma but contribute neutral chroma so hidden colours cannot bleed into
/// neighbouring visible pixels.
#[allow(clippy::many_single_char_names)] // r/g/b/a are canonical colour components.
#[cfg(feature = "img-avif-enc")]
fn fill_yuv444(
    frame: &mut Frame<u8>,
    pixels: &[u8],
    width: usize,
    height: usize,
    format: DecodedPixelFormat,
) {
    let [y_plane, u_plane, v_plane] = &mut frame.planes;
    let mut y_rows = y_plane.rows_iter_mut();
    let mut u_rows = u_plane.rows_iter_mut();
    let mut v_rows = v_plane.rows_iter_mut();
    let bpp = match format {
        DecodedPixelFormat::L8 => 1_usize,
        DecodedPixelFormat::La8 => 2_usize,
        DecodedPixelFormat::Rgb8 => 3_usize,
        DecodedPixelFormat::Rgba8 => 4_usize,
    };

    for row_index in 0..height {
        let (Some(y_dst), Some(u_dst), Some(v_dst)) = (y_rows.next(), u_rows.next(), v_rows.next())
        else {
            break;
        };
        let row_start = row_index * width * bpp;
        for x in 0..width {
            let i = row_start + x * bpp;
            let (r, g, b, alpha) = match format {
                DecodedPixelFormat::L8 | DecodedPixelFormat::La8 => {
                    let value = i32::from(pixels[i]);
                    (value, value, value, None)
                }
                DecodedPixelFormat::Rgb8 => (
                    i32::from(pixels[i]),
                    i32::from(pixels[i + 1]),
                    i32::from(pixels[i + 2]),
                    None,
                ),
                DecodedPixelFormat::Rgba8 => (
                    i32::from(pixels[i]),
                    i32::from(pixels[i + 1]),
                    i32::from(pixels[i + 2]),
                    Some(pixels[i + 3]),
                ),
            };
            y_dst[x] = luma_bt601(r, g, b);
            if alpha == Some(0) {
                (u_dst[x], v_dst[x]) = (128, 128);
            } else {
                let (cb, cr) = chroma_bt601(r, g, b);
                (u_dst[x], v_dst[x]) = (cb, cr);
            }
        }
    }
}

/// SIMD RGB→YUV conversion written straight into rav1e's padded planes. Only
/// opaque RGB8/RGBA8 use this path: the scalar path's alpha-weighted chroma is
/// required for partially transparent blocks, and grayscale needs no RGB matrix.
#[cfg(feature = "img-avif-enc")]
fn fill_yuv_simd(
    target: &Path,
    frame: &mut Frame<u8>,
    pixels: &[u8],
    width: usize,
    height: usize,
    format: DecodedPixelFormat,
    chroma: ChromaSubsampling,
) -> Result<(), PipelineError> {
    let encode_error = |reason: String| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason,
    };
    let strides = {
        let [y, u, v] = &frame.planes;
        (
            u32::try_from(y.cfg.stride)
                .map_err(|_| encode_error("AVIF luma stride overflow".to_owned()))?,
            u32::try_from(u.cfg.stride)
                .map_err(|_| encode_error("AVIF chroma stride overflow".to_owned()))?,
            u32::try_from(v.cfg.stride)
                .map_err(|_| encode_error("AVIF chroma stride overflow".to_owned()))?,
        )
    };
    let bpp = match format {
        DecodedPixelFormat::Rgb8 => 3_usize,
        DecodedPixelFormat::Rgba8 => 4_usize,
        _ => return Err(encode_error("SIMD YUV requires RGB8 or RGBA8".to_owned())),
    };
    let src_stride = width
        .checked_mul(bpp)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| encode_error("AVIF source row stride overflow".to_owned()))?;
    let w =
        u32::try_from(width).map_err(|_| encode_error("AVIF width exceeds u32::MAX".to_owned()))?;
    let h = u32::try_from(height)
        .map_err(|_| encode_error("AVIF height exceeds u32::MAX".to_owned()))?;

    // The borrowed slices must end at the last visible row so their lengths
    // equal the visible geometry; rav1e's bottom padding is not part of it.
    let chroma_h = match chroma {
        ChromaSubsampling::Yuv420 => height.div_ceil(2),
        ChromaSubsampling::Yuv444 => height,
    };
    let y_len = usize::try_from(strides.0)
        .ok()
        .and_then(|s| s.checked_mul(height))
        .ok_or_else(|| encode_error("AVIF luma plane length overflow".to_owned()))?;
    let c_len = usize::try_from(strides.1)
        .ok()
        .and_then(|s| s.checked_mul(chroma_h))
        .ok_or_else(|| encode_error("AVIF chroma plane length overflow".to_owned()))?;

    let [y_plane, u_plane, v_plane] = &mut frame.planes;
    let y_data = y_plane.data_origin_mut();
    let u_data = u_plane.data_origin_mut();
    let v_data = v_plane.data_origin_mut();
    if y_data.len() < y_len || u_data.len() < c_len || v_data.len() < c_len {
        return Err(encode_error(
            "AVIF plane smaller than the visible frame".to_owned(),
        ));
    }
    let mut image = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut y_data[..y_len]),
        y_stride: strides.0,
        u_plane: BufferStoreMut::Borrowed(&mut u_data[..c_len]),
        u_stride: strides.1,
        v_plane: BufferStoreMut::Borrowed(&mut v_data[..c_len]),
        v_stride: strides.2,
        width: w,
        height: h,
    };
    let result = match (format, chroma) {
        (DecodedPixelFormat::Rgb8, ChromaSubsampling::Yuv420) => rgb_to_yuv420(
            &mut image,
            pixels,
            src_stride,
            YuvRange::Full,
            YuvStandardMatrix::Bt601,
            YuvConversionMode::Balanced,
        ),
        (DecodedPixelFormat::Rgba8, ChromaSubsampling::Yuv420) => rgba_to_yuv420(
            &mut image,
            pixels,
            src_stride,
            YuvRange::Full,
            YuvStandardMatrix::Bt601,
            YuvConversionMode::Balanced,
        ),
        (DecodedPixelFormat::Rgb8, ChromaSubsampling::Yuv444) => rgb_to_yuv444(
            &mut image,
            pixels,
            src_stride,
            YuvRange::Full,
            YuvStandardMatrix::Bt601,
            YuvConversionMode::Balanced,
        ),
        (DecodedPixelFormat::Rgba8, ChromaSubsampling::Yuv444) => rgba_to_yuv444(
            &mut image,
            pixels,
            src_stride,
            YuvRange::Full,
            YuvStandardMatrix::Bt601,
            YuvConversionMode::Balanced,
        ),
        _ => return Err(encode_error("unsupported SIMD YUV source".to_owned())),
    };
    result.map_err(|err| encode_error(format!("SIMD RGB to YUV conversion failed: {err}")))
}

#[cfg(feature = "img-avif-enc")]
fn fill_alpha(
    frame: &mut Frame<u8>,
    pixels: &[u8],
    width: usize,
    height: usize,
    alpha_stride: usize,
    alpha_offset: usize,
) {
    for (y, row) in frame.planes[0].rows_iter_mut().take(height).enumerate() {
        let row_offset = y * width * alpha_stride + alpha_offset;
        for (x, dst) in row.iter_mut().take(width).enumerate() {
            *dst = pixels[row_offset + x * alpha_stride];
        }
    }
}

#[cfg(feature = "img-avif-enc")]
type FillYuv = fn(&mut Frame<u8>, &[u8], usize, usize, DecodedPixelFormat);

#[cfg(feature = "img-avif-enc")]
struct AvifColorPlan {
    sampling: ChromaSampling,
    fill: FillYuv,
    seq_profile: u8,
    subsampled_xy: (bool, bool),
}

#[cfg(feature = "img-avif-enc")]
impl AvifColorPlan {
    fn new(chroma: ChromaSubsampling) -> Self {
        // Color frames always carry three planes: fc-avif-mux hardcodes a
        // 3-channel PixiBox even when monochrome is signalled, so grayscale sources
        // use neutral chroma rather than a single-plane AV1 frame.
        let (sampling, fill, seq_profile, subsampled_xy) = match chroma {
            ChromaSubsampling::Yuv420 => (
                ChromaSampling::Cs420,
                fill_yuv420 as FillYuv,
                0_u8,
                (true, true),
            ),
            ChromaSubsampling::Yuv444 => (
                ChromaSampling::Cs444,
                fill_yuv444 as FillYuv,
                1_u8,
                (false, false),
            ),
        };
        Self {
            sampling,
            fill,
            seq_profile,
            subsampled_xy,
        }
    }
}

#[cfg(feature = "img-avif-enc")]
struct AvifFrameSettings {
    quantizer: usize,
    level: CompressionLevel,
    threads: usize,
}

#[cfg_attr(
    not(feature = "img-avif-enc"),
    allow(
        dead_code,
        reason = "encoder-only fields consumed by the gated AVIF encoder"
    )
)]
pub(crate) struct AvifEncodeRequest<'a> {
    pub(crate) target: &'a Path,
    pub(crate) quality: ImageQuality,
    pub(crate) level: CompressionLevel,
    pub(crate) chroma: ChromaSubsampling,
    pub(crate) threads: usize,
    pub(crate) pixels: &'a [u8],
    pub(crate) decoded: DecodedFrameMeta,
    pub(crate) encoded_buf: &'a mut Vec<u8>,
}

#[cfg(feature = "img-avif-enc")]
fn validated_avif_layout(
    target: &Path,
    decoded: DecodedFrameMeta,
    pixels: &[u8],
) -> Result<(usize, usize, usize), PipelineError> {
    let width = usize::try_from(decoded.width).map_err(|_| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: format!("AVIF width {} is too large", decoded.width),
    })?;
    let height = usize::try_from(decoded.height).map_err(|_| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: format!("AVIF height {} is too large", decoded.height),
    })?;
    if width == 0 || height == 0 {
        return Err(PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: "AVIF dimensions must be non-zero".to_owned(),
        });
    }
    let bpp = match decoded.format {
        DecodedPixelFormat::L8 => 1,
        DecodedPixelFormat::La8 => 2,
        DecodedPixelFormat::Rgb8 => 3,
        DecodedPixelFormat::Rgba8 => 4,
    };
    let expected = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(bpp))
        .ok_or_else(|| PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: "AVIF pixel buffer size overflow".to_owned(),
        })?;
    if pixels.len() != expected {
        return Err(PipelineError::DecodeFailed {
            path: target.to_path_buf(),
            reason: format!(
                "AVIF decoded pixel buffer has {} bytes, expected {expected}",
                pixels.len()
            ),
        });
    }
    Ok((width, height, bpp))
}

#[cfg(feature = "img-avif-enc")]
fn encode_avif_alpha(
    target: &Path,
    pixels: &[u8],
    width: usize,
    height: usize,
    bpp: usize,
    opaque: bool,
    settings: &AvifFrameSettings,
) -> Result<Option<Vec<u8>>, PipelineError> {
    if opaque {
        return Ok(None);
    }
    let alpha_offset = bpp - 1;
    encode_av1_frame(
        target,
        width,
        height,
        ChromaSampling::Cs400,
        true,
        settings.quantizer,
        settings.level,
        settings.threads,
        |frame| {
            fill_alpha(frame, pixels, width, height, bpp, alpha_offset);
            Ok(())
        },
    )
    .map(Some)
}

#[cfg(feature = "img-avif-enc")]
fn serialize_avif(
    target: &Path,
    encoded_buf: &mut Vec<u8>,
    color: &[u8],
    alpha: Option<&[u8]>,
    decoded: DecodedFrameMeta,
    plan: &AvifColorPlan,
) -> Result<(), PipelineError> {
    encoded_buf.clear();
    let mut aviffy = Aviffy::new();
    aviffy
        .set_seq_profile(plan.seq_profile)
        .set_chroma_subsampling(plan.subsampled_xy)
        .set_monochrome(false)
        .set_full_color_range(true)
        .set_color_primaries(fc_avif_mux::constants::ColorPrimaries::Bt709)
        .set_transfer_characteristics(fc_avif_mux::constants::TransferCharacteristics::Srgb)
        .set_matrix_coefficients(fc_avif_mux::constants::MatrixCoefficients::Bt601);
    aviffy
        .write(
            &mut *encoded_buf,
            color,
            alpha,
            decoded.width,
            decoded.height,
            8,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: format!("failed to serialize AVIF boxes: {err}"),
        })?;
    if encoded_buf.is_empty() {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }
    Ok(())
}

#[cfg(feature = "img-avif-enc")]
pub(crate) fn encode_avif_into(request: AvifEncodeRequest<'_>) -> Result<(), PipelineError> {
    let AvifEncodeRequest {
        target,
        quality,
        level,
        chroma,
        threads,
        pixels,
        decoded,
        encoded_buf,
    } = request;
    let (width, height, bpp) = validated_avif_layout(target, decoded, pixels)?;
    let settings = AvifFrameSettings {
        quantizer: quality_to_quantizer(quality.get()),
        level,
        threads,
    };
    let plan = AvifColorPlan::new(chroma);
    // One alpha scan drives both the SIMD decision and the auxiliary plane
    // decision; opaque RGBA8 otherwise paid for the same scan twice.
    let has_alpha = matches!(
        decoded.format,
        DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8
    );
    let opaque = !has_alpha
        || pixels
            .chunks_exact(bpp)
            .all(|pixel| pixel[bpp - 1] == u8::MAX);
    let simd_rgb = matches!(decoded.format, DecodedPixelFormat::Rgb8)
        || (opaque && decoded.format == DecodedPixelFormat::Rgba8);
    let color = encode_av1_frame(
        target,
        width,
        height,
        plan.sampling,
        false,
        settings.quantizer,
        settings.level,
        settings.threads,
        |frame| {
            if simd_rgb {
                fill_yuv_simd(target, frame, pixels, width, height, decoded.format, chroma)
            } else {
                (plan.fill)(frame, pixels, width, height, decoded.format);
                Ok(())
            }
        },
    )?;
    let alpha = if has_alpha {
        encode_avif_alpha(target, pixels, width, height, bpp, opaque, &settings)?
    } else {
        None
    };
    serialize_avif(
        target,
        encoded_buf,
        &color,
        alpha.as_deref(),
        decoded,
        &plan,
    )
}

#[cfg(not(feature = "img-avif-enc"))]
#[allow(
    clippy::needless_pass_by_value,
    reason = "signature must match the gated real encoder"
)]
pub(crate) fn encode_avif_into(request: AvifEncodeRequest<'_>) -> Result<(), PipelineError> {
    Err(PipelineError::feature_disabled(
        request.target,
        "AVIF encoding",
        "img-avif-enc",
    ))
}

#[cfg(feature = "img-avif-dec")]
// Matches `fc-av1-dec`'s internal 1 GiB frame-buffer cap (`MAX_FRAME_BUFFER_BYTES`),
// bounding input + output + live decoded frames + tile payloads + scratch together.
// Single-item stills exceeding this working set are rejected even below 128 MP;
// tiled grids decode tile-by-tile within the same 1 GiB cap.
const STILL_AVIF_MEMORY_LIMIT: u64 = 1024 * 1024 * 1024;
#[cfg(feature = "img-avif-dec")]
const STILL_AVIF_MAX_PIXELS: u64 = 128 * 1024 * 1024;

#[cfg(feature = "img-avif-dec")]
#[allow(
    clippy::ptr_arg,
    reason = "distinguishes heap-allocated Cow::Owned capacity from zero-copy Cow::Borrowed slices"
)]
fn owned_cow_bytes(data: &std::borrow::Cow<'_, [u8]>) -> u64 {
    match data {
        std::borrow::Cow::Borrowed(_) => 0,
        std::borrow::Cow::Owned(buf) => u64::try_from(buf.capacity()).unwrap_or(u64::MAX),
    }
}

#[cfg(feature = "img-avif-dec")]
fn grid_decoder_settings(memory_limit_bytes: u64) -> fc_av1_dec::Settings {
    // Cropped grid tiles may exceed `grid.output_width x grid.output_height`
    // (e.g. two 512x512 tiles covering a 1000x100 canvas); bound coded tile
    // dimensions by `STILL_AVIF_MAX_PIXELS` and enforce the shared byte cap.
    fc_av1_dec::Settings {
        threads: 1,
        max_frame_delay: 1,
        frame_size_limit: u32::try_from(STILL_AVIF_MAX_PIXELS).unwrap_or(128 * 1024 * 1024),
        memory_limit_bytes,
    }
}

#[cfg(feature = "img-avif-dec")]
fn avif_decode_error(source: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::DecodeFailed {
        path: source.to_path_buf(),
        reason: reason.into(),
    }
}

#[cfg(feature = "img-avif-dec")]
fn still_decoder_settings(
    width: u32,
    height: u32,
    memory_limit_bytes: u64,
) -> fc_av1_dec::Settings {
    // Allow one 128-px superblock of coded padding above ISOBMFF `ispe`
    // display dimensions without reopening the full 128M-pixel cap.
    let padded_w = u64::from(width.saturating_add(127) & !127);
    let padded_h = u64::from(height.saturating_add(127) & !127);
    let padded_pixels = padded_w.saturating_mul(padded_h).max(1);
    let limit = padded_pixels.min(STILL_AVIF_MAX_PIXELS);
    fc_av1_dec::Settings {
        threads: 1,
        max_frame_delay: 1,
        frame_size_limit: u32::try_from(limit).unwrap_or(128 * 1024 * 1024),
        memory_limit_bytes,
    }
}

#[cfg(feature = "img-avif-dec")]
fn decode_still_av1_item(
    decoder: &mut fc_av1_dec::Decoder,
    data: &[u8],
    source: &Path,
    label: &str,
) -> Result<fc_av1_dec::Frame, PipelineError> {
    let frame = match decoder
        .decode(data)
        .map_err(|err| avif_decode_error(source, format!("failed to decode AVIF {label}: {err}")))?
    {
        Some(frame) => frame,
        None => match decoder.get_frame().map_err(|err| {
            avif_decode_error(source, format!("failed to read AVIF {label}: {err}"))
        })? {
            Some(frame) => frame,
            None => decoder
                .flush()
                .map_err(|err| {
                    avif_decode_error(source, format!("failed to flush AVIF {label}: {err}"))
                })?
                .into_iter()
                .last()
                .ok_or_else(|| {
                    avif_decode_error(source, format!("AVIF decoder produced no {label}"))
                })?,
        },
    };
    decoder.flush().map_err(|err| {
        avif_decode_error(
            source,
            format!("failed to reset AVIF decoder after {label}: {err}"),
        )
    })?;
    Ok(frame)
}

#[cfg(feature = "img-avif-dec")]
fn limited_to_full_alpha_u8(value: u16, bit_depth: u8) -> u8 {
    if bit_depth == 8 {
        let scaled = ((i32::from(value) - 16).max(0) * 255 / 219).min(255);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped explicitly to 0..=255"
        )]
        let out = scaled as u8;
        return out;
    }
    let shift = u32::from(bit_depth.saturating_sub(8));
    let max_val = (1_u32 << bit_depth) - 1;
    let y_min = 16_u32 << shift;
    let y_range = 219_u32 << shift;
    let scaled = (u32::from(value).saturating_sub(y_min) * max_val / y_range).min(max_val);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "scaled <= (1 << bit_depth) - 1 so shifting right by bit_depth - 8 fits in u8"
    )]
    let out = (scaled >> shift) as u8;
    out
}

#[cfg(feature = "img-avif-dec")]
fn unpremultiply_rgba_pixel(pixel: &mut [u8]) {
    let a = u16::from(pixel[3]);
    if a == 0 || a == 255 {
        return;
    }
    for channel in &mut pixel[..3] {
        let unpremult = ((u16::from(*channel) * 255 + a / 2) / a).min(255);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "clamped explicitly to 0..=255"
        )]
        let value = unpremult as u8;
        *channel = value;
    }
}

#[cfg(feature = "img-avif-dec")]
#[derive(Clone, Copy)]
struct AlphaView<'a> {
    frame: &'a fc_av1_dec::Frame,
    x_off: usize,
    y_off: usize,
    /// Active region width/height when sampling a cropped region of a
    /// full-canvas alpha frame paired with a grid tile.
    region_w: usize,
    region_h: usize,
}

#[cfg(feature = "img-avif-dec")]
fn alpha_to_native(raw: u16, alpha_bit_depth: u8, limited: bool, target_bit_depth: u8) -> u32 {
    let target_max = (1_u32 << target_bit_depth) - 1;
    if limited {
        let shift = u32::from(alpha_bit_depth.saturating_sub(8));
        let y_min = 16_u32 << shift;
        let y_range = 219_u32 << shift;
        return (u32::from(raw).saturating_sub(y_min) * target_max / y_range).min(target_max);
    }
    if alpha_bit_depth == target_bit_depth {
        return u32::from(raw);
    }
    let alpha_max = (1_u32 << alpha_bit_depth) - 1;
    (u32::from(raw) * target_max + alpha_max / 2) / alpha_max
}

#[cfg(feature = "img-avif-dec")]
fn unpremultiply_native_to_u8(sample: u16, alpha_native: u32, max_val: u32, shift: u32) -> u8 {
    let raw = if alpha_native == 0 || alpha_native >= max_val {
        u32::from(sample)
    } else {
        ((u32::from(sample) * max_val + alpha_native / 2) / alpha_native).min(max_val)
    };
    #[allow(
        clippy::cast_possible_truncation,
        reason = "raw <= (1 << bit_depth) - 1 so shifting right by bit_depth - 8 fits in u8"
    )]
    let out = (raw >> shift) as u8;
    out
}

#[cfg(feature = "img-avif-dec")]
fn read_alpha_sample_native(
    alpha: &fc_av1_dec::Frame,
    alpha_bit_depth: u8,
    limited: bool,
    x: usize,
    y: usize,
    target_bit_depth: u8,
) -> u32 {
    let raw = match alpha.planes() {
        fc_av1_dec::Planes::Depth8(planes) => u16::from(planes.y().row(y)[x]),
        fc_av1_dec::Planes::Depth16(planes) => planes.y().row(y)[x],
    };
    alpha_to_native(raw, alpha_bit_depth, limited, target_bit_depth)
}

#[cfg(feature = "img-avif-dec")]
fn validate_alpha_view(source: &Path, alpha: AlphaView<'_>) -> Result<(u8, bool), PipelineError> {
    let bit_depth = alpha.frame.bit_depth();
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(avif_decode_error(
            source,
            format!("unsupported AVIF alpha bit depth {bit_depth}"),
        ));
    }
    let alpha_w = usize::try_from(alpha.frame.width())
        .map_err(|_| avif_decode_error(source, "AVIF alpha width overflows usize"))?;
    let alpha_h = usize::try_from(alpha.frame.height())
        .map_err(|_| avif_decode_error(source, "AVIF alpha height overflows usize"))?;
    let need_w = alpha
        .x_off
        .checked_add(alpha.region_w)
        .ok_or_else(|| avif_decode_error(source, "AVIF alpha region width overflow"))?;
    let need_h = alpha
        .y_off
        .checked_add(alpha.region_h)
        .ok_or_else(|| avif_decode_error(source, "AVIF alpha region height overflow"))?;
    if alpha_w < need_w || alpha_h < need_h {
        return Err(avif_decode_error(
            source,
            format!("AVIF alpha dimensions {alpha_w}x{alpha_h} are smaller than {need_w}x{need_h}"),
        ));
    }
    Ok((
        bit_depth,
        alpha.frame.color_info().color_range == fc_av1_dec::ColorRange::Limited,
    ))
}

#[cfg(feature = "img-avif-dec")]
struct YuvCoeffs {
    red_from_v: f64,
    blue_from_u: f64,
    green_from_v: f64,
    green_from_u: f64,
}

#[cfg(feature = "img-avif-dec")]
fn yuv_coeffs(conversion: crate::avif_anim::ColorConversion) -> YuvCoeffs {
    let (kr, kb) = match conversion {
        crate::avif_anim::ColorConversion::Yuv(_, fc_yuv::YuvStandardMatrix::Bt601) => {
            (0.299_f64, 0.114_f64)
        }
        crate::avif_anim::ColorConversion::Yuv(_, fc_yuv::YuvStandardMatrix::Bt709) => {
            (0.2126_f64, 0.0722_f64)
        }
        crate::avif_anim::ColorConversion::Yuv(_, fc_yuv::YuvStandardMatrix::Bt2020) => {
            (0.2627_f64, 0.0593_f64)
        }
        crate::avif_anim::ColorConversion::Yuv(_, fc_yuv::YuvStandardMatrix::Smpte240) => {
            (0.212_f64, 0.087_f64)
        }
        crate::avif_anim::ColorConversion::Yuv(_, fc_yuv::YuvStandardMatrix::Fcc) => {
            (0.300_f64, 0.110_f64)
        }
        crate::avif_anim::ColorConversion::Gbr(_) => (0.0_f64, 0.0_f64),
    };
    let kg = 1.0_f64 - kr - kb;
    YuvCoeffs {
        red_from_v: 2.0_f64 * (1.0_f64 - kr),
        blue_from_u: 2.0_f64 * (1.0_f64 - kb),
        green_from_v: -2.0_f64 * kr * (1.0_f64 - kr) / kg,
        green_from_u: -2.0_f64 * kb * (1.0_f64 - kb) / kg,
    }
}

#[cfg(feature = "img-avif-dec")]
#[allow(
    clippy::too_many_lines,
    reason = "native-depth GBR/YUV decoding, alpha scaling, unpremultiplication, and 8-bit downshift share one validated row pass"
)]
fn convert_depth16_premultiplied_rgba(
    source: &Path,
    frame: &fc_av1_dec::Frame,
    alpha: AlphaView<'_>,
    conversion: crate::avif_anim::ColorConversion,
    rgba: &mut [u8],
) -> Result<(), PipelineError> {
    let (alpha_bit_depth, alpha_limited) = validate_alpha_view(source, alpha)?;
    let width = usize::try_from(frame.width())
        .map_err(|_| avif_decode_error(source, "AVIF width overflows usize"))?;
    let height = usize::try_from(frame.height())
        .map_err(|_| avif_decode_error(source, "AVIF height overflows usize"))?;
    let bit_depth = frame.bit_depth();
    let layout = frame.pixel_layout();
    let fc_av1_dec::Planes::Depth16(planes) = frame.planes() else {
        return Err(avif_decode_error(
            source,
            "expected high-bit-depth AVIF planes for native unpremultiply",
        ));
    };
    let y_view = planes.y();
    let u_view = planes.u();
    let v_view = planes.v();
    if matches!(conversion, crate::avif_anim::ColorConversion::Gbr(_))
        && layout != fc_av1_dec::PixelLayout::I444
    {
        return Err(avif_decode_error(
            source,
            "AVIF identity matrix requires 4:4:4 chroma sampling",
        ));
    }
    if layout != fc_av1_dec::PixelLayout::I400 && (u_view.is_none() || v_view.is_none()) {
        return Err(avif_decode_error(source, "AVIF missing U/V plane"));
    }
    let shift = u32::from(bit_depth.saturating_sub(8));
    let max_val = (1_u32 << bit_depth) - 1;
    let max_f = f64::from(max_val);
    let y_min_f = f64::from(16_u32 << shift);
    let y_range_f = f64::from(219_u32 << shift);
    let uv_mid_f = f64::from(128_u32 << shift);
    let uv_range_f = f64::from(224_u32 << shift);
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| avif_decode_error(source, "AVIF RGBA row size overflow"))?;
    let active_w = alpha.region_w.min(width);
    let active_h = alpha.region_h.min(height);
    let (sub_x, sub_y) = match layout {
        fc_av1_dec::PixelLayout::I420 => (1_usize, 1_usize),
        fc_av1_dec::PixelLayout::I422 => (1_usize, 0_usize),
        fc_av1_dec::PixelLayout::I400 | fc_av1_dec::PixelLayout::I444 => (0_usize, 0_usize),
    };
    let coeffs = yuv_coeffs(conversion);
    let clamp_sample = |value: f64| -> u16 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped explicitly to 0.0..=max_f where max_f <= 4095.0"
        )]
        let out = (value * max_f).round().clamp(0.0, max_f) as u16;
        out
    };

    for row_idx in 0..active_h {
        let start = row_idx.saturating_mul(row_bytes);
        let Some(dst_row) = rgba.get_mut(start..start.saturating_add(row_bytes)) else {
            return Err(avif_decode_error(source, "AVIF RGBA buffer too small"));
        };
        let y_row = y_view.row(row_idx);
        let u_row = u_view.as_ref().map(|view| view.row(row_idx >> sub_y));
        let v_row = v_view.as_ref().map(|view| view.row(row_idx >> sub_y));
        for (col_idx, px) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .take(active_w)
            .enumerate()
        {
            let a_native = read_alpha_sample_native(
                alpha.frame,
                alpha_bit_depth,
                alpha_limited,
                alpha.x_off + col_idx,
                alpha.y_off + row_idx,
                bit_depth,
            );
            let (red, green, blue) = match conversion {
                crate::avif_anim::ColorConversion::Gbr(_) => {
                    let green = y_row[col_idx];
                    let blue = u_row.map_or(green, |row| row[col_idx]);
                    let red = v_row.map_or(green, |row| row[col_idx]);
                    (red, green, blue)
                }
                crate::avif_anim::ColorConversion::Yuv(range, _) => {
                    let y_val = f64::from(y_row[col_idx]);
                    let (y_norm, u_norm, v_norm) = if layout == fc_av1_dec::PixelLayout::I400 {
                        let yn = if range == fc_yuv::YuvRange::Limited {
                            (y_val - y_min_f) / y_range_f
                        } else {
                            y_val / max_f
                        };
                        (yn, 0.0_f64, 0.0_f64)
                    } else {
                        let cx = col_idx >> sub_x;
                        let u_val = f64::from(u_row.map_or(0, |row| row[cx]));
                        let v_val = f64::from(v_row.map_or(0, |row| row[cx]));
                        if range == fc_yuv::YuvRange::Limited {
                            (
                                (y_val - y_min_f) / y_range_f,
                                (u_val - uv_mid_f) / uv_range_f,
                                (v_val - uv_mid_f) / uv_range_f,
                            )
                        } else {
                            (
                                y_val / max_f,
                                (u_val - uv_mid_f) / max_f,
                                (v_val - uv_mid_f) / max_f,
                            )
                        }
                    };
                    (
                        clamp_sample(coeffs.red_from_v.mul_add(v_norm, y_norm)),
                        clamp_sample(
                            coeffs
                                .green_from_u
                                .mul_add(u_norm, coeffs.green_from_v.mul_add(v_norm, y_norm)),
                        ),
                        clamp_sample(coeffs.blue_from_u.mul_add(u_norm, y_norm)),
                    )
                }
            };
            px[0] = unpremultiply_native_to_u8(red, a_native, max_val, shift);
            px[1] = unpremultiply_native_to_u8(green, a_native, max_val, shift);
            px[2] = unpremultiply_native_to_u8(blue, a_native, max_val, shift);
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a_native <= (1 << bit_depth) - 1 so shifting right by bit_depth - 8 fits in u8"
            )]
            let a_u8 = (a_native >> shift) as u8;
            px[3] = a_u8;
        }
    }
    Ok(())
}

#[cfg(feature = "img-avif-dec")]
fn attach_alpha_to_rgba(
    source: &Path,
    alpha: AlphaView<'_>,
    width: usize,
    height: usize,
    premultiplied: bool,
    rgba: &mut [u8],
) -> Result<(), PipelineError> {
    let (bit_depth, limited) = validate_alpha_view(source, alpha)?;
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| avif_decode_error(source, "AVIF RGBA row size overflow"))?;
    let active_w = alpha.region_w.min(width);
    let active_h = alpha.region_h.min(height);
    match alpha.frame.planes() {
        fc_av1_dec::Planes::Depth8(planes) => {
            let y_view = planes.y();
            for row_idx in 0..active_h {
                let src_row = y_view.row(alpha.y_off + row_idx);
                let start = row_idx.saturating_mul(row_bytes);
                let Some(dst_row) = rgba.get_mut(start..start.saturating_add(row_bytes)) else {
                    return Err(avif_decode_error(source, "AVIF RGBA buffer too small"));
                };
                for (&a_raw, px) in src_row[alpha.x_off..]
                    .iter()
                    .take(active_w)
                    .zip(dst_row.as_chunks_mut::<4>().0)
                {
                    px[3] = if limited {
                        limited_to_full_alpha_u8(u16::from(a_raw), 8)
                    } else {
                        a_raw
                    };
                    if premultiplied {
                        unpremultiply_rgba_pixel(px);
                    }
                }
            }
        }
        fc_av1_dec::Planes::Depth16(planes) => {
            let y_view = planes.y();
            for row_idx in 0..active_h {
                let src_row = y_view.row(alpha.y_off + row_idx);
                let start = row_idx.saturating_mul(row_bytes);
                let Some(dst_row) = rgba.get_mut(start..start.saturating_add(row_bytes)) else {
                    return Err(avif_decode_error(source, "AVIF RGBA buffer too small"));
                };
                for (&a_raw, px) in src_row[alpha.x_off..]
                    .iter()
                    .take(active_w)
                    .zip(dst_row.as_chunks_mut::<4>().0)
                {
                    px[3] = if limited {
                        limited_to_full_alpha_u8(a_raw, bit_depth)
                    } else {
                        crate::avif_anim::downshift(a_raw, bit_depth)
                    };
                    if premultiplied {
                        unpremultiply_rgba_pixel(px);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "img-avif-dec")]
fn ensure_buffer_len(
    source: &Path,
    buf: &mut Vec<u8>,
    needed: usize,
    label: &str,
) -> Result<(), PipelineError> {
    if buf.len() < needed {
        buf.try_reserve_exact(needed - buf.len())
            .map_err(|_| avif_decode_error(source, format!("{label} allocation failed")))?;
        buf.resize(needed, 0);
    }
    Ok(())
}

#[cfg(feature = "img-avif-dec")]
#[derive(Default)]
struct StillYuvScratch {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    tile_rgb: Vec<u8>,
}

#[cfg(feature = "img-avif-dec")]
impl StillYuvScratch {
    fn capacity_bytes(&self) -> u64 {
        let cap = self
            .y
            .capacity()
            .saturating_add(self.u.capacity())
            .saturating_add(self.v.capacity())
            .saturating_add(self.tile_rgb.capacity());
        u64::try_from(cap).unwrap_or(u64::MAX)
    }

    fn yuv_capacity_bytes(&self) -> u64 {
        let cap = self
            .y
            .capacity()
            .saturating_add(self.u.capacity())
            .saturating_add(self.v.capacity());
        u64::try_from(cap).unwrap_or(u64::MAX)
    }
}

#[cfg(feature = "img-avif-dec")]
fn reserve_still_output(
    source: &Path,
    file_bytes_len: usize,
    width: u32,
    height: u32,
    channels: usize,
    memory_limit: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<usize, PipelineError> {
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| avif_decode_error(source, "AVIF dimensions overflow pixel count"))?;
    if pixel_count == 0 {
        return Err(avif_decode_error(
            source,
            "AVIF dimensions must be non-zero",
        ));
    }
    if pixel_count > STILL_AVIF_MAX_PIXELS {
        return Err(avif_decode_error(
            source,
            format!("AVIF pixel count ({pixel_count}) exceeds {STILL_AVIF_MAX_PIXELS}-pixel limit"),
        ));
    }
    let expected_len = usize::try_from(width)
        .ok()
        .and_then(|w| {
            usize::try_from(height).ok().and_then(|h| {
                w.checked_mul(h)
                    .and_then(|pixels| pixels.checked_mul(channels))
            })
        })
        .ok_or_else(|| avif_decode_error(source, "AVIF dimensions overflow decoded buffer size"))?;
    let projected = u64::try_from(file_bytes_len)
        .unwrap_or(u64::MAX)
        .checked_add(u64::try_from(expected_len.max(pixel_buf.capacity())).unwrap_or(u64::MAX))
        .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
    if projected > memory_limit {
        return Err(avif_decode_error(
            source,
            "AVIF input and output buffers exceed the 1 GiB memory limit",
        ));
    }
    ensure_buffer_len(source, pixel_buf, expected_len, "AVIF pixel buffer")?;
    Ok(expected_len)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "compact planar conversion, optional alpha attachment and native-precision unpremultiply share one validated pass"
)]
#[cfg(feature = "img-avif-dec")]
fn convert_still_frame_into(
    source: &Path,
    frame: &fc_av1_dec::Frame,
    alpha_view: Option<AlphaView<'_>>,
    premultiplied: bool,
    channels: usize,
    external_live_bytes: u64,
    memory_limit: u64,
    scratch: &mut StillYuvScratch,
    dst: &mut [u8],
) -> Result<(u32, u32, usize), PipelineError> {
    let width = frame.width();
    let height = frame.height();
    let bit_depth = frame.bit_depth();
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(avif_decode_error(
            source,
            format!("unsupported AVIF bit depth {bit_depth}"),
        ));
    }
    let w = usize::try_from(width)
        .map_err(|_| avif_decode_error(source, "AVIF width overflows usize"))?;
    let h = usize::try_from(height)
        .map_err(|_| avif_decode_error(source, "AVIF height overflows usize"))?;
    if w == 0 || h == 0 {
        return Err(avif_decode_error(
            source,
            "AVIF decoded dimensions are zero",
        ));
    }
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| avif_decode_error(source, "AVIF dimensions overflow pixel count"))?;
    if pixel_count > STILL_AVIF_MAX_PIXELS {
        return Err(avif_decode_error(
            source,
            format!("AVIF pixel count ({pixel_count}) exceeds {STILL_AVIF_MAX_PIXELS}-pixel limit"),
        ));
    }
    let dst_stride_usize = w
        .checked_mul(channels)
        .ok_or_else(|| avif_decode_error(source, "AVIF output row stride overflow"))?;
    let expected_len = dst_stride_usize
        .checked_mul(h)
        .ok_or_else(|| avif_decode_error(source, "AVIF output buffer size overflow"))?;
    if dst.len() < expected_len {
        return Err(avif_decode_error(
            source,
            "AVIF output buffer is smaller than the decoded frame",
        ));
    }
    let color = frame.color_info();
    let conversion = crate::avif_anim::color_params(color.matrix_coefficients, color.color_range)?;
    let out_slice = &mut dst[..expected_len];
    if channels == 4
        && premultiplied
        && bit_depth > 8
        && let Some(alpha) = alpha_view
    {
        convert_depth16_premultiplied_rgba(source, frame, alpha, conversion, out_slice)?;
        return Ok((width, height, expected_len));
    }
    let layout = frame.pixel_layout();
    let (cw, ch) = match layout {
        fc_av1_dec::PixelLayout::I400 => (0_usize, 0_usize),
        fc_av1_dec::PixelLayout::I420 => (w.div_ceil(2), h.div_ceil(2)),
        fc_av1_dec::PixelLayout::I422 => (w.div_ceil(2), h),
        fc_av1_dec::PixelLayout::I444 => (w, h),
    };
    let y_stride = w.next_multiple_of(8);
    let uv_stride = if cw == 0 { 0 } else { cw.next_multiple_of(8) };
    let y_len = y_stride
        .checked_mul(h)
        .ok_or_else(|| avif_decode_error(source, "AVIF luma scratch size overflow"))?;
    let uv_len = uv_stride
        .checked_mul(ch)
        .ok_or_else(|| avif_decode_error(source, "AVIF chroma scratch size overflow"))?;
    let scratch_bytes = u64::try_from(y_len.max(scratch.y.capacity()))
        .unwrap_or(u64::MAX)
        .checked_add(
            u64::try_from(uv_len.max(scratch.u.capacity()))
                .unwrap_or(u64::MAX)
                .saturating_add(
                    u64::try_from(uv_len.max(scratch.v.capacity())).unwrap_or(u64::MAX),
                ),
        )
        .ok_or_else(|| avif_decode_error(source, "AVIF scratch budget overflow"))?;
    let total = external_live_bytes
        .checked_add(scratch_bytes)
        .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
    if total > memory_limit {
        return Err(avif_decode_error(
            source,
            "AVIF conversion scratch exceeds the 1 GiB memory limit",
        ));
    }
    ensure_buffer_len(source, &mut scratch.y, y_len, "AVIF luma scratch")?;
    if uv_len > 0 {
        ensure_buffer_len(source, &mut scratch.u, uv_len, "AVIF chroma U scratch")?;
        ensure_buffer_len(source, &mut scratch.v, uv_len, "AVIF chroma V scratch")?;
    }
    match frame.planes() {
        fc_av1_dec::Planes::Depth8(planes) => {
            crate::avif_anim::fill_plane8(&planes.y(), w, h, y_stride, &mut scratch.y);
            if uv_len > 0 {
                let u_plane = planes
                    .u()
                    .ok_or_else(|| avif_decode_error(source, "AVIF missing U plane"))?;
                let v_plane = planes
                    .v()
                    .ok_or_else(|| avif_decode_error(source, "AVIF missing V plane"))?;
                crate::avif_anim::fill_plane8(&u_plane, cw, ch, uv_stride, &mut scratch.u);
                crate::avif_anim::fill_plane8(&v_plane, cw, ch, uv_stride, &mut scratch.v);
            }
        }
        fc_av1_dec::Planes::Depth16(planes) => {
            crate::avif_anim::fill_plane16(&planes.y(), w, h, y_stride, bit_depth, &mut scratch.y);
            if uv_len > 0 {
                let u_plane = planes
                    .u()
                    .ok_or_else(|| avif_decode_error(source, "AVIF missing U plane"))?;
                let v_plane = planes
                    .v()
                    .ok_or_else(|| avif_decode_error(source, "AVIF missing V plane"))?;
                crate::avif_anim::fill_plane16(
                    &u_plane,
                    cw,
                    ch,
                    uv_stride,
                    bit_depth,
                    &mut scratch.u,
                );
                crate::avif_anim::fill_plane16(
                    &v_plane,
                    cw,
                    ch,
                    uv_stride,
                    bit_depth,
                    &mut scratch.v,
                );
            }
        }
    }
    let y_stride_u32 = u32::try_from(y_stride)
        .map_err(|_| avif_decode_error(source, "AVIF luma stride overflow"))?;
    let uv_stride_u32 = u32::try_from(uv_stride)
        .map_err(|_| avif_decode_error(source, "AVIF chroma stride overflow"))?;
    let dst_stride_u32 = u32::try_from(dst_stride_usize)
        .map_err(|_| avif_decode_error(source, "AVIF output stride overflow"))?;
    let converted = match conversion {
        crate::avif_anim::ColorConversion::Gbr(range) => {
            if layout != fc_av1_dec::PixelLayout::I444 {
                return Err(avif_decode_error(
                    source,
                    "AVIF identity matrix requires 4:4:4 chroma sampling",
                ));
            }
            let image = fc_yuv::YuvPlanarImage {
                y_plane: &scratch.y[..y_len],
                y_stride: y_stride_u32,
                u_plane: &scratch.u[..uv_len],
                u_stride: uv_stride_u32,
                v_plane: &scratch.v[..uv_len],
                v_stride: uv_stride_u32,
                width,
                height,
            };
            if channels == 4 {
                fc_yuv::gbr_to_rgba(&image, out_slice, dst_stride_u32, range)
            } else {
                fc_yuv::gbr_to_rgb(&image, out_slice, dst_stride_u32, range)
            }
        }
        crate::avif_anim::ColorConversion::Yuv(range, matrix) => match layout {
            fc_av1_dec::PixelLayout::I400 => {
                let gray = fc_yuv::YuvGrayImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: y_stride_u32,
                    width,
                    height,
                };
                if channels == 4 {
                    fc_yuv::yuv400_to_rgba(&gray, out_slice, dst_stride_u32, range, matrix)
                } else {
                    fc_yuv::yuv400_to_rgb(&gray, out_slice, dst_stride_u32, range, matrix)
                }
            }
            fc_av1_dec::PixelLayout::I420 => {
                let image = fc_yuv::YuvPlanarImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: y_stride_u32,
                    u_plane: &scratch.u[..uv_len],
                    u_stride: uv_stride_u32,
                    v_plane: &scratch.v[..uv_len],
                    v_stride: uv_stride_u32,
                    width,
                    height,
                };
                if channels == 4 {
                    fc_yuv::yuv420_to_rgba(&image, out_slice, dst_stride_u32, range, matrix)
                } else {
                    fc_yuv::yuv420_to_rgb(&image, out_slice, dst_stride_u32, range, matrix)
                }
            }
            fc_av1_dec::PixelLayout::I422 => {
                let image = fc_yuv::YuvPlanarImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: y_stride_u32,
                    u_plane: &scratch.u[..uv_len],
                    u_stride: uv_stride_u32,
                    v_plane: &scratch.v[..uv_len],
                    v_stride: uv_stride_u32,
                    width,
                    height,
                };
                if channels == 4 {
                    fc_yuv::yuv422_to_rgba(&image, out_slice, dst_stride_u32, range, matrix)
                } else {
                    fc_yuv::yuv422_to_rgb(&image, out_slice, dst_stride_u32, range, matrix)
                }
            }
            fc_av1_dec::PixelLayout::I444 => {
                let image = fc_yuv::YuvPlanarImage {
                    y_plane: &scratch.y[..y_len],
                    y_stride: y_stride_u32,
                    u_plane: &scratch.u[..uv_len],
                    u_stride: uv_stride_u32,
                    v_plane: &scratch.v[..uv_len],
                    v_stride: uv_stride_u32,
                    width,
                    height,
                };
                if channels == 4 {
                    fc_yuv::yuv444_to_rgba(&image, out_slice, dst_stride_u32, range, matrix)
                } else {
                    fc_yuv::yuv444_to_rgb(&image, out_slice, dst_stride_u32, range, matrix)
                }
            }
        },
    };
    converted.map_err(|err| {
        avif_decode_error(source, format!("AVIF colour conversion failed: {err}"))
    })?;
    if channels == 4
        && let Some(alpha) = alpha_view
    {
        attach_alpha_to_rgba(source, alpha, w, h, premultiplied, out_slice)?;
    }
    Ok((width, height, expected_len))
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "grid iteration, tile dimension validation, optional alpha stitching and output copy share one bounded pass"
)]
#[cfg(feature = "img-avif-dec")]
fn decode_avif_grid_into(
    source: &Path,
    file_bytes_len: usize,
    parser: &fc_avif_parse::AvifParser<'_>,
    grid: fc_avif_parse::GridConfig,
    has_alpha: bool,
    alpha_grid: Option<fc_avif_parse::GridConfig>,
    premultiplied: bool,
    channels: usize,
    memory_limit: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, usize), PipelineError> {
    if let Some(ag) = alpha_grid
        && (ag.rows != grid.rows
            || ag.cols != grid.cols
            || ag.output_width != grid.output_width
            || ag.output_height != grid.output_height)
    {
        return Err(avif_decode_error(
            source,
            "AVIF alpha grid geometry does not match color grid",
        ));
    }
    // Surplus capacity retained from an earlier, larger decode must not make a
    // smaller AVIF fail admission against the shared memory budget.
    let canvas_bound = u64::from(grid.output_width)
        .saturating_mul(u64::from(grid.output_height))
        .saturating_mul(u64::try_from(channels).unwrap_or(4));
    if u64::try_from(pixel_buf.capacity()).unwrap_or(u64::MAX) > canvas_bound {
        *pixel_buf = Vec::new();
    }
    let expected_len = reserve_still_output(
        source,
        file_bytes_len,
        grid.output_width,
        grid.output_height,
        channels,
        memory_limit,
        pixel_buf,
    )?;
    let out_w = usize::try_from(grid.output_width)
        .map_err(|_| avif_decode_error(source, "AVIF grid width overflows usize"))?;
    let out_h = usize::try_from(grid.output_height)
        .map_err(|_| avif_decode_error(source, "AVIF grid height overflows usize"))?;
    let rows = usize::try_from(grid.rows)
        .map_err(|_| avif_decode_error(source, "AVIF grid row count overflows usize"))?;
    let cols = usize::try_from(grid.cols)
        .map_err(|_| avif_decode_error(source, "AVIF grid column count overflows usize"))?;
    let expected_tiles = rows
        .checked_mul(cols)
        .ok_or_else(|| avif_decode_error(source, "AVIF grid tile count overflow"))?;
    // `fc-avif-parse` always counts source bytes once inside every `*_with_live`
    // call, and `GridTiles::retained_bytes()` holds only non-source heap bytes.
    let source_live = u64::try_from(file_bytes_len).unwrap_or(u64::MAX);
    let output_live = u64::try_from(pixel_buf.capacity()).unwrap_or(u64::MAX);
    let mut color_tiles = parser
        .grid_tiles_with_live(output_live)
        .map_err(|err| avif_decode_error(source, format!("invalid AVIF grid: {err}")))?;
    let color_iter_bytes = color_tiles.retained_bytes();
    let mut alpha_tiles = parser
        .alpha_grid_tiles_with_live(output_live.saturating_add(color_iter_bytes))
        .map_err(|err| avif_decode_error(source, format!("invalid AVIF alpha grid: {err}")))?;
    let alpha_iter_bytes = alpha_tiles
        .as_ref()
        .map_or(0, fc_avif_parse::GridTiles::retained_bytes);
    let non_source_iters = output_live
        .checked_add(color_iter_bytes)
        .and_then(|v| v.checked_add(alpha_iter_bytes))
        .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
    let iters_live = source_live
        .checked_add(non_source_iters)
        .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
    let single_alpha_frame = if has_alpha && alpha_grid.is_none() {
        let alpha_data = parser
            .alpha_data_with_live(non_source_iters)
            .map_err(|err| avif_decode_error(source, format!("invalid AVIF alpha item: {err}")))?
            .ok_or_else(|| avif_decode_error(source, "missing AVIF alpha payload"))?;
        let alpha_budget = memory_limit
            .checked_sub(iters_live.saturating_add(owned_cow_bytes(&alpha_data)))
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                avif_decode_error(
                    source,
                    "no memory budget remains for AVIF grid alpha decoder",
                )
            })?;
        let mut alpha_decoder = fc_av1_dec::Decoder::with_settings(grid_decoder_settings(
            alpha_budget,
        ))
        .map_err(|err| avif_decode_error(source, format!("failed to create AV1 decoder: {err}")))?;
        let frame = decode_still_av1_item(&mut alpha_decoder, &alpha_data, source, "alpha frame")?;
        drop(alpha_decoder);
        drop(alpha_data);
        let alpha_w = usize::try_from(frame.width())
            .map_err(|_| avif_decode_error(source, "AVIF alpha width overflows usize"))?;
        let alpha_h = usize::try_from(frame.height())
            .map_err(|_| avif_decode_error(source, "AVIF alpha height overflows usize"))?;
        if alpha_w < out_w || alpha_h < out_h {
            return Err(avif_decode_error(
                source,
                format!(
                    "AVIF alpha dimensions {alpha_w}x{alpha_h} are smaller than {out_w}x{out_h}"
                ),
            ));
        }
        Some(frame)
    } else {
        None
    };
    let single_alpha_bytes = single_alpha_frame
        .as_ref()
        .map_or(0, fc_av1_dec::Frame::allocated_bytes);

    let mut scratch = StillYuvScratch::default();
    let mut tile_dims: Option<(u32, u32)> = None;
    let out_row_bytes = out_w
        .checked_mul(channels)
        .ok_or_else(|| avif_decode_error(source, "AVIF grid row stride overflow"))?;

    for tile_idx in 0..expected_tiles {
        let scratch_cap = scratch.capacity_bytes();
        let color_other_non_source = output_live
            .checked_add(alpha_iter_bytes)
            .and_then(|v| v.checked_add(scratch_cap))
            .and_then(|v| v.checked_add(single_alpha_bytes))
            .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
        let color_live_base = iters_live
            .checked_add(scratch_cap)
            .and_then(|v| v.checked_add(single_alpha_bytes))
            .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
        let color_bytes = color_tiles
            .next_with_live(color_other_non_source)
            .ok_or_else(|| avif_decode_error(source, "AVIF grid ended before rows*cols tiles"))?
            .map_err(|err| avif_decode_error(source, format!("invalid AVIF grid tile: {err}")))?;
        let color_budget = memory_limit
            .checked_sub(color_live_base.saturating_add(owned_cow_bytes(&color_bytes)))
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                avif_decode_error(
                    source,
                    "no memory budget remains for AVIF grid tile decoder",
                )
            })?;
        let mut color_decoder = fc_av1_dec::Decoder::with_settings(grid_decoder_settings(
            color_budget,
        ))
        .map_err(|err| avif_decode_error(source, format!("failed to create AV1 decoder: {err}")))?;
        let color_frame =
            decode_still_av1_item(&mut color_decoder, &color_bytes, source, "grid tile")?;
        drop(color_decoder);
        // Release the owned tile payload before the alpha iterator can allocate its own.
        drop(color_bytes);
        let color_frame_bytes = color_frame.allocated_bytes();

        let alpha_frame = if let Some(iter) = alpha_tiles.as_mut() {
            let alpha_other_non_source = output_live
                .checked_add(color_iter_bytes)
                .and_then(|v| v.checked_add(scratch_cap))
                .and_then(|v| v.checked_add(single_alpha_bytes))
                .and_then(|v| v.checked_add(color_frame_bytes))
                .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
            let alpha_live_base = color_live_base
                .checked_add(color_frame_bytes)
                .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
            let alpha_bytes = iter
                .next_with_live(alpha_other_non_source)
                .ok_or_else(|| {
                    avif_decode_error(source, "AVIF alpha grid ended before rows*cols tiles")
                })?
                .map_err(|err| {
                    avif_decode_error(source, format!("invalid AVIF alpha grid tile: {err}"))
                })?;
            let alpha_budget = memory_limit
                .checked_sub(alpha_live_base.saturating_add(owned_cow_bytes(&alpha_bytes)))
                .filter(|&b| b > 0)
                .ok_or_else(|| {
                    avif_decode_error(
                        source,
                        "no memory budget remains for AVIF alpha grid tile decoder",
                    )
                })?;
            let mut alpha_decoder =
                fc_av1_dec::Decoder::with_settings(grid_decoder_settings(alpha_budget)).map_err(
                    |err| avif_decode_error(source, format!("failed to create AV1 decoder: {err}")),
                )?;
            let frame =
                decode_still_av1_item(&mut alpha_decoder, &alpha_bytes, source, "alpha grid tile")?;
            drop(alpha_decoder);
            drop(alpha_bytes);
            Some(frame)
        } else {
            None
        };
        let (tile_width, tile_height) = (color_frame.width(), color_frame.height());
        if let Some(alpha) = alpha_frame.as_ref()
            && (alpha.width(), alpha.height()) != (tile_width, tile_height)
        {
            return Err(avif_decode_error(
                source,
                format!(
                    "AVIF alpha grid tile dimensions {}x{} do not match color tile dimensions {tile_width}x{tile_height}",
                    alpha.width(),
                    alpha.height()
                ),
            ));
        }
        let tile_w = usize::try_from(tile_width)
            .map_err(|_| avif_decode_error(source, "AVIF tile width overflows usize"))?;
        let tile_h = usize::try_from(tile_height)
            .map_err(|_| avif_decode_error(source, "AVIF tile height overflows usize"))?;
        if let Some((first_w, first_h)) = tile_dims {
            if (tile_width, tile_height) != (first_w, first_h) {
                return Err(avif_decode_error(
                    source,
                    format!(
                        "AVIF grid tile dimensions {tile_width}x{tile_height} do not match {first_w}x{first_h}"
                    ),
                ));
            }
        } else {
            if tile_w == 0 || tile_h == 0 {
                return Err(avif_decode_error(source, "AVIF grid tile has zero size"));
            }
            let covered_w = tile_w.checked_mul(cols);
            let covered_h = tile_h.checked_mul(rows);
            if covered_w.is_none_or(|cw| cw < out_w) || covered_h.is_none_or(|ch| ch < out_h) {
                return Err(avif_decode_error(
                    source,
                    "AVIF grid tiles do not cover declared output dimensions",
                ));
            }
            if cols.saturating_sub(1).saturating_mul(tile_w) >= out_w
                || rows.saturating_sub(1).saturating_mul(tile_h) >= out_h
            {
                return Err(avif_decode_error(
                    source,
                    "AVIF grid contains tiles outside declared output dimensions",
                ));
            }
            tile_dims = Some((tile_width, tile_height));
        }
        let tile_row_bytes = tile_w
            .checked_mul(channels)
            .ok_or_else(|| avif_decode_error(source, "AVIF tile row stride overflow"))?;
        let tile_len = tile_row_bytes
            .checked_mul(tile_h)
            .ok_or_else(|| avif_decode_error(source, "AVIF tile buffer size overflow"))?;
        let alpha_tile_bytes = alpha_frame
            .as_ref()
            .map_or(0, fc_av1_dec::Frame::allocated_bytes);
        let tile_live_est = iters_live
            .checked_add(single_alpha_bytes)
            .and_then(|v| v.checked_add(color_frame_bytes))
            .and_then(|v| v.checked_add(alpha_tile_bytes))
            .and_then(|v| v.checked_add(scratch.yuv_capacity_bytes()))
            .and_then(|v| {
                v.checked_add(
                    u64::try_from(tile_len.max(scratch.tile_rgb.capacity())).unwrap_or(u64::MAX),
                )
            })
            .ok_or_else(|| avif_decode_error(source, "AVIF tile memory budget overflow"))?;
        if tile_live_est > memory_limit {
            return Err(avif_decode_error(
                source,
                "AVIF grid tile scratch exceeds the 1 GiB memory limit",
            ));
        }
        ensure_buffer_len(source, &mut scratch.tile_rgb, tile_len, "AVIF tile buffer")?;
        let tile_live = iters_live
            .checked_add(single_alpha_bytes)
            .and_then(|v| v.checked_add(color_frame_bytes))
            .and_then(|v| v.checked_add(alpha_tile_bytes))
            .and_then(|v| {
                v.checked_add(u64::try_from(scratch.tile_rgb.capacity()).unwrap_or(u64::MAX))
            })
            .ok_or_else(|| avif_decode_error(source, "AVIF tile memory budget overflow"))?;
        if tile_live > memory_limit {
            return Err(avif_decode_error(
                source,
                "AVIF grid tile scratch exceeds the 1 GiB memory limit",
            ));
        }
        let row = tile_idx / cols;
        let col = tile_idx % cols;
        let dst_x = col.saturating_mul(tile_w);
        let dst_y = row.saturating_mul(tile_h);
        let copy_w = tile_w.min(out_w - dst_x);
        let copy_h = tile_h.min(out_h - dst_y);
        let alpha_view = if let Some(ref alpha) = alpha_frame {
            Some(AlphaView {
                frame: alpha,
                x_off: 0,
                y_off: 0,
                region_w: tile_w,
                region_h: tile_h,
            })
        } else {
            single_alpha_frame.as_ref().map(|alpha| AlphaView {
                frame: alpha,
                x_off: dst_x,
                y_off: dst_y,
                region_w: copy_w,
                region_h: copy_h,
            })
        };
        let mut tile_buf = std::mem::take(&mut scratch.tile_rgb);
        let convert_res = convert_still_frame_into(
            source,
            &color_frame,
            alpha_view,
            premultiplied,
            channels,
            tile_live,
            memory_limit,
            &mut scratch,
            &mut tile_buf[..tile_len],
        );
        scratch.tile_rgb = tile_buf;
        convert_res?;

        let copy_bytes = copy_w.saturating_mul(channels);
        let dst_x_bytes = dst_x.saturating_mul(channels);
        for y in 0..copy_h {
            let src_off = y.saturating_mul(tile_row_bytes);
            let dst_off = dst_y
                .saturating_add(y)
                .saturating_mul(out_row_bytes)
                .saturating_add(dst_x_bytes);
            pixel_buf[dst_off..dst_off + copy_bytes]
                .copy_from_slice(&scratch.tile_rgb[src_off..src_off + copy_bytes]);
        }
    }
    let tail_other_non_source = output_live
        .saturating_add(scratch.capacity_bytes())
        .saturating_add(single_alpha_bytes);
    if color_tiles
        .next_with_live(tail_other_non_source.saturating_add(alpha_iter_bytes))
        .is_some()
    {
        return Err(avif_decode_error(
            source,
            "AVIF grid carries more tiles than rows*cols",
        ));
    }
    if let Some(iter) = alpha_tiles.as_mut()
        && iter
            .next_with_live(tail_other_non_source.saturating_add(color_iter_bytes))
            .is_some()
    {
        return Err(avif_decode_error(
            source,
            "AVIF alpha grid carries more tiles than rows*cols",
        ));
    }
    Ok((grid.output_width, grid.output_height, expected_len))
}

#[cfg(feature = "img-avif-dec")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-item decode sequences primary, optional alpha, budget accounting, and conversion in one pass"
)]
fn decode_single_still_avif(
    source: &Path,
    file_bytes_len: usize,
    parser: &fc_avif_parse::AvifParser<'_>,
    has_alpha: bool,
    premultiplied: bool,
    channels: usize,
    memory_limit: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, usize), PipelineError> {
    let primary_meta = parser
        .primary_metadata()
        .map_err(|err| avif_decode_error(source, format!("invalid AVIF primary item: {err}")))?;
    let mut cap_w = primary_meta.max_frame_width.get();
    let mut cap_h = primary_meta.max_frame_height.get();
    if has_alpha
        && let Some(alpha_meta) = parser.alpha_metadata().map_err(|err| {
            avif_decode_error(source, format!("invalid AVIF alpha metadata: {err}"))
        })?
    {
        cap_w = cap_w.max(alpha_meta.max_frame_width.get());
        cap_h = cap_h.max(alpha_meta.max_frame_height.get());
    }
    // Release surplus capacity retained from an earlier, larger decode so a
    // smaller still AVIF is never rejected by stale buffer capacity.
    let output_bound = u64::from(cap_w)
        .saturating_mul(u64::from(cap_h))
        .saturating_mul(u64::try_from(channels).unwrap_or(4));
    if u64::try_from(pixel_buf.capacity()).unwrap_or(u64::MAX) > output_bound {
        *pixel_buf = Vec::new();
    }
    // `fc-avif-parse` counts source bytes once inside `*_data_with_live`, so
    // pass only non-source caller allocations (`output_live`, `primary_live`).
    let source_live = u64::try_from(file_bytes_len).unwrap_or(u64::MAX);
    let output_live = u64::try_from(pixel_buf.capacity())
        .unwrap_or(u64::MAX)
        .max(output_bound);
    let reserved_in_out = source_live
        .checked_add(output_live)
        .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
    let remaining = memory_limit.checked_sub(reserved_in_out).ok_or_else(|| {
        avif_decode_error(
            source,
            "AVIF input and output exceed the 1 GiB memory limit",
        )
    })?;
    let primary_data = parser
        .primary_data_with_live(output_live)
        .map_err(|err| avif_decode_error(source, format!("invalid AVIF primary item: {err}")))?;
    // Give the primary decode the full remaining budget (alpha does not exist yet).
    let primary_decoder_budget = remaining
        .checked_sub(owned_cow_bytes(&primary_data))
        .filter(|&b| b > 0)
        .ok_or_else(|| avif_decode_error(source, "no memory budget remains for AVIF decoder"))?;
    let mut decoder = fc_av1_dec::Decoder::with_settings(still_decoder_settings(
        cap_w,
        cap_h,
        primary_decoder_budget,
    ))
    .map_err(|err| avif_decode_error(source, format!("failed to create AV1 decoder: {err}")))?;
    let primary_frame =
        decode_still_av1_item(&mut decoder, &primary_data, source, "primary frame")?;
    drop(decoder);
    drop(primary_data);
    let primary_live = primary_frame.allocated_bytes();

    let alpha_frame = if has_alpha {
        let alpha_other_non_source = output_live
            .checked_add(primary_live)
            .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
        let alpha_live_base = reserved_in_out
            .checked_add(primary_live)
            .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
        let alpha_data = parser
            .alpha_data_with_live(alpha_other_non_source)
            .map_err(|err| avif_decode_error(source, format!("invalid AVIF alpha item: {err}")))?
            .ok_or_else(|| avif_decode_error(source, "missing AVIF alpha payload"))?;
        let alpha_decoder_budget = memory_limit
            .checked_sub(alpha_live_base.saturating_add(owned_cow_bytes(&alpha_data)))
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                avif_decode_error(source, "no memory budget remains for AVIF alpha decoder")
            })?;
        let mut alpha_decoder = fc_av1_dec::Decoder::with_settings(still_decoder_settings(
            cap_w,
            cap_h,
            alpha_decoder_budget,
        ))
        .map_err(|err| avif_decode_error(source, format!("failed to create AV1 decoder: {err}")))?;
        let frame = decode_still_av1_item(&mut alpha_decoder, &alpha_data, source, "alpha frame")?;
        drop(alpha_decoder);
        drop(alpha_data);
        Some(frame)
    } else {
        None
    };
    let expected_len = reserve_still_output(
        source,
        file_bytes_len,
        primary_frame.width(),
        primary_frame.height(),
        channels,
        memory_limit,
        pixel_buf,
    )?;
    let alpha_live = alpha_frame
        .as_ref()
        .map_or(0, fc_av1_dec::Frame::allocated_bytes);
    let external_live = source_live
        .checked_add(u64::try_from(pixel_buf.capacity()).unwrap_or(u64::MAX))
        .and_then(|v| v.checked_add(primary_live))
        .and_then(|v| v.checked_add(alpha_live))
        .ok_or_else(|| avif_decode_error(source, "AVIF memory budget overflow"))?;
    let alpha_view = alpha_frame.as_ref().map(|frame| AlphaView {
        frame,
        x_off: 0,
        y_off: 0,
        region_w: usize::try_from(primary_frame.width()).unwrap_or(usize::MAX),
        region_h: usize::try_from(primary_frame.height()).unwrap_or(usize::MAX),
    });
    let mut scratch = StillYuvScratch::default();
    convert_still_frame_into(
        source,
        &primary_frame,
        alpha_view,
        premultiplied,
        channels,
        external_live,
        memory_limit,
        &mut scratch,
        &mut pixel_buf[..expected_len],
    )
}

#[cfg(feature = "img-avif-dec")]
/// Decodes a still AVIF (single item or grid, 8/10/12-bit, optional alpha)
/// into `pixel_buf`, reusing its allocation when large enough.
///
/// The container pixel cap is 128 MP, while the unified still-AVIF working set
/// (source bytes, output buffer, decoded frames, tile payloads, and conversion
/// scratch) is capped at 1 GiB to match `fc-av1-dec`'s internal frame-buffer
/// cap. Single-item stills exceeding that 1 GiB working set fail with an
/// explicit memory-limit error; tiled grids decode tile-by-tile under the same
/// 1 GiB cap.
pub(crate) fn decode_avif_slice_into(
    source: &Path,
    file_bytes: &[u8],
    pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    decode_avif_slice_with_limit(source, file_bytes, STILL_AVIF_MEMORY_LIMIT, pixel_buf)
}

#[cfg(feature = "img-avif-dec")]
fn decode_avif_slice_with_limit(
    source: &Path,
    file_bytes: &[u8],
    memory_limit: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    let parse_config = fc_avif_parse::DecodeConfig::default()
        .lenient(true)
        .with_peak_memory_limit(memory_limit)
        .with_total_megapixels_limit(128);
    let parser = fc_avif_parse::AvifParser::from_bytes_with_config(file_bytes, &parse_config)
        .map_err(|err| avif_decode_error(source, format!("invalid AVIF container: {err}")))?;
    if parser.major_brand() == *b"avis"
        || parser.animation_info().is_some()
        || parser.has_animation_track()
    {
        return Err(avif_decode_error(
            source,
            "animated AVIF is not supported by the still-image pipeline",
        ));
    }
    let has_alpha = parser
        .has_alpha_item()
        .map_err(|err| avif_decode_error(source, format!("invalid AVIF alpha item: {err}")))?;
    let premultiplied = has_alpha
        && parser
            .premultiplied_alpha()
            .map_err(|err| avif_decode_error(source, format!("invalid AVIF prem ref: {err}")))?;
    let (format, channels) = if has_alpha {
        (DecodedPixelFormat::Rgba8, 4_usize)
    } else {
        (DecodedPixelFormat::Rgb8, 3_usize)
    };
    let alpha_grid = if has_alpha {
        parser
            .alpha_grid_config()
            .map_err(|err| avif_decode_error(source, format!("invalid AVIF alpha grid: {err}")))?
    } else {
        None
    };

    if let Some(grid) = parser.grid_config().copied() {
        let (width, height, expected_len) = decode_avif_grid_into(
            source,
            file_bytes.len(),
            &parser,
            grid,
            has_alpha,
            alpha_grid,
            premultiplied,
            channels,
            memory_limit,
            pixel_buf,
        )?;
        return Ok((width, height, format, expected_len));
    }
    if alpha_grid.is_some() {
        return Err(avif_decode_error(
            source,
            "grid alpha item on a non-grid AVIF primary is not supported",
        ));
    }

    let (width, height, written) = decode_single_still_avif(
        source,
        file_bytes.len(),
        &parser,
        has_alpha,
        premultiplied,
        channels,
        memory_limit,
        pixel_buf,
    )?;
    Ok((width, height, format, written))
}

#[cfg(all(test, feature = "img-avif-enc"))]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;
    use fastconv_domain::ImageQuality;

    fn first_chroma(frame: &Frame<u8>, plane: usize) -> Option<u8> {
        frame
            .planes
            .get(plane)
            .and_then(|p| p.rows_iter().next())
            .and_then(|row| row.first().copied())
    }

    fn missing_chroma() -> PipelineError {
        PipelineError::EncodeFailed {
            path: Path::new("test.avif").to_path_buf(),
            reason: "missing chroma sample in test frame".to_owned(),
        }
    }

    fn meta(format: DecodedPixelFormat, width: u32, height: u32) -> DecodedFrameMeta {
        DecodedFrameMeta {
            width,
            height,
            format,
            byte_len: 0,
            input_file_bytes: 0,
            has_non_opaque_native_alpha: false,
        }
    }

    fn encode_test_avif_with(
        format: DecodedPixelFormat,
        width: u32,
        height: u32,
        transparent: bool,
        level: CompressionLevel,
        chroma: ChromaSubsampling,
    ) -> Result<Vec<u8>, PipelineError> {
        let bpp = match format {
            DecodedPixelFormat::L8 => 1,
            DecodedPixelFormat::La8 => 2,
            DecodedPixelFormat::Rgb8 => 3,
            DecodedPixelFormat::Rgba8 => 4,
        };
        let mut pixels: Vec<u8> = (0..width as usize * height as usize * bpp)
            .map(|i| u8::try_from((i * 37) % 256).unwrap_or(0))
            .collect();
        if matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8) {
            let alpha_value = if transparent { 128 } else { u8::MAX };
            for pixel in pixels.chunks_exact_mut(bpp) {
                if let Some(alpha) = pixel.last_mut() {
                    *alpha = alpha_value;
                }
            }
        }
        let quality = ImageQuality::new(80).unwrap_or(ImageQuality::DEFAULT);
        let mut out = Vec::new();
        encode_avif_into(AvifEncodeRequest {
            target: Path::new("test.avif"),
            quality,
            level,
            chroma,
            threads: 1,
            pixels: &pixels,
            decoded: meta(format, width, height),
            encoded_buf: &mut out,
        })?;
        assert!(out.len() > 8);
        assert_eq!(&out[4..8], b"ftyp", "AVIF must start with an ftyp box");
        Ok(out)
    }

    fn encode_test_avif(
        format: DecodedPixelFormat,
        width: u32,
        height: u32,
        transparent: bool,
    ) -> Result<Vec<u8>, PipelineError> {
        encode_test_avif_with(
            format,
            width,
            height,
            transparent,
            CompressionLevel::Fast,
            ChromaSubsampling::Yuv420,
        )
    }

    fn has_alpha_aux_box(avif: &[u8]) -> bool {
        avif.windows(4).any(|window| window == b"auxC")
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn encodes_rgb8_and_opaque_rgba8_without_alpha_plane() -> Result<(), PipelineError> {
        let rgb = encode_test_avif(DecodedPixelFormat::Rgb8, 53, 37, false)?;
        let opaque_rgba = encode_test_avif(DecodedPixelFormat::Rgba8, 53, 37, false)?;
        assert!(!has_alpha_aux_box(&rgb));
        assert!(!has_alpha_aux_box(&opaque_rgba));
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn encodes_transparent_and_grayscale_variants() -> Result<(), PipelineError> {
        let transparent_rgba = encode_test_avif(DecodedPixelFormat::Rgba8, 16, 16, true)?;
        let gray = encode_test_avif(DecodedPixelFormat::L8, 16, 16, false)?;
        let opaque_la = encode_test_avif(DecodedPixelFormat::La8, 17, 15, false)?;
        let transparent_la = encode_test_avif(DecodedPixelFormat::La8, 17, 15, true)?;
        assert!(has_alpha_aux_box(&transparent_rgba));
        assert!(!has_alpha_aux_box(&gray));
        assert!(!has_alpha_aux_box(&opaque_la));
        assert!(has_alpha_aux_box(&transparent_la));
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn encodes_1x1_and_odd_dimensions() -> Result<(), PipelineError> {
        encode_test_avif(DecodedPixelFormat::Rgb8, 1, 1, false)?;
        encode_test_avif(DecodedPixelFormat::L8, 1, 1, false)?;
        encode_test_avif(DecodedPixelFormat::La8, 1, 1, true)?;
        encode_test_avif(DecodedPixelFormat::Rgba8, 53, 37, true)?;
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn transparent_pixels_do_not_shift_shared_chroma() -> Result<(), PipelineError> {
        // rav1e requires at least 16x16; the pattern lives in the first 2x2 block.
        const SIDE: usize = 16;
        let cfg = EncoderConfig {
            width: SIDE,
            height: SIDE,
            bit_depth: 8,
            chroma_sampling: ChromaSampling::Cs420,
            ..Default::default()
        };
        let ctx = Config::new()
            .with_encoder_config(cfg)
            .with_threads(1)
            .new_context::<u8>()
            .map_err(|err| PipelineError::EncodeFailed {
                path: Path::new("test.avif").to_path_buf(),
                reason: format!("failed to create AV1 encoder context: {err}"),
            })?;
        let mut frame = ctx.new_frame();

        // One opaque red pixel and three transparent blue pixels: hidden RGB
        // must not pull the 4:2:0 chroma away from the visible red pixel.
        let mut pixels = vec![0_u8; SIDE * SIDE * 4];
        pixels[..16].copy_from_slice(&[255, 0, 0, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0]);
        fill_yuv420(&mut frame, &pixels, SIDE, SIDE, DecodedPixelFormat::Rgba8);
        let cb = first_chroma(&frame, 1).ok_or_else(missing_chroma)?;
        let cr = first_chroma(&frame, 2).ok_or_else(missing_chroma)?;
        assert_eq!((cb, cr), chroma_bt601(255, 0, 0));

        // An all-transparent block has no visible colour: neutral chroma.
        let transparent = vec![0_u8; SIDE * SIDE * 4];
        fill_yuv420(
            &mut frame,
            &transparent,
            SIDE,
            SIDE,
            DecodedPixelFormat::Rgba8,
        );
        let cb = first_chroma(&frame, 1).ok_or_else(missing_chroma)?;
        let cr = first_chroma(&frame, 2).ok_or_else(missing_chroma)?;
        assert_eq!((cb, cr), (128, 128));
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn simd_yuv_matches_scalar_within_one_step() -> Result<(), PipelineError> {
        let target = Path::new("test.avif");
        for (width, height) in [(16_u32, 16_u32), (53, 37), (17, 17), (19, 16)] {
            for chroma in [ChromaSubsampling::Yuv420, ChromaSubsampling::Yuv444] {
                let sampling = match chroma {
                    ChromaSubsampling::Yuv420 => ChromaSampling::Cs420,
                    ChromaSubsampling::Yuv444 => ChromaSampling::Cs444,
                };
                let cfg = EncoderConfig {
                    width: width as usize,
                    height: height as usize,
                    bit_depth: 8,
                    chroma_sampling: sampling,
                    ..Default::default()
                };
                let ctx = Config::new()
                    .with_encoder_config(cfg)
                    .with_threads(1)
                    .new_context::<u8>()
                    .map_err(|err| PipelineError::EncodeFailed {
                        path: target.to_path_buf(),
                        reason: format!("failed to create test AV1 context: {err}"),
                    })?;
                for format in [DecodedPixelFormat::Rgb8, DecodedPixelFormat::Rgba8] {
                    let bpp = if format == DecodedPixelFormat::Rgb8 {
                        3
                    } else {
                        4
                    };
                    let mut pixels: Vec<u8> = (0..width as usize * height as usize * bpp)
                        .map(|i| u8::try_from((i * 37 + 11) % 256).unwrap_or(0))
                        .collect();
                    if bpp == 4 {
                        for pixel in pixels.as_chunks_mut::<4>().0 {
                            pixel[3] = u8::MAX;
                        }
                    }
                    let mut scalar = ctx.new_frame();
                    let mut simd = ctx.new_frame();
                    match chroma {
                        ChromaSubsampling::Yuv420 => {
                            fill_yuv420(
                                &mut scalar,
                                &pixels,
                                width as usize,
                                height as usize,
                                format,
                            );
                        }
                        ChromaSubsampling::Yuv444 => {
                            fill_yuv444(
                                &mut scalar,
                                &pixels,
                                width as usize,
                                height as usize,
                                format,
                            );
                        }
                    }
                    fill_yuv_simd(
                        target,
                        &mut simd,
                        &pixels,
                        width as usize,
                        height as usize,
                        format,
                        chroma,
                    )?;
                    for (index, (splane, dplane)) in
                        scalar.planes.iter().zip(simd.planes.iter()).enumerate()
                    {
                        for (row_idx, (srow, drow)) in
                            splane.rows_iter().zip(dplane.rows_iter()).enumerate()
                        {
                            for (col_idx, (&s, &d)) in srow.iter().zip(drow.iter()).enumerate() {
                                assert!(
                                    s.abs_diff(d) <= 1,
                                    "{format:?} {chroma:?} {width}x{height} plane {index} at ({row_idx},{col_idx}): scalar {s} vs SIMD {d}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn quality_curve_is_monotonic() {
        assert_eq!(quality_to_quantizer(100), 0);
        assert_eq!(quality_to_quantizer(99), 7);
        assert_eq!(quality_to_quantizer(90), 66);
        assert!(quality_to_quantizer(90) < quality_to_quantizer(80));
        assert!(quality_to_quantizer(80) < quality_to_quantizer(50));
        assert!(quality_to_quantizer(50) < quality_to_quantizer(10));
    }

    #[cfg(feature = "img-avif-dec")]
    fn assert_decode_roundtrip(
        format: DecodedPixelFormat,
        width: u32,
        height: u32,
        transparent: bool,
    ) -> Result<(), PipelineError> {
        let encoded = encode_test_avif(format, width, height, transparent)?;
        let mut pixels = Vec::new();
        let (decoded_w, decoded_h, decoded_format, byte_len) =
            decode_avif_slice_into(Path::new("test.avif"), encoded.as_slice(), &mut pixels)?;
        assert_eq!((decoded_w, decoded_h), (width, height));
        let bpp = match decoded_format {
            DecodedPixelFormat::L8 => 1_usize,
            DecodedPixelFormat::La8 => 2_usize,
            DecodedPixelFormat::Rgb8 => 3_usize,
            DecodedPixelFormat::Rgba8 => 4_usize,
        };
        assert_eq!(
            byte_len,
            usize::try_from(width).unwrap_or(0) * usize::try_from(height).unwrap_or(0) * bpp
        );
        assert!(pixels.len() >= byte_len);
        if transparent {
            assert!(
                matches!(
                    decoded_format,
                    DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8
                ),
                "transparent AVIF must decode with alpha, got {decoded_format:?}"
            );
        }
        if matches!(format, DecodedPixelFormat::L8 | DecodedPixelFormat::Rgb8) {
            assert!(
                matches!(
                    decoded_format,
                    DecodedPixelFormat::L8 | DecodedPixelFormat::Rgb8
                ),
                "opaque AVIF must decode without alpha, got {decoded_format:?}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn decodes_rgb8_and_opaque_rgba8_roundtrip() -> Result<(), PipelineError> {
        assert_decode_roundtrip(DecodedPixelFormat::Rgb8, 53, 37, false)?;
        assert_decode_roundtrip(DecodedPixelFormat::Rgba8, 53, 37, false)?;
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn decodes_transparent_rgba8_roundtrip() -> Result<(), PipelineError> {
        assert_decode_roundtrip(DecodedPixelFormat::Rgba8, 16, 16, true)
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn decodes_grayscale_and_grayscale_alpha_roundtrip() -> Result<(), PipelineError> {
        assert_decode_roundtrip(DecodedPixelFormat::L8, 16, 16, false)?;
        assert_decode_roundtrip(DecodedPixelFormat::La8, 17, 15, false)?;
        assert_decode_roundtrip(DecodedPixelFormat::La8, 17, 15, true)?;
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn decodes_1x1_and_odd_dimensions() -> Result<(), PipelineError> {
        assert_decode_roundtrip(DecodedPixelFormat::Rgb8, 1, 1, false)?;
        assert_decode_roundtrip(DecodedPixelFormat::L8, 1, 1, false)?;
        assert_decode_roundtrip(DecodedPixelFormat::Rgba8, 53, 37, true)?;
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    fn assert_level_chroma_roundtrip(
        level: CompressionLevel,
        chroma: ChromaSubsampling,
        format: DecodedPixelFormat,
        transparent: bool,
        width: u32,
        height: u32,
    ) -> Result<(), PipelineError> {
        let encoded = encode_test_avif_with(format, width, height, transparent, level, chroma)?;
        assert!(encoded.len() > 8, "{level:?} {chroma:?} produced no AVIF");
        let mut pixels = Vec::new();
        let (decoded_w, decoded_h, decoded_format, byte_len) =
            decode_avif_slice_into(Path::new("test.avif"), &encoded, &mut pixels)?;
        assert_eq!((decoded_w, decoded_h), (width, height));
        let bpp = match decoded_format {
            DecodedPixelFormat::L8 => 1_usize,
            DecodedPixelFormat::La8 => 2_usize,
            DecodedPixelFormat::Rgb8 => 3_usize,
            DecodedPixelFormat::Rgba8 => 4_usize,
        };
        let usize_w = usize::try_from(width).unwrap_or(0);
        let usize_h = usize::try_from(height).unwrap_or(0);
        assert_eq!(byte_len, usize_w * usize_h * bpp);
        assert!(pixels.len() >= byte_len);
        if transparent {
            assert!(
                matches!(
                    decoded_format,
                    DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8
                ),
                "transparent AVIF must keep alpha"
            );
        }
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn encodes_and_decodes_every_level_and_chroma_mode() -> Result<(), PipelineError> {
        for level in [
            CompressionLevel::Fast,
            CompressionLevel::Balanced,
            CompressionLevel::Best,
        ] {
            for chroma in [ChromaSubsampling::Yuv420, ChromaSubsampling::Yuv444] {
                for format in [
                    DecodedPixelFormat::Rgb8,
                    DecodedPixelFormat::Rgba8,
                    DecodedPixelFormat::L8,
                    DecodedPixelFormat::La8,
                ] {
                    assert_level_chroma_roundtrip(level, chroma, format, false, 37, 27)?;
                }
                assert_level_chroma_roundtrip(
                    level,
                    chroma,
                    DecodedPixelFormat::Rgba8,
                    true,
                    37,
                    27,
                )?;
                assert_level_chroma_roundtrip(
                    level,
                    chroma,
                    DecodedPixelFormat::La8,
                    true,
                    19,
                    17,
                )?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn yuv444_keeps_full_resolution_chroma_and_neutralizes_transparent_samples()
    -> Result<(), PipelineError> {
        const SIDE: usize = 16;
        let cfg = EncoderConfig {
            width: SIDE,
            height: SIDE,
            bit_depth: 8,
            chroma_sampling: ChromaSampling::Cs444,
            ..Default::default()
        };
        let ctx = Config::new()
            .with_encoder_config(cfg)
            .with_threads(1)
            .new_context::<u8>()
            .map_err(|err| PipelineError::EncodeFailed {
                path: Path::new("test.avif").to_path_buf(),
                reason: format!("failed to create AV1 encoder context: {err}"),
            })?;
        let mut frame = ctx.new_frame();
        let mut pixels = vec![0_u8; SIDE * SIDE * 4];
        pixels[..4].copy_from_slice(&[255, 0, 0, 255]);
        pixels[4..8].copy_from_slice(&[0, 255, 0, 0]);
        fill_yuv444(&mut frame, &pixels, SIDE, SIDE, DecodedPixelFormat::Rgba8);

        assert_eq!(first_luma(&frame, 0), luma_bt601(255, 0, 0));
        assert_eq!(
            (
                first_chroma(&frame, 1).ok_or_else(missing_chroma)?,
                first_chroma(&frame, 2).ok_or_else(missing_chroma)?
            ),
            chroma_bt601(255, 0, 0)
        );
        let u_plane = frame
            .planes
            .get(1)
            .and_then(|plane| plane.rows_iter().next())
            .ok_or_else(missing_chroma)?;
        let v_plane = frame
            .planes
            .get(2)
            .and_then(|plane| plane.rows_iter().next())
            .ok_or_else(missing_chroma)?;
        assert_eq!((u_plane[1], v_plane[1]), (128, 128));
        assert!(u_plane.len() >= SIDE, "4:4:4 chroma must be full width");
        Ok(())
    }

    fn first_luma(frame: &Frame<u8>, plane: usize) -> u8 {
        frame
            .planes
            .get(plane)
            .and_then(|p| p.rows_iter().next())
            .and_then(|row| row.first().copied())
            .unwrap_or_default()
    }

    #[cfg(feature = "img-avif-dec")]
    fn iso_box(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = u32::try_from(8 + payload.len()).unwrap_or(u32::MAX);
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&kind);
        out.extend_from_slice(payload);
        out
    }

    #[cfg(feature = "img-avif-dec")]
    fn iso_full(kind: [u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + payload.len());
        body.push(version);
        body.extend_from_slice(&flags.to_be_bytes()[1..4]);
        body.extend_from_slice(payload);
        iso_box(kind, &body)
    }

    #[cfg(feature = "img-avif-dec")]
    fn iso_infe(id: u16, item_type: [u8; 4], hidden: bool) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&0_u16.to_be_bytes());
        body.extend_from_slice(&item_type);
        body.push(0);
        iso_full(*b"infe", 2, u32::from(hidden), &body)
    }

    #[cfg(feature = "img-avif-dec")]
    fn iso_iloc_v0_extents(entries: &[(u16, &[(u64, u64)])]) -> Vec<u8> {
        let mut body = vec![0x44, 0x00];
        body.extend_from_slice(&u16::try_from(entries.len()).unwrap_or(0).to_be_bytes());
        for &(id, extents) in entries {
            body.extend_from_slice(&id.to_be_bytes());
            body.extend_from_slice(&0_u16.to_be_bytes());
            body.extend_from_slice(&u16::try_from(extents.len()).unwrap_or(0).to_be_bytes());
            for &(offset, len) in extents {
                body.extend_from_slice(&u32::try_from(offset).unwrap_or(0).to_be_bytes());
                body.extend_from_slice(&u32::try_from(len).unwrap_or(0).to_be_bytes());
            }
        }
        iso_full(*b"iloc", 0, 0, &body)
    }

    /// Contiguous extents covering one payload: a single extent normally, or
    /// two halves when `multi` exercises the parser concatenation path.
    #[cfg(feature = "img-avif-dec")]
    fn split_payload_extents(offset: u64, len: u64, multi: bool) -> Vec<(u64, u64)> {
        if multi && len > 1 {
            let first = len / 2;
            vec![(offset, first), (offset + first, len - first)]
        } else {
            vec![(offset, len)]
        }
    }

    #[cfg(feature = "img-avif-dec")]
    fn encode_solid_av1(
        width: usize,
        height: usize,
        rgb: [u8; 3],
        monochrome: bool,
    ) -> Result<Vec<u8>, PipelineError> {
        let target = Path::new("tile.avif");
        if monochrome {
            let luma = rgb[0];
            encode_av1_frame(
                target,
                width,
                height,
                ChromaSampling::Cs400,
                true,
                0,
                CompressionLevel::Fast,
                1,
                |frame| {
                    for row in frame.planes[0].rows_iter_mut().take(height) {
                        row[..width].fill(luma);
                    }
                    Ok(())
                },
            )
        } else {
            let mut pixels = Vec::with_capacity(width * height * 3);
            for _ in 0..(width * height) {
                pixels.extend_from_slice(&rgb);
            }
            encode_av1_frame(
                target,
                width,
                height,
                ChromaSampling::Cs420,
                false,
                0,
                CompressionLevel::Fast,
                1,
                |frame| {
                    fill_yuv420(frame, &pixels, width, height, DecodedPixelFormat::Rgb8);
                    Ok(())
                },
            )
        }
    }

    #[cfg(feature = "img-avif-dec")]
    fn build_still_avif_with_alpha(
        width: u32,
        height: u32,
        color: &[u8],
        alpha: &[u8],
        premultiplied: bool,
    ) -> Vec<u8> {
        build_still_avif_with_alpha_impl(width, height, color, alpha, premultiplied, false)
    }

    #[cfg(feature = "img-avif-dec")]
    fn build_still_avif_with_alpha_multi_extent(
        width: u32,
        height: u32,
        color: &[u8],
        alpha: &[u8],
        premultiplied: bool,
    ) -> Vec<u8> {
        build_still_avif_with_alpha_impl(width, height, color, alpha, premultiplied, true)
    }

    #[cfg(feature = "img-avif-dec")]
    fn build_still_avif_with_alpha_impl(
        width: u32,
        height: u32,
        color: &[u8],
        alpha: &[u8],
        premultiplied: bool,
        multi_extent: bool,
    ) -> Vec<u8> {
        let mut ftyp_body = Vec::from(&b"avif"[..]);
        ftyp_body.extend_from_slice(&0_u32.to_be_bytes());
        ftyp_body.extend_from_slice(b"avif");
        ftyp_body.extend_from_slice(b"mif1");
        let ftyp = iso_box(*b"ftyp", &ftyp_body);

        let mut meta_prefix = iso_full(*b"pitm", 0, 0, &1_u16.to_be_bytes());
        let mut iinf = Vec::new();
        iinf.extend_from_slice(&2_u16.to_be_bytes());
        iinf.extend_from_slice(&iso_infe(1, *b"av01", false));
        iinf.extend_from_slice(&iso_infe(2, *b"av01", true));
        meta_prefix.extend_from_slice(&iso_full(*b"iinf", 0, 0, &iinf));
        let mut ispe = Vec::new();
        ispe.extend_from_slice(&width.to_be_bytes());
        ispe.extend_from_slice(&height.to_be_bytes());
        let mut ipco = iso_full(*b"ispe", 0, 0, &ispe);
        ipco.extend_from_slice(&iso_full(
            *b"auxC",
            0,
            0,
            b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0",
        ));
        let mut ipma = Vec::new();
        ipma.extend_from_slice(&2_u32.to_be_bytes());
        ipma.extend_from_slice(&1_u16.to_be_bytes());
        ipma.extend_from_slice(&[1, 1]);
        ipma.extend_from_slice(&2_u16.to_be_bytes());
        ipma.extend_from_slice(&[2, 1, 2]);
        let mut iprp = iso_box(*b"ipco", &ipco);
        iprp.extend_from_slice(&iso_full(*b"ipma", 0, 0, &ipma));
        meta_prefix.extend_from_slice(&iso_box(*b"iprp", &iprp));
        let mut iref_body = iso_box(
            *b"auxl",
            &[
                2_u16.to_be_bytes(),
                1_u16.to_be_bytes(),
                1_u16.to_be_bytes(),
            ]
            .concat(),
        );
        if premultiplied {
            iref_body.extend_from_slice(&iso_box(
                *b"prem",
                &[
                    1_u16.to_be_bytes(),
                    1_u16.to_be_bytes(),
                    2_u16.to_be_bytes(),
                ]
                .concat(),
            ));
        }
        meta_prefix.extend_from_slice(&iso_full(*b"iref", 0, 0, &iref_body));
        let probe_color = split_payload_extents(0, color.len() as u64, multi_extent);
        let probe_alpha = split_payload_extents(0, alpha.len() as u64, multi_extent);
        let probe_iloc = iso_iloc_v0_extents(&[(1, &probe_color), (2, &probe_alpha)]);
        let mut probe_meta = meta_prefix.clone();
        probe_meta.extend_from_slice(&probe_iloc);
        let mdat_start = (ftyp.len() + iso_full(*b"meta", 0, 0, &probe_meta).len() + 8) as u64;
        let real_color = split_payload_extents(mdat_start, color.len() as u64, multi_extent);
        let real_alpha = split_payload_extents(
            mdat_start + color.len() as u64,
            alpha.len() as u64,
            multi_extent,
        );
        meta_prefix.extend_from_slice(&iso_iloc_v0_extents(&[(1, &real_color), (2, &real_alpha)]));
        let mut payload = color.to_vec();
        payload.extend_from_slice(alpha);
        let mut out = ftyp;
        out.extend_from_slice(&iso_full(*b"meta", 0, 0, &meta_prefix));
        out.extend_from_slice(&iso_box(*b"mdat", &payload));
        out
    }

    #[cfg(feature = "img-avif-dec")]
    fn build_grid_avif(
        rows: u8,
        cols: u8,
        output_w: u16,
        output_h: u16,
        color_tiles: &[Vec<u8>],
        alpha_tiles: Option<&[Vec<u8>]>,
        single_alpha: Option<&[u8]>,
    ) -> Vec<u8> {
        build_grid_avif_impl(
            rows,
            cols,
            output_w,
            output_h,
            color_tiles,
            alpha_tiles,
            single_alpha,
            false,
        )
    }

    #[cfg(feature = "img-avif-dec")]
    #[allow(clippy::too_many_arguments)]
    fn build_grid_avif_multi_extent(
        rows: u8,
        cols: u8,
        output_w: u16,
        output_h: u16,
        color_tiles: &[Vec<u8>],
        alpha_tiles: Option<&[Vec<u8>]>,
        single_alpha: Option<&[u8]>,
    ) -> Vec<u8> {
        build_grid_avif_impl(
            rows,
            cols,
            output_w,
            output_h,
            color_tiles,
            alpha_tiles,
            single_alpha,
            true,
        )
    }

    #[cfg(feature = "img-avif-dec")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn build_grid_avif_impl(
        rows: u8,
        cols: u8,
        output_w: u16,
        output_h: u16,
        color_tiles: &[Vec<u8>],
        alpha_tiles: Option<&[Vec<u8>]>,
        single_alpha: Option<&[u8]>,
        multi_extent: bool,
    ) -> Vec<u8> {
        let mut ftyp_body = Vec::from(&b"avif"[..]);
        ftyp_body.extend_from_slice(&0_u32.to_be_bytes());
        ftyp_body.extend_from_slice(b"avif");
        ftyp_body.extend_from_slice(b"mif1");
        let ftyp = iso_box(*b"ftyp", &ftyp_body);

        let mut grid_desc = vec![0_u8, 0, rows - 1, cols - 1];
        grid_desc.extend_from_slice(&output_w.to_be_bytes());
        grid_desc.extend_from_slice(&output_h.to_be_bytes());

        let mut items: Vec<(u16, [u8; 4], bool, Vec<u8>)> = Vec::new();
        items.push((1, *b"grid", false, grid_desc.clone()));
        let mut color_ids = Vec::new();
        let mut next_id = 2_u16;
        for tile in color_tiles {
            items.push((next_id, *b"av01", false, tile.clone()));
            color_ids.push(next_id);
            next_id += 1;
        }
        let mut alpha_grid_id = None;
        let mut alpha_tile_ids = Vec::new();
        let mut single_alpha_id = None;
        if let Some(a_tiles) = alpha_tiles {
            let gid = next_id;
            next_id += 1;
            items.push((gid, *b"grid", true, grid_desc));
            alpha_grid_id = Some(gid);
            for tile in a_tiles {
                items.push((next_id, *b"av01", true, tile.clone()));
                alpha_tile_ids.push(next_id);
                next_id += 1;
            }
        } else if let Some(a_bytes) = single_alpha {
            let aid = next_id;
            items.push((aid, *b"av01", true, a_bytes.to_vec()));
            single_alpha_id = Some(aid);
        }

        let mut meta_prefix = iso_full(*b"pitm", 0, 0, &1_u16.to_be_bytes());
        let mut iinf = Vec::new();
        iinf.extend_from_slice(&u16::try_from(items.len()).unwrap_or(0).to_be_bytes());
        for &(id, kind, hidden, _) in &items {
            iinf.extend_from_slice(&iso_infe(id, kind, hidden));
        }
        meta_prefix.extend_from_slice(&iso_full(*b"iinf", 0, 0, &iinf));

        let mut ispe = Vec::new();
        ispe.extend_from_slice(&u32::from(output_w).to_be_bytes());
        ispe.extend_from_slice(&u32::from(output_h).to_be_bytes());
        let mut ipco = iso_full(*b"ispe", 0, 0, &ispe);
        ipco.extend_from_slice(&iso_full(
            *b"auxC",
            0,
            0,
            b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0",
        ));
        let alpha_owner = alpha_grid_id.or(single_alpha_id);
        let mut ipma = Vec::new();
        let assoc_items = 1_u32 + u32::from(alpha_owner.is_some());
        ipma.extend_from_slice(&assoc_items.to_be_bytes());
        ipma.extend_from_slice(&1_u16.to_be_bytes());
        ipma.extend_from_slice(&[1, 1]);
        if let Some(aid) = alpha_owner {
            ipma.extend_from_slice(&aid.to_be_bytes());
            ipma.extend_from_slice(&[2, 1, 2]);
        }
        let mut iprp = iso_box(*b"ipco", &ipco);
        iprp.extend_from_slice(&iso_full(*b"ipma", 0, 0, &ipma));
        meta_prefix.extend_from_slice(&iso_box(*b"iprp", &iprp));

        let mut dimg = Vec::new();
        dimg.extend_from_slice(&1_u16.to_be_bytes());
        dimg.extend_from_slice(&u16::try_from(color_ids.len()).unwrap_or(0).to_be_bytes());
        for id in &color_ids {
            dimg.extend_from_slice(&id.to_be_bytes());
        }
        let mut iref_body = iso_box(*b"dimg", &dimg);
        if let Some(gid) = alpha_grid_id {
            let mut a_dimg = Vec::new();
            a_dimg.extend_from_slice(&gid.to_be_bytes());
            a_dimg.extend_from_slice(
                &u16::try_from(alpha_tile_ids.len())
                    .unwrap_or(0)
                    .to_be_bytes(),
            );
            for id in &alpha_tile_ids {
                a_dimg.extend_from_slice(&id.to_be_bytes());
            }
            iref_body.extend_from_slice(&iso_box(*b"dimg", &a_dimg));
            iref_body.extend_from_slice(&iso_box(
                *b"auxl",
                &[gid.to_be_bytes(), 1_u16.to_be_bytes(), 1_u16.to_be_bytes()].concat(),
            ));
        } else if let Some(aid) = single_alpha_id {
            iref_body.extend_from_slice(&iso_box(
                *b"auxl",
                &[aid.to_be_bytes(), 1_u16.to_be_bytes(), 1_u16.to_be_bytes()].concat(),
            ));
        }
        meta_prefix.extend_from_slice(&iso_full(*b"iref", 0, 0, &iref_body));

        let probe_extents: Vec<Vec<(u64, u64)>> = items
            .iter()
            .map(|(_, _, _, bytes)| split_payload_extents(0, bytes.len() as u64, multi_extent))
            .collect();
        let probe_entries: Vec<(u16, &[(u64, u64)])> = items
            .iter()
            .zip(&probe_extents)
            .map(|((id, _, _, _), extents)| (*id, extents.as_slice()))
            .collect();
        let mut probe_meta = meta_prefix.clone();
        probe_meta.extend_from_slice(&iso_iloc_v0_extents(&probe_entries));
        let mdat_start = (ftyp.len() + iso_full(*b"meta", 0, 0, &probe_meta).len() + 8) as u64;
        let mut cursor = mdat_start;
        let mut real_extents: Vec<Vec<(u64, u64)>> = Vec::with_capacity(items.len());
        let mut mdat_payload = Vec::new();
        for (_, _, _, bytes) in &items {
            real_extents.push(split_payload_extents(
                cursor,
                bytes.len() as u64,
                multi_extent,
            ));
            cursor += bytes.len() as u64;
            mdat_payload.extend_from_slice(bytes);
        }
        let entries: Vec<(u16, &[(u64, u64)])> = items
            .iter()
            .zip(&real_extents)
            .map(|((id, _, _, _), extents)| (*id, extents.as_slice()))
            .collect();
        meta_prefix.extend_from_slice(&iso_iloc_v0_extents(&entries));
        let mut out = ftyp;
        out.extend_from_slice(&iso_full(*b"meta", 0, 0, &meta_prefix));
        out.extend_from_slice(&iso_box(*b"mdat", &mdat_payload));
        out
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn decodes_cropped_2x2_grid_rgb_and_alpha_variants() -> Result<(), PipelineError> {
        let t0 = encode_solid_av1(32, 32, [240, 20, 20], false)?;
        let t1 = encode_solid_av1(32, 32, [20, 240, 20], false)?;
        let t2 = encode_solid_av1(32, 32, [20, 20, 240], false)?;
        let t3 = encode_solid_av1(32, 32, [240, 240, 20], false)?;
        let a0 = encode_solid_av1(32, 32, [64, 0, 0], true)?;
        let a1 = encode_solid_av1(32, 32, [128, 0, 0], true)?;
        let a2 = encode_solid_av1(32, 32, [192, 0, 0], true)?;
        let a3 = encode_solid_av1(32, 32, [255, 0, 0], true)?;

        // Cropped 50x40 RGB grid.
        let rgb_grid = build_grid_avif(
            2,
            2,
            50,
            40,
            &[t0.clone(), t1.clone(), t2.clone(), t3.clone()],
            None,
            None,
        );
        let mut out = Vec::new();
        let (w, h, fmt, len) = decode_avif_slice_into(Path::new("grid.avif"), &rgb_grid, &mut out)?;
        assert_eq!(
            (w, h, fmt, len),
            (50, 40, DecodedPixelFormat::Rgb8, 50 * 40 * 3)
        );
        assert!(out[0].abs_diff(240) <= 6 && out[1].abs_diff(20) <= 6);
        let top_right = 40 * 3;
        assert!(out[top_right + 1].abs_diff(240) <= 6);
        let bot_left = 35 * 50 * 3;
        assert!(out[bot_left + 2].abs_diff(240) <= 6);
        let bot_right = (35 * 50 + 40) * 3;
        assert!(out[bot_right].abs_diff(240) <= 6 && out[bot_right + 1].abs_diff(240) <= 6);

        // Matching 2x2 alpha grid.
        let alpha_grid_file = build_grid_avif(
            2,
            2,
            50,
            40,
            &[t0.clone(), t1.clone(), t2.clone(), t3.clone()],
            Some(&[a0, a1, a2, a3]),
            None,
        );
        let (w, h, fmt, len) =
            decode_avif_slice_into(Path::new("grid_alpha.avif"), &alpha_grid_file, &mut out)?;
        assert_eq!(
            (w, h, fmt, len),
            (50, 40, DecodedPixelFormat::Rgba8, 50 * 40 * 4)
        );
        assert!(out[3].abs_diff(64) <= 6);
        assert!(out[40 * 4 + 3].abs_diff(128) <= 6);
        assert!(out[35 * 50 * 4 + 3].abs_diff(192) <= 6);
        assert!(out[(35 * 50 + 40) * 4 + 3].abs_diff(255) <= 6);

        // Single full-canvas alpha item paired with a 2x2 color grid.
        let full_alpha = encode_solid_av1(64, 64, [150, 0, 0], true)?;
        let single_alpha_grid =
            build_grid_avif(2, 2, 50, 40, &[t0, t1, t2, t3], None, Some(&full_alpha));
        let (w, h, fmt, len) = decode_avif_slice_into(
            Path::new("grid_single_alpha.avif"),
            &single_alpha_grid,
            &mut out,
        )?;
        assert_eq!(
            (w, h, fmt, len),
            (50, 40, DecodedPixelFormat::Rgba8, 50 * 40 * 4)
        );
        assert!(out[3].abs_diff(150) <= 6);
        assert!(out[(35 * 50 + 40) * 4 + 3].abs_diff(150) <= 6);
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn grid_rejects_mismatched_tiles_and_outside_output() -> Result<(), PipelineError> {
        let small = encode_solid_av1(16, 16, [200, 0, 0], false)?;
        let big = encode_solid_av1(32, 32, [0, 200, 0], false)?;
        // Put 32x32 first so coverage/outside checks pass and decoding reaches
        // the second 16x16 tile's dimension-mismatch check.
        let mismatch = build_grid_avif(1, 2, 48, 16, &[big, small.clone()], None, None);
        let mismatch_err =
            decode_avif_slice_into(Path::new("mismatch.avif"), &mismatch, &mut Vec::new())
                .err()
                .ok_or_else(|| {
                    avif_decode_error(Path::new("mismatch.avif"), "expected tile mismatch error")
                })?;
        assert!(
            mismatch_err.to_string().contains("do not match 32x32"),
            "unexpected mismatch error: {mismatch_err}"
        );
        let outside = build_grid_avif(1, 2, 16, 16, &[small.clone(), small], None, None);
        let outside_err =
            decode_avif_slice_into(Path::new("outside.avif"), &outside, &mut Vec::new())
                .err()
                .ok_or_else(|| {
                    avif_decode_error(Path::new("outside.avif"), "expected outside-output error")
                })?;
        assert!(
            outside_err
                .to_string()
                .contains("outside declared output dimensions"),
            "unexpected outside-output error: {outside_err}"
        );
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn grid_rejects_mismatched_alpha_tile_dimensions() -> Result<(), PipelineError> {
        let c0 = encode_solid_av1(64, 64, [200, 20, 20], false)?;
        let c1 = encode_solid_av1(64, 64, [20, 200, 20], false)?;
        let a0 = encode_solid_av1(80, 64, [128, 0, 0], true)?;
        let a1 = encode_solid_av1(80, 64, [200, 0, 0], true)?;
        let mismatched_alpha = build_grid_avif(1, 2, 100, 64, &[c0, c1], Some(&[a0, a1]), None);
        let err = decode_avif_slice_into(
            Path::new("alpha_mismatch.avif"),
            &mismatched_alpha,
            &mut Vec::new(),
        )
        .err()
        .ok_or_else(|| {
            avif_decode_error(
                Path::new("alpha_mismatch.avif"),
                "expected alpha tile mismatch error",
            )
        })?;
        assert!(
            err.to_string().contains(
                "alpha grid tile dimensions 80x64 do not match color tile dimensions 64x64"
            ),
            "unexpected alpha mismatch error: {err}"
        );
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn grid_decodes_cropped_tiles_larger_than_canvas() -> Result<(), PipelineError> {
        let t0 = encode_solid_av1(512, 512, [240, 20, 20], false)?;
        let t1 = encode_solid_av1(512, 512, [20, 240, 20], false)?;
        let cropped = build_grid_avif(1, 2, 1000, 100, &[t0, t1], None, None);
        let mut out = Vec::new();
        let (w, h, fmt, len) =
            decode_avif_slice_into(Path::new("cropped_tiles.avif"), &cropped, &mut out)?;
        assert_eq!(
            (w, h, fmt, len),
            (1000, 100, DecodedPixelFormat::Rgb8, 1000 * 100 * 3)
        );
        assert!(out[0].abs_diff(240) <= 6);
        assert!(out[600 * 3 + 1].abs_diff(240) <= 6);
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn releases_oversized_retained_buffer_before_decoding_small_avif() -> Result<(), PipelineError>
    {
        let small = encode_test_avif(DecodedPixelFormat::Rgb8, 16, 16, false)?;
        let mut huge_buf = Vec::new();
        // Reserve a large retained buffer from a simulated prior decode without
        // forcing a 1 GiB test allocation.
        huge_buf
            .try_reserve_exact(64 * 1024 * 1024)
            .map_err(|_| avif_decode_error(Path::new("small.avif"), "test reserve failed"))?;
        let (w, h, fmt, len) =
            decode_avif_slice_into(Path::new("small.avif"), &small, &mut huge_buf)?;
        assert_eq!(
            (w, h, fmt, len),
            (16, 16, DecodedPixelFormat::Rgb8, 16 * 16 * 3)
        );
        assert!(
            huge_buf.capacity() < 64 * 1024 * 1024,
            "oversized retained buffer must be released before admission"
        );
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn native_depth_unpremultiply_preserves_10bit_precision() {
        // CodeRabbit R-CODEC-04 regression: 10-bit full-range sample 3 with
        // alpha 5 yields (3 * 1023 + 2) / 5 = 614 -> 614 >> 2 = 153 (not 0).
        let a_native = alpha_to_native(5, 10, false, 10);
        assert_eq!(a_native, 5);
        assert_eq!(unpremultiply_native_to_u8(3, a_native, 1023, 2), 153);
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn grid_and_single_memory_accounting_counts_source_once() -> Result<(), PipelineError> {
        let c0 = encode_solid_av1(16, 16, [200, 20, 20], false)?;
        let c1 = encode_solid_av1(16, 16, [20, 200, 20], false)?;
        let a0 = encode_solid_av1(16, 16, [128, 0, 0], true)?;
        let a1 = encode_solid_av1(16, 16, [255, 0, 0], true)?;
        // Multi-extent payloads (color, alpha, and every grid tile split in
        // two) so the tight limit also exercises the concatenation accounting
        // in `next_with_live` / `primary_data_with_live`, not just borrowing.
        let mut grid = build_grid_avif_multi_extent(1, 2, 32, 16, &[c0, c1], Some(&[a0, a1]), None);
        // Append a 4 MiB `free` box so the source dominates the real working set:
        // counting source bytes twice or three times would exceed 1.5x file size.
        grid.extend_from_slice(&iso_box(*b"free", &vec![0_u8; 4 * 1024 * 1024]));
        let tight_limit = (grid.len() as u64) + 2 * 1024 * 1024;
        assert!(
            tight_limit < (grid.len() as u64) * 2,
            "limit must reject duplicate source charges"
        );
        let mut out = Vec::new();
        let (w, h, fmt, len) = decode_avif_slice_with_limit(
            Path::new("padded_grid.avif"),
            &grid,
            tight_limit,
            &mut out,
        )?;
        assert_eq!((w, h, fmt, len), (32, 16, DecodedPixelFormat::Rgba8, 2048));

        let color = encode_solid_av1(16, 16, [180, 90, 40], false)?;
        let alpha = encode_solid_av1(16, 16, [200, 0, 0], true)?;
        let mut single = build_still_avif_with_alpha_multi_extent(16, 16, &color, &alpha, false);
        single.extend_from_slice(&iso_box(*b"free", &vec![0_u8; 4 * 1024 * 1024]));
        let single_limit = (single.len() as u64) + 2 * 1024 * 1024;
        assert!(single_limit < (single.len() as u64) * 2);
        let (w, h, fmt, len) = decode_avif_slice_with_limit(
            Path::new("padded_single.avif"),
            &single,
            single_limit,
            &mut out,
        )?;
        assert_eq!((w, h, fmt, len), (16, 16, DecodedPixelFormat::Rgba8, 1024));
        Ok(())
    }

    #[cfg(feature = "img-avif-dec")]
    #[test]
    fn decodes_premultiplied_alpha_and_limited_alpha_math() -> Result<(), PipelineError> {
        // Premultiplied RGB=(100, 50, 0) at alpha=128 should unpremultiply near (199, 100, 0).
        let color = encode_solid_av1(16, 16, [100, 50, 0], false)?;
        let alpha = encode_solid_av1(16, 16, [128, 0, 0], true)?;
        let prem = build_still_avif_with_alpha(16, 16, &color, &alpha, true);
        let mut out = Vec::new();
        let (w, h, fmt, len) = decode_avif_slice_into(Path::new("prem.avif"), &prem, &mut out)?;
        assert_eq!(
            (w, h, fmt, len),
            (16, 16, DecodedPixelFormat::Rgba8, 16 * 16 * 4)
        );
        assert!(out[3].abs_diff(128) <= 6);
        assert!(out[0].abs_diff(199) <= 10, "expected ~199, got {}", out[0]);
        assert!(out[1].abs_diff(100) <= 10, "expected ~100, got {}", out[1]);

        assert_eq!(limited_to_full_alpha_u8(16, 8), 0);
        assert_eq!(limited_to_full_alpha_u8(235, 8), 255);
        assert_eq!(limited_to_full_alpha_u8(64, 10), 0);
        assert_eq!(limited_to_full_alpha_u8(940, 10), 255);
        assert_eq!(limited_to_full_alpha_u8(256, 12), 0);
        assert_eq!(limited_to_full_alpha_u8(3760, 12), 255);
        Ok(())
    }
}
