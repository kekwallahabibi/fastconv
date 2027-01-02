use super::{
    AnimFrameInfo, ColorConversion, color_params, decode_avif_frames_streaming_pixels,
    decode_avif_frames_streaming_rgb, decode_error, demux_avif_metadata, encode_av1_sequence,
    encode_avif_animation_stream,
};
use crate::PipelineError;
use crate::video_anim::ANIM_MEMORY_LIMIT;
use fastconv_domain::{AnimationLoop, VideoQuality};
use std::fs;
use std::fs::File;
use std::num::NonZeroU16;
use std::path::PathBuf;

use fc_av1_dec::managed::{ColorRange as Rav1dRange, MatrixCoefficients as Rav1dMatrix};
use fc_yuv::{YuvRange as SimdRange, YuvStandardMatrix};

#[test]
fn mobile_4k_animation_threads_cap_only_mobile_4k_frames() {
    use fastconv_domain::ResourceBudget;
    use std::num::{NonZeroU64, NonZeroUsize};
    let mobile = ResourceBudget::mobile_preset(
        NonZeroU64::new(12 * 1024 * 1024 * 1024),
        NonZeroUsize::new(8),
    );
    // 4K-class mobile frames: at most 2 rav1e threads, never zero.
    assert_eq!(
        super::mobile_4k_animation_threads(8, &mobile, 3840, 2160),
        2
    );
    assert_eq!(
        super::mobile_4k_animation_threads(8, &mobile, 4000, 2000),
        2
    );
    assert_eq!(super::mobile_4k_animation_threads(8, &mobile, 0, 0), 8);
    // Smaller mobile frames keep the historical MAX_ANIM_WORKERS clamp.
    assert_eq!(
        super::mobile_4k_animation_threads(8, &mobile, 1920, 1080),
        8
    );
    // Desktop budgets are 100% unchanged.
    let desktop = ResourceBudget::desktop_default();
    assert_eq!(
        super::mobile_4k_animation_threads(8, &desktop, 3840, 2160),
        8
    );
    assert_eq!(
        super::mobile_4k_animation_threads(64, &desktop, 3840, 2160),
        crate::video_anim::MAX_ANIM_WORKERS
    );
}

fn test_pts_us<T: TryInto<i64>>(index: T) -> i64 {
    index.try_into().unwrap_or(0).saturating_mul(100_000)
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "fastconv-avif-anim-{}-{name}.avif",
        std::process::id()
    ))
}

fn rw(path: &std::path::Path) -> Result<File, PipelineError> {
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(true);
    options.open(path).map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn frames(width: u32, height: u32, count: u32, alpha: bool) -> Vec<Vec<u8>> {
    (0..count)
        .map(|index| {
            let color = match index % 3 {
                0 => [220_u8, 24, 24],
                1 => [24, 220, 24],
                _ => [24, 24, 220],
            };
            let channels = if alpha { 4 } else { 3 };
            let pixel_count =
                usize::try_from(width).unwrap_or(0) * usize::try_from(height).unwrap_or(0);
            let mut out = Vec::with_capacity(pixel_count * channels);
            for i in 0..pixel_count {
                out.extend_from_slice(&color);
                if alpha {
                    out.push(if i % 7 == 0 { 128 } else { 255 });
                }
            }
            out
        })
        .collect()
}

#[test]
fn avif_sequence_roundtrip() -> Result<(), PipelineError> {
    let path = temp_path("roundtrip");
    let count = 3_u32;
    {
        let file = rw(&path)?;
        let produced = encode_avif_animation_stream(
            VideoQuality::DEFAULT,
            2,
            AnimationLoop::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN)),
            &file,
            u64::MAX,
            |sink| {
                for (index, pixels) in frames(16, 12, count, false).into_iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 16,
                            height: 12,
                            pts_us: test_pts_us(index),
                            duration_us: 100_000,
                            channels: 3,
                        },
                        &pixels,
                    )?;
                }
                Ok(())
            },
        )?;
        assert_eq!(produced, u64::from(count));
    }
    let bytes = fs::read(&path).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    assert!(fc_avif_parse::AvifParser::from_bytes(&bytes).is_ok());
    assert_eq!(
        crate::isobmff_seq::read_loop_count(&bytes),
        AnimationLoop::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN))
    );
    let parser = fc_avif_parse::AvifParser::from_bytes(&bytes)
        .map_err(|err| decode_error(&path, format!("primary item parse failed: {err}")))?;
    let primary = parser
        .primary_data()
        .map_err(|err| decode_error(&path, format!("primary item data missing: {err}")))?;
    let mut still_dec = fc_av1_dec::Decoder::new()
        .map_err(|err| decode_error(&path, format!("AV1 decoder init failed: {err}")))?;
    let still = still_dec
        .decode(primary)
        .map_err(|err| decode_error(&path, format!("primary item not decodable: {err}")))?
        .ok_or_else(|| decode_error(&path, "primary item produced no frame"))?;
    // rav1e codes at least 16x16; `meta/ispe` declares the coded size and
    // `meta/iprp/ipco/clap` carries the display crop the decoder applies.
    assert!(still.width() >= 16 && still.height() >= 12);
    let mut decoded = 0_usize;
    decode_avif_frames_streaming_rgb(&path, |info, rgb| {
        assert_eq!((info.width, info.height), (16, 12));
        assert_eq!(rgb.len(), 16 * 12 * 3);
        decoded += 1;
        Ok(())
    })?;
    assert_eq!(decoded, count as usize);
    let media = demux_avif_metadata(&path)?;
    assert_eq!(media.packets.len(), count as usize);
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn avif_sequence_odd_dimensions_and_alpha() -> Result<(), PipelineError> {
    let path = temp_path("odd-alpha");
    {
        let file = rw(&path)?;
        encode_avif_animation_stream(
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |sink| {
                for (index, pixels) in frames(15, 17, 2, true).into_iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 15,
                            height: 17,
                            pts_us: test_pts_us(index),
                            duration_us: 120_000,
                            channels: 4,
                        },
                        &pixels,
                    )?;
                }
                Ok(())
            },
        )?;
    }
    let bytes = fs::read(&path).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    assert_eq!(
        crate::isobmff_seq::read_loop_count(&bytes),
        AnimationLoop::Infinite
    );
    // The hidden auxiliary alpha `infe` must not hide the primary still item.
    let parser = fc_avif_parse::AvifParser::from_bytes(&bytes)
        .map_err(|err| decode_error(&path, format!("primary item parse failed: {err}")))?;
    let primary = parser
        .primary_data()
        .map_err(|err| decode_error(&path, format!("primary item data missing: {err}")))?;
    let mut still_dec = fc_av1_dec::Decoder::new()
        .map_err(|err| decode_error(&path, format!("AV1 decoder init failed: {err}")))?;
    let still = still_dec
        .decode(primary)
        .map_err(|err| decode_error(&path, format!("primary item not decodable: {err}")))?
        .ok_or_else(|| decode_error(&path, "primary item produced no frame"))?;
    assert!(still.width() >= 15 && still.height() >= 17);
    parser
        .alpha_data()
        .map_err(|err| decode_error(&path, format!("alpha item not readable: {err}")))?;
    let mut decoded = 0_usize;
    decode_avif_frames_streaming_pixels(&path, |info, pixels| {
        assert_eq!((info.width, info.height), (15, 17));
        assert_eq!(info.channels, 4);
        assert_eq!(pixels.len(), 15 * 17 * 4);
        assert!(
            pixels.as_chunks::<4>().0.iter().any(|p| p[3] < 255),
            "alpha channel must survive the sequence round-trip"
        );
        decoded += 1;
        Ok(())
    })?;
    assert_eq!(decoded, 2);
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn avif_three_distinct_frames() -> Result<(), PipelineError> {
    let path = temp_path("three-distinct");
    {
        let file = rw(&path)?;
        encode_avif_animation_stream(
            VideoQuality::new(95).map_err(|_| PipelineError::EncodeFailed {
                path: path.clone(),
                reason: "bad quality".to_owned(),
            })?,
            8,
            AnimationLoop::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN)),
            &file,
            u64::MAX,
            |sink| {
                for (index, value) in [32_u8, 96, 160].into_iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 24,
                            height: 16,
                            pts_us: test_pts_us(index),
                            duration_us: 100_000,
                            channels: 3,
                        },
                        &vec![value; 24 * 16 * 3],
                    )?;
                }
                Ok(())
            },
        )?;
    }
    let mut seen = Vec::new();
    decode_avif_frames_streaming_rgb(&path, |_info, rgb| {
        seen.push(rgb[0]);
        Ok(())
    })?;
    assert_eq!(seen.len(), 3);
    for (&decoded, &expected) in seen.iter().zip([32_u8, 96, 160].iter()) {
        assert!(
            decoded.abs_diff(expected) <= 12,
            "AVIF frame diverged: {decoded} vs {expected}"
        );
    }
    let bytes = fs::read(&path).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    let parser = fc_avif_parse::AvifParser::from_bytes(&bytes)
        .map_err(|err| decode_error(&path, format!("parse animation: {err}")))?;
    let anim = parser
        .animation_info()
        .ok_or_else(|| decode_error(&path, "missing animation info"))?;
    assert_eq!(anim.frame_count, 3);
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn avif_small_frame_alpha_survives() -> Result<(), PipelineError> {
    let path = temp_path("small-alpha");
    {
        let file = rw(&path)?;
        encode_avif_animation_stream(
            VideoQuality::new(100).map_err(|_| PipelineError::EncodeFailed {
                path: path.clone(),
                reason: "bad quality".to_owned(),
            })?,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |sink| {
                for index in 0_u32..2 {
                    let mut rgba = Vec::with_capacity(8 * 8 * 4);
                    for y in 0_u32..8 {
                        for x in 0_u32..8 {
                            rgba.extend_from_slice(&[
                                u8::try_from(index).unwrap_or(u8::MAX).wrapping_mul(40),
                                u8::try_from(y * 20).unwrap_or(u8::MAX),
                                u8::try_from(x * 20).unwrap_or(u8::MAX),
                                if x < 4 { 255 } else { 0 },
                            ]);
                        }
                    }
                    sink(
                        AnimFrameInfo {
                            width: 8,
                            height: 8,
                            pts_us: test_pts_us(index),
                            duration_us: 100_000,
                            channels: 4,
                        },
                        &rgba,
                    )?;
                }
                Ok(())
            },
        )?;
    }
    let mut seen = Vec::new();
    decode_avif_frames_streaming_pixels(&path, |_info, pixels| {
        seen.push(pixels.to_vec());
        Ok(())
    })?;
    let first = seen.first().ok_or_else(|| PipelineError::DecodeFailed {
        path: path.clone(),
        reason: "no frames".to_owned(),
    })?;
    assert_eq!(first[3], 255);
    assert_eq!(first[(4 * 7 + 3) * 4 + 3], 0);
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn avif_variable_delays_and_still_rejection() -> Result<(), PipelineError> {
    let path = temp_path("variable-delays");
    let delays = [50_000_u64, 200_000, 100_000];
    {
        let file = rw(&path)?;
        encode_avif_animation_stream(
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |sink| {
                for (index, &duration_us) in delays.iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 16,
                            height: 16,
                            pts_us: test_pts_us(index),
                            duration_us,
                            channels: 3,
                        },
                        &vec![64_u8; 16 * 16 * 3],
                    )?;
                }
                Ok(())
            },
        )?;
    }
    let media = demux_avif_metadata(&path)?;
    let actual: Vec<u64> = media.packets.iter().map(|packet| packet.duration).collect();
    assert_eq!(actual, delays);
    let bytes = fs::read(&path).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    assert!(
        crate::avif::decode_avif_slice_into(&path, &bytes, &mut Vec::new()).is_err(),
        "the still-image decoder must reject an animation"
    );
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn avif_rejects_empty_and_malformed() -> Result<(), PipelineError> {
    let path = temp_path("empty");
    {
        let file = rw(&path)?;
        let result = encode_avif_animation_stream(
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |_sink| Ok(()),
        );
        assert!(result.is_err(), "zero-frame AVIF must be rejected");
    }
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })?;
    let bad = temp_path("malformed");
    fs::write(&bad, b"not an avif").map_err(|source| PipelineError::Io {
        path: bad.clone(),
        source,
    })?;
    assert!(decode_avif_frames_streaming_rgb(&bad, |_info, _pixels| Ok(())).is_err());
    assert!(demux_avif_metadata(&bad).is_err());
    fs::remove_file(&bad).map_err(|source| PipelineError::Io { path: bad, source })
}

/// Animated AVIF signals full-range BT.601, so the RGB->YUV420 conversion must
/// not crush near-black or wash out near-white the way limited range would.
#[test]
fn avif_full_range_extremes_round_trip() -> Result<(), PipelineError> {
    let path = temp_path("full-range-extremes");
    let levels = [0_u8, 16, 240, 255];
    {
        let file = rw(&path)?;
        encode_avif_animation_stream(
            VideoQuality::new(100).map_err(|_| PipelineError::EncodeFailed {
                path: path.clone(),
                reason: "bad quality".to_owned(),
            })?,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |sink| {
                for (index, &level) in levels.iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 24,
                            height: 16,
                            pts_us: test_pts_us(index),
                            duration_us: 100_000,
                            channels: 3,
                        },
                        &vec![level; 24 * 16 * 3],
                    )?;
                }
                Ok(())
            },
        )?;
    }
    let mut seen = Vec::new();
    decode_avif_frames_streaming_rgb(&path, |_info, rgb| {
        seen.push(rgb[0]);
        Ok(())
    })?;
    assert_eq!(seen.len(), levels.len());
    for (&decoded, &expected) in seen.iter().zip(levels.iter()) {
        assert!(
            decoded.abs_diff(expected) <= 12,
            "full-range AVIF frame diverged: {decoded} vs {expected}"
        );
    }
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

/// Identity-matrix planes already carry G/B/R; they must never be fed through
/// a YUV matrix, and matrices without a converter must fail explicitly.
#[test]
fn avif_colour_matrix_mapping() -> Result<(), PipelineError> {
    assert_eq!(
        color_params(Rav1dMatrix::Identity, Rav1dRange::Full)?,
        ColorConversion::Gbr(SimdRange::Full)
    );
    assert!(color_params(Rav1dMatrix::Identity, Rav1dRange::Limited).is_err());
    assert_eq!(
        color_params(Rav1dMatrix::BT601, Rav1dRange::Full)?,
        ColorConversion::Yuv(SimdRange::Full, YuvStandardMatrix::Bt601)
    );
    assert_eq!(
        color_params(Rav1dMatrix::BT470BG, Rav1dRange::Limited)?,
        ColorConversion::Yuv(SimdRange::Limited, YuvStandardMatrix::Bt601)
    );
    assert_eq!(
        color_params(Rav1dMatrix::FCC, Rav1dRange::Full)?,
        ColorConversion::Yuv(SimdRange::Full, YuvStandardMatrix::Fcc)
    );
    assert_eq!(
        color_params(Rav1dMatrix::BT2020NCL, Rav1dRange::Full)?,
        ColorConversion::Yuv(SimdRange::Full, YuvStandardMatrix::Bt2020)
    );
    for matrix in [
        Rav1dMatrix::Reserved,
        Rav1dMatrix::YCgCo,
        Rav1dMatrix::BT2020CL,
        Rav1dMatrix::SMPTE2085,
        Rav1dMatrix::ChromaDerivedNCL,
        Rav1dMatrix::ChromaDerivedCL,
        Rav1dMatrix::ICtCp,
    ] {
        assert!(
            color_params(matrix, Rav1dRange::Full).is_err(),
            "unsupported matrix {matrix:?} must not fall back to BT.601"
        );
    }
    Ok(())
}

/// A stack of narrow frames must drain rav1e packets between submissions;
/// every frame must still come out exactly once and in input order. The order
/// is encoded as five high-contrast bits (0 vs 255) so an adjacent swap cannot
/// hide inside lossy-decode noise as a narrow level sequence could.
#[test]
fn avif_many_narrow_frames_keep_packet_order() -> Result<(), PipelineError> {
    let path = temp_path("many-narrow-frames");
    let count = 24_u32;
    // 2x2 blocks at fixed positions encode one bit each; the rest is mid-grey.
    let bit_blocks: [(usize, usize); 5] = [(0, 0), (0, 2), (0, 4), (0, 6), (2, 0)];
    let frames: Vec<Vec<u8>> = (0..count)
        .map(|index| {
            let mut pixels = vec![128_u8; 8 * 8 * 3];
            for (bit, &(row, col)) in bit_blocks.iter().enumerate() {
                let value = if (index >> bit) & 1 == 1 { 255 } else { 0 };
                for dy in 0..2 {
                    for dx in 0..2 {
                        let offset = ((row + dy) * 8 + (col + dx)) * 3;
                        if let Some(pixel) = pixels.get_mut(offset..offset + 3) {
                            pixel.copy_from_slice(&[value, value, value]);
                        }
                    }
                }
            }
            pixels
        })
        .collect();
    {
        let file = rw(&path)?;
        let produced = encode_avif_animation_stream(
            VideoQuality::new(95).map_err(|_| PipelineError::EncodeFailed {
                path: path.clone(),
                reason: "bad quality".to_owned(),
            })?,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |sink| {
                for (index, pixels) in frames.iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 8,
                            height: 8,
                            pts_us: test_pts_us(index),
                            duration_us: 100_000,
                            channels: 3,
                        },
                        pixels,
                    )?;
                }
                Ok(())
            },
        )?;
        assert_eq!(produced, u64::from(count));
    }
    let media = demux_avif_metadata(&path)?;
    assert_eq!(media.packets.len(), frames.len());
    let mut seen = Vec::new();
    decode_avif_frames_streaming_rgb(&path, |info, rgb| {
        assert_eq!((info.width, info.height), (8, 8));
        let mut index = 0_u32;
        for (bit, &(row, col)) in bit_blocks.iter().enumerate() {
            let mut sum = 0_u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let offset = ((row + dy) * 8 + (col + dx)) * 3;
                    sum += rgb.get(offset).copied().map_or(0_u32, u32::from);
                }
            }
            if sum >= 512 {
                index |= 1_u32 << bit;
            }
        }
        seen.push(index);
        Ok(())
    })?;
    let expected: Vec<u32> = (0..count).collect();
    assert_eq!(seen, expected, "drained AVIF frames left the input order");
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

/// Regression: per-frame RGB-to-YUV scratch is freed after conversion. The old
/// code charged a fresh scratch set for every frame without releasing it, so a
/// sequence crossed `ANIM_MEMORY_LIMIT` even though only one scratch set is
/// live at a time. Start the shared budget just below the cap with tiny frames
/// so the accounting path is exercised without encoding megapixel images.
#[test]
fn avif_frames_release_scratch_charge() -> Result<(), PipelineError> {
    let path = temp_path("scratch-charge");
    let frame = vec![64_u8; 8 * 8 * 3];
    let frames = vec![frame.clone(), frame];
    let mut live_bytes = ANIM_MEMORY_LIMIT - 8192;
    let (packets, _header) = encode_av1_sequence(
        &path,
        8,
        8,
        16,
        16,
        252,
        1,
        &frames,
        3,
        false,
        &mut live_bytes,
    )?;
    assert_eq!(packets.len(), 2);
    Ok(())
}
