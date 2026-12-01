use super::{
    AnimFrameInfo, decode_avif_frames_streaming_pixels, decode_avif_frames_streaming_rgb,
    decode_error, demux_avif_metadata, encode_avif_animation_stream,
};
use crate::PipelineError;
use fastconv_domain::{AnimationLoop, VideoQuality};
use std::fs;
use std::fs::File;
use std::num::NonZeroU16;
use std::path::PathBuf;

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
                            pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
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
    assert!(zenavif_parse::AvifParser::from_bytes(&bytes).is_ok());
    assert_eq!(
        crate::isobmff_seq::read_loop_count(&bytes),
        AnimationLoop::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN))
    );
    let still = zenavif::decode(&bytes)
        .map_err(|err| decode_error(&path, format!("primary item not decodable: {err}")))?;
    // rav1e codes at least 16x16; the primary item is decodable at coded size
    // while `meta/ispe` and the animation decoder report the display size.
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
                            pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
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
    let still = zenavif::decode(&bytes)
        .map_err(|err| decode_error(&path, format!("primary item not decodable: {err}")))?;
    assert!(still.width() >= 15 && still.height() >= 17);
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
                            pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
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
    let animation = zenavif::decode_animation(&bytes)
        .map_err(|err| decode_error(&path, format!("zenavif animation: {err}")))?;
    assert_eq!(animation.frames.len(), 3);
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
                            pts_us: i64::from(index) * 100_000,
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
                            pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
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
                            pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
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
