use super::{
    ANIM_MEMORY_LIMIT, AnimFrameInfo, AnimPixelMode, decode_heic_frames_streaming_pixels,
    decode_heic_frames_streaming_rgb, demux_heic_metadata, displayed_dimensions,
    encode_heic_animation_stream, first_pass_presentation, heic_streaming_impl,
};
use crate::PipelineError;
use fastconv_domain::{AnimationLoop, VideoQuality};
use heifer::EncodeOptions;
use heifer::heifer_isobmff::track::parse_tracks;
use std::fs;
use std::fs::File;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "fastconv-heic-anim-{}-{name}.heic",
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
fn heic_sequence_roundtrip() -> Result<(), PipelineError> {
    let path = temp_path("roundtrip");
    let count = 3_u32;
    {
        let file = rw(&path)?;
        let produced = encode_heic_animation_stream(
            VideoQuality::DEFAULT,
            2,
            AnimationLoop::Times(NonZeroU16::new(3).unwrap_or(NonZeroU16::MIN)),
            &file,
            u64::MAX,
            |sink| {
                for (index, pixels) in frames(32, 24, count, false).into_iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 32,
                            height: 24,
                            pts_us: i64::try_from(index).unwrap_or(0) * 250_000,
                            duration_us: 250_000,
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
    assert_eq!(
        crate::isobmff_seq::read_loop_count(&bytes),
        AnimationLoop::Times(NonZeroU16::new(3).unwrap_or(NonZeroU16::MIN))
    );
    let sequence = heifer::read_sequence(&bytes)
        .map_err(|err| PipelineError::DecodeFailed {
            path: path.clone(),
            reason: format!("invalid HEIC sequence: {err}"),
        })?
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: path.clone(),
            reason: "HEIC sequence not found".to_owned(),
        })?;
    // heifer 0.10 expands the three edit-list plays into presentation frames;
    // fastconv must still decode and demux one frame per stored sample.
    assert_eq!(sequence.frames.len(), count as usize * 3);
    let still = heifer::decode(&bytes).map_err(|err| PipelineError::DecodeFailed {
        path: path.clone(),
        reason: format!("primary item not decodable: {err}"),
    })?;
    assert!(still.width >= 32 && still.height >= 24);
    let mut decoded = 0_usize;
    decode_heic_frames_streaming_rgb(&path, |info, rgb| {
        assert_eq!((info.width, info.height), (32, 24));
        assert_eq!(rgb.len(), 32 * 24 * 3);
        decoded += 1;
        Ok(())
    })?;
    assert_eq!(decoded, count as usize);
    let media = demux_heic_metadata(&path)?;
    assert_eq!(media.packets.len(), count as usize);
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn heic_sequence_odd_dimensions_and_alpha() -> Result<(), PipelineError> {
    let path = temp_path("odd-alpha");
    {
        let file = rw(&path)?;
        encode_heic_animation_stream(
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
                            pts_us: i64::try_from(index).unwrap_or(0) * 120_000,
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
    let still = heifer::decode(&bytes).map_err(|err| PipelineError::DecodeFailed {
        path: path.clone(),
        reason: format!("primary item not decodable: {err}"),
    })?;
    assert!(still.width >= 15 && still.height >= 17);
    let mut decoded = 0_usize;
    decode_heic_frames_streaming_pixels(&path, |info, pixels| {
        assert_eq!((info.width, info.height), (15, 17));
        assert_eq!(info.channels, 4);
        assert_eq!(pixels.len(), 15 * 17 * 4);
        decoded += 1;
        Ok(())
    })?;
    assert_eq!(decoded, 2);
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn heic_variable_delays_and_still_rejection() -> Result<(), PipelineError> {
    let path = temp_path("variable-delays");
    let delays = [50_000_u64, 200_000, 100_000];
    {
        let file = rw(&path)?;
        encode_heic_animation_stream(
            VideoQuality::DEFAULT,
            1,
            AnimationLoop::Infinite,
            &file,
            u64::MAX,
            |sink| {
                for (index, &duration_us) in delays.iter().enumerate() {
                    sink(
                        AnimFrameInfo {
                            width: 32,
                            height: 32,
                            pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
                            duration_us,
                            channels: 3,
                        },
                        &vec![64_u8; 32 * 32 * 3],
                    )?;
                }
                Ok(())
            },
        )?;
    }
    let media = demux_heic_metadata(&path)?;
    let actual: Vec<u64> = media.packets.iter().map(|packet| packet.duration).collect();
    assert_eq!(actual, delays);
    let bytes = fs::read(&path).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    assert!(
        crate::heic::decode_heic_slice_into(
            &path,
            &bytes,
            crate::decode::DecodeTargetHint::Native,
            &mut Vec::new()
        )
        .is_err(),
        "the still-image decoder must reject an animation"
    );
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

#[test]
fn heic_rejects_empty_and_malformed() -> Result<(), PipelineError> {
    let path = temp_path("empty");
    {
        let file = rw(&path)?;
        assert!(
            encode_heic_animation_stream(
                VideoQuality::DEFAULT,
                1,
                AnimationLoop::Infinite,
                &file,
                u64::MAX,
                |_sink| Ok(()),
            )
            .is_err()
        );
    }
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })?;
    let bad = temp_path("malformed");
    fs::write(&bad, b"not a heic").map_err(|source| PipelineError::Io {
        path: bad.clone(),
        source,
    })?;
    assert!(decode_heic_frames_streaming_rgb(&bad, |_info, _pixels| Ok(())).is_err());
    assert!(demux_heic_metadata(&bad).is_err());
    fs::remove_file(&bad).map_err(|source| PipelineError::Io { path: bad, source })
}

fn decode_native<F>(path: &Path, on_frame: F) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    heic_streaming_impl(path, AnimPixelMode::Native, ANIM_MEMORY_LIMIT, on_frame)
}

fn collect_frames(
    path: &Path,
    mode: AnimPixelMode,
) -> Result<Vec<(AnimFrameInfo, Vec<u8>)>, PipelineError> {
    let mut seen = Vec::new();
    heic_streaming_impl(path, mode, ANIM_MEMORY_LIMIT, |info, pixels| {
        seen.push((info, pixels.to_vec()));
        Ok(())
    })?;
    Ok(seen)
}

/// Builds solid-colour frames; `alphas` is empty for RGB frames and holds one
/// alpha value per frame for RGBA frames.
fn solid_frames(width: u32, height: u32, colors: &[[u8; 3]], alphas: &[u8]) -> Vec<Vec<u8>> {
    let pixels = usize::try_from(width).unwrap_or(0) * usize::try_from(height).unwrap_or(0);
    let channels = if alphas.is_empty() { 3_usize } else { 4 };
    colors
        .iter()
        .enumerate()
        .map(|(index, color)| {
            let mut frame = Vec::with_capacity(pixels.saturating_mul(channels));
            for _ in 0..pixels {
                frame.extend_from_slice(color);
                if let Some(&alpha) = alphas.get(index) {
                    frame.push(alpha);
                }
            }
            frame
        })
        .collect()
}

fn encode_frames(
    path: &Path,
    width: u32,
    height: u32,
    frames: Vec<Vec<u8>>,
    channels: u8,
) -> Result<(), PipelineError> {
    let quality = VideoQuality::new(100).map_err(|_| PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: "invalid quality".to_owned(),
    })?;
    let file = rw(path)?;
    encode_heic_animation_stream(
        quality,
        1,
        AnimationLoop::Infinite,
        &file,
        u64::MAX,
        |sink| {
            for (index, pixels) in frames.into_iter().enumerate() {
                sink(
                    AnimFrameInfo {
                        width,
                        height,
                        pts_us: i64::try_from(index).unwrap_or(0) * 100_000,
                        duration_us: 100_000,
                        channels,
                    },
                    &pixels,
                )?;
            }
            Ok(())
        },
    )?;
    Ok(())
}

fn assert_solid_colour(pixels: &[u8], expected: [u8; 3], tolerance: u8) {
    let rgb = [pixels[0], pixels[1], pixels[2]];
    for (&got, &want) in rgb.iter().zip(expected.iter()) {
        assert!(
            got.abs_diff(want) <= tolerance,
            "HEIC colour diverged: {rgb:?} vs {expected:?}"
        );
    }
    let hi = rgb.into_iter().max().unwrap_or(0);
    let lo = rgb.into_iter().min().unwrap_or(0);
    assert!(
        hi.saturating_sub(lo) >= 100,
        "HEIC decoded colour must not be grey: {rgb:?}"
    );
}

fn assert_solid_alpha(pixels: &[u8], expected: u8, tolerance: u8) {
    let alpha = pixels[3];
    assert!(
        alpha.abs_diff(expected) <= tolerance,
        "HEIC alpha diverged: {alpha} vs {expected}"
    );
    assert!(alpha < 250, "HEIC alpha must survive as transparency");
}

/// Regression for the `fastconv frames` / `fastconv video` path: an opaque HEIC
/// sequence must be reported AND stored as packed RGB in `Native` mode, not as
/// RGBA with the alpha byte read from the wrong pixels (which looked grey).
#[test]
fn heic_opaque_colour_fidelity_all_pixel_modes() -> Result<(), PipelineError> {
    let path = temp_path("opaque-colour");
    let colors = [
        [220_u8, 30, 30],
        [20, 200, 40],
        [30, 40, 220],
        [230, 220, 30],
    ];
    encode_frames(&path, 32, 32, solid_frames(32, 32, &colors, &[]), 3)?;

    let native = collect_frames(&path, AnimPixelMode::Native)?;
    assert_eq!(native.len(), colors.len());
    for ((info, pixels), expected) in native.iter().zip(colors.iter()) {
        assert_eq!((info.width, info.height), (32, 32));
        assert_eq!(
            info.channels, 3,
            "opaque Native HEIC must report packed RGB"
        );
        assert_eq!(pixels.len(), 32 * 32 * 3);
        assert_solid_colour(pixels, *expected, 20);
    }

    let flat = collect_frames(&path, AnimPixelMode::FlattenedRgb)?;
    assert_eq!(flat.len(), colors.len());
    for ((info, pixels), expected) in flat.iter().zip(colors.iter()) {
        assert_eq!(info.channels, 3);
        assert_eq!(pixels.len(), 32 * 32 * 3);
        assert_solid_colour(pixels, *expected, 20);
    }

    let rgba = collect_frames(&path, AnimPixelMode::AlwaysRgba)?;
    assert_eq!(rgba.len(), colors.len());
    for ((info, pixels), expected) in rgba.iter().zip(colors.iter()) {
        assert_eq!(info.channels, 4);
        assert_eq!(pixels.len(), 32 * 32 * 4);
        assert_solid_colour(pixels, *expected, 20);
        assert_eq!(pixels[3], 255, "opaque HEIC alpha must be fully opaque");
    }
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

/// The same three modes with a real auxiliary alpha track: `Native` and
/// `AlwaysRgba` must keep both the colour and the alpha samples.
#[test]
fn heic_alpha_colour_fidelity_all_pixel_modes() -> Result<(), PipelineError> {
    let path = temp_path("alpha-colour");
    let colors = [[220_u8, 30, 30], [20, 200, 40]];
    let alphas = [64_u8, 192];
    encode_frames(&path, 32, 32, solid_frames(32, 32, &colors, &alphas), 4)?;

    let native = collect_frames(&path, AnimPixelMode::Native)?;
    assert_eq!(native.len(), colors.len());
    for ((info, pixels), (color, alpha)) in native.iter().zip(colors.iter().zip(alphas.iter())) {
        assert_eq!(info.channels, 4, "alpha Native HEIC must report RGBA");
        assert_eq!(pixels.len(), 32 * 32 * 4);
        assert_solid_colour(pixels, *color, 20);
        assert_solid_alpha(pixels, *alpha, 24);
    }

    let flat = collect_frames(&path, AnimPixelMode::FlattenedRgb)?;
    assert_eq!(flat.len(), colors.len());
    for ((info, pixels), color) in flat.iter().zip(colors.iter()) {
        assert_eq!(info.channels, 3);
        assert_eq!(pixels.len(), 32 * 32 * 3);
        assert_solid_colour(pixels, *color, 20);
    }

    let rgba = collect_frames(&path, AnimPixelMode::AlwaysRgba)?;
    assert_eq!(rgba.len(), colors.len());
    for ((info, pixels), (color, alpha)) in rgba.iter().zip(colors.iter().zip(alphas.iter())) {
        assert_eq!(info.channels, 4);
        assert_eq!(pixels.len(), 32 * 32 * 4);
        assert_solid_colour(pixels, *color, 20);
        assert_solid_alpha(pixels, *alpha, 24);
    }
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

/// A one-frame HEIC still takes the 8-bit fallback path; `Native` must report
/// 3 channels for an opaque still and keep the source colour.
#[test]
fn heic_still_native_colour_fidelity() -> Result<(), PipelineError> {
    let path = temp_path("still-native-colour");
    let (width, height) = (32_u32, 24_u32);
    let color = [230_u8, 220, 30];
    let frames = solid_frames(width, height, &[color], &[]);
    let pixels = frames.first().ok_or_else(|| PipelineError::DecodeFailed {
        path: path.clone(),
        reason: "no still pixels".to_owned(),
    })?;
    let options = EncodeOptions::new().with_quality(100).with_max_threads(1);
    let encoded = heifer::encode_rgb8(width, height, pixels, &options).map_err(|err| {
        PipelineError::EncodeFailed {
            path: path.clone(),
            reason: format!("HEVC still encoding failed: {err}"),
        }
    })?;
    fs::write(&path, encoded).map_err(|source| PipelineError::Io {
        path: path.clone(),
        source,
    })?;
    assert_eq!(demux_heic_metadata(&path)?.packets.len(), 1);

    decode_native(&path, |info, decoded| {
        assert_eq!((info.width, info.height, info.channels), (width, height, 3));
        assert_eq!(decoded.len(), 32 * 24 * 3);
        assert_solid_colour(decoded, color, 20);
        Ok(())
    })?;
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

/// Encodes a small non-square still. heifer's public encoder has no transform
/// property API, but it always writes an RGB `pixi` full box; the fixture below
/// renames that box in place.
fn heic_still_bytes(width: u32, height: u32, color: [u8; 3]) -> Result<Vec<u8>, PipelineError> {
    let path = Path::new("synthetic-irot.heic");
    let pixels = solid_frames(width, height, &[color], &[]);
    let source = pixels.first().ok_or_else(|| PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: "no still pixels".to_owned(),
    })?;
    let options = EncodeOptions::new().with_max_threads(1);
    heifer::encode_rgb8(width, height, source, &options).map_err(|err| {
        PipelineError::EncodeFailed {
            path: path.to_path_buf(),
            reason: format!("HEVC still encoding failed: {err}"),
        }
    })
}

/// Turns the still's associated `pixi` property into `irot` without touching
/// box lengths or `ipma` associations: a heifer RGB `pixi` box is 16 bytes
/// (header + version/flags + channel count + three 8-bit depths). heifer's
/// `irot` reader takes the first content byte — the former version byte — as
/// the quarter-turn count. This is the same fixture technique used by the
/// `probe` crate's HEIC transform test.
fn patch_pixi_to_irot(bytes: &mut [u8], quarters: u8) -> Result<(), PipelineError> {
    let path = Path::new("synthetic-irot.heic");
    let no_pixi = || PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: "test HEIC has no RGB pixi property".to_owned(),
    };
    let at = bytes
        .windows(4)
        .position(|window| window == b"pixi")
        .ok_or_else(no_pixi)?;
    let size_at = at.checked_sub(4).ok_or_else(no_pixi)?;
    let size = bytes
        .get(size_at..at)
        .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
        .ok_or_else(no_pixi)?;
    // Guard against matching a coincidental byte sequence in coded data.
    if u32::from_be_bytes(size) != 16
        || bytes.get(at + 4..at + 8) != Some(&[0_u8, 0, 0, 0][..])
        || bytes.get(at + 8) != Some(&3)
    {
        return Err(no_pixi());
    }
    bytes[at..at + 4].copy_from_slice(b"irot");
    bytes[at + 4] = quarters & 0x03;
    Ok(())
}

/// `ispe` stores pre-rotation dimensions but `heifer::decode_rgba8` applies
/// `irot`, so a 90°/270° rotate must swap the size the streaming path checks.
#[test]
fn heic_rotated_dimensions_match_decoder_output() -> Result<(), PipelineError> {
    let (width, height) = (4032_u32, 3024_u32);
    assert_eq!(displayed_dimensions(width, height, 0), (width, height));
    assert_eq!(displayed_dimensions(width, height, 1), (height, width));
    assert_eq!(displayed_dimensions(width, height, 2), (width, height));
    assert_eq!(displayed_dimensions(width, height, 3), (height, width));

    // Exercise the real property lookup and decoder with a non-square still:
    // the metadata scan reads `irot` through `primary_rotation_quarters`, while
    // the still decoder applies the same property. `heic_streaming_impl`
    // rejects a mismatch between the two sizes, so both must agree.
    let color = [220_u8, 30, 30];
    let original = heic_still_bytes(64, 48, color)?;
    let path = temp_path("rotated-still");
    let check_dimensions = |bytes: &[u8], expected: (u16, u16)| -> Result<(), PipelineError> {
        fs::write(&path, bytes).map_err(|source| PipelineError::Io {
            path: path.clone(),
            source,
        })?;
        let media = demux_heic_metadata(&path)?;
        assert_eq!(media.packets.len(), 1);
        let track = media
            .tracks
            .first()
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: path.clone(),
                reason: "rotated HEIC still has no video track".to_owned(),
            })?;
        assert_eq!(
            (track.width, track.height),
            (Some(expected.0), Some(expected.1))
        );
        let mut frames = 0_usize;
        decode_native(&path, |info, pixels| {
            assert_eq!(
                (info.width, info.height),
                (u32::from(expected.0), u32::from(expected.1))
            );
            assert_eq!(info.channels, 3);
            assert_eq!(
                pixels.len(),
                usize::from(expected.0) * usize::from(expected.1) * 3
            );
            assert_solid_colour(pixels, color, 20);
            frames += 1;
            Ok(())
        })?;
        assert_eq!(frames, 1);
        Ok(())
    };

    // No transform property: the coded 64x48 size is also the displayed size.
    check_dimensions(&original, (64, 48))?;
    // 90° and 270° rotations are associated with the primary item via `ipma`.
    for quarters in [1_u8, 3] {
        let mut rotated = original.clone();
        patch_pixi_to_irot(&mut rotated, quarters)?;
        check_dimensions(&rotated, (48, 64))?;
    }
    fs::remove_file(&path).map_err(|source| PipelineError::Io { path, source })
}

/// Builds a minimal ISOBMFF file with one `pict` track and a custom edit list,
/// so `parse_tracks` (and thus `first_pass_presentation`) can be exercised
/// without constructing heifer's non-exhaustive `Edit`/`Sample` types directly.
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn build_test_heic(
    timescale: u32,
    width: u32,
    height: u32,
    edits: &[(i64, u64, bool)], // (media_time, duration, dwell)
    sample_durations: &[u32],
    composition_offsets: &[i32],
) -> Vec<u8> {
    let full_box = |kind: &[u8; 4], version: u8, flags: u32, payload: &[u8]| -> Vec<u8> {
        let mut body = Vec::with_capacity(payload.len().saturating_add(4));
        body.push(version);
        body.push(u8::try_from((flags >> 16) & 0xFF).unwrap_or(0));
        body.push(u8::try_from((flags >> 8) & 0xFF).unwrap_or(0));
        body.push(u8::try_from(flags & 0xFF).unwrap_or(0));
        body.extend_from_slice(payload);
        let size = 8_usize.saturating_add(body.len());
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(&(u32::try_from(size).unwrap_or(u32::MAX)).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&body);
        out
    };
    let box_bytes = |kind: &[u8; 4], payload: &[u8]| -> Vec<u8> {
        let size = 8_usize.saturating_add(payload.len());
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(&(u32::try_from(size).unwrap_or(u32::MAX)).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    };

    let total_duration: u32 = sample_durations.iter().sum();
    let sample_count = sample_durations.len() as u32;
    let repeat = edits.iter().any(|(_, _, r)| *r);

    // mvhd
    let mut mvhd_body = Vec::new();
    mvhd_body.extend_from_slice(&0_u32.to_be_bytes()); // creation
    mvhd_body.extend_from_slice(&0_u32.to_be_bytes()); // modification
    mvhd_body.extend_from_slice(&timescale.to_be_bytes()); // timescale
    mvhd_body.extend_from_slice(&total_duration.to_be_bytes()); // duration

    // tkhd
    let mut tkhd_body = Vec::new();
    tkhd_body.extend_from_slice(&0_u32.to_be_bytes()); // creation
    tkhd_body.extend_from_slice(&0_u32.to_be_bytes()); // modification
    tkhd_body.extend_from_slice(&1_u32.to_be_bytes()); // id
    tkhd_body.extend_from_slice(&0_u32.to_be_bytes()); // reserved
    tkhd_body.extend_from_slice(&total_duration.to_be_bytes()); // duration
    tkhd_body.extend_from_slice(&[0u8; 52]); // reserved, layer, group, volume, reserved, matrix
    tkhd_body.extend_from_slice(&(width << 16).to_be_bytes()); // width
    tkhd_body.extend_from_slice(&(height << 16).to_be_bytes()); // height

    // mdhd
    let mut mdhd_body = Vec::new();
    mdhd_body.extend_from_slice(&0_u32.to_be_bytes()); // creation
    mdhd_body.extend_from_slice(&0_u32.to_be_bytes()); // modification
    mdhd_body.extend_from_slice(&timescale.to_be_bytes()); // timescale

    // elst
    let mut elst_body = Vec::new();
    elst_body.extend_from_slice(&(edits.len() as u32).to_be_bytes()); // entry count
    for &(media_time, duration, dwell) in edits {
        elst_body.extend_from_slice(&u32::try_from(duration).unwrap_or(u32::MAX).to_be_bytes());
        elst_body.extend_from_slice(
            &u32::try_from(media_time).unwrap_or(u32::MAX).to_be_bytes(), // i64 as u32 bits
        );
        let rate = u16::from(!dwell);
        elst_body.extend_from_slice(&rate.to_be_bytes());
        elst_body.extend_from_slice(&0_u16.to_be_bytes());
    }

    // hdlr
    let mut hdlr_body = Vec::new();
    hdlr_body.extend_from_slice(&0_u32.to_be_bytes()); // pre_defined
    hdlr_body.extend_from_slice(b"pict");

    // stsd: one hvc1 entry with exactly 78 bytes of visual sample entry,
    // so `entry.content.get(78..)` is empty and `child()` finds no hvcc/auxi.
    let hvc1_entry = [0u8; 78];
    let stsd_entries = box_bytes(b"hvc1", &hvc1_entry);
    let mut stsd_body = Vec::new();
    stsd_body.extend_from_slice(&1_u32.to_be_bytes()); // entry count
    stsd_body.extend_from_slice(&stsd_entries);

    // stsz
    let mut stsz_body = Vec::new();
    stsz_body.extend_from_slice(&0_u32.to_be_bytes()); // uniform = 0
    stsz_body.extend_from_slice(&sample_count.to_be_bytes()); // sample count
    for _ in 0..sample_count {
        stsz_body.extend_from_slice(&100_u32.to_be_bytes());
    }

    // stco
    let mut stco_body = Vec::new();
    stco_body.extend_from_slice(&1_u32.to_be_bytes()); // count
    stco_body.extend_from_slice(&0_u32.to_be_bytes()); // offset

    // stsc
    let mut stsc_body = Vec::new();
    stsc_body.extend_from_slice(&1_u32.to_be_bytes()); // count
    stsc_body.extend_from_slice(&1_u32.to_be_bytes()); // first chunk
    stsc_body.extend_from_slice(&sample_count.to_be_bytes()); // samples per chunk
    stsc_body.extend_from_slice(&1_u32.to_be_bytes()); // sample description index

    // stts
    let mut stts_body = Vec::new();
    stts_body.extend_from_slice(&1_u32.to_be_bytes()); // count
    stts_body.extend_from_slice(&sample_count.to_be_bytes()); // run
    stts_body.extend_from_slice(&sample_durations[0].to_be_bytes()); // delta

    // ctts
    let mut ctts_body = Vec::new();
    ctts_body.extend_from_slice(&1_u32.to_be_bytes()); // count
    ctts_body.extend_from_slice(&sample_count.to_be_bytes()); // run
    for &off in composition_offsets {
        ctts_body.extend_from_slice(&off.to_be_bytes());
    }

    // stss: all sync samples
    let mut stss_body = Vec::new();
    stss_body.extend_from_slice(&sample_count.to_be_bytes()); // count
    for i in 0..sample_count {
        stss_body.extend_from_slice(&(i + 1).to_be_bytes());
    }

    let stbl = box_bytes(
        b"stbl",
        &[
            full_box(b"stsd", 0, 0, &stsd_body),
            full_box(b"stsz", 0, 0, &stsz_body),
            full_box(b"stco", 0, 0, &stco_body),
            full_box(b"stsc", 0, 0, &stsc_body),
            full_box(b"stts", 0, 0, &stts_body),
            full_box(b"ctts", 0, 0, &ctts_body),
            full_box(b"stss", 0, 0, &stss_body),
        ]
        .concat(),
    );
    let mut mdia = Vec::new();
    mdia.extend_from_slice(&full_box(b"mdhd", 0, 0, &mdhd_body));
    mdia.extend_from_slice(&full_box(b"hdlr", 0, 0, &hdlr_body));
    mdia.extend_from_slice(&box_bytes(b"minf", &stbl));

    let mut trak = Vec::new();
    trak.extend_from_slice(&full_box(b"tkhd", 0, 0, &tkhd_body));
    if !edits.is_empty() {
        // heifer looks for `edts` as a direct child of `trak`, not inside `mdia`.
        trak.extend_from_slice(&box_bytes(
            b"edts",
            &full_box(b"elst", 0, u32::from(repeat), &elst_body),
        ));
    }
    trak.extend_from_slice(&box_bytes(b"mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend_from_slice(&full_box(b"mvhd", 0, 0, &mvhd_body));
    moov.extend_from_slice(&box_bytes(b"trak", &trak));

    box_bytes(b"moov", &moov)
}

/// C029-style: one pass presents [0, 1, 0, 1, 2, 3]; duplicates within the
/// pass must be kept, not cut at the first repeated sample.
#[test]
fn first_pass_keeps_duplicates_within_pass() -> Result<(), PipelineError> {
    let bytes = build_test_heic(
        100,
        32,
        32,
        &[
            (0, 1, false),
            (1, 1, false),
            (0, 1, false),
            (1, 1, false),
            (2, 1, false),
            (3, 1, false),
        ],
        &[1, 1, 1, 1],
        &[0, 1, 2, 3],
    );
    let tracks = parse_tracks(&bytes).map_err(|err| PipelineError::DecodeFailed {
        path: PathBuf::from("test"),
        reason: err.to_string(),
    })?;
    let track = tracks
        .into_iter()
        .next()
        .ok_or(PipelineError::DecodeFailed {
            path: PathBuf::from("test"),
            reason: "no track".to_string(),
        })?;
    let pass = first_pass_presentation(&track);
    let indices: Vec<usize> = pass.iter().map(|(i, _)| *i).collect();
    assert_eq!(indices, vec![0, 1, 0, 1, 2, 3]);
    Ok(())
}

/// A leading empty edit is start delay, not part of the first play's duration.
#[test]
fn first_pass_leading_empty_edit_is_start_delay() -> Result<(), PipelineError> {
    let bytes = build_test_heic(
        100,
        32,
        32,
        &[(-1, 1, false), (0, 1, false), (1, 1, false), (2, 1, false)],
        &[1, 1, 1],
        &[0, 1, 2],
    );
    let tracks = parse_tracks(&bytes).map_err(|err| PipelineError::DecodeFailed {
        path: PathBuf::from("test"),
        reason: err.to_string(),
    })?;
    let track = tracks
        .into_iter()
        .next()
        .ok_or(PipelineError::DecodeFailed {
            path: PathBuf::from("test"),
            reason: "no track".to_string(),
        })?;
    let pass = first_pass_presentation(&track);
    let indices: Vec<usize> = pass.iter().map(|(i, _)| *i).collect();
    assert_eq!(indices, vec![0, 1, 2]);
    let total_ticks: u64 = pass.iter().map(|(_, t)| t).sum();
    assert_eq!(total_ticks, 3);
    Ok(())
}

/// A non-repeating list that dwells on A then plays A,B,C yields [A,A,B,C].
#[test]
fn first_pass_dwell_then_sequence() -> Result<(), PipelineError> {
    let bytes = build_test_heic(
        100,
        32,
        32,
        &[(0, 1, true), (0, 1, false), (1, 1, false), (2, 1, false)],
        &[1, 1, 1],
        &[0, 1, 2],
    );
    let tracks = parse_tracks(&bytes).map_err(|err| PipelineError::DecodeFailed {
        path: PathBuf::from("test"),
        reason: err.to_string(),
    })?;
    let track = tracks
        .into_iter()
        .next()
        .ok_or(PipelineError::DecodeFailed {
            path: PathBuf::from("test"),
            reason: "no track".to_string(),
        })?;
    let pass = first_pass_presentation(&track);
    let indices: Vec<usize> = pass.iter().map(|(i, _)| *i).collect();
    assert_eq!(indices, vec![0, 0, 1, 2]);
    Ok(())
}

/// Without an edit list, all samples are shown in display order.
#[test]
fn first_pass_no_edit_shows_all_samples() -> Result<(), PipelineError> {
    let bytes = build_test_heic(100, 32, 32, &[], &[1, 1, 1], &[0, 1, 2]);
    let tracks = parse_tracks(&bytes).map_err(|err| PipelineError::DecodeFailed {
        path: PathBuf::from("test"),
        reason: err.to_string(),
    })?;
    let track = tracks
        .into_iter()
        .next()
        .ok_or(PipelineError::DecodeFailed {
            path: PathBuf::from("test"),
            reason: "no track".to_string(),
        })?;
    let pass = first_pass_presentation(&track);
    let indices: Vec<usize> = pass.iter().map(|(i, _)| *i).collect();
    assert_eq!(indices, vec![0, 1, 2]);
    Ok(())
}
