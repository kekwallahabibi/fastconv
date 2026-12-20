//! Streaming decode and encode of animated HEIC/HEIF (`msf1`/`hevc`)
//! image sequences via `heifer`.
//!
//! Decoding uses one `SequenceFrames` iterator (single decoder thread) and a
//! reusable RGB/RGBA output buffer. Encoding uses one HEVC `SequenceEncoder`
//! for colour and a monochrome one for alpha, producing length-prefixed NAL
//! samples that the shared ISOBMFF muxer writes alongside the primary still.

#[cfg(feature = "img-heic-enc")]
use std::fs::File;
use std::ops::ControlFlow;
use std::path::Path;

use fastconv_domain::VideoCodec;
#[cfg(feature = "img-heic-enc")]
use fastconv_domain::{AnimationLoop, ResourceBudget, VideoQuality};
#[cfg(feature = "img-heic-enc")]
use fc_yuv::{
    BufferStoreMut, YuvConversionMode, YuvPlanarImageMut, YuvRange, YuvStandardMatrix,
    rgb_to_yuv420, rgba_to_yuv420,
};
#[cfg(feature = "img-heic-enc")]
use heifer::heifer_hevc_enc::encoder::{
    ChromaFormat, CodingOptions, EncoderConfig, Planes16, SequenceEncoder, SpeedPreset,
};
use heifer::heifer_isobmff::{HeifFile, boxes::Property};

use crate::PipelineError;
use crate::isobmff_seq::primary_dimensions;
#[cfg(feature = "img-heic-enc")]
use crate::isobmff_seq::{
    HevcConfigData, ImageSequence, SeqCodecConfig, SeqSample, write_image_sequence,
};
use crate::video_anim::{
    ANIM_MEMORY_LIMIT, AnimFrameInfo, AnimPixelMode, FRAMES_EARLY_STOP, MAX_ANIM_FRAMES,
    animation_media, byte_len, even_dim, read_bounded_animation_file, rgb_to_rgba, rgba_to_rgb,
    write_pixels_nv12,
};
#[cfg(test)]
use crate::video_codecs::Yuv420Frame;
use crate::video_container::ContainerMedia;

fn decode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::DecodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

#[cfg(feature = "img-heic-enc")]
fn encode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn decode_options() -> heifer::Options {
    heifer::Options::new()
        .with_max_threads(1)
        .with_max_pixels(128 * 1024 * 1024)
}

/// `ispe` stores the pre-rotation size, while heifer applies `irot` on decode.
/// A net odd number of 90° quarter-turns therefore swaps the displayed
/// width and height.
fn displayed_dimensions(width: u32, height: u32, irot_quarters: u8) -> (u32, u32) {
    if irot_quarters % 2 == 1 {
        (height, width)
    } else {
        (width, height)
    }
}

/// Net `irot` quarter-turns associated with the primary item. Returns 0 when
/// the container cannot be parsed; the caller then sees the raw `ispe` size.
fn primary_rotation_quarters(bytes: &[u8]) -> u8 {
    let Ok(file) = HeifFile::parse(bytes) else {
        return 0;
    };
    let Ok(properties) = file.item_properties(file.primary_id) else {
        return 0;
    };
    let quarters = properties.fold(0_u64, |total, property| match property {
        Property::Rotation(q) => total.saturating_add(u64::from(*q)),
        _ => total,
    });
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the remainder modulo 4 is provably in 0..=3"
    )]
    let result = (quarters % 4) as u8;
    result
}

/// Displayed (post-rotation) dimensions of the primary still image.
fn primary_display_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let (width, height) = primary_dimensions(bytes)?;
    Some(displayed_dimensions(
        width,
        height,
        primary_rotation_quarters(bytes),
    ))
}

/// Frame-delay conversion shared by the metadata scan and the frame decoder.
fn duration_us(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 100_000;
    }
    let millis = (seconds * 1_000_000.0).round();
    if !millis.is_finite() || millis < 1.0 {
        100_000
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "millis is finite, positive and already rounded to a non-negative integer"
        )]
        let result = millis as u64;
        result.max(1)
    }
}

/// One pass through the edit list: the frames heifer presents in a single play,
/// including duplicates within the pass (e.g. a C029-style [0,1,0,1,2,3]). This
/// is the same order `decode_sequence*()` decodes, so timing and images stay
/// paired. A leading empty edit is start delay, not part of the first play's
/// duration; an empty edit with nothing shown before it contributes nothing.
fn first_pass_presentation(track: &heifer::heifer_isobmff::track::Track) -> Vec<(usize, u64)> {
    let times = track.composition_times();
    let order = track.display_order();
    let spans: Vec<(usize, i64, i64)> = order
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let start = times[i];
            let end = order.get(k + 1).map_or_else(
                || start.saturating_add(i64::from(track.samples[i].duration)),
                |&next| times[next],
            );
            (i, start, end)
        })
        .collect();
    let mut out: Vec<(usize, u64)> = Vec::new();
    for edit in &track.edits {
        if edit.media_time < 0 {
            // Empty edit: holds the previous frame, or is a leading start delay.
            if let Some(last) = out.last_mut() {
                last.1 = last.1.saturating_add(edit.duration);
            }
            continue;
        }
        let start = edit.media_time;
        let first = spans.partition_point(|&(_, _, e)| e <= start);
        if edit.dwell {
            if let Some(&(i, ..)) = spans[first..]
                .iter()
                .find(|&&(_, s, e)| s <= start && start < e)
            {
                out.push((i, edit.duration));
            }
            continue;
        }
        let end = start.saturating_add(i64::try_from(edit.duration).unwrap_or(i64::MAX));
        for &(i, s, e) in &spans[first..] {
            if s >= end {
                break;
            }
            let (from, to) = (s.max(start), e.min(end));
            if from < to {
                out.push((i, from.abs_diff(to)));
            }
        }
    }
    if out.is_empty() {
        // No edit, or none that selects a picture: show the media as it is.
        out = spans
            .iter()
            .map(|&(i, s, e)| (i, s.abs_diff(e.max(s))))
            .collect();
    }
    out
}

/// One-pass HEIC sequence metadata: canvas, track id and per-frame durations.
///
/// heifer 0.10's `read_sequence()` expands finite edit-list repeats before
/// returning. Derive the metadata directly from the parsed track so the frame
/// ceiling is checked before any repeat-aware sequence API is used. `first_pass_presentation`
/// is heifer's edit-aware order for a single play — the same order in which
/// `decode_sequence*()` yields images — so keeping its first pass both matches
/// decoded frame timing and preserves the pre-0.10 "one frame per stored sample"
/// rule; the loop count stays in `AnimationMeta`.
fn one_pass_sequence(
    bytes: &[u8],
    path: &Path,
) -> Result<Option<(u32, u32, Vec<u64>)>, PipelineError> {
    let tracks = heifer::heifer_isobmff::track::parse_tracks(bytes)
        .map_err(|err| decode_error(path, format!("invalid HEIC sequence track: {err}")))?;
    let Some(track) = tracks.into_iter().find(|track| {
        matches!(&track.handler.0, b"pict" | b"vide")
            && !track
                .references
                .iter()
                .any(|(kind, _)| matches!(&kind.0, b"thmb" | b"auxl"))
    }) else {
        return Ok(None);
    };
    if track.width == 0 || track.height == 0 {
        return Err(decode_error(path, "HEIC canvas has a zero width or height"));
    }
    let scale = f64::from(track.timescale.max(1));
    let mut durations = Vec::new();
    for (_, ticks) in first_pass_presentation(&track) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "edit-list tick counts fit in f64's 53-bit mantissa at practical timescales"
        )]
        let seconds = ticks as f64 / scale;
        durations.push(duration_us(seconds));
    }
    if durations.is_empty() {
        return Err(decode_error(
            path,
            "HEIC sequence has no displayable frames",
        ));
    }
    if durations.len() > MAX_ANIM_FRAMES {
        return Err(decode_error(
            path,
            "HEIC sequence declares too many frames to buffer safely",
        ));
    }
    Ok(Some((track.width, track.height, durations)))
}

/// Lightweight metadata scan, without decoding any pixels.
pub(crate) fn demux_heic_metadata(path: &Path) -> Result<ContainerMedia, PipelineError> {
    let bytes = read_bounded_animation_file(path, ANIM_MEMORY_LIMIT)?;
    if let Some((width, height, durations)) = one_pass_sequence(&bytes, path)? {
        Ok(animation_media(width, height, VideoCodec::Heic, &durations))
    } else {
        let (width, height) = primary_display_dimensions(&bytes)
            .ok_or_else(|| decode_error(path, "still HEIC has no readable image dimensions"))?;
        Ok(animation_media(
            width,
            height,
            VideoCodec::Heic,
            &[100_000_u64],
        ))
    }
}

fn downshift(value: u16, bit_depth: u8) -> u8 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the shifted sample is provably <= 255 after downshifting to 8 bits"
    )]
    let result = (value >> bit_depth.saturating_sub(8)) as u8;
    result
}

/// Copies one heifer RGBA image into a tightly packed destination, converting
/// the channel count only when the caller asks for flattened RGB. Sequence
/// frames arrive as 16-bit samples; still frames arrive as 8-bit samples.
fn copy_image_u16(
    path: &Path,
    image: &heifer::Image<u16>,
    mode: AnimPixelMode,
    out: &mut Vec<u8>,
) -> Result<u8, PipelineError> {
    let width = usize::try_from(image.width)
        .map_err(|_| decode_error(path, "HEIC width overflows usize"))?;
    let height = usize::try_from(image.height)
        .map_err(|_| decode_error(path, "HEIC height overflows usize"))?;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| decode_error(path, "HEIC pixel buffer size overflow"))?;
    if image.data.len() != expected {
        return Err(decode_error(
            path,
            "HEIC decoder produced a short RGBA buffer",
        ));
    }
    let channels = match mode {
        AnimPixelMode::FlattenedRgb => 3_usize,
        AnimPixelMode::AlwaysRgba => 4,
        AnimPixelMode::Native => {
            if image.has_alpha {
                4
            } else {
                3
            }
        }
    };
    prepare_output(path, image.width, image.height, channels, out)?;
    for index in 0..expected / 4 {
        let src = &image.data[index * 4..index * 4 + 4];
        let dst = &mut out[index * channels..index * channels + channels];
        dst[0] = downshift(src[0], image.bit_depth);
        dst[1] = downshift(src[1], image.bit_depth);
        dst[2] = downshift(src[2], image.bit_depth);
        if channels == 4 {
            dst[3] = downshift(src[3], image.bit_depth);
        }
    }
    u8::try_from(channels).map_err(|_| decode_error(path, "HEIC channel count overflow"))
}

fn copy_image_u8(
    path: &Path,
    image: &heifer::Image<u8>,
    mode: AnimPixelMode,
    out: &mut Vec<u8>,
) -> Result<u8, PipelineError> {
    let width = usize::try_from(image.width)
        .map_err(|_| decode_error(path, "HEIC width overflows usize"))?;
    let height = usize::try_from(image.height)
        .map_err(|_| decode_error(path, "HEIC height overflows usize"))?;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| decode_error(path, "HEIC pixel buffer size overflow"))?;
    if image.data.len() != expected {
        return Err(decode_error(
            path,
            "HEIC decoder produced a short RGBA buffer",
        ));
    }
    let channels = match mode {
        AnimPixelMode::FlattenedRgb => 3_usize,
        AnimPixelMode::AlwaysRgba => 4,
        AnimPixelMode::Native => {
            if image.has_alpha {
                4
            } else {
                3
            }
        }
    };
    prepare_output(path, image.width, image.height, channels, out)?;
    let needed = byte_len(image.width, image.height, channels)?;
    if channels == 4 {
        out[..needed].copy_from_slice(&image.data[..needed]);
    } else {
        for (dst, src) in out[..needed]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(image.data.as_chunks::<4>().0)
        {
            dst.copy_from_slice(&src[..3]);
        }
    }
    u8::try_from(channels).map_err(|_| decode_error(path, "HEIC channel count overflow"))
}

fn prepare_output(
    path: &Path,
    width: u32,
    height: u32,
    channels: usize,
    out: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    let needed = byte_len(width, height, channels)?;
    if out.len() < needed {
        out.try_reserve_exact(needed.saturating_sub(out.len()))
            .map_err(|_| decode_error(path, "HEIC frame buffer allocation failed"))?;
        out.resize(needed, 0);
    }
    Ok(())
}

fn emit(
    path: &Path,
    mode: AnimPixelMode,
    info: AnimFrameInfo,
    pixel_buf: &[u8],
    on_frame: &mut impl FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
) -> Result<(), PipelineError> {
    let needed = byte_len(info.width, info.height, usize::from(info.channels))?;
    match mode {
        AnimPixelMode::Native => on_frame(info, &pixel_buf[..needed]),
        AnimPixelMode::AlwaysRgba => {
            if info.channels == 4 {
                on_frame(info, &pixel_buf[..needed])
            } else {
                let rgba = rgb_to_rgba(&pixel_buf[..needed], info.width, info.height)?;
                on_frame(info, &rgba)
            }
        }
        AnimPixelMode::FlattenedRgb => {
            if info.channels == 3 {
                on_frame(info, &pixel_buf[..needed])
            } else {
                let rgb = rgba_to_rgb(&pixel_buf[..needed], 4, info.width, info.height)?;
                on_frame(info, &rgb)
            }
        }
    }
    .map_err(|err| {
        if matches!(err, PipelineError::DecodeFailed { .. }) {
            err
        } else {
            decode_error(path, err.to_string())
        }
    })
}

/// The HEIC streaming state machine: one sequence iterator and one reusable
/// output buffer. Retained-frame memory is bounded by each collector; frames
/// released by the caller are not charged to this per-frame callback.
fn heic_streaming_impl<F>(
    path: &Path,
    mode: AnimPixelMode,
    frame_memory_limit: u64,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    let bytes = read_bounded_animation_file(path, ANIM_MEMORY_LIMIT)?;
    let (width, height, durations, animated) =
        if let Some((width, height, durations)) = one_pass_sequence(&bytes, path)? {
            (width, height, durations, true)
        } else {
            let (width, height) = primary_display_dimensions(&bytes)
                .ok_or_else(|| decode_error(path, "still HEIC has no readable image dimensions"))?;
            (width, height, vec![100_000_u64], false)
        };
    if width == 0 || height == 0 {
        return Err(decode_error(path, "HEIC canvas has a zero width or height"));
    }
    // heifer's RGBA output always has an alpha channel; the public mode decides
    // whether it is exposed to the caller.
    let out_channels = match mode {
        AnimPixelMode::FlattenedRgb => 3_usize,
        AnimPixelMode::AlwaysRgba | AnimPixelMode::Native => 4,
    };
    let needed = byte_len(width, height, out_channels)?;
    if u64::try_from(needed).unwrap_or(u64::MAX) > frame_memory_limit.min(ANIM_MEMORY_LIMIT) {
        return Err(decode_error(path, "HEIC frame exceeds the memory limit"));
    }
    let mut pixel_buf = Vec::new();
    pixel_buf
        .try_reserve_exact(needed)
        .map_err(|_| decode_error(path, "HEIC frame buffer allocation failed"))?;
    pixel_buf.resize(needed, 0);
    let mut pts_us = 0_i64;
    let mut emitted = 0_u64;
    if animated {
        let frames = heifer::decode_sequence_with_options(&bytes, &decode_options())
            .map_err(|err| decode_error(path, format!("HEIC sequence decode failed: {err}")))?;
        // heifer 0.10 yields one image per presentation, including edit-list
        // repeats; keep only the first pass so loop count stays in `AnimationMeta`.
        for (index, image) in frames.take(durations.len()).enumerate() {
            let image = image
                .map_err(|err| decode_error(path, format!("HEIC frame decode failed: {err}")))?;
            if image.width != width || image.height != height {
                return Err(decode_error(
                    path,
                    "HEIC frame dimensions do not match the sequence canvas",
                ));
            }
            // No cumulative charge here: each output frame is released by the
            // caller before the next decode, so only retained frames must be
            // budgeted (done by each collector, e.g. `decode_heic_frames_yuv420`).
            let actual_channels = copy_image_u16(path, &image, mode, &mut pixel_buf)?;
            let duration = durations.get(index).copied().unwrap_or(100_000);
            let info = AnimFrameInfo {
                width,
                height,
                pts_us,
                duration_us: duration,
                channels: actual_channels,
            };
            emit(path, mode, info, &pixel_buf, &mut on_frame)?;
            pts_us = pts_us.saturating_add(i64::try_from(duration).unwrap_or(i64::MAX));
            emitted = emitted.saturating_add(1);
        }
    } else {
        let image = heifer::decode_rgba8(&bytes, &decode_options())
            .map_err(|err| decode_error(path, format!("HEIC still decode failed: {err}")))?;
        if image.width != width || image.height != height {
            return Err(decode_error(
                path,
                "HEIC still dimensions do not match the primary image",
            ));
        }
        let actual_channels = copy_image_u8(path, &image, mode, &mut pixel_buf)?;
        let info = AnimFrameInfo {
            width,
            height,
            pts_us: 0,
            duration_us: 100_000,
            channels: actual_channels,
        };
        emit(path, mode, info, &pixel_buf, &mut on_frame)?;
        emitted = 1;
    }
    if emitted == 0 {
        return Err(decode_error(path, "HEIC decoder produced no frames"));
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
pub(crate) fn decode_heic_frames_streaming_rgb<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    heic_streaming_impl(
        path,
        AnimPixelMode::FlattenedRgb,
        ANIM_MEMORY_LIMIT,
        on_frame,
    )
}

pub(crate) fn decode_heic_frames_streaming_pixels<F>(
    path: &Path,
    on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
{
    heic_streaming_impl(path, AnimPixelMode::AlwaysRgba, ANIM_MEMORY_LIMIT, on_frame)
}

pub(crate) fn decode_heic_frames_streaming_pixels_ctrl<F>(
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
    match heic_streaming_impl(path, AnimPixelMode::Native, limit, wrapped) {
        Ok(()) => Ok(ControlFlow::Continue(())),
        Err(PipelineError::DecodeFailed { reason, .. })
            if stopped && reason == FRAMES_EARLY_STOP =>
        {
            Ok(ControlFlow::Break(()))
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn decode_heic_frames_streaming_nv12<F>(
    path: &Path,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(
        AnimFrameInfo,
        &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    heic_streaming_impl(
        path,
        AnimPixelMode::Native,
        ANIM_MEMORY_LIMIT,
        |info, pixels| {
            let padded_width =
                even_dim(info.width).ok_or_else(|| decode_error(path, "HEIC width overflow"))?;
            let padded_height =
                even_dim(info.height).ok_or_else(|| decode_error(path, "HEIC height overflow"))?;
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
#[cfg(test)]
pub(crate) fn decode_heic_frames_yuv420(
    path: &Path,
    max_decoded_bytes: u64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let mut frames = Vec::new();
    // Only frames still owned by `frames` are charged: the reusable decode
    // buffer is released between callbacks, so it must not count here.
    let mut used = 0_u64;
    heic_streaming_impl(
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
                    "decoded HEIC exceeds the decoded byte budget",
                ));
            }
            frames.push(frame);
            Ok(())
        },
    )?;
    Ok(frames)
}

#[cfg(feature = "img-heic-enc")]
struct EncodedFrame {
    samples: Vec<u8>,
    keyframe: bool,
    config: HevcConfigData,
}

#[cfg(feature = "img-heic-enc")]
fn hevc_config(
    picture: &heifer::heifer_hevc_enc::encoder::EncodedPicture,
    bit_depth: u8,
) -> HevcConfigData {
    HevcConfigData {
        profile_idc: picture.profile_idc,
        level_idc: picture.level_idc,
        chroma_format: picture.chroma_format,
        bit_depth_luma: bit_depth,
        bit_depth_chroma: bit_depth,
        nal_units: picture.parameter_sets.clone(),
    }
}

#[cfg(feature = "img-heic-enc")]
fn prefix_nals(
    path: &Path,
    picture: &heifer::heifer_hevc_enc::encoder::EncodedPicture,
) -> Result<Vec<u8>, PipelineError> {
    let mut size = 0_usize;
    for nal in &picture.slices {
        let nal_size = nal
            .len()
            .checked_add(4)
            .ok_or_else(|| encode_error(path, "HEVC NAL length overflow"))?;
        size = size
            .checked_add(nal_size)
            .ok_or_else(|| encode_error(path, "HEVC NAL total length overflow"))?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| encode_error(path, "HEVC packet allocation failed"))?;
    for nal in &picture.slices {
        let len = u32::try_from(nal.len())
            .map_err(|_| encode_error(path, "HEVC NAL exceeds the 4 GiB length prefix"))?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nal);
    }
    Ok(out)
}

/// Charge each compressed packet against the single combined live-buffer
/// counter so NAL samples share `ANIM_MEMORY_LIMIT` with the raw frames, the
/// u16 planes and the conversion scratch instead of getting a separate ceiling.
#[cfg(feature = "img-heic-enc")]
fn account_encoded_packet(
    path: &Path,
    live_bytes: &mut u64,
    packet: &[u8],
) -> Result<(), PipelineError> {
    let next = live_bytes
        .checked_add(u64::try_from(packet.len()).unwrap_or(u64::MAX))
        .ok_or_else(|| encode_error(path, "HEVC packet byte count overflow"))?;
    if next > ANIM_MEMORY_LIMIT {
        return Err(encode_error(
            path,
            "HEIC encoded buffers exceed the memory limit",
        ));
    }
    *live_bytes = next;
    Ok(())
}

#[cfg(feature = "img-heic-enc")]
fn quality_qp(quality: VideoQuality) -> u8 {
    let q = f64::from(quality.get().min(100));
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the quantizer is clamped to 8..=51 before the cast"
    )]
    let qp = (68.0_f64 - 0.6 * q).round().clamp(8.0, 51.0) as u8;
    qp
}

// Canonical luma/chroma plane and geometry names keep the conversion readable.
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    reason = "canonical luma/chroma plane names and the shared scratch buffers"
)]
#[cfg(feature = "img-heic-enc")]
fn convert_planes(
    path: &Path,
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    y: &mut Vec<u16>,
    u: &mut Vec<u16>,
    v: &mut Vec<u16>,
) -> Result<(), PipelineError> {
    let padded_w = even_dim(width).ok_or_else(|| encode_error(path, "HEIC width overflow"))?;
    let padded_h = even_dim(height).ok_or_else(|| encode_error(path, "HEIC height overflow"))?;
    let w = usize::try_from(padded_w).unwrap_or(usize::MAX);
    // Keep one full padded row of slack so the SIMD converter's odd-height
    // remainder path always has a row to read from.
    let h = usize::try_from(padded_h).unwrap_or(usize::MAX);
    let luma = w
        .checked_mul(h)
        .ok_or_else(|| encode_error(path, "HEIC luma plane overflow"))?;
    let scratch_len = luma
        .checked_add(w)
        .ok_or_else(|| encode_error(path, "HEIC scratch length overflow"))?;
    // Charge every working buffer this pass needs before allocating any of
    // them: three caller-owned u16 planes (Y/U/V) and the three temporary u8
    // planes (y8/u8/v8) must all fit under one animation memory ceiling.
    let luma_bytes = u64::try_from(luma)
        .unwrap_or(u64::MAX)
        .checked_mul(6)
        .ok_or_else(|| encode_error(path, "HEIC plane budget overflow"))?;
    let scratch_bytes = u64::try_from(scratch_len)
        .unwrap_or(u64::MAX)
        .checked_mul(3)
        .ok_or_else(|| encode_error(path, "HEIC scratch budget overflow"))?;
    let total = luma_bytes
        .checked_add(scratch_bytes)
        .ok_or_else(|| encode_error(path, "HEIC conversion budget overflow"))?;
    if total > ANIM_MEMORY_LIMIT {
        return Err(encode_error(
            path,
            "HEIC conversion working buffers exceed the memory limit",
        ));
    }
    for buf in [&mut *y, &mut *u, &mut *v] {
        if buf.len() < luma {
            buf.try_reserve_exact(luma - buf.len())
                .map_err(|_| encode_error(path, "HEIC plane allocation failed"))?;
            buf.resize(luma, 0);
        }
    }
    let src_stride = u32::try_from(
        usize::try_from(width)
            .unwrap_or(usize::MAX)
            .saturating_mul(channels),
    )
    .unwrap_or(u32::MAX);
    let y_stride = u32::try_from(w).unwrap_or(u32::MAX);
    let c_stride = u32::try_from(w / 2).unwrap_or(u32::MAX);
    // The extra row is already included in `scratch_len` above; only the first
    // `luma` samples are coded.
    let mut y8 = vec![0_u8; scratch_len];
    let mut u8 = vec![0_u8; scratch_len];
    let mut v8 = vec![0_u8; scratch_len];
    {
        let mut image8 = YuvPlanarImageMut {
            y_plane: BufferStoreMut::Borrowed(&mut y8[..scratch_len]),
            y_stride,
            u_plane: BufferStoreMut::Borrowed(&mut u8[..scratch_len]),
            u_stride: c_stride,
            v_plane: BufferStoreMut::Borrowed(&mut v8[..scratch_len]),
            v_stride: c_stride,
            width,
            height,
        };
        let result = if channels == 4 {
            rgba_to_yuv420(
                &mut image8,
                pixels,
                src_stride,
                YuvRange::Full,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
        } else {
            rgb_to_yuv420(
                &mut image8,
                pixels,
                src_stride,
                YuvRange::Full,
                YuvStandardMatrix::Bt601,
                YuvConversionMode::Balanced,
            )
        };
        result
            .map_err(|err| encode_error(path, format!("HEIC colour conversion failed: {err}")))?;
    }
    for (out, value) in y[..luma].iter_mut().zip(y8.iter()) {
        *out = u16::from(*value);
    }
    for (out, value) in u[..luma].iter_mut().zip(u8.iter()) {
        *out = u16::from(*value);
    }
    for (out, value) in v[..luma].iter_mut().zip(v8.iter()) {
        *out = u16::from(*value);
    }
    Ok(())
}

/// Encodes an RGB/RGBA frame stream into an animated HEIC file.
// Frame admission, two sequence encoders and packet assembly are one pass so
// every buffered frame is charged before the encoders see it.
/// Historical entry point under the desktop budget (mobile 4K cap inert).
/// Test-only since production goes through the budget-aware entry point.
#[cfg(all(test, feature = "img-heic-enc"))]
pub(crate) fn encode_heic_animation_stream<P>(
    quality: VideoQuality,
    // heifer's `SequenceEncoder` has no thread-configuration hook; each frame
    // is encoded in order, so the caller's worker count is intentionally unused.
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
    encode_heic_animation_stream_with_budget(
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
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "frame admission, colour+alpha encoders and packet assembly share one pass"
)]
#[cfg(feature = "img-heic-enc")]
pub(crate) fn encode_heic_animation_stream_with_budget<P>(
    quality: VideoQuality,
    // heifer's `SequenceEncoder` is serial: it exposes no thread hook, so the
    // caller's worker count and budget need no 4K cap here.
    _worker_threads: usize,
    loop_count: AnimationLoop,
    file: &File,
    max_inflight_bytes: u64,
    _resource_budget: &ResourceBudget,
    produce: P,
) -> Result<u64, PipelineError>
where
    P: FnOnce(
        &mut dyn FnMut(AnimFrameInfo, &[u8]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    let path = Path::new("heic-animation-encoder");
    let budget = ANIM_MEMORY_LIMIT.min(crate::video_anim::ANIM_DECODED_BUDGET);
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut infos: Vec<AnimFrameInfo> = Vec::new();
    let mut used = 0_u64;
    {
        let mut push = |info: AnimFrameInfo, pixels: &[u8]| -> Result<(), PipelineError> {
            if info.width == 0 || info.height == 0 || !matches!(info.channels, 3 | 4) {
                return Err(encode_error(path, "invalid HEIC animation frame layout"));
            }
            if infos.len() >= MAX_ANIM_FRAMES {
                return Err(encode_error(
                    path,
                    "HEIC animation has too many frames to buffer safely",
                ));
            }
            let expected = byte_len(info.width, info.height, usize::from(info.channels))?;
            if pixels.len() != expected {
                return Err(encode_error(
                    path,
                    "HEIC animation frame has the wrong length",
                ));
            }
            if let Some(first) = infos.first()
                && (first.width, first.height, first.channels)
                    != (info.width, info.height, info.channels)
            {
                return Err(encode_error(
                    path,
                    "HEIC animation frames must share dimensions",
                ));
            }
            let next = used.saturating_add(u64::try_from(expected).unwrap_or(u64::MAX));
            if next > budget || (max_inflight_bytes != u64::MAX && next > max_inflight_bytes) {
                return Err(encode_error(
                    path,
                    "HEIC animation exceeds the memory budget",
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
        .ok_or_else(|| encode_error(path, "HEIC animation source produced no frames"))?;
    let (width, height, channels) = (first.width, first.height, usize::from(first.channels));
    let padded_w = even_dim(width).ok_or_else(|| encode_error(path, "HEIC width overflow"))?;
    let padded_h = even_dim(height).ok_or_else(|| encode_error(path, "HEIC height overflow"))?;
    let qp = quality_qp(quality);
    let has_alpha = channels == 4
        && frames.iter().any(|frame| {
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| pixel[3] != u8::MAX)
        });
    let config = EncoderConfig {
        qp,
        full_range: true,
        colour: (1, 13, 6),
        speed: SpeedPreset::Fast,
    };
    let mut encoder =
        SequenceEncoder::new(padded_w, padded_h, CodingOptions::default(), config, 30)
            .with_b_frames(0);
    let mut alpha_encoder = has_alpha.then(|| {
        SequenceEncoder::new(
            padded_w,
            padded_h,
            CodingOptions {
                chroma_format: ChromaFormat::Monochrome,
                lossless: false,
            },
            EncoderConfig {
                qp,
                full_range: true,
                colour: (1, 13, 6),
                speed: SpeedPreset::Fast,
            },
            30,
        )
        .with_b_frames(0)
    });
    let luma = usize::try_from(padded_w)
        .ok()
        .and_then(|w| {
            usize::try_from(padded_h)
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .ok_or_else(|| encode_error(path, "HEIC luma plane overflow"))?;
    let chroma_len = luma / 4;
    // `convert_planes` keeps three u8 scratch planes (one padded row of slack
    // each) alive while the u16 planes and the raw frames are still resident.
    // Size them here so they are charged by the same check, not a second ceiling.
    let w = usize::try_from(padded_w).unwrap_or(usize::MAX);
    let scratch_len = luma
        .checked_add(w)
        .ok_or_else(|| encode_error(path, "HEIC scratch length overflow"))?;
    let conversion_scratch_bytes = u64::try_from(scratch_len)
        .unwrap_or(u64::MAX)
        .checked_mul(3)
        .ok_or_else(|| encode_error(path, "HEIC scratch budget overflow"))?;
    // ONE combined admission check, before growing any working buffer: raw
    // frames, four u16 planes, conversion scratch and the two encoded-frame
    // vectors. Retained NAL bytes join the same counter via
    // `account_encoded_packet`, so the ceilings can no longer be summed past
    // ANIM_MEMORY_LIMIT. `frames.len()` is already bounded by MAX_ANIM_FRAMES.
    let planes_bytes = u64::try_from(luma)
        .unwrap_or(u64::MAX)
        .checked_mul(8)
        .ok_or_else(|| encode_error(path, "HEIC plane budget overflow"))?;
    let per_frame = u64::try_from(std::mem::size_of::<EncodedFrame>()).unwrap_or(u64::MAX);
    let color_vec_bytes = u64::try_from(frames.len())
        .unwrap_or(u64::MAX)
        .checked_mul(per_frame)
        .ok_or_else(|| encode_error(path, "HEIC frame vector budget overflow"))?;
    let alpha_vec_bytes = if has_alpha { color_vec_bytes } else { 0 };
    let mut live_bytes = used
        .checked_add(planes_bytes)
        .and_then(|sum| sum.checked_add(conversion_scratch_bytes))
        .and_then(|sum| sum.checked_add(color_vec_bytes))
        .and_then(|sum| sum.checked_add(alpha_vec_bytes))
        .ok_or_else(|| encode_error(path, "HEIC encoder budget overflow"))?;
    if live_bytes > ANIM_MEMORY_LIMIT {
        return Err(encode_error(
            path,
            "HEIC encoder working buffers exceed the memory limit",
        ));
    }
    let mut y = vec![0_u16; luma];
    let mut u = vec![0_u16; luma];
    let mut v = vec![0_u16; luma];
    let mut alpha_y = vec![0_u16; luma];
    let mut color_frames = Vec::with_capacity(frames.len());
    let mut alpha_frames = Vec::with_capacity(if has_alpha { frames.len() } else { 0 });
    for pixels in &frames {
        convert_planes(
            path, pixels, width, height, channels, &mut y, &mut u, &mut v,
        )?;
        let (picture, keyframe) = encoder
            .encode(Planes16 {
                y: &y[..luma],
                chroma: Some((&u[..chroma_len], &v[..chroma_len])),
                bit_depth: 8,
            })
            .map_err(|err| encode_error(path, format!("HEVC colour encoding failed: {err}")))?;
        let samples = prefix_nals(path, &picture)?;
        account_encoded_packet(path, &mut live_bytes, &samples)?;
        color_frames.push(EncodedFrame {
            samples,
            keyframe,
            config: hevc_config(&picture, 8),
        });
        if let Some(alpha_encoder) = &mut alpha_encoder {
            let w = usize::try_from(width).unwrap_or(usize::MAX);
            let h = usize::try_from(height).unwrap_or(usize::MAX);
            for row in 0..h.min(usize::try_from(padded_h).unwrap_or(usize::MAX)) {
                for x in 0..w.min(usize::try_from(padded_w).unwrap_or(usize::MAX)) {
                    let index = row
                        .saturating_mul(w)
                        .saturating_mul(channels)
                        .saturating_add(x.saturating_mul(channels).saturating_add(3));
                    let value = pixels.get(index).copied().unwrap_or(u8::MAX);
                    let dst = row
                        .saturating_mul(usize::try_from(padded_w).unwrap_or(usize::MAX))
                        .saturating_add(x);
                    if let Some(slot) = alpha_y.get_mut(dst) {
                        *slot = u16::from(value);
                    }
                }
            }
            let (picture, keyframe) = alpha_encoder
                .encode(Planes16 {
                    y: &alpha_y[..luma],
                    chroma: None,
                    bit_depth: 8,
                })
                .map_err(|err| encode_error(path, format!("HEVC alpha encoding failed: {err}")))?;
            let samples = prefix_nals(path, &picture)?;
            account_encoded_packet(path, &mut live_bytes, &samples)?;
            alpha_frames.push(EncodedFrame {
                samples,
                keyframe,
                config: hevc_config(&picture, 8),
            });
        }
    }
    let color_config = color_frames
        .first()
        .map(|frame| frame.config.clone())
        .ok_or_else(|| encode_error(path, "HEVC encoder produced no frames"))?;
    let alpha_config = alpha_frames.first().map(|frame| frame.config.clone());
    // Move the packets into their samples: the encoded-frame vectors are no
    // longer needed here, and cloning would double the live packet bytes that
    // the combined budget already charged.
    let to_samples = |encoded: Vec<EncodedFrame>| -> Vec<SeqSample> {
        encoded
            .into_iter()
            .enumerate()
            .map(|(index, frame)| SeqSample {
                data: frame.samples,
                duration_ms: infos.get(index).map_or(100, |info| {
                    u32::try_from(info.duration_us.saturating_add(500) / 1_000)
                        .unwrap_or(u32::MAX)
                        .max(1)
                }),
                keyframe: frame.keyframe,
            })
            .collect()
    };
    let mut samples = to_samples(color_frames);
    if let Some(sample) = samples.first_mut() {
        sample.keyframe = true;
    }
    let mut alpha_samples = to_samples(alpha_frames);
    if let Some(sample) = alpha_samples.first_mut() {
        sample.keyframe = true;
    }
    if let Some(config) = &alpha_config
        && config.chroma_format != 0
    {
        return Err(encode_error(path, "HEVC alpha track is not monochrome"));
    }
    let color_cfg = SeqCodecConfig::Heic(color_config);
    let alpha_codec = alpha_config.map(SeqCodecConfig::Heic);
    let sequence = ImageSequence {
        width,
        height,
        codec: &color_cfg,
        alpha_codec,
        color: &samples,
        alpha: &alpha_samples,
        loop_count,
    };
    write_image_sequence(file, path, &sequence)?;
    Ok(u64::try_from(samples.len()).unwrap_or(u64::MAX))
}

#[cfg(all(test, feature = "img-heic-enc"))]
#[path = "heic_anim_test.rs"]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests;
