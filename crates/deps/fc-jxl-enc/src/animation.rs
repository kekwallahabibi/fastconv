//! Multi-frame animation encoding for ISO/IEC 18181-1 JPEG XL codestreams.
//!
//! Emits a single codestream header carrying `AnimationHeader` followed by
//! one independent, full-canvas, byte-aligned frame (`BlendingMode::Replace`)
//! per input frame. Lossless configs use Modular frames; lossy configs use
//! `VarDCT` frames.

use crate::api::{EncodeConfig, PixelFormat, validate_image_input};
use crate::bit_writer::BitWriter;
use crate::error::{EncodeError, Result};
use crate::headers::{AnimationHeader, ImageMetadata, SizeHeader, write_file_header};
use crate::modular::{encode_modular_frame_bytes, modular_working_bytes};
use crate::vardct::{
    VardctOptions, WorkingBudget, check_vardct_working_budget, vardct_working_bytes,
    write_vardct_frame,
};

/// Returns the minimum `max_working_bytes` required by [`encode_animation`]
/// to pass preflight for one frame of `(width, height, format)` in the chosen
/// coding mode (`Modular` when `lossless` is `true`, `VarDCT` otherwise).
///
/// # Errors
/// Returns [`EncodeError::SizeOverflow`] on dimension/sample arithmetic overflow.
pub fn animation_min_working_bytes(
    width: usize,
    height: usize,
    format: PixelFormat,
    lossless: bool,
) -> Result<usize> {
    let raw = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(format.channels()))
        .ok_or(EncodeError::SizeOverflow)?;
    let mode_min = if lossless {
        modular_working_bytes(width, height, format)?
    } else {
        vardct_working_bytes(width, height, format)?
    };
    Ok(mode_min.max(raw))
}

/// Timing and loop configuration for an animated JPEG XL codestream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationParams {
    /// Ticks per second numerator (must be non-zero).
    pub tps_numerator: u32,
    /// Ticks per second denominator (must be non-zero).
    pub tps_denominator: u32,
    /// Number of animation loops (`0` = infinite).
    pub num_loops: u32,
}

/// One full-canvas frame of an animated JPEG XL codestream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationFrame<'a> {
    /// Packed pixel buffer matching `width * height * format.channels()`.
    pub pixels: &'a [u8],
    /// Display duration in `AnimationParams` ticks.
    pub duration: u32,
}

/// Encodes `frames` as an animated JPEG XL codestream.
///
/// Selects Modular encoding when `config.lossless` is `true` and `VarDCT`
/// encoding otherwise. All frames share `width`, `height`, and `format`, and
/// every frame replaces the full canvas with `BlendingMode::Replace`.
///
/// # Errors
/// Returns [`EncodeError`] on empty frame lists, invalid dimensions, buffer
/// mismatches, unrepresentable animation timing, violated output/working-memory
/// budgets, or encoder failures.
pub fn encode_animation(
    frames: &[AnimationFrame<'_>],
    width: usize,
    height: usize,
    format: PixelFormat,
    animation: &AnimationParams,
    config: &EncodeConfig,
) -> Result<Vec<u8>> {
    let first = frames.first().ok_or(EncodeError::InvalidConfig(
        "animation requires at least one frame",
    ))?;
    if animation.tps_numerator == 0 || animation.tps_denominator == 0 {
        return Err(EncodeError::UnrepresentableValue(
            "animation ticks per second",
        ));
    }
    validate_image_input(first.pixels, width, height, format, config)?;
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(format.channels()))
        .ok_or(EncodeError::SizeOverflow)?;
    for frame in &frames[1..] {
        if frame.pixels.len() != expected {
            return Err(EncodeError::InvalidBufferLength {
                expected,
                actual: frame.pixels.len(),
            });
        }
    }

    let size = SizeHeader {
        width: u32::try_from(width)
            .map_err(|_| EncodeError::InvalidDimensions { width, height })?,
        height: u32::try_from(height)
            .map_err(|_| EncodeError::InvalidDimensions { width, height })?,
    };
    let anim_header = AnimationHeader {
        tps_numerator: animation.tps_numerator,
        tps_denominator: animation.tps_denominator,
        num_loops: animation.num_loops,
        have_timecodes: false,
    };
    let meta = ImageMetadata::animated(
        format.is_gray(),
        format.has_alpha(),
        !config.lossless,
        anim_header,
    );

    if config.lossless {
        return encode_modular_animation(frames, width, height, format, config, size, &meta);
    }
    encode_vardct_animation(frames, width, height, format, config, size, &meta)
}

fn append_modular_frame_within_budget(
    out: &mut BitWriter,
    frame_bytes: Vec<u8>,
    config: &EncodeConfig,
) -> Result<()> {
    // Charge the still-live frame buffer before growing `out` so the two
    // allocations never exceed `config.max_working_bytes` together.
    let frame_cap = frame_bytes.capacity();
    let work_allowance =
        config
            .max_working_bytes
            .checked_sub(frame_cap)
            .ok_or(EncodeError::LimitExceeded(
                "frame buffer exceeds max_working_bytes",
            ))?;
    let needed_out = out
        .total_bits()
        .div_ceil(8)
        .checked_add(frame_bytes.len())
        .ok_or(EncodeError::SizeOverflow)?;
    if out.capacity() > work_allowance || needed_out > work_allowance {
        return Err(EncodeError::LimitExceeded(
            "output buffer plus frame buffer exceeds max_working_bytes",
        ));
    }
    out.set_max_bytes(config.max_output_bytes.min(work_allowance));
    out.append_aligned_bytes(&frame_bytes);
    debug_assert!(
        out.capacity().saturating_add(frame_cap) <= config.max_working_bytes,
        "out capacity {} + frame capacity {} exceeded max_working_bytes {}",
        out.capacity(),
        frame_cap,
        config.max_working_bytes
    );
    out.check()?;
    drop(frame_bytes);
    out.set_max_bytes(config.max_output_bytes.min(config.max_working_bytes));
    Ok(())
}

fn encode_modular_animation(
    frames: &[AnimationFrame<'_>],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    size: SizeHeader,
    meta: &ImageMetadata,
) -> Result<Vec<u8>> {
    let mut out = BitWriter::new(config.max_output_bytes.min(config.max_working_bytes));
    write_file_header(size, meta, &mut out)?;
    out.check()?;
    for (idx, frame) in frames.iter().enumerate() {
        let out_used = out.total_bits().div_ceil(8);
        let remaining_out = config.max_output_bytes.saturating_sub(out_used);
        if remaining_out == 0 {
            return Err(EncodeError::LimitExceeded("max_output_bytes exceeded"));
        }
        let remaining_work = config.max_working_bytes.checked_sub(out.capacity()).ok_or(
            EncodeError::LimitExceeded("output buffer exceeds max_working_bytes"),
        )?;
        let frame_cfg = EncodeConfig {
            max_output_bytes: remaining_out,
            max_working_bytes: remaining_work,
            ..*config
        };
        let is_last = idx + 1 == frames.len();
        let frame_bytes = encode_modular_frame_bytes(
            frame.pixels,
            width,
            height,
            format,
            &frame_cfg,
            size,
            meta,
            frame.duration,
            is_last,
        )?;
        append_modular_frame_within_budget(&mut out, frame_bytes, config)?;
    }
    out.into_bytes()
}

fn encode_vardct_animation(
    frames: &[AnimationFrame<'_>],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    size: SizeHeader,
    meta: &ImageMetadata,
) -> Result<Vec<u8>> {
    let options = VardctOptions::for_config(config);
    let mut budget = WorkingBudget::new(config.max_working_bytes);
    let mut out = BitWriter::new(config.max_output_bytes.min(budget.remaining()));
    let mut out_charged = 0usize;
    write_file_header(size, meta, &mut out)?;
    budget.sync_bw(&out, &mut out_charged, "output bitstream")?;
    for (idx, frame) in frames.iter().enumerate() {
        check_vardct_working_budget(width, height, format, budget.remaining())?;
        let is_last = idx + 1 == frames.len();
        write_vardct_frame(
            frame.pixels,
            width,
            height,
            format,
            config,
            options,
            meta,
            None,
            frame.duration,
            is_last,
            &mut out,
            &mut out_charged,
            &mut budget,
        )?;
    }
    let (encoded, encoded_cap) = budget.finalize_bw(out, out_charged, "output bitstream")?;
    budget.release(encoded_cap);
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_modular_frame_charges_capacity_and_rejects_combined_overrun() -> Result<()> {
        let mut out = BitWriter::with_capacity(1_048_576, 4 * 1024 * 1024)?;
        let prefill = vec![0x5a_u8; 1_048_500];
        out.append_aligned_bytes(&prefill);

        let mut frame = Vec::with_capacity(17_976);
        frame.extend(std::iter::repeat_n(0xa5_u8, 1_000));
        assert!(frame.capacity() > frame.len());

        // Case A: combined peak must clamp `out.capacity()` by `frame.capacity()`,
        // not `frame.len()`, across the 1 MiB step growth boundary.
        let cfg = EncodeConfig {
            max_output_bytes: 4 * 1024 * 1024,
            max_working_bytes: 2_097_152,
            ..EncodeConfig::default()
        };
        let expected_cap = cfg.max_working_bytes - frame.capacity();
        append_modular_frame_within_budget(&mut out, frame, &cfg)?;
        assert_eq!(out.capacity(), expected_cap);

        // Case B: `out_used + frame.len()` fits `max_working_bytes`, but adding
        // `frame.capacity()` overflows it -> exact live-frame guard error.
        let mut out_tight = BitWriter::with_capacity(1_048_576, 4 * 1024 * 1024)?;
        out_tight.append_aligned_bytes(&prefill);
        let mut frame_tight = Vec::with_capacity(17_976);
        frame_tight.extend(std::iter::repeat_n(0x3c_u8, 1_000));
        let tight_cfg = EncodeConfig {
            max_output_bytes: 4 * 1024 * 1024,
            max_working_bytes: 1_050_000,
            ..EncodeConfig::default()
        };
        assert!(
            out_tight.total_bits().div_ceil(8) + frame_tight.len() <= tight_cfg.max_working_bytes
        );
        assert_eq!(
            append_modular_frame_within_budget(&mut out_tight, frame_tight, &tight_cfg),
            Err(EncodeError::LimitExceeded(
                "output buffer plus frame buffer exceeds max_working_bytes"
            ))
        );
        Ok(())
    }
}
