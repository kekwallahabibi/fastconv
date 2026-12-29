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
use crate::modular::encode_modular_frame_bytes;
use crate::vardct::{
    VardctOptions, WorkingBudget, check_vardct_working_budget, write_vardct_frame,
};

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
