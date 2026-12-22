//! Adaptive Golomb-Rice coding of predictor residuals, including the ALAC
//! zero-run escape. The encoder state (`mb`, sign toggle, zero-run end)
//! advances exactly as the decoder's does, so the two stay in lock-step.

use crate::bit_writer::BitWriter;

/// `pb`, `mb` and `kb` from the ALAC specific configuration (magic cookie).
pub const RICE_PB: u32 = 40;
pub const RICE_MB: u32 = 10;
pub const RICE_KB: u32 = 14;

/// Derives the Rice parameter from the running mean, as the decoder does.
fn rice_param(mb: u32) -> u32 {
    ((mb >> 9) + 3).ilog2()
}

/// Derives the parameter for a zero-run code from the updated mean.
fn zero_run_param(mb: u32) -> u32 {
    mb.leading_zeros() - 24 + ((mb + 16) >> 6)
}

/// Zigzag maps a signed residual to the unsigned value the Rice code carries.
fn to_unsigned(value: i32) -> u32 {
    (value.wrapping_shl(1) ^ (value >> 31)).cast_unsigned()
}

/// Writes one modified Rice code. Returns `false` when the value cannot be
/// represented (the escape form only carries `bits` bits).
fn write_code(writer: &mut BitWriter, value: u32, k: u32, bits: u32) -> bool {
    if k == 0 {
        if value != 0 {
            return false;
        }
        writer.write_bits(0, 1);
        return true;
    }
    if k == 1 {
        if value <= 8 {
            writer.write_ones(value);
            writer.write_bits(0, 1);
            return true;
        }
        return write_escape(writer, value, bits);
    }
    let modulus = (1_u32 << k) - 1;
    let quotient = value / modulus;
    if quotient > 8 {
        return write_escape(writer, value, bits);
    }
    let remainder = value % modulus;
    writer.write_ones(quotient);
    writer.write_bits(0, 1);
    if remainder == 0 {
        writer.write_bits(0, k - 1);
    } else {
        // The decoder reads k-1 bits; a zero suffix means remainder 0, so a
        // positive remainder is biased by one before splitting off the LSB.
        writer.write_bits((remainder + 1) >> 1, k - 1);
        writer.write_bits((remainder + 1) & 1, 1);
    }
    true
}

fn write_escape(writer: &mut BitWriter, value: u32, bits: u32) -> bool {
    if bits < 32 && value >= (1_u32 << bits) {
        return false;
    }
    writer.write_ones(9);
    writer.write_bits(value, bits);
    true
}

/// Rice-codes a whole residual channel into `writer`.
///
/// Returns `false` when a residual (or the sample following a zero run) is
/// not representable; the caller then falls back to verbatim coding for the
/// element. The zero-run length is the full run of zero residuals (bounded
/// by the frame length), which guarantees the first sample after a run is
/// non-zero, as the decoder's sign-toggle arithmetic requires.
pub fn write_residuals(
    writer: &mut BitWriter,
    residuals: &[i32],
    bits: u32,
    pb_factor: u32,
) -> bool {
    let mut mb = RICE_MB;
    let mut sign_toggle: u32 = 0;
    let mut zero_run_end = 0_usize;

    for (i, &residual) in residuals.iter().enumerate() {
        if i < zero_run_end {
            continue;
        }
        let value = to_unsigned(residual);
        let Some(coded) = value.checked_sub(sign_toggle) else {
            return false;
        };
        let k = rice_param(mb).min(RICE_KB);
        if !write_code(writer, coded, k, bits) {
            return false;
        }
        if value > 0xFFFF {
            mb = 0xFFFF;
        } else {
            mb = mb
                .wrapping_add(pb_factor.wrapping_mul(value))
                .wrapping_sub(pb_factor.wrapping_mul(mb) >> 9);
        }
        sign_toggle = 0;

        if mb < 128 && i + 1 < residuals.len() {
            let zeros = residuals[i + 1..]
                .iter()
                .take_while(|&&next| next == 0)
                .count();
            let k = zero_run_param(mb).min(RICE_KB);
            if !write_code(writer, u32::try_from(zeros).unwrap_or(u32::MAX), k, 16) {
                return false;
            }
            // Every run length `write_code` accepted is at most 0xFFFF, and
            // the decoder sets its sign toggle for all of them.
            sign_toggle = 1;
            mb = 0;
            zero_run_end = i + 1 + zeros;
        }
    }
    true
}
