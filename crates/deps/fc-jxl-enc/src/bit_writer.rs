//! Fallible LSB-first bit writer for ISO/IEC 18181-1 bitstreams.
//!
//! Growth is step-bounded (doubling below 1 MiB, fixed 1 MiB steps above),
//! capped by `max_bytes`, and uses `try_reserve_exact`. Any limit or allocation
//! failure latches into `self.error` so writes never abort via infallible
//! `Vec::push` growth; callers observe the latched error in `check()` or
//! `into_bytes()`.

use crate::error::{EncodeError, Result};

const STEP_THRESHOLD: usize = 1024 * 1024;

/// Selector-coded integer arm (`u2S` in ISO/IEC 18181-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum U2s {
    /// Constant value (`0` extra bits).
    Val(u32),
    /// Unsigned integer stored in `n` bits.
    Bits(usize),
    /// Unsigned integer stored as `n` bits plus `off`.
    BitsOffset { n: usize, off: u32 },
}

impl U2s {
    fn encode_if_fits(self, value: u32) -> Option<(usize, u64)> {
        match self {
            Self::Val(v) => (value == v).then_some((0, 0)),
            Self::Bits(n) => {
                if n > 32 {
                    return None;
                }
                if n == 32 {
                    return Some((32, u64::from(value)));
                }
                let max = (1u32 << n) - 1;
                (value <= max).then_some((n, u64::from(value)))
            }
            Self::BitsOffset { n, off } => {
                let delta = value.checked_sub(off)?;
                if n > 32 {
                    return None;
                }
                if n == 32 {
                    return Some((32, u64::from(delta)));
                }
                let max = (1u32 << n) - 1;
                (delta <= max).then_some((n, u64::from(delta)))
            }
        }
    }
}

/// LSB-first bit writer with bounded fallible growth and error latching.
#[derive(Debug)]
pub struct BitWriter {
    buf: Vec<u8>,
    /// Accumulated LSB-first bits waiting to be flushed to `buf`.
    acc: u64,
    /// Number of valid bits currently in `acc` (`0..=63`).
    acc_bits: usize,
    /// Maximum allowed finalized byte count.
    max_bytes: usize,
    /// Latched first failure (limit exceeded, OOM, or unrepresentable field).
    error: Option<EncodeError>,
}

impl BitWriter {
    /// Creates a new writer capped at `max_bytes`.
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            acc_bits: 0,
            max_bytes,
            error: None,
        }
    }

    /// Creates a writer with an upfront fallible reservation bounded by `max_bytes`.
    ///
    /// # Errors
    /// Returns [`EncodeError::LimitExceeded`] if `capacity > max_bytes`, or
    /// [`EncodeError::OutOfMemory`] if reservation fails.
    pub fn with_capacity(capacity: usize, max_bytes: usize) -> Result<Self> {
        if capacity > max_bytes {
            return Err(EncodeError::LimitExceeded("bit writer initial capacity"));
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(capacity)
            .map_err(|_| EncodeError::OutOfMemory("bit writer buffer"))?;
        Ok(Self {
            buf,
            acc: 0,
            acc_bits: 0,
            max_bytes,
            error: None,
        })
    }

    /// Total number of bits written so far (flushed + pending in accumulator).
    #[must_use]
    pub const fn total_bits(&self) -> usize {
        self.buf
            .len()
            .saturating_mul(8)
            .saturating_add(self.acc_bits)
    }

    /// Current heap capacity of the backing buffer in bytes.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Updates the maximum allowed finalized byte count for subsequent writes.
    pub const fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
    }

    /// Returns the first latched error, if any.
    ///
    /// # Errors
    /// Returns the latched [`EncodeError`].
    pub fn check(&self) -> Result<()> {
        match &self.error {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    fn latch(&mut self, err: EncodeError) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    fn ensure_room(&mut self, additional: usize) -> bool {
        if self.error.is_some() {
            return false;
        }
        let Some(needed) = self.buf.len().checked_add(additional) else {
            self.latch(EncodeError::SizeOverflow);
            return false;
        };
        if needed > self.max_bytes {
            self.latch(EncodeError::LimitExceeded("encoded bitstream size"));
            return false;
        }
        let cap = self.buf.capacity();
        if cap >= needed {
            return true;
        }
        let grown = if cap == 0 {
            needed.max(256)
        } else if cap < STEP_THRESHOLD {
            cap.saturating_mul(2).max(needed)
        } else {
            cap.saturating_add(STEP_THRESHOLD).max(needed)
        };
        let target = grown.min(self.max_bytes);
        let extra = target.saturating_sub(self.buf.len());
        if self.buf.try_reserve_exact(extra).is_err() {
            self.latch(EncodeError::OutOfMemory("bit writer buffer"));
            return false;
        }
        true
    }

    fn flush_full_bytes(&mut self) {
        while self.acc_bits >= 8 {
            if !self.ensure_room(1) {
                return;
            }
            let byte = (self.acc & 0xff) as u8;
            self.buf.push(byte);
            self.acc >>= 8;
            self.acc_bits -= 8;
        }
    }

    /// Writes the low `n` bits (`n <= 64`) of `value`, LSB first.
    pub fn write_bits(&mut self, value: u64, n: usize) {
        if self.error.is_some() || n == 0 {
            return;
        }
        if n > 64 {
            self.latch(EncodeError::UnrepresentableValue("bit width above 64"));
            return;
        }
        let masked = if n == 64 {
            value
        } else {
            value & ((1u64 << n) - 1)
        };
        if self.acc_bits + n < 64 {
            self.acc |= masked << self.acc_bits;
            self.acc_bits += n;
            self.flush_full_bytes();
            return;
        }
        // Split cleanly so shifts stay strictly in 0..64.
        let mut remaining = n;
        let mut val = masked;
        while remaining > 0 {
            let space = 64 - self.acc_bits;
            let take = remaining.min(space);
            let chunk = if take == 64 {
                val
            } else {
                val & ((1u64 << take) - 1)
            };
            self.acc |= chunk << self.acc_bits;
            self.acc_bits += take;
            val = if take == 64 { 0 } else { val >> take };
            remaining -= take;
            self.flush_full_bytes();
            if self.error.is_some() {
                return;
            }
        }
    }

    /// Writes a single boolean bit (`0` or `1`).
    pub fn write_bool(&mut self, value: bool) {
        self.write_bits(u64::from(value), 1);
    }

    /// Writes a `u32` using the shortest matching selector arm.
    ///
    /// # Errors
    /// Returns [`EncodeError::UnrepresentableValue`] if no arm covers `value`.
    pub fn write_u2s(&mut self, value: u32, coders: &[U2s; 4]) -> Result<()> {
        for (selector, coder) in coders.iter().enumerate() {
            if let Some((nbits, payload)) = coder.encode_if_fits(value) {
                self.write_bits(selector as u64, 2);
                self.write_bits(payload, nbits);
                return self.check();
            }
        }
        self.latch(EncodeError::UnrepresentableValue("u2s selector field"));
        self.check()
    }

    /// Writes a variable-length `u64` matching ISO/IEC 18181-1 `U64()`.
    pub fn write_u64_varlen(&mut self, value: u64) {
        if value == 0 {
            self.write_bits(0, 2);
        } else if value <= 16 {
            self.write_bits(1, 2);
            self.write_bits(value - 1, 4);
        } else if value <= 272 {
            self.write_bits(2, 2);
            self.write_bits(value - 17, 8);
        } else {
            self.write_bits(3, 2);
            self.write_bits(value & 0x0fff, 12);
            let mut rem = value >> 12;
            let mut shift = 12u32;
            while rem > 0 {
                self.write_bool(true);
                if shift >= 60 {
                    self.write_bits(rem & 0x0f, 4);
                    return;
                }
                self.write_bits(rem & 0xff, 8);
                rem >>= 8;
                shift += 8;
            }
            self.write_bool(false);
        }
    }

    /// Writes an enum value using the spec default selector table.
    ///
    /// # Errors
    /// Returns [`EncodeError`] if `value > 81` or a write limit is reached.
    pub fn write_enum(&mut self, value: u32) -> Result<()> {
        self.write_u2s(
            value,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::BitsOffset { n: 4, off: 2 },
                U2s::BitsOffset { n: 6, off: 18 },
            ],
        )
    }

    /// Writes a length-prefixed byte string (max length `1071`).
    ///
    /// # Errors
    /// Returns [`EncodeError`] if the string is too long or a write limit is reached.
    pub fn write_string(&mut self, text: &str) -> Result<()> {
        let len =
            u32::try_from(text.len()).map_err(|_| EncodeError::UnrepresentableValue("string"))?;
        self.write_u2s(
            len,
            &[
                U2s::Val(0),
                U2s::Bits(4),
                U2s::BitsOffset { n: 5, off: 16 },
                U2s::BitsOffset { n: 10, off: 48 },
            ],
        )?;
        for &byte in text.as_bytes() {
            self.write_bits(u64::from(byte), 8);
        }
        self.check()
    }

    /// Writes a finite IEEE 754 binary16 value representing `value`.
    ///
    /// # Errors
    /// Returns [`EncodeError::UnrepresentableValue`] if `value` is non-finite or overflows f16.
    pub fn write_f16(&mut self, value: f32) -> Result<()> {
        let bits = f32_to_f16(value)?;
        self.write_bits(u64::from(bits), 16);
        self.check()
    }

    /// Zero-pads the stream to the next byte boundary.
    pub fn zero_pad_to_byte(&mut self) {
        if self.acc_bits == 0 || self.error.is_some() {
            return;
        }
        let pad = 8 - self.acc_bits;
        self.write_bits(0, pad);
    }

    /// Zero-pads to a byte boundary and appends raw bytes verbatim.
    pub fn append_aligned_bytes(&mut self, bytes: &[u8]) {
        self.zero_pad_to_byte();
        if self.error.is_some() || bytes.is_empty() {
            return;
        }
        if !self.ensure_room(bytes.len()) {
            return;
        }
        self.buf.extend_from_slice(bytes);
    }

    /// Zero-pads to a byte boundary and returns the encoded byte buffer.
    ///
    /// # Errors
    /// Returns any latched [`EncodeError`].
    pub fn into_bytes(mut self) -> Result<Vec<u8>> {
        self.zero_pad_to_byte();
        if let Some(err) = self.error {
            return Err(err);
        }
        Ok(self.buf)
    }
}

/// Zig-zag packs a signed `i32` into the unsigned form expected by JXL entropy
/// and header coders (exact inverse of `unpack_signed`).
#[must_use]
pub const fn pack_signed(value: i32) -> u32 {
    let bits = value.cast_unsigned();
    if value >= 0 {
        bits.wrapping_shl(1)
    } else {
        (!bits).wrapping_shl(1) | 1
    }
}

/// Converts a finite `f32` to IEEE 754 binary16 with round-to-nearest-even.
///
/// # Errors
/// Returns [`EncodeError::UnrepresentableValue`] for NaN, infinity, or magnitude
/// exceeding binary16 max (`65504.0`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sign/exponent/mantissa bitfields are explicitly masked and range-checked for binary16"
)]
pub fn f32_to_f16(value: f32) -> Result<u16> {
    if !value.is_finite() {
        return Err(EncodeError::UnrepresentableValue("non-finite f16 field"));
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed() - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        return Err(EncodeError::UnrepresentableValue("f16 overflow"));
    }
    if exp >= -14 {
        // Normal binary16 value with round-to-nearest-even on the dropped 13 bits.
        let half_exp = (exp + 15) as u16;
        let round_bit = mant & 0x1000;
        let sticky = mant & 0x0fff;
        let mut frac = (mant >> 13) as u16;
        if round_bit != 0 && (sticky != 0 || (frac & 1) != 0) {
            frac += 1;
            if frac == 0x400 {
                if half_exp == 30 {
                    return Err(EncodeError::UnrepresentableValue("f16 overflow"));
                }
                return Ok(sign | ((half_exp + 1) << 10));
            }
        }
        return Ok(sign | (half_exp << 10) | frac);
    }
    if exp < -25 {
        return Ok(sign);
    }
    // Subnormal binary16 value.
    let shift = (-14 - exp) as u32;
    let full = u64::from(0x0080_0000 | mant);
    let total_shift = 13 + shift;
    let half = 1u64 << (total_shift - 1);
    let mask = (1u64 << total_shift) - 1;
    let mut frac = full >> total_shift;
    let rem = full & mask;
    if rem > half || (rem == half && (frac & 1) != 0) {
        frac += 1;
    }
    if frac >= 0x400 {
        return Ok(sign | (1u16 << 10));
    }
    Ok(sign | frac as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_writer_latches_limit_without_panicking() {
        let mut bw = BitWriter::new(2);
        bw.write_bits(0x1234, 16);
        assert!(bw.check().is_ok());
        bw.write_bits(0x56, 8);
        assert!(matches!(
            bw.into_bytes(),
            Err(EncodeError::LimitExceeded(_))
        ));
    }

    #[test]
    fn zigzag_pack_covers_boundaries() {
        for value in [0i32, 1, -1, 2, -2, 127, -128, i32::MAX, i32::MIN] {
            let packed = pack_signed(value);
            let unpacked = ((packed >> 1) ^ ((!packed) & 1).wrapping_sub(1)).cast_signed();
            assert_eq!(unpacked, value, "roundtrip failed for {value}");
        }
    }

    #[test]
    fn f16_roundtrip_matches_common_values() -> Result<()> {
        for value in [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            255.0,
            6.5,
            0.46,
            0.115_169_525,
        ] {
            let h = f32_to_f16(value)?;
            let sign = u32::from((h >> 15) & 1);
            let exp = u32::from((h >> 10) & 0x1f);
            let frac = u32::from(h & 0x3ff);
            let f = if exp == 0 && frac == 0 {
                f32::from_bits(sign << 31)
            } else {
                f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
            };
            assert!(
                (f - value).abs() <= value.abs() * 0.002 + 1e-6,
                "value={value} got={f}"
            );
        }
        assert!(matches!(
            f32_to_f16(f32::NAN),
            Err(EncodeError::UnrepresentableValue(_))
        ));
        assert!(matches!(
            f32_to_f16(100_000.0),
            Err(EncodeError::UnrepresentableValue(_))
        ));
        Ok(())
    }

    #[test]
    fn u64_varlen_encodes_all_tiers() -> Result<()> {
        let mut bw = BitWriter::new(64);
        let vals = [0u64, 1, 16, 17, 272, 273, 4096, 1_000_000, u64::MAX];
        for v in vals {
            bw.write_u64_varlen(v);
        }
        let bytes = bw.into_bytes()?;
        assert_ne!(bytes, []);
        Ok(())
    }
}
