//! Bounds-checked AV1 bitstream reader implementing Section 4.10 descriptors:
//! `f(n)`, `uvlc()`, `le(n)`, `leb128()`, `su(n)`, `ns(n)`, `trailing_bits()`,
//! and `byte_alignment()`.

use crate::managed::{Error, Result};

/// MSB-first bit reader over an immutable byte slice.
#[derive(Clone, Debug)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Result<Self> {
        let total_bits = data
            .len()
            .checked_mul(8)
            .ok_or_else(|| Error::limit("bitstream length overflows bit counter"))?;
        Ok(Self {
            data,
            bit_pos: 0,
            total_bits,
        })
    }

    pub(crate) const fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    pub(crate) const fn total_bits(&self) -> usize {
        self.total_bits
    }

    pub(crate) const fn remaining_bits(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    pub(crate) const fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    pub(crate) const fn is_byte_aligned(&self) -> bool {
        self.bit_pos.is_multiple_of(8)
    }

    pub(crate) fn read_bit(&mut self) -> Result<u8> {
        if self.bit_pos >= self.total_bits {
            return Err(Error::invalid("unexpected end of bitstream"));
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok((byte >> shift) & 1)
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_bit()? != 0)
    }

    /// Reads `n` bits (`0 <= n <= 64`) as `u64` (`f(n)`).
    pub(crate) fn read_bits(&mut self, n: u8) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        if n > 64 {
            return Err(Error::invalid(format!("f({n}) exceeds 64 bits")));
        }
        let need = usize::from(n);
        if self.remaining_bits() < need {
            return Err(Error::invalid("unexpected end of bitstream in f(n)"));
        }
        let mut out = 0_u64;
        let mut left = need;
        while left > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let avail = 8 - bit_off;
            let take = avail.min(left);
            let mask = u8::try_from((1_u16 << take) - 1).unwrap_or(u8::MAX);
            let bits = (self.data[byte_idx] >> (avail - take)) & mask;
            out = (out << take) | u64::from(bits);
            self.bit_pos += take;
            left -= take;
        }
        Ok(out)
    }

    pub(crate) fn read_u8(&mut self, n: u8) -> Result<u8> {
        if n > 8 {
            return Err(Error::invalid(format!("f({n}) exceeds 8 bits")));
        }
        let v = self.read_bits(n)?;
        u8::try_from(v).map_err(|_| Error::invalid("f(n) overflow u8"))
    }

    pub(crate) fn read_u16(&mut self, n: u8) -> Result<u16> {
        if n > 16 {
            return Err(Error::invalid(format!("f({n}) exceeds 16 bits")));
        }
        let v = self.read_bits(n)?;
        u16::try_from(v).map_err(|_| Error::invalid("f(n) overflow u16"))
    }

    pub(crate) fn read_u32(&mut self, n: u8) -> Result<u32> {
        if n > 32 {
            return Err(Error::invalid(format!("f({n}) exceeds 32 bits")));
        }
        let v = self.read_bits(n)?;
        u32::try_from(v).map_err(|_| Error::invalid("f(n) overflow u32"))
    }

    /// Section 4.10.3: `uvlc()`.
    pub(crate) fn read_uvlc(&mut self) -> Result<u32> {
        let mut leading_zeros = 0_u32;
        while !self.read_bool()? {
            leading_zeros = leading_zeros.saturating_add(1);
        }
        if leading_zeros >= 32 {
            return Ok(u32::MAX);
        }
        let lz = u8::try_from(leading_zeros).map_err(|_| Error::invalid("uvlc overflow"))?;
        let val = self.read_bits(lz)?;
        let base = (1_u64 << lz) - 1;
        u32::try_from(val.saturating_add(base)).map_err(|_| Error::invalid("uvlc overflow"))
    }

    /// Section 4.10.4: `le(n)` where `n` is bytes (`1..=4`).
    #[allow(dead_code, reason = "part of AV1 Section 4.10 descriptor surface")]
    pub(crate) fn read_le(&mut self, bytes: u8) -> Result<u32> {
        if !self.is_byte_aligned() {
            return Err(Error::invalid("le(n) requires byte alignment"));
        }
        if bytes > 4 {
            return Err(Error::invalid("le(n) supports at most 4 bytes"));
        }
        let mut t = 0_u32;
        for i in 0..bytes {
            let b = self.read_u8(8)?;
            t |= u32::from(b) << (i * 8);
        }
        Ok(t)
    }

    /// Section 4.10.5: `leb128()`.
    pub(crate) fn read_leb128(&mut self) -> Result<u64> {
        if !self.is_byte_aligned() {
            return Err(Error::invalid("leb128() requires byte alignment"));
        }
        let mut value = 0_u64;
        for i in 0..8_u8 {
            let byte = self.read_u8(8)?;
            value |= u64::from(byte & 0x7F) << (i * 7);
            if (byte & 0x80) == 0 {
                if value > u64::from(u32::MAX) {
                    return Err(Error::invalid("leb128 value exceeds u32::MAX"));
                }
                return Ok(value);
            }
        }
        Err(Error::invalid("leb128 exceeds 8 bytes"))
    }

    /// Section 4.10.6: `su(n)` signed two's complement `n`-bit integer.
    pub(crate) fn read_su(&mut self, n: u8) -> Result<i32> {
        if n == 0 || n > 32 {
            return Err(Error::invalid(format!("invalid su({n}) width")));
        }
        let raw = self.read_bits(n)?;
        let sign_mask = 1_u64 << (n - 1);
        let extended = if (raw & sign_mask) != 0 {
            let sub = 1_i64 << n;
            i64::try_from(raw)
                .map_err(|_| Error::invalid("su(n) overflow"))?
                .saturating_sub(sub)
        } else {
            i64::try_from(raw).map_err(|_| Error::invalid("su(n) overflow"))?
        };
        i32::try_from(extended).map_err(|_| Error::invalid("su(n) overflow i32"))
    }

    /// Section 4.10.7: `ns(n)` non-symmetric unsigned integer in `0..n`.
    pub(crate) fn read_ns(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Err(Error::invalid("ns(0) is undefined"));
        }
        if n == 1 {
            return Ok(0);
        }
        let w = floor_log2_u32(n) + 1;
        let m = (1_u32 << w) - n;
        let v = self.read_u32(w - 1)?;
        if v < m {
            return Ok(v);
        }
        let extra = self.read_u32(1)?;
        Ok((v << 1) - m + extra)
    }

    /// Section 5.3.4: `trailing_bits()`.
    pub(crate) fn trailing_bits(&mut self) -> Result<()> {
        let one = self.read_bit()?;
        if one != 1 {
            return Err(Error::invalid("trailing_bits missing leading 1 bit"));
        }
        while !self.is_byte_aligned() {
            let zero = self.read_bit()?;
            if zero != 0 {
                return Err(Error::invalid("trailing_bits has non-zero padding bit"));
            }
        }
        Ok(())
    }

    /// Section 5.3.5: `byte_alignment()`.
    pub(crate) fn byte_alignment(&mut self) -> Result<()> {
        while !self.is_byte_aligned() {
            let zero = self.read_bit()?;
            if zero != 0 {
                return Err(Error::invalid("byte_alignment has non-zero padding bit"));
            }
        }
        Ok(())
    }

    /// Skips `bytes` full bytes when byte-aligned and returns the slice.
    pub(crate) fn read_bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        if !self.is_byte_aligned() {
            return Err(Error::invalid("read_bytes requires byte alignment"));
        }
        let start = self.byte_pos();
        let end = start
            .checked_add(count)
            .ok_or_else(|| Error::invalid("byte slice offset overflow"))?;
        let slice = self
            .data
            .get(start..end)
            .ok_or_else(|| Error::invalid("unexpected end of bitstream reading bytes"))?;
        self.bit_pos = end
            .checked_mul(8)
            .ok_or_else(|| Error::invalid("bit position overflow"))?;
        Ok(slice)
    }

    pub(crate) fn remaining_slice(&self) -> Result<&'a [u8]> {
        if !self.is_byte_aligned() {
            return Err(Error::invalid("remaining_slice requires byte alignment"));
        }
        Ok(&self.data[self.byte_pos()..])
    }
}

/// Section 4.7: `FloorLog2(x)` for `x > 0` (returns `0` for `x == 0`).
#[must_use]
pub(crate) const fn floor_log2_u32(x: u32) -> u8 {
    if x == 0 {
        0
    } else {
        #[allow(clippy::cast_possible_truncation, reason = "31 - leading_zeros <= 31")]
        let v = (31 - x.leading_zeros()) as u8;
        v
    }
}

/// Section 4.7: `CeilLog2(x)` (`tile_log2(1, x)`).
#[must_use]
pub(crate) const fn tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut k = 0_u32;
    while (blk_size << k) < target && k < 31 {
        k += 1;
    }
    k
}

#[must_use]
pub(crate) const fn clip3_i32(x: i32, lo: i32, hi: i32) -> i32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[must_use]
pub(crate) const fn clip1(x: i32, bit_depth: u8) -> u16 {
    let max_val = (1_i32 << bit_depth) - 1;
    let clamped = clip3_i32(x, 0, max_val);
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "clamped to 0..=(1<<12)-1"
    )]
    let out = clamped as u16;
    out
}

/// Section 4.7: `Round2(x, n) = (x + (1 << (n - 1))) >> n` (for `n == 0`, returns `x`).
#[must_use]
pub(crate) const fn round2_i32(x: i32, n: u8) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1_i32 << (n - 1))) >> n
    }
}

#[must_use]
pub(crate) const fn round2_i64(x: i64, n: u8) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1_i64 << (n - 1))) >> n
    }
}

/// Section 4.7: `Round2Signed(x, n)`.
#[must_use]
pub(crate) const fn round2_signed_i32(x: i32, n: u8) -> i32 {
    if x >= 0 {
        round2_i32(x, n)
    } else {
        -round2_i32(-x, n)
    }
}

/// Section 4.7: `Round2Signed(x, n)` for `i64`.
#[must_use]
pub(crate) const fn round2_signed_i64(x: i64, n: u8) -> i64 {
    if x >= 0 {
        round2_i64(x, n)
    } else {
        -round2_i64(-x, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_uvlc_consumes_terminator_after_32_zeros() -> Result<()> {
        // 32 zero bits, terminating 1 bit, then trailing flag 0 bit (padded to 5 bytes).
        let data = [0x00, 0x00, 0x00, 0x00, 0x80];
        let mut br = BitReader::new(&data)?;
        assert_eq!(br.read_uvlc()?, u32::MAX);
        assert_eq!(br.bit_pos(), 33);
        Ok(())
    }
}
