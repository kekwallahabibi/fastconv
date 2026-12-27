//! LSB-first bit reader over a byte slice.
//!
//! JPEG XL packs bits little-endian: the first bit of a field is the least
//! significant bit of the first byte it touches. `peek` zero-pads past the
//! end of the buffer (so table lookups near EOF behave like the reference),
//! while `read`/`consume` report [`Error::OutOfBounds`] when they run past
//! the available bytes, which is how truncated streams are detected.

use crate::error::{Error, Result};

/// Returns an `OutOfBounds` error carrying the number of additional bytes
/// that were missing.
fn oob(missing_bits: usize) -> Error {
    Error::OutOfBounds(missing_bits.div_ceil(8))
}

#[derive(Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Total bits consumed since the reader was created.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn total_bits_read(&self) -> usize {
        self.pos
    }

    pub(crate) fn bits_available(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }

    /// Reads `n` bits (n <= 64) as an unsigned integer, first bit = LSB.
    pub(crate) fn read(&mut self, n: usize) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        if n > 64 {
            return Err(Error::InvalidValue("bit count above 64"));
        }
        if self.bits_available() < n {
            return Err(oob(n - self.bits_available()));
        }
        Ok(self.read_unchecked(n))
    }

    fn read_unchecked(&mut self, n: usize) -> u64 {
        let mut value: u64 = 0;
        let mut remaining = n;
        while remaining > 0 {
            let byte_idx = self.pos / 8;
            let bit_idx = self.pos % 8;
            let take = remaining.min(8 - bit_idx).min(64);
            let mask: u64 = if take >= 64 {
                u64::MAX
            } else {
                (1u64 << take) - 1
            };
            let bits = u64::from(self.data[byte_idx] >> bit_idx) & mask;
            let shift = n - remaining;
            value |= bits << shift;
            self.pos += take;
            remaining -= take;
        }
        value
    }

    /// Peeks up to 32 bits without consuming. Missing bits read as zero.
    pub(crate) fn peek(&self, n: usize) -> u64 {
        let mut value: u64 = 0;
        let avail = self.bits_available().min(n);
        let mut remaining = avail;
        let mut base = self.pos;
        while remaining > 0 {
            let byte_idx = base / 8;
            let bit_idx = base % 8;
            let take = remaining.min(8 - bit_idx).min(64);
            let mask: u64 = if take >= 64 {
                u64::MAX
            } else {
                (1u64 << take) - 1
            };
            let bits = u64::from(self.data[byte_idx] >> bit_idx) & mask;
            // Chunk positions are relative to `avail`, not the requested
            // `n`: near the end of the slice fewer than `n` bits remain,
            // and anchoring at `n` would left-shift the peeked value.
            let shift = avail - remaining;
            value |= bits << shift;
            base += take;
            remaining -= take;
        }
        value
    }

    /// Consumes `n` bits, failing if fewer than `n` bits remain.
    pub(crate) fn consume(&mut self, n: usize) -> Result<()> {
        if self.bits_available() < n {
            return Err(oob(n - self.bits_available()));
        }
        self.pos += n;
        Ok(())
    }

    pub(crate) fn skip_bits(&mut self, n: usize) -> Result<()> {
        self.consume(n)
    }

    pub(crate) fn jump_to_byte_boundary(&mut self) {
        self.pos = self.pos.div_ceil(8) * 8;
    }

    /// Reads one byte-aligned byte (the reader must be byte-aligned).
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read_byte_aligned(&mut self) -> Result<u8> {
        debug_assert_eq!(self.pos % 8, 0);
        Ok(self.read(8)? as u8)
    }
}

#[allow(
    clippy::elidable_lifetime_names,
    reason = "named lifetime is required by the constructor signature"
)]
impl<'a> BitReader<'a> {
    /// `U32` selector-coded value: 2-bit selector picks one of four coders,
    /// each either a constant or a fixed-width bit field plus an offset.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn u2s(&mut self, coders: &[U2s; 4]) -> Result<u32> {
        let selector = self.read(2)? as usize;
        coders[selector].read(self)
    }

    /// Variable-length unsigned integer used by extension record sizes.
    pub(crate) fn read_u64_varlen(&mut self) -> Result<u64> {
        match self.read(2)? {
            0 => Ok(0),
            1 => Ok(1 + self.read(4)?),
            2 => Ok(17 + self.read(8)?),
            _ => {
                let mut result: u64 = self.read(12)?;
                let mut shift = 12u32;
                loop {
                    if self.read(1)? == 0 {
                        break;
                    }
                    if shift >= 60 {
                        result |= self.read(4)? << shift;
                        break;
                    }
                    result |= self.read(8)? << shift;
                    shift += 8;
                }
                Ok(result)
            }
        }
    }

    /// Enum fields using the default selector coding:
    /// 0 -> 0, 1 -> 1, 2 -> 4 bits + 2, 3 -> 6 bits + 18.
    pub(crate) fn read_enum(&mut self) -> Result<u32> {
        self.u2s(&[
            U2s::Val(0),
            U2s::Val(1),
            U2s::BitsOffset { n: 4, off: 2 },
            U2s::BitsOffset { n: 6, off: 18 },
        ])
    }

    /// Length-prefixed string: selector-coded length, then raw bytes.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read_string(&mut self) -> Result<String> {
        let len = self.u2s(&[
            U2s::Val(0),
            U2s::Bits(4),
            U2s::BitsOffset { n: 5, off: 16 },
            U2s::BitsOffset { n: 10, off: 48 },
        ])? as usize;
        // Cap allocation by remaining input (R-MEM-02).
        if len * 8 > self.bits_available() {
            return Err(oob(len * 8 - self.bits_available()));
        }
        let mut bytes: Vec<u8> = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..len {
            bytes.push(self.read(8)? as u8);
        }
        // Names in practice are ASCII; lossy conversion mirrors the format's
        // byte-string nature without failing the whole frame.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// IEEE 754 half-precision float stored in 16 bits.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read_f32(&mut self) -> Result<f32> {
        let bits = self.read(16)? as u16;
        let value = f16_to_f32(bits);
        if !value.is_finite() {
            return Err(Error::InvalidValue("non-finite float field"));
        }
        Ok(value)
    }

    /// Skips an extension block list: a variable-length selector bitmask, a
    /// size per set bit, then that many bytes of payload.
    pub(crate) fn read_extensions(&mut self) -> Result<()> {
        let selector = self.read_u64_varlen()?;
        let mut total: u64 = 0;
        for i in 0..64u32 {
            if selector & (1u64 << i) != 0 {
                let size = self.read_u64_varlen()?;
                total = total.checked_add(size).ok_or(Error::SizeOverflow)?;
            }
        }
        let total = usize::try_from(total).map_err(|_| Error::SizeOverflow)?;
        let total_bits = total.checked_mul(8).ok_or(Error::SizeOverflow)?;
        self.skip_bits(total_bits)
    }
}

/// One arm of a selector-coded unsigned integer (`u2S` in the spec tables).
#[derive(Clone, Copy)]
pub(crate) enum U2s {
    Val(u32),
    Bits(usize),
    BitsOffset { n: usize, off: u32 },
}

impl U2s {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(self, br: &mut BitReader<'_>) -> Result<u32> {
        match self {
            U2s::Val(v) => Ok(v),
            U2s::Bits(n) => Ok(br.read(n)? as u32),
            U2s::BitsOffset { n, off } => Ok(br.read(n)? as u32 + off),
        }
    }
}

/// Converts an IEEE 754 binary16 value to binary32.
#[allow(
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) const fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x3ff;
    let out: u32 = match exp {
        0 => {
            if frac == 0 {
                (sign as u32) << 31
            } else {
                // Subnormal: normalize. frac is at most 10 bits.
                let mut e: i32 = -14;
                let mut f: u32 = frac as u32;
                while f & 0x400 == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x3ff;
                ((sign as u32) << 31) | (((e + 127) as u32) << 23) | (f << 13)
            }
        }
        31 => ((sign as u32) << 31) | (0xff << 23) | ((frac as u32) << 13),
        _ => ((sign as u32) << 31) | (((exp as u32) + 112) << 23) | ((frac as u32) << 13),
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod peek_tests {
    use super::BitReader;

    #[test]
    fn peek_matches_read_including_truncated_tail() {
        let data: Vec<u8> = (0..64u32)
            .map(|i| u8::try_from((i * 37 + 11) % 256).unwrap_or(0))
            .collect();
        for pos in 0..data.len() * 8 {
            for n in [1usize, 3, 4, 7, 8, 13, 16] {
                let mut br = BitReader::new(&data);
                br.pos = pos;
                let peeked = br.peek(n);
                let avail = (data.len() * 8 - pos).min(n);
                let mut br2 = BitReader::new(&data);
                br2.pos = pos;
                let readv = br2.read_unchecked(avail);
                assert_eq!(peeked, readv, "pos={pos} n={n}");
            }
        }
    }
}
