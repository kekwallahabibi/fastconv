//! MSB-first (FLAC/ALAC) and LSB-first (Vorbis) bit readers.

use crate::error::{Error, Result};

/// MSB-first bit reader over a byte slice (used by FLAC and ALAC).
#[derive(Debug, Clone)]
pub struct BitReaderMsb<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReaderMsb<'a> {
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[must_use]
    pub const fn byte_pos(&self) -> usize {
        self.byte_pos
    }

    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            0
        } else {
            (self.data.len() - self.byte_pos)
                .saturating_mul(8)
                .saturating_sub(self.bit_pos as usize)
        }
    }

    #[must_use]
    pub const fn is_aligned(&self) -> bool {
        self.bit_pos == 0
    }

    /// Reads 1 bit as `bool`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] at EOF.
    pub fn read_bit(&mut self) -> Result<bool> {
        let &byte = self
            .data
            .get(self.byte_pos)
            .ok_or_else(|| Error::invalid("unexpected EOF reading bit"))?;
        let shift = 7 - self.bit_pos;
        let bit = ((byte >> shift) & 1) != 0;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    /// Reads up to 32 bits MSB-first into a `u32`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if fewer than `count` bits remain.
    pub fn read_u32(&mut self, mut count: u32) -> Result<u32> {
        if count > 32 {
            return Err(Error::invalid("read_u32 bit count exceeds 32"));
        }
        let mut out = 0_u32;
        while count > 0 {
            let &byte = self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| Error::invalid("unexpected EOF reading bits"))?;
            let avail = u32::from(8 - self.bit_pos);
            let take = count.min(avail);
            let shift = avail - take;
            let mask = (1_u32 << take) - 1;
            let chunk = (u32::from(byte) >> shift) & mask;
            out = (out << take) | chunk;
            self.bit_pos += u8::try_from(take).unwrap_or(8);
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            count -= take;
        }
        Ok(out)
    }

    /// Reads up to 64 bits MSB-first into a `u64`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if fewer than `count` bits remain.
    pub fn read_u64(&mut self, count: u32) -> Result<u64> {
        if count > 64 {
            return Err(Error::invalid("read_u64 bit count exceeds 64"));
        }
        if count <= 32 {
            return Ok(u64::from(self.read_u32(count)?));
        }
        let hi = self.read_u32(count - 32)?;
        let lo = self.read_u32(32)?;
        Ok((u64::from(hi) << 32) | u64::from(lo))
    }

    /// Reads a signed two's-complement integer of `count` bits (1..=32).
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if `count` is invalid or EOF is reached.
    pub fn read_i32(&mut self, count: u32) -> Result<i32> {
        if count == 0 || count > 32 {
            return Err(Error::invalid("read_i32 bit count out of range"));
        }
        let raw = self.read_u32(count)?;
        if count == 32 {
            return Ok(raw.cast_signed());
        }
        let shift = 32 - count;
        Ok((raw << shift).cast_signed() >> shift)
    }

    /// Reads a signed two's-complement integer of `count` bits (1..=64).
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if `count` is invalid or EOF is reached.
    pub fn read_i64(&mut self, count: u32) -> Result<i64> {
        if count == 0 || count > 64 {
            return Err(Error::invalid("read_i64 bit count out of range"));
        }
        let raw = self.read_u64(count)?;
        if count == 64 {
            return Ok(raw.cast_signed());
        }
        let shift = 64 - count;
        Ok((raw << shift).cast_signed() >> shift)
    }

    /// Counts consecutive zero bits until a `1` bit is consumed (FLAC unary).
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] on EOF or if more than `max_zeros` zeros appear.
    pub fn read_unary_zeros(&mut self, max_zeros: u32) -> Result<u32> {
        let mut zeros = 0_u32;
        loop {
            let &byte = self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| Error::invalid("unexpected EOF reading unary code"))?;
            let avail = 8 - self.bit_pos;
            let shifted = (byte << self.bit_pos) >> self.bit_pos;
            let lead = shifted
                .leading_zeros()
                .saturating_sub(u32::from(self.bit_pos));
            let avail_u32 = u32::from(avail);
            if lead < avail_u32 {
                zeros = zeros
                    .checked_add(lead)
                    .ok_or_else(|| Error::invalid("unary code overflow"))?;
                if zeros > max_zeros {
                    return Err(Error::invalid("unary code exceeded maximum"));
                }
                let advance = u8::try_from(lead + 1).unwrap_or(8);
                self.bit_pos += advance;
                if self.bit_pos == 8 {
                    self.bit_pos = 0;
                    self.byte_pos += 1;
                }
                return Ok(zeros);
            }
            zeros = zeros
                .checked_add(avail_u32)
                .ok_or_else(|| Error::invalid("unary code overflow"))?;
            if zeros > max_zeros {
                return Err(Error::invalid("unary code exceeded maximum"));
            }
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    /// Advances to the next byte boundary if not already aligned.
    pub fn align_to_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    /// Advances to the next byte boundary and verifies padding bits are zero.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if padding bits are non-zero.
    pub fn align_to_byte_zero(&mut self) -> Result<()> {
        if self.bit_pos != 0 {
            let &byte = self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| Error::invalid("unexpected EOF aligning byte"))?;
            let mask = (1_u8 << (8 - self.bit_pos)) - 1;
            if (byte & mask) != 0 {
                return Err(Error::invalid("non-zero padding bits before byte boundary"));
            }
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(())
    }

    /// Reads an exact slice of bytes while byte-aligned.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if unaligned or EOF is reached.
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.bit_pos != 0 {
            return Err(Error::invalid("read_bytes called while unaligned"));
        }
        let end = self
            .byte_pos
            .checked_add(len)
            .ok_or_else(|| Error::invalid("read_bytes overflow"))?;
        let slice = self
            .data
            .get(self.byte_pos..end)
            .ok_or_else(|| Error::invalid("unexpected EOF reading bytes"))?;
        self.byte_pos = end;
        Ok(slice)
    }

    /// Counts consecutive `1` bits up to `max_ones` (stops at first `0` and consumes it if present).
    /// Returns `(ones, saw_zero)`.
    #[must_use]
    pub fn read_unary_ones(&mut self, max_ones: u32) -> (u32, bool) {
        let mut ones = 0_u32;
        while ones < max_ones {
            let Ok(bit) = self.read_bit() else {
                return (ones, false);
            };
            if bit {
                ones += 1;
            } else {
                return (ones, true);
            }
        }
        (ones, false)
    }

    /// Peeks up to 32 bits without advancing.
    #[must_use]
    pub fn peek_u32(&self, count: u32) -> u32 {
        let mut clone = self.clone();
        clone.read_u32(count).unwrap_or(0)
    }
}

/// LSB-first bit reader over a byte slice (used by Vorbis I).
#[derive(Debug, Clone)]
pub struct BitReaderLsb<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReaderLsb<'a> {
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            0
        } else {
            (self.data.len() - self.byte_pos)
                .saturating_mul(8)
                .saturating_sub(self.bit_pos as usize)
        }
    }

    /// Reads 1 bit LSB-first.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] at EOF.
    pub fn read_bit(&mut self) -> Result<bool> {
        let &byte = self
            .data
            .get(self.byte_pos)
            .ok_or_else(|| Error::invalid("unexpected EOF reading Vorbis bit"))?;
        let bit = ((byte >> self.bit_pos) & 1) != 0;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    /// Reads up to 32 bits LSB-first into a `u32`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if fewer than `count` bits remain.
    pub fn read_u32(&mut self, mut count: u32) -> Result<u32> {
        if count > 32 {
            return Err(Error::invalid("Vorbis read_u32 bit count exceeds 32"));
        }
        let mut out = 0_u32;
        let mut filled = 0_u32;
        while count > 0 {
            let &byte = self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| Error::invalid("unexpected EOF reading Vorbis bits"))?;
            let avail = u32::from(8 - self.bit_pos);
            let take = count.min(avail);
            let mask = (1_u32 << take) - 1;
            let chunk = (u32::from(byte) >> self.bit_pos) & mask;
            out |= chunk << filled;
            filled += take;
            self.bit_pos += u8::try_from(take).unwrap_or(8);
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            count -= take;
        }
        Ok(out)
    }

    /// Peeks up to 32 bits LSB-first, padding missing trailing bits with zero.
    /// Returns `(bits, available)` where `available <= count`.
    #[must_use]
    pub fn peek_bits_padded(&self, count: u32) -> (u32, u32) {
        let mut out = 0_u32;
        let mut filled = 0_u32;
        let mut byte_pos = self.byte_pos;
        let mut bit_pos = self.bit_pos;
        let mut rem = count.min(32);
        while rem > 0 {
            let Some(&byte) = self.data.get(byte_pos) else {
                break;
            };
            let avail = u32::from(8 - bit_pos);
            let take = rem.min(avail);
            let mask = (1_u32 << take) - 1;
            let chunk = (u32::from(byte) >> bit_pos) & mask;
            out |= chunk << filled;
            filled += take;
            bit_pos += u8::try_from(take).unwrap_or(8);
            if bit_pos == 8 {
                bit_pos = 0;
                byte_pos += 1;
            }
            rem -= take;
        }
        (out, filled)
    }

    /// Advances by `count` bits.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if advancing past EOF.
    pub fn skip_bits(&mut self, count: u32) -> Result<()> {
        let count_usize = usize::try_from(count).unwrap_or(usize::MAX);
        if count_usize > self.bits_remaining() {
            return Err(Error::invalid("unexpected EOF skipping Vorbis bits"));
        }
        let total = usize::from(self.bit_pos) + count_usize;
        self.byte_pos += total / 8;
        self.bit_pos = u8::try_from(total % 8).unwrap_or(0);
        Ok(())
    }

    /// Reads `len` bytes LSB-first (aligned or unaligned).
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] on EOF.
    pub fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| Error::limit("failed to allocate Vorbis byte slice"))?;
        for _ in 0..len {
            out.push(u8::try_from(self.read_u32(8)?).unwrap_or(0));
        }
        Ok(out)
    }
}

/// Vorbis `ilog(x)` (Vorbis I §9.2.1): floor(log2(x)) + 1 for x > 0, else 0.
#[must_use]
pub const fn ilog(x: i32) -> u32 {
    if x <= 0 { 0 } else { 32 - x.leading_zeros() }
}
