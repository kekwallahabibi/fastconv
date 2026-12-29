//! MSB-first bit reader over one RBSP. Every read is length-checked: running
//! past the end is [`Error::Truncated`], never zero padding, so a truncated
//! parameter set cannot fabricate plausible-looking fields (R-CODEC-02).

use crate::{Error, Result};

/// Bit reader for a single RBSP byte string.
pub(crate) struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    /// Reads `count` (at most 32) bits as an unsigned integer. One bounds
    /// check spans the whole read: the bytes covering
    /// `[bit_pos, bit_pos+count)` are loaded big-endian into a `u64` and the
    /// field is extracted with a single shift/mask.
    pub(crate) fn read_bits(&mut self, count: u32) -> Result<u32> {
        if count > 32 {
            return Err(Error::Invalid("bit read larger than 32 bits"));
        }
        if count == 0 {
            return Ok(0);
        }
        let count_usize = count as usize;
        let end = self
            .bit_pos
            .checked_add(count_usize)
            .ok_or(Error::Overflow("bit offset overflow"))?;
        if end.div_ceil(8) > self.bytes.len() {
            return Err(Error::Truncated("unexpected end of RBSP"));
        }
        let byte_idx = self.bit_pos / 8;
        let bit_shift = self.bit_pos % 8;
        let take = (bit_shift + count_usize).div_ceil(8);
        let mut word: u64 = 0;
        for offset in 0..take {
            let byte = self.bytes.get(byte_idx + offset).copied().unwrap_or(0);
            word = (word << 8) | u64::from(byte);
        }
        let drop = take * 8 - bit_shift - count_usize;
        let mask = (1_u64 << count) - 1;
        let value = u32::try_from((word >> drop) & mask)
            .map_err(|_| Error::Overflow("bit field overflow"))?;
        self.bit_pos = end;
        Ok(value)
    }

    /// Bits not yet consumed. Each further Exp-Golomb entry costs at least
    /// one bit, so this bounds untrusted table sizes before allocating.
    pub(crate) fn remaining_bits(&self) -> usize {
        self.bytes
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    /// Consumes `byte_alignment()` (§7.3.2.11): one `1` bit followed by zero
    /// bits up to the next byte boundary, returning that byte offset.
    #[cfg(feature = "decoder")]
    pub(crate) fn read_byte_alignment(&mut self) -> Result<usize> {
        if !self.read_flag()? {
            return Err(Error::Invalid("alignment_bit_equal_to_one"));
        }
        let rem = self.bit_pos % 8;
        if rem != 0 {
            let pad = 8 - rem;
            let bits = self.read_bits(u32::try_from(pad).unwrap_or(0))?;
            if bits != 0 {
                return Err(Error::Invalid("alignment_bit_equal_to_zero"));
            }
        }
        Ok(self.bit_pos / 8)
    }

    /// Reads one bit as a flag.
    pub(crate) fn read_flag(&mut self) -> Result<bool> {
        Ok(self.read_bits(1)? != 0)
    }

    /// Skips `count` bits without materialising them.
    pub(crate) fn skip_bits(&mut self, count: usize) -> Result<()> {
        let next = self
            .bit_pos
            .checked_add(count)
            .ok_or(Error::Overflow("bit offset overflow"))?;
        if next.div_ceil(8) > self.bytes.len() {
            return Err(Error::Truncated("unexpected end of RBSP"));
        }
        self.bit_pos = next;
        Ok(())
    }

    /// Unsigned Exp-Golomb `ue(v)` (§9.2). Leading-zero counts above 31 are
    /// rejected so the value always fits the `u32` result.
    pub(crate) fn read_ue(&mut self) -> Result<u32> {
        let mut leading_zeros: u32 = 0;
        while self.read_bits(1)? == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return Err(Error::Invalid("Exp-Golomb code exceeds 31 bits"));
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(leading_zeros)?;
        let base = 1_u32
            .checked_shl(leading_zeros)
            .and_then(|value| value.checked_sub(1))
            .ok_or(Error::Overflow("Exp-Golomb value overflow"))?;
        base.checked_add(suffix)
            .ok_or(Error::Overflow("Exp-Golomb value overflow"))
    }

    /// `ue(v)` with a spec maximum; values above `max` are invalid.
    pub(crate) fn read_ue_max(&mut self, max: u32) -> Result<u32> {
        let value = self.read_ue()?;
        if value > max {
            return Err(Error::Invalid("Exp-Golomb value exceeds maximum"));
        }
        Ok(value)
    }

    /// Signed Exp-Golomb `se(v)` (§9.3): codeNum `k` maps through
    /// `(-1)^(k+1) * ceil(k/2)`.
    pub(crate) fn read_se(&mut self) -> Result<i32> {
        let code = i64::from(self.read_ue()?);
        let magnitude = (code + 1) / 2;
        let signed = if code % 2 == 0 { -magnitude } else { magnitude };
        i32::try_from(signed).map_err(|_| Error::Overflow("signed Exp-Golomb overflow"))
    }
}

#[cfg(test)]
mod tests {
    use super::BitReader;

    #[test]
    fn reads_bits_msb_first_and_rejects_truncation() -> Result<(), crate::Error> {
        // 0b1010_0110 0b1100_0000
        let mut r = BitReader::new(&[0xA6, 0xC0]);
        assert_eq!(r.read_bits(4)?, 0b1010);
        assert_eq!(r.read_bits(4)?, 0b0110);
        assert!(r.read_flag()?);
        assert!(r.read_flag()?);
        assert_eq!(r.read_bits(4)?, 0);
        assert_eq!(r.read_bits(2)?, 0);
        assert!(matches!(r.read_bits(1), Err(crate::Error::Truncated(_))));
        Ok(())
    }

    #[test]
    fn exp_golomb_round_trip_values() -> Result<(), crate::Error> {
        // ue(0)="1", ue(1)="010", ue(2)="011", ue(5)="00110"; se(-1) is
        // codeNum 2 = "011".
        let mut r = BitReader::new(&[0b1000_0000]);
        assert_eq!(r.read_ue()?, 0);
        let mut r = BitReader::new(&[0b0100_0000]);
        assert_eq!(r.read_ue()?, 1);
        let mut r = BitReader::new(&[0b0110_0000]);
        assert_eq!(r.read_ue()?, 2);
        let mut r = BitReader::new(&[0b0011_0000]);
        assert_eq!(r.read_ue()?, 5);
        let mut r = BitReader::new(&[0b0110_0000]);
        assert_eq!(r.read_se()?, -1);
        let mut r = BitReader::new(&[0b1000_0000]);
        assert_eq!(r.read_se()?, 0);
        Ok(())
    }

    #[test]
    fn overlong_exp_golomb_is_rejected() {
        let mut r = BitReader::new(&[0_u8; 8]);
        assert!(r.read_ue().is_err());
    }
}
