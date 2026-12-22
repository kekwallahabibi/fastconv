//! MSB-first bit reader/writer for the AAC bitstream (ISO/IEC 14496-3 syntax
//! elements are packed most-significant-bit first within each byte).

use crate::{Error, Result};

/// Forward bit reader over a byte slice. Reads past the end are a typed
/// `InvalidData` error, never a panic, so malformed frames fail cleanly.
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[must_use]
    pub fn remaining_bits(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }

    fn bit_at(&self, index: usize) -> Result<u32> {
        let byte = index / 8;
        let Some(&b) = self.data.get(byte) else {
            return Err(Error::invalid("aac: unexpected end of bitstream"));
        };
        let shift = 7 - (index % 8);
        Ok(u32::from((b >> shift) & 1))
    }

    /// Read `n` bits (n <= 32) as an unsigned integer, MSB first.
    pub fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n > 32 || self.remaining_bits() < usize::try_from(n).unwrap_or(usize::MAX) {
            return Err(Error::invalid("aac: unexpected end of bitstream"));
        }
        let mut value: u32 = 0;
        for _ in 0..n {
            value = (value << 1) | self.bit_at(self.pos)?;
            self.pos += 1;
        }
        Ok(value)
    }

    pub fn read_bit(&mut self) -> Result<u32> {
        self.read_bits(1)
    }

    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_bit()? != 0)
    }

    pub fn skip(&mut self, n: u32) -> Result<()> {
        if self.remaining_bits() < usize::try_from(n).unwrap_or(usize::MAX) {
            return Err(Error::invalid("aac: unexpected end of bitstream"));
        }
        self.pos += usize::try_from(n).unwrap_or(0);
        Ok(())
    }

    /// Peek up to `n` bits without consuming. Bits past the available stream
    /// read as zero; the returned count is how many real bits were available.
    /// Used by Huffman decoding near the end of a frame.
    pub fn peek_padded(&self, n: u32) -> (u32, usize) {
        let available = self.remaining_bits().min(usize::try_from(n).unwrap_or(32));
        let mut value: u32 = 0;
        for i in 0..available {
            let bit = self.bit_at(self.pos + i).unwrap_or(0);
            value |= bit << (n - 1 - u32::try_from(i).unwrap_or(u32::MAX));
        }
        (value, available)
    }

    pub fn byte_align(&mut self) {
        let rem = self.pos % 8;
        if rem != 0 {
            self.pos += 8 - rem;
        }
    }
}

/// MSB-first bit writer with fallible, pre-reserved growth. Used for encoded
/// frames whose size is bounded by the AAC frame bit budget.
pub struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    cur_bits: u32,
    total_bits: usize,
}

impl BitWriter {
    pub fn with_capacity(bytes: usize) -> Result<Self> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(bytes)
            .map_err(|_| Error::invalid("aac: allocation failure in bit writer"))?;
        Ok(Self {
            bytes: buf,
            cur: 0,
            cur_bits: 0,
            total_bits: 0,
        })
    }

    #[must_use]
    pub fn bit_len(&self) -> usize {
        self.total_bits
    }

    fn push_byte(&mut self, byte: u8) -> Result<()> {
        if self.bytes.len() == self.bytes.capacity() {
            self.bytes
                .try_reserve(512)
                .map_err(|_| Error::invalid("aac: allocation failure in bit writer"))?;
        }
        self.bytes.push(byte);
        Ok(())
    }

    pub fn write_bits(&mut self, value: u32, n: u32) -> Result<()> {
        for i in (0..n).rev() {
            let bit = ((value >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.cur_bits += 1;
            self.total_bits += 1;
            if self.cur_bits == 8 {
                self.push_byte(self.cur)?;
                self.cur = 0;
                self.cur_bits = 0;
            }
        }
        Ok(())
    }

    pub fn write_bool(&mut self, value: bool) -> Result<()> {
        self.write_bits(u32::from(value), 1)
    }

    /// Write one packed Huffman entry (`code | length << 24`).
    pub fn write_code(&mut self, entry: u32) -> Result<()> {
        self.write_bits(entry & 0x00FF_FFFF, entry >> 24)
    }

    pub fn into_bytes(mut self) -> Vec<u8> {
        if self.cur_bits > 0 {
            let pad = 8 - self.cur_bits;
            self.cur <<= pad;
            // Capacity was reserved for the frame budget; a grow here would
            // only happen on an internal size misestimate. Fall back to a
            // plain push of this single final byte.
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{BitReader, BitWriter};

    #[test]
    fn roundtrip_bits() -> Result<(), Box<dyn std::error::Error>> {
        let mut w = BitWriter::with_capacity(16)?;
        w.write_bits(0b101, 3)?;
        w.write_bits(0xF0, 8)?;
        w.write_bool(true)?;
        assert_eq!(w.bit_len(), 12);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_bits(3)?, 0b101);
        assert_eq!(r.read_bits(8)?, 0xF0);
        assert!(r.read_bool()?);
        assert_eq!(r.read_bits(4)?, 0);
        Ok(())
    }

    #[test]
    fn reader_errors_past_end() {
        let mut r = BitReader::new(&[0xFF]);
        assert!(matches!(r.read_bits(9), Err(crate::Error::InvalidData(_))));
        assert!(matches!(r.skip(9), Err(crate::Error::InvalidData(_))));
    }
}
