//! Bit packing for DEFLATE: LSB-first bit order plus a byte-refill reader.
//!
//! RFC 1951 packs all fields least-significant bit first. Huffman codes are
//! the one exception: a canonical code is written most-significant bit first,
//! so callers reverse a code before handing it to [`BitWriter::write`].

use crate::Error;

/// Bits held by the reader accumulator.
const ACC_BITS: u32 = 64;
/// Highest bit count still allowing a full byte refill.
const REFILL_LIMIT: u32 = ACC_BITS - 8;

/// Returns the low `count` bits of a mask; `count <= 64`.
const fn mask(count: u32) -> u64 {
    if count >= ACC_BITS {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

/// Returns the low 32 bits of an accumulator value.
const fn low_u32(value: u64) -> u32 {
    let bytes = value.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Fails with [`Error::OutputTooLarge`] when `needed` more bytes would pass
/// the caller's cap.
pub(crate) fn check_output(max_output: usize, produced: usize, needed: usize) -> Result<(), Error> {
    match max_output.checked_sub(produced) {
        Some(remaining) if remaining >= needed => Ok(()),
        _ => Err(Error::OutputTooLarge),
    }
}

/// Reads LSB-first bit fields, refilling one byte at a time into a 64-bit
/// accumulator.
#[derive(Debug)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            acc: 0,
            nbits: 0,
        }
    }

    /// Pulls whole bytes into the accumulator while there is room.
    fn refill(&mut self) {
        while self.nbits <= REFILL_LIMIT {
            let Some(&byte) = self.data.get(self.pos) else {
                return;
            };
            self.acc |= u64::from(byte) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }

    /// Peeks up to `count` bits (zero-padded past the end) and reports how
    /// many of them were actually available.
    pub(crate) fn peek_upto(&mut self, count: u32) -> (u32, u32) {
        self.refill();
        let value = low_u32(self.acc & mask(count));
        (value, self.nbits.min(count))
    }

    /// Reads `count` bits, or fails when the input ends first.
    pub(crate) fn read(&mut self, count: u32) -> Result<u32, Error> {
        let (value, available) = self.peek_upto(count);
        if available < count {
            return Err(Error::Truncated);
        }
        self.consume(count);
        Ok(value)
    }

    /// Drops `count` buffered bits.
    pub(crate) fn consume(&mut self, count: u32) {
        debug_assert!(count <= self.nbits);
        self.acc >>= count;
        self.nbits -= count;
    }

    /// Drops bits up to the next byte boundary.
    pub(crate) fn align_to_byte(&mut self) {
        let drop = self.nbits % 8;
        self.consume(drop);
    }

    /// Number of whole input bytes fully consumed so far.
    ///
    /// The reader refills eagerly, so buffered whole bytes are subtracted.
    pub(crate) fn bytes_consumed(&self) -> usize {
        self.pos - (self.nbits / 8) as usize
    }

    /// Copies `len` bytes of stored-block payload into `out`.
    ///
    /// The reader must be byte-aligned. The output cap is checked for the
    /// whole chunk before anything is appended.
    pub(crate) fn copy_aligned_bytes(
        &mut self,
        out: &mut Vec<u8>,
        len: usize,
        max_output: usize,
    ) -> Result<(), Error> {
        debug_assert_eq!(self.nbits % 8, 0);
        check_output(max_output, out.len(), len)?;
        let mut remaining = len;
        while remaining > 0 && self.nbits >= 8 {
            // The low byte of the accumulator is the next stream byte.
            out.push(self.acc.to_le_bytes()[0]);
            self.consume(8);
            remaining -= 1;
        }
        let available = self.data.len() - self.pos;
        let take = remaining.min(available);
        out.extend_from_slice(&self.data[self.pos..self.pos + take]);
        self.pos += take;
        remaining -= take;
        if remaining > 0 {
            return Err(Error::Truncated);
        }
        Ok(())
    }
}

/// Packs LSB-first bit fields into bytes.
#[derive(Debug)]
pub(crate) struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            out: Vec::with_capacity(capacity),
            acc: 0,
            nbits: 0,
        }
    }

    /// Appends the low `count` bits of `value`, LSB first.
    pub(crate) fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32);
        self.acc |= u64::from(value) << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            // The low byte of the accumulator is the next stream byte.
            self.out.push(self.acc.to_le_bytes()[0]);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    /// Appends `bytes`; the writer must be byte-aligned.
    pub(crate) fn write_aligned_bytes(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.nbits % 8, 0);
        while self.nbits >= 8 {
            self.out.push(self.acc.to_le_bytes()[0]);
            self.acc >>= 8;
            self.nbits -= 8;
        }
        self.out.extend_from_slice(bytes);
    }

    /// Pads with zero bits up to the next byte boundary.
    pub(crate) fn align_to_byte(&mut self) {
        let pad = (8 - self.nbits % 8) % 8;
        if pad > 0 {
            self.write(0, pad);
        }
    }

    /// Number of bits written so far, including pending partial bits.
    pub(crate) fn bit_len(&self) -> u64 {
        self.out.len() as u64 * 8 + u64::from(self.nbits)
    }

    /// Flushes the final partial byte (zero-padded) and returns the buffer.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.out.push(self.acc.to_le_bytes()[0]);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_reader_roundtrip() -> Result<(), Error> {
        let fields = [(1u32, 1u32), (0b101, 3), (0xFFFF, 16), (0, 5), (0x1FFF, 13)];
        let mut writer = BitWriter::with_capacity(8);
        for &(value, count) in &fields {
            writer.write(value, count);
        }
        let bytes = writer.finish();
        let mut reader = BitReader::new(&bytes);
        for &(value, count) in &fields {
            assert_eq!(reader.read(count)?, value);
        }
        Ok(())
    }

    #[test]
    fn reader_reports_truncation() {
        let mut reader = BitReader::new(&[0xF0]);
        assert!(matches!(reader.read(9), Err(Error::Truncated)));
        assert_eq!(reader.read(4).unwrap_or(0), 0x0);
    }
}
