//! LSB-first bit packing for Vorbis packets (Vorbis I §3.1 / §9.2.5).
//!
//! Bits are packed low-to-high: the first bit written becomes bit 0 of the
//! first byte. Multi-bit values are written least-significant bit first.
//! Codewords are the exception: they are written most-significant bit first
//! (see `codebook`), matching the reference packet reader.

use std::io;

/// Converts a bounded integer (indices and levels below 2^24 in this crate)
/// to `f32`; every such value is exactly representable.
#[allow(
    clippy::cast_precision_loss,
    reason = "callers pass magnitudes below 2^24, exactly representable in f32"
)]
#[must_use]
pub fn f32_from_i32(value: i32) -> f32 {
    value as f32
}

/// Converts a bounded unsigned integer below 2^24 to `f32` exactly.
#[allow(
    clippy::cast_precision_loss,
    reason = "callers pass magnitudes below 2^24, exactly representable in f32"
)]
#[must_use]
pub fn f32_from_u32(value: u32) -> f32 {
    value as f32
}

/// Narrows an `f64` to the `f32` storage format. Callers pass cosines,
/// window values, or quantizer steps whose narrowing error is far below
/// the quantization step they feed.
#[allow(
    clippy::cast_possible_truncation,
    reason = "narrowing to f32 storage; inputs are bounded cosines/steps"
)]
#[must_use]
pub fn f32_from_f64(value: f64) -> f32 {
    value as f32
}

/// Converts a range-clamped `f32` to `i32`. Callers clamp to small integer
/// ranges (curve indices 0..=255, quantizer levels) before calling.
#[allow(
    clippy::cast_possible_truncation,
    reason = "callers clamp to small integer ranges before converting"
)]
#[must_use]
pub fn i32_from_f32(value: f32) -> i32 {
    value as i32
}

/// Returns the position of the highest set bit in the two's-complement value
/// `x` (Vorbis I §9.2.1): `ilog(0) == 0`, `ilog(1) == 1`, `ilog(2..=3) == 2`.
#[must_use]
pub fn ilog(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// LSB-first bit writer over a growable byte buffer.
pub struct BitWriter {
    bytes: Vec<u8>,
    /// Pending bits, low bits first; `nbits` bits are valid.
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    /// Creates an empty writer.
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    /// Creates a writer with room for roughly `capacity` more bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the reservation fails.
    pub fn with_capacity(capacity: usize) -> io::Result<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve(capacity).map_err(io::Error::from)?;
        Ok(Self {
            bytes,
            acc: 0,
            nbits: 0,
        })
    }

    /// Writes the low `count` bits of `value` (least-significant bit first).
    /// `count` must be at most 32; excess bits of `value` are ignored.
    ///
    /// # Errors
    ///
    /// Returns an error if growing the output buffer fails.
    pub fn write_bits(&mut self, value: u32, count: u32) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        debug_assert!(count <= 32);
        let masked = if count >= 32 {
            u64::from(value)
        } else {
            u64::from(value) & ((1_u64 << count) - 1)
        };
        self.acc |= masked << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            if self.bytes.len() == self.bytes.capacity() {
                self.bytes.try_reserve(1024).map_err(io::Error::from)?;
            }
            self.bytes
                .push(u8::try_from(self.acc & 0xFF).unwrap_or(0xFF));
            self.acc >>= 8;
            self.nbits -= 8;
        }
        Ok(())
    }

    /// Writes a single bit.
    ///
    /// # Errors
    ///
    /// Returns an error if growing the output buffer fails.
    pub fn write_bit(&mut self, bit: bool) -> io::Result<()> {
        self.write_bits(u32::from(bit), 1)
    }

    /// Writes a Huffman codeword most-significant bit first.
    ///
    /// # Errors
    ///
    /// Returns an error if growing the output buffer fails.
    pub fn write_codeword(&mut self, codeword: u32, length: u8) -> io::Result<()> {
        let length = u32::from(length);
        for shift in (0..length).rev() {
            self.write_bits((codeword >> shift) & 1, 1)?;
        }
        Ok(())
    }

    /// Pads the final partial byte with zero bits and returns the packet.
    ///
    /// # Errors
    ///
    /// Returns an error if growing the output buffer fails.
    pub fn into_bytes(mut self) -> io::Result<Vec<u8>> {
        if self.nbits > 0 {
            if self.bytes.len() == self.bytes.capacity() {
                self.bytes.try_reserve(1).map_err(io::Error::from)?;
            }
            self.bytes
                .push(u8::try_from(self.acc & 0xFF).unwrap_or(0xFF));
            self.acc = 0;
            self.nbits = 0;
        }
        Ok(self.bytes)
    }
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ilog_matches_spec() {
        assert_eq!(ilog(0), 0);
        assert_eq!(ilog(1), 1);
        assert_eq!(ilog(2), 2);
        assert_eq!(ilog(3), 2);
        assert_eq!(ilog(4), 3);
        assert_eq!(ilog(255), 8);
        assert_eq!(ilog(256), 9);
    }

    #[test]
    fn bits_pack_lsb_first() -> io::Result<()> {
        let mut w = BitWriter::new();
        w.write_bits(0b101, 3)?;
        w.write_bits(0b11, 2)?;
        // Bits in order: 1,0,1,1,1 then zero padding -> 0b00011101.
        assert_eq!(w.into_bytes()?, vec![0b0001_1101]);
        Ok(())
    }

    #[test]
    fn codewords_pack_msb_first() -> io::Result<()> {
        let mut w = BitWriter::new();
        // Codeword 0b110 (len 3) then bit 1: stream bits 1,1,0,1 -> 0b00001011.
        w.write_codeword(0b110, 3)?;
        w.write_bit(true)?;
        assert_eq!(w.into_bytes()?, vec![0b0000_1011]);
        Ok(())
    }
}
