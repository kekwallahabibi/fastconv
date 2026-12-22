//! MSB-first bit packing for the ALAC bitstream.

/// Accumulates bits most-significant-bit first; the final byte is zero-padded.
///
/// The backing buffer is reserved once up front, so writing never allocates:
/// a packet that would exceed the reserved capacity latches an overflow and
/// [`BitWriter::into_bytes`] returns `None` instead of growing or truncating.
#[derive(Clone, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
    capacity: usize,
    overflowed: bool,
}

impl BitWriter {
    /// Starts with room for `capacity` bytes, or `None` when that reservation
    /// fails.
    pub fn with_capacity(capacity: usize) -> Option<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve(capacity).ok()?;
        Some(Self {
            bytes,
            bit_len: 0,
            capacity,
            overflowed: false,
        })
    }

    pub fn write_bits(&mut self, value: u32, count: u32) {
        for shift in (0..count).rev() {
            self.write_bit((value >> shift) & 1);
        }
    }

    pub fn write_signed(&mut self, value: i32, count: u32) {
        let masked = if count >= 32 {
            value.cast_unsigned()
        } else if count == 0 {
            0
        } else {
            value.cast_unsigned() & ((1_u32 << count) - 1)
        };
        self.write_bits(masked, count);
    }

    pub fn write_ones(&mut self, count: u32) {
        for _ in 0..count {
            self.write_bit(1);
        }
    }

    /// The packed bytes, or `None` when the packet exceeded the reserved
    /// capacity and was latched as overflowed.
    pub fn into_bytes(self) -> Option<Vec<u8>> {
        if self.overflowed {
            None
        } else {
            Some(self.bytes)
        }
    }

    fn write_bit(&mut self, bit: u32) {
        if self.overflowed {
            return;
        }
        let byte_index = self.bit_len / 8;
        if byte_index == self.bytes.len() {
            if self.bytes.len() >= self.capacity {
                self.overflowed = true;
                return;
            }
            // Still inside the successful reservation above: no allocation.
            self.bytes.push(0);
        }
        if bit != 0 {
            let offset = u8::try_from(self.bit_len % 8).unwrap_or(0);
            let shift = 7 - offset;
            if let Some(byte) = self.bytes.get_mut(byte_index) {
                *byte |= 1_u8 << shift;
            }
        }
        self.bit_len += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_within_capacity_pack_msb_first() {
        let mut writer = BitWriter::with_capacity(2).unwrap_or_default();
        writer.write_bits(0b1010_0101, 8);
        writer.write_bits(0b0000_0011, 2);
        assert_eq!(writer.into_bytes(), Some(vec![0b1010_0101, 0b1100_0000]));
    }

    #[test]
    fn overflow_latches_instead_of_growing() {
        let mut writer = BitWriter::with_capacity(1).unwrap_or_default();
        writer.write_bits(0xFFFF, 16);
        assert!(writer.into_bytes().is_none());
    }
}
