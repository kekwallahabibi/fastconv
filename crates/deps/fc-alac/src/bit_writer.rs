//! MSB-first bit packing for the ALAC bitstream.

/// Accumulates bits most-significant-bit first; the final byte is zero-padded.
#[derive(Clone, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    /// Starts with room for `capacity` bytes when the reservation succeeds;
    /// on failure the writer simply grows as before.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut bytes = Vec::new();
        let _ = bytes.try_reserve(capacity);
        Self { bytes, bit_len: 0 }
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

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    fn write_bit(&mut self, bit: u32) {
        let byte_index = self.bit_len / 8;
        if byte_index == self.bytes.len() {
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
