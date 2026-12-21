//! MSB-first bit writer over a growable byte buffer.
//!
//! Bits are emitted most-significant first, as the FLAC frame format
//! (RFC 9639) requires. Whole bytes written while byte-aligned take a fast
//! path straight into the buffer.

/// Growable byte sink with an MSB-first bit accumulator.
#[derive(Debug, Default)]
pub struct ByteSink {
    /// Completed bytes.
    buf: Vec<u8>,
    /// Pending bits, right-aligned in the low `acc_bits` bits.
    acc: u64,
    /// Number of pending bits in `acc` (always below 8 between writes).
    acc_bits: u32,
}

impl ByteSink {
    /// Creates an empty sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty sink with room for roughly `capacity` bytes.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            acc: 0,
            acc_bits: 0,
        }
    }

    /// Returns the completed bytes written so far.
    ///
    /// Bits still pending in the accumulator are not included; callers
    /// writing complete frames align to a byte boundary first.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Discards all bytes and pending bits, keeping the allocation.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.acc_bits = 0;
    }

    /// Consumes the sink and returns its bytes.
    #[must_use]
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    /// Writes the low `count` bits of `value`, most-significant first.
    /// `count` must be at most 32.
    pub(crate) fn write_bits(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        debug_assert!(count <= 32);
        let mask = if count >= 32 {
            u64::from(u32::MAX)
        } else {
            (1_u64 << count) - 1
        };
        self.acc = (self.acc << count) | (u64::from(value) & mask);
        self.acc_bits += count;
        while self.acc_bits >= 8 {
            self.acc_bits -= 8;
            let byte = u8::try_from((self.acc >> self.acc_bits) & 0xFF).unwrap_or(0);
            self.buf.push(byte);
            self.acc = if self.acc_bits == 0 {
                0
            } else {
                self.acc & ((1_u64 << self.acc_bits) - 1)
            };
        }
    }

    /// Writes the low `count` bits of a 64-bit `value`, most-significant
    /// first. `count` must be at most 64.
    pub(crate) fn write_bits64(&mut self, value: u64, count: u32) {
        let mut remaining = count;
        while remaining > 0 {
            let take = remaining.min(32);
            let shift = remaining - take;
            let chunk = u32::try_from((value >> shift) & 0xFFFF_FFFF).unwrap_or(u32::MAX);
            self.write_bits(chunk, take);
            remaining -= take;
        }
    }

    /// Writes one bit.
    pub(crate) fn write_bit(&mut self, bit: bool) {
        self.write_bits(u32::from(bit), 1);
    }

    /// Writes `count` bits holding the two's-complement low bits of
    /// `value` (which may be negative).
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "explicit low-bits two's-complement masking for `count` <= 32"
    )]
    pub(crate) fn write_signed(&mut self, value: i64, count: u32) {
        let masked = if count >= 32 {
            value as u32
        } else {
            (value as u32) & ((1_u32 << count) - 1)
        };
        self.write_bits(masked, count);
    }

    /// Writes one byte, taking the whole-byte fast path when aligned.
    pub(crate) fn write_byte(&mut self, byte: u8) {
        if self.acc_bits == 0 {
            self.buf.push(byte);
        } else {
            self.write_bits(u32::from(byte), 8);
        }
    }

    /// Writes a byte slice, taking the fast path when aligned.
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        if self.acc_bits == 0 {
            self.buf.extend_from_slice(bytes);
        } else {
            for &byte in bytes {
                self.write_byte(byte);
            }
        }
    }

    /// Pads with zero bits to the next byte boundary.
    pub(crate) fn align_to_byte(&mut self) {
        if self.acc_bits > 0 {
            let pad = 8 - self.acc_bits;
            self.write_bits(0, pad);
        }
    }
}
