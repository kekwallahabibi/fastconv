//! Fixed-bit reader (uncompressed header) and the VP9 boolean arithmetic
//! coder/decoder, per spec §9.1–§9.2. The boolean coder state is 16-bit
//! `range`/`value` with a bit budget; probabilities are P(bit == 0) * 256.

#[cfg(any(feature = "decoder", feature = "encoder"))]
use crate::error::{Error, Result};

/// MSB-first fixed-bit reader over a byte slice (spec §9.1).
#[cfg(feature = "decoder")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

#[cfg(feature = "decoder")]
impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    /// Byte position, requiring byte alignment (true after trailing bits).
    pub(crate) fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    pub(crate) fn read_bit(&mut self) -> Result<u32> {
        let byte = self
            .data
            .get(self.bit_pos / 8)
            .ok_or_else(|| Error::invalid("VP9 bitstream overrun in fixed-bit header"))?;
        let shift = 7 - (self.bit_pos % 8);
        self.bit_pos = self.bit_pos.saturating_add(1);
        Ok(u32::from((byte >> shift) & 1))
    }

    /// Read `n` bits MSB-first (`f(n)`).
    pub(crate) fn read_bits(&mut self, n: u32) -> Result<u32> {
        let mut value = 0_u32;
        for _ in 0..n {
            value = (value << 1) | self.read_bit()?;
        }
        Ok(value)
    }

    /// Read a signed `s(n)`: n magnitude bits plus a 1-bit sign flag.
    pub(crate) fn read_signed(&mut self, n: u32) -> Result<i32> {
        let magnitude = i32::try_from(self.read_bits(n)?)
            .map_err(|_| Error::invalid("VP9 signed header field overflow"))?;
        let sign = self.read_bit()?;
        Ok(if sign == 1 { -magnitude } else { magnitude })
    }

    /// Skip zero bits to the next byte boundary (trailing bits, §6.1.1).
    pub(crate) fn align_byte(&mut self) -> Result<()> {
        while !self.bit_pos.is_multiple_of(8) {
            if self.read_bit()? != 0 {
                return Err(Error::invalid("VP9 trailing bit is not zero"));
            }
        }
        Ok(())
    }
}

/// VP9 boolean decoder (spec §9.2).
#[cfg(feature = "decoder")]
#[derive(Debug, Clone)]
pub(crate) struct BoolDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u32,
    value: u32,
    range: u32,
    max_bits: i64,
    // Set when symbols demanded bits past the partition end; exit_bool
    // reports it as an overrun instead of decoding zero-padded garbage.
    overread: bool,
}

#[cfg(feature = "decoder")]
impl<'a> BoolDecoder<'a> {
    /// `init_bool(sz)`: seed value with the first byte, then read (and check)
    /// the marker bool with probability 128, which must decode to 0.
    pub(crate) fn new(data: &'a [u8]) -> Result<Self> {
        let first = *data
            .first()
            .ok_or_else(|| Error::invalid("VP9 boolean partition is empty"))?;
        let mut dec = Self {
            data,
            byte_pos: 1,
            bit_buf: 0,
            bit_count: 0,
            value: u32::from(first),
            range: 255,
            max_bits: i64::try_from(data.len())
                .map_err(|_| Error::invalid("VP9 partition size overflow"))?
                .saturating_mul(8)
                .saturating_sub(8),
            overread: false,
        };
        if dec.read_bool(128) != 0 {
            return Err(Error::invalid("VP9 boolean marker is not zero"));
        }
        Ok(dec)
    }

    fn read_bit(&mut self) -> u32 {
        if self.max_bits <= 0 {
            self.overread = true;
            return 0;
        }
        self.max_bits -= 1;
        if self.bit_count == 0 {
            let byte = self.data.get(self.byte_pos).copied().unwrap_or(0);
            self.byte_pos = self.byte_pos.saturating_add(1);
            self.bit_buf = u32::from(byte);
            self.bit_count = 8;
        }
        // MSB-first refill: bits are consumed from the top of the buffer.
        let bit = self.bit_buf >> 7;
        self.bit_buf = (self.bit_buf << 1) & 0xFF;
        self.bit_count -= 1;
        bit & 1
    }

    /// `read_bool(p)`: decode one boolean with P(0) = p/256 (spec §9.2.2).
    pub(crate) fn read_bool(&mut self, p: u32) -> u32 {
        let prob = p.clamp(1, 255);
        let split = 1 + (((self.range - 1) * prob) >> 8);
        let bit = if self.value < split {
            self.range = split;
            0
        } else {
            self.range -= split;
            self.value -= split;
            1
        };
        while self.range < 128 {
            let new_bit = self.read_bit();
            self.range <<= 1;
            self.value = (self.value << 1) + new_bit;
        }
        bit
    }

    /// `read_literal(n)`: n booleans at p=128, MSB first.
    pub(crate) fn read_literal(&mut self, n: u32) -> u32 {
        let mut x = 0_u32;
        for _ in 0..n {
            x = (x << 1) | self.read_bool(128);
        }
        x
    }

    /// `exit_bool()`: consume padding bits (must be zero on conforming
    /// streams; tolerated here because partitions share fixed byte ranges and
    /// padding content carries no information).
    pub(crate) fn exit_bool(&mut self) -> Result<()> {
        while self.max_bits > 0 {
            let _ = self.read_bit();
        }
        if self.overread {
            return Err(Error::invalid("VP9 boolean partition overrun"));
        }
        Ok(())
    }
}

/// VP9 boolean encoder: the exact inverse of [`BoolDecoder`] (spec §7.2 of
/// the VP8 format guide, whose boolean coder VP9 shares). State is the
/// 8-bit interval `bottom` plus already-emitted bits; a symbol-1 update may
/// overflow `bottom` past 255, in which case a carry propagates into the
/// already-emitted bits. Renormalisation emits the top bit of `bottom`.
/// The marker bool (0 at p=128) is encoded by [`BoolEncoder::new`].
#[cfg(feature = "encoder")]
#[derive(Debug, Clone)]
pub(crate) struct BoolEncoder {
    range: u32,
    bottom: u32,
    bits: Vec<u8>,
    // Latched when a fallible reservation fails or the hard capacity cap is
    // exceeded; finish() then reports the failure instead of the process
    // aborting on allocation growth (R-MEM-02).
    failed: bool,
    cap: usize,
}

#[cfg(feature = "encoder")]
impl BoolEncoder {
    pub(crate) fn new() -> Self {
        let mut enc = Self {
            range: 255,
            bottom: 0,
            bits: Vec::new(),
            failed: false,
            cap: usize::MAX,
        };
        enc.write_bool(0, 128);
        enc
    }

    /// Reserve a bit budget up front (one byte per emitted bit) with a hard
    /// capacity cap: growth beyond `cap` latches failure instead of
    /// allocating, so peak writer memory is bounded by the caller's budget.
    pub(crate) fn with_capacity(bits_budget: usize, cap: usize) -> Result<Self> {
        let mut bits: Vec<u8> = Vec::new();
        bits.try_reserve_exact(bits_budget.min(cap))
            .map_err(|_| Error::invalid("VP9 bool encoder allocation failed"))?;
        let mut enc = Self {
            range: 255,
            bottom: 0,
            bits,
            failed: false,
            cap,
        };
        enc.write_bool(0, 128);
        Ok(enc)
    }

    fn ensure_capacity(&mut self, extra: usize) {
        if self.failed {
            return;
        }
        if self.bits.len().saturating_add(extra) > self.cap {
            self.failed = true;
            return;
        }
        let available = self.bits.capacity() - self.bits.len();
        if available < extra {
            let need = extra - available;
            if self.bits.try_reserve(need).is_err() {
                self.failed = true;
            }
        }
    }

    /// Number of bits emitted so far (for trial-cost estimates).
    #[must_use]
    pub(crate) fn bit_len(&self) -> usize {
        self.bits.len()
    }

    fn carry(&mut self) {
        self.ensure_capacity(1);
        if self.failed {
            return;
        }
        let mut i = self.bits.len();
        while i > 0 {
            i -= 1;
            if self.bits[i] == 1 {
                self.bits[i] = 0;
            } else {
                self.bits[i] = 1;
                return;
            }
        }
        self.bits.insert(0, 1);
    }

    fn renormalise(&mut self) {
        while self.range < 128 {
            self.ensure_capacity(1);
            if self.failed {
                return;
            }
            self.bits
                .push(u8::try_from((self.bottom >> 7) & 1).unwrap_or(0));
            self.bottom = (self.bottom << 1) & 0xFF;
            self.range <<= 1;
        }
    }

    /// Encode one boolean with P(0) = p/256.
    pub(crate) fn write_bool(&mut self, bit: u32, p: u32) {
        if self.failed {
            return;
        }
        let prob = p.clamp(1, 255);
        let split = 1 + (((self.range - 1) * prob) >> 8);
        if bit == 0 {
            self.range = split;
        } else {
            self.bottom += split;
            self.range -= split;
            if self.bottom > 255 {
                self.bottom -= 256;
                self.carry();
            }
        }
        self.renormalise();
    }

    pub(crate) fn write_literal(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            self.write_bool((value >> i) & 1, 128);
        }
    }

    /// Finish: renormalise, then append the 8 bits of `bottom`, zero-pad to
    /// a byte boundary, and append a zero byte if the final byte would
    /// otherwise look like a superframe marker (0b110xxxxx).
    pub(crate) fn finish(mut self) -> Result<Vec<u8>> {
        self.ensure_capacity(16);
        self.renormalise();
        if self.failed {
            return Err(Error::invalid("VP9 bool encoder allocation failed"));
        }
        for i in (0..8).rev() {
            self.bits
                .push(u8::try_from((self.bottom >> i) & 1).unwrap_or(0));
        }
        let mut out: Vec<u8> = Vec::new();
        out.try_reserve_exact(self.bits.len() / 8 + 2)
            .map_err(|_| Error::invalid("VP9 packed output allocation failed"))?;
        for chunk in self.bits.chunks(8) {
            let mut byte = 0_u8;
            for &bit in chunk {
                byte = (byte << 1) | (bit & 1);
            }
            byte <<= 8 - u32::try_from(chunk.len()).unwrap_or(8);
            out.push(byte);
        }
        if out.is_empty() {
            out.push(0);
        }
        if let Some(last) = out.last()
            && last & 0xE0 == 0xC0
        {
            out.push(0);
        }
        Ok(out)
    }
}

#[cfg(feature = "encoder")]
impl Default for BoolEncoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, feature = "decoder", feature = "encoder"))]
mod tests {
    use super::{BoolDecoder, BoolEncoder};

    #[test]
    fn bool_codec_roundtrips() -> Result<(), crate::error::Error> {
        // Deterministic pseudo-random symbol/probability sequence (LCG).
        let mut state = 0x1234_5678_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 16
        };
        let mut symbols: Vec<(u32, u32)> = Vec::new();
        let mut enc = BoolEncoder::new();
        for _ in 0..5000 {
            let bit = next() & 1;
            let prob = (next() % 255) + 1;
            symbols.push((bit, prob));
            enc.write_bool(bit, prob);
        }
        let bytes = enc.finish()?;
        assert_ne!(bytes, [] as [u8; 0]);
        let mut dec = BoolDecoder::new(&bytes)?;
        for (bit, prob) in symbols {
            let got = dec.read_bool(prob);
            assert_eq!(got, bit, "prob {prob}");
        }
        Ok(())
    }
}
