//! MSB-first bit reader/writer, Exp-Golomb codes, RBSP emulation
//! prevention stripping/insertion and Annex-B NAL splitting.

use crate::DecodeError;

/// MSB-first bit reader over an RBSP byte slice.
#[cfg(any(feature = "decoder", feature = "encoder"))]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Absolute bit position.
    pos: usize,
}

#[cfg(any(feature = "decoder", feature = "encoder"))]
impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Underlying RBSP bytes (for the CABAC engine sharing the stream).
    pub(crate) const fn bytes(&self) -> &[u8] {
        self.data
    }

    pub(crate) fn bits_left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }

    /// True when every remaining bit is RBSP trailing bits: exactly one
    /// `rbsp_stop_one_bit` followed by alignment zeros (possibly zero
    /// padding bytes). An empty or all-zero remainder is NOT trailing
    /// bits — it means the slice data ran out (truncated), since every
    /// encoded slice carries its stop bit.
    pub(crate) fn at_trailing_only(&self) -> bool {
        // The stop bit directly follows the last syntax element: the
        // first remaining bit must be that 1 (leading zeros are data
        // that was never consumed, i.e. a truncated/invalid slice).
        let total0 = self.data.len().saturating_mul(8);
        if self.pos >= total0 || (self.data[self.pos / 8] >> (7 - (self.pos % 8))) & 1 == 0 {
            return false;
        }
        let mut seen_stop = false;
        let mut pos = self.pos;
        let total = self.data.len().saturating_mul(8);
        while pos < total {
            let byte = self.data[pos / 8];
            let bit = (byte >> (7 - (pos % 8))) & 1;
            if bit == 1 {
                if seen_stop {
                    return false;
                }
                seen_stop = true;
            }
            pos += 1;
        }
        seen_stop
    }

    pub(crate) fn read_bit(&mut self) -> Result<u32, DecodeError> {
        let byte_idx = self.pos / 8;
        let byte = self
            .data
            .get(byte_idx)
            .copied()
            .ok_or(DecodeError::Truncated)?;
        let shift = 7 - (self.pos % 8);
        self.pos = self.pos.saturating_add(1);
        Ok(u32::from((byte >> shift) & 1))
    }

    pub(crate) fn read_bits(&mut self, n: u32) -> Result<u32, DecodeError> {
        let mut value = 0_u32;
        for _ in 0..n {
            value = (value << 1) | self.read_bit()?;
        }
        Ok(value)
    }

    /// Unsigned Exp-Golomb (`ue(v)`).
    pub(crate) fn ue(&mut self) -> Result<u32, DecodeError> {
        let mut zeros = 0_u32;
        loop {
            if self.read_bit()? == 1 {
                break;
            }
            zeros = zeros
                .checked_add(1)
                .ok_or(DecodeError::Invalid("ue prefix"))?;
            if zeros > 31 {
                return Err(DecodeError::Invalid("ue prefix too long"));
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(zeros)?;
        ((1_u64 << zeros) - 1 + u64::from(suffix))
            .try_into()
            .map_err(|_| DecodeError::Invalid("ue overflow"))
    }

    /// Signed Exp-Golomb (`se(v)`).
    pub(crate) fn se(&mut self) -> Result<i32, DecodeError> {
        let code = self.ue()?;
        let mag = (code / 2)
            .checked_add(code % 2)
            .ok_or(DecodeError::Invalid("se"))?;
        let mag = i32::try_from(mag).map_err(|_| DecodeError::Invalid("se overflow"))?;
        Ok(if code % 2 == 1 { mag } else { -mag })
    }

    /// Skip `n` bits (already-validated counts).
    pub(crate) fn skip_bits(&mut self, n: u32) -> Result<(), DecodeError> {
        for _ in 0..n {
            self.read_bit()?;
        }
        Ok(())
    }

    /// Current byte index (rounds up; readers must be byte-aligned to use).
    pub(crate) const fn byte_pos(&self) -> usize {
        self.pos.div_ceil(8)
    }

    /// Byte index of the next aligned byte; caller reads raw bytes there.
    pub(crate) fn skip_to_byte(&mut self) {
        if !self.pos.is_multiple_of(8) {
            self.pos = self.pos.saturating_add(8 - (self.pos % 8));
        }
    }

    /// Peek up to 24 bits without consuming (for VLC table lookups).
    pub(crate) fn peek_bits(&self, n: u32) -> u32 {
        let mut value = 0_u32;
        let mut pos = self.pos;
        for _ in 0..n {
            let byte_idx = pos / 8;
            match self.data.get(byte_idx) {
                Some(&byte) => {
                    let shift = 7 - (pos % 8);
                    value = (value << 1) | u32::from((byte >> shift) & 1);
                }
                None => value <<= 1,
            }
            pos = pos.saturating_add(1);
        }
        value
    }

    /// Whole-byte read at the current (aligned) position.
    pub(crate) fn read_byte_aligned(&mut self) -> Result<u8, DecodeError> {
        debug_assert_eq!(self.pos % 8, 0);
        let byte = self
            .data
            .get(self.pos / 8)
            .copied()
            .ok_or(DecodeError::Truncated)?;
        self.pos = self.pos.saturating_add(8);
        Ok(byte)
    }
}

/// MSB-first bit writer with Annex-B emulation-prevention insertion.
#[derive(Default)]
#[cfg(feature = "encoder")]
pub(crate) struct BitWriter {
    buf: Vec<u8>,
    zeros: u32,
    cur: u8,
    cur_bits: u32,
    /// Latched allocation failure: writes become no-ops and the caller
    /// must check `failed()` (or the empty `into_bytes`) before use.
    oom: bool,
}

#[cfg(feature = "encoder")]
impl BitWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Reserve a checked packet bound once, before emitting bits
    /// (R-MEM-02: writers never allocate per byte while writing).
    /// Writes past the bound fall back to amortized chunk growth and
    /// latch `oom` only if that fails too.
    pub(crate) fn reserve_bound(&mut self, cap: usize) {
        if self.buf.try_reserve_exact(cap).is_err() {
            self.oom = true;
        }
    }

    fn push_byte_raw(&mut self, byte: u8) {
        if self.oom {
            return;
        }
        // Emulation prevention: after two zero bytes, a byte <= 0x03 would
        // look like a start code / forbidden sequence; insert 0x03 before it.
        if self.zeros >= 2 && byte <= 0x03 {
            if !self.grow_once() {
                return;
            }
            self.buf.push(0x03);
            self.zeros = 0;
        }
        if !self.grow_once() {
            return;
        }
        self.buf.push(byte);
        if byte == 0 {
            self.zeros = self.zeros.saturating_add(1);
        } else {
            self.zeros = 0;
        }
    }

    /// Whether any buffer growth failed while writing.
    pub(crate) fn failed(&self) -> bool {
        self.oom
    }

    /// Amortized chunk growth (only when the reserved bound is exceeded).
    fn grow_once(&mut self) -> bool {
        if self.buf.len() < self.buf.capacity() {
            return true;
        }
        if self.buf.try_reserve(8192).is_err() {
            self.oom = true;
            return false;
        }
        true
    }

    pub(crate) fn write_bit(&mut self, bit: u32) {
        self.cur = (self.cur << 1) | u8::try_from(bit & 1).unwrap_or(0);
        self.cur_bits = self.cur_bits.saturating_add(1);
        if self.cur_bits == 8 {
            self.push_byte_raw(self.cur);
            self.cur = 0;
            self.cur_bits = 0;
        }
    }

    pub(crate) fn write_bits(&mut self, value: u32, n: u32) {
        for i in 0..n {
            let shift = n - 1 - i;
            self.write_bit((value >> shift) & 1);
        }
    }

    /// Unsigned Exp-Golomb.
    pub(crate) fn ue(&mut self, value: u32) {
        let code_num = value.saturating_add(1);
        let zeros = 31_u32.saturating_sub(code_num.leading_zeros());
        for _ in 0..zeros {
            self.write_bit(0);
        }
        self.write_bits(code_num, zeros.saturating_add(1));
    }

    /// Signed Exp-Golomb.
    pub(crate) fn se(&mut self, value: i32) {
        let code_num: u32 = if value > 0 {
            u32::try_from(value)
                .unwrap_or(u32::MAX)
                .saturating_mul(2)
                .saturating_sub(1)
        } else {
            value.unsigned_abs().saturating_mul(2)
        };
        self.ue(code_num);
    }

    /// rbsp stop bit plus zero alignment to the byte boundary.
    pub(crate) fn rbsp_trailing(&mut self) {
        self.write_bit(1);
        while self.cur_bits != 0 {
            self.write_bit(0);
        }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        if self.oom { Vec::new() } else { self.buf }
    }
}

/// Strip emulation-prevention bytes from a NAL payload (after the header
/// byte), returning the RBSP with fallible allocation (R-MEM-02).
#[cfg(feature = "decoder")]
pub(crate) fn rbsp_from_nal(payload_after_header: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(payload_after_header.len())
        .map_err(|_| DecodeError::Invalid("allocation"))?;
    let mut zeros = 0_u32;
    for &byte in payload_after_header {
        if zeros >= 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(byte);
        zeros = if byte == 0 {
            zeros.saturating_add(1)
        } else {
            0
        };
    }
    Ok(out)
}

/// One Annex-B NAL unit view (header byte plus payload).
#[cfg(feature = "decoder")]
pub(crate) struct Nal<'a> {
    pub header: u8,
    /// Payload after the header byte (still emulation-prevented).
    pub payload: &'a [u8],
}

/// Split an Annex-B byte stream into NAL units. Trailing zero bytes before
/// a start code are not part of the previous payload beyond RBSP trailing
/// zeros (they are dropped: payload ends right before the 0x000001 prefix,
/// which matches how encoders frame units).
#[cfg(feature = "decoder")]
pub(crate) fn split_annex_b(data: &[u8]) -> Result<Vec<Nal<'_>>, DecodeError> {
    // Count start codes first so the reservation is sized by the actual
    // descriptor count, not by input length (a 16 MiB single-NAL access
    // unit must not pre-allocate an 85 MiB descriptor table).
    let mut starts: Vec<(usize, usize)> = Vec::new(); // (start_code_pos, header_pos)
    {
        let mut count = 0_usize;
        let mut i = 0_usize;
        while i + 2 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                count += 1;
                i += 3;
            } else {
                i += 1;
            }
        }
        starts
            .try_reserve_exact(count)
            .map_err(|_| DecodeError::Invalid("allocation"))?;
    }
    let mut i = 0_usize;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    // Include the 4-byte form naturally: 00 00 00 01 matches at the second 00.
    let mut nals: Vec<Nal<'_>> = Vec::new();
    nals.try_reserve_exact(starts.len())
        .map_err(|_| DecodeError::Invalid("allocation"))?;
    for (idx, &(_, header_pos)) in starts.iter().enumerate() {
        if header_pos >= data.len() {
            continue;
        }
        // Adjacent start codes produce an empty entry (end == header_pos
        // or even header_pos+1 with a zero header trimmed to inversion):
        // skip it instead of slicing an inverted range.
        let raw_end = starts.get(idx + 1).map_or(data.len(), |(pos, _)| *pos);
        if raw_end <= header_pos {
            continue;
        }
        let end = starts.get(idx + 1).map_or(data.len(), |(pos, _)| *pos);
        // Trim trailing zero bytes that belong to the next start code's
        // leading_zero_8bits framing (possibly several in padded
        // streams). Never trim the header byte itself (a 0x00 header
        // would otherwise invert the payload range).
        let mut trimmed_end = end;
        while trimmed_end > header_pos + 1 && data[trimmed_end - 1] == 0 {
            trimmed_end -= 1;
        }
        // But keep at least the header byte.
        nals.push(Nal {
            header: data[header_pos],
            payload: &data[header_pos + 1..trimmed_end],
        });
    }
    Ok(nals)
}

/// Append a NAL unit (header + payload-with-emulation-prevention already
/// applied by the writer) to an Annex-B buffer.
#[cfg(feature = "encoder")]
pub(crate) fn push_nal(out: &mut Vec<u8>, header: u8, payload: &[u8]) {
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, header]);
    out.extend_from_slice(payload);
}
