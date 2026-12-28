//! Bounded MSB-first bit writer for AV1 OBU headers, frame headers, and
//! LEB128 size fields. Reserves memory fallibly and latches overflow instead
//! of panicking or performing infallible growth mid-write.

/// Error returned when a bounded bit writer runs out of memory or hits its
/// configured capacity cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitWriteError;

/// MSB-first bit writer backed by a byte `Vec` with latched allocation failure.
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
    cap: usize,
    failed: bool,
}

impl BitWriter {
    /// Creates a writer with a hard byte cap and fallible initial capacity.
    pub(crate) fn with_capacity(initial: usize, cap: usize) -> Self {
        let mut bytes = Vec::new();
        let reserve = initial.min(cap);
        let failed = reserve > 0 && bytes.try_reserve(reserve).is_err();
        Self {
            bytes,
            cur: 0,
            bits_in_cur: 0,
            cap,
            failed,
        }
    }

    #[inline]
    fn push_byte(&mut self, byte: u8) {
        if self.failed {
            return;
        }
        let next_len = self.bytes.len().saturating_add(1);
        if next_len > self.cap {
            self.failed = true;
            return;
        }
        if self.bytes.len() == self.bytes.capacity() {
            let grow = self.bytes.capacity().clamp(64, 1024 * 1024);
            let target = self
                .bytes
                .len()
                .saturating_add(grow)
                .min(self.cap)
                .max(next_len);
            if self
                .bytes
                .try_reserve(target.saturating_sub(self.bytes.len()))
                .is_err()
            {
                self.failed = true;
                return;
            }
        }
        self.bytes.push(byte);
    }

    /// Writes a single bit (`0` or `1`).
    #[inline]
    pub(crate) fn write_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            let b = self.cur;
            self.cur = 0;
            self.bits_in_cur = 0;
            self.push_byte(b);
        }
    }

    /// Writes the low `n` bits of `val` MSB-first (`n <= 64`).
    #[inline]
    pub(crate) fn write_bits(&mut self, n: u32, val: u64) {
        for i in (0..n).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    /// Writes a signed `n`-bit two's complement integer (`su(n)` in AV1 spec).
    #[inline]
    #[allow(dead_code, reason = "kept for complete AV1 syntax helpers")]
    pub(crate) fn write_su(&mut self, n: u32, val: i32) {
        let mask = if n >= 32 { u64::MAX } else { (1_u64 << n) - 1 };
        #[allow(clippy::cast_sign_loss)]
        self.write_bits(n, (i64::from(val) as u64) & mask);
    }

    /// Writes a non-symmetric unsigned integer in `0..n` (`ns(n)` in AV1 spec).
    #[allow(dead_code, reason = "kept for complete AV1 syntax helpers")]
    pub(crate) fn write_ns(&mut self, n: u32, val: u32) {
        if n <= 1 {
            return;
        }
        let w = 32 - n.leading_zeros();
        let m = (1_u32 << w) - n;
        if val < m {
            self.write_bits(w - 1, u64::from(val));
        } else {
            self.write_bits(w, u64::from(val + m));
        }
    }

    /// Writes AV1 `trailing_bits()`: one `1` bit followed by `0` bits to a byte
    /// boundary.
    pub(crate) fn trailing_bits(&mut self) {
        self.write_bit(true);
        while self.bits_in_cur != 0 {
            self.write_bit(false);
        }
    }

    /// Writes AV1 `byte_alignment()`: `0` bits until byte aligned.
    pub(crate) fn byte_alignment(&mut self) {
        while self.bits_in_cur != 0 {
            self.write_bit(false);
        }
    }

    /// Appends raw bytes (requires byte alignment).
    pub(crate) fn write_bytes(&mut self, data: &[u8]) {
        debug_assert_eq!(self.bits_in_cur, 0);
        if self.failed {
            return;
        }
        let Some(new_len) = self.bytes.len().checked_add(data.len()) else {
            self.failed = true;
            return;
        };
        if new_len > self.cap {
            self.failed = true;
            return;
        }
        if self.bytes.try_reserve(data.len()).is_err() {
            self.failed = true;
            return;
        }
        self.bytes.extend_from_slice(data);
    }

    /// Finishes writing and returns the backing bytes if no overflow occurred.
    pub(crate) fn into_bytes(self) -> Result<Vec<u8>, BitWriteError> {
        if self.failed || self.bits_in_cur != 0 {
            Err(BitWriteError)
        } else {
            Ok(self.bytes)
        }
    }
}

/// Encodes `value` as an unsigned LEB128 byte sequence (AV1 `leb128()`).
pub(crate) fn encode_leb128(mut value: u64, out: &mut [u8; 8]) -> usize {
    let mut len = 0_usize;
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out[len] = byte;
        len += 1;
        if value == 0 {
            break;
        }
    }
    len
}

/// Wraps `payload` in an AV1 OBU with `obu_has_size_field = 1`.
pub(crate) fn append_obu(
    out: &mut Vec<u8>,
    obu_type: u8,
    payload: &[u8],
    cap: usize,
) -> Result<(), BitWriteError> {
    let mut leb = [0_u8; 8];
    let leb_len = encode_leb128(payload.len() as u64, &mut leb);
    let need = 1_usize
        .checked_add(leb_len)
        .and_then(|s| s.checked_add(payload.len()))
        .ok_or(BitWriteError)?;
    let total = out.len().checked_add(need).ok_or(BitWriteError)?;
    if total > cap {
        return Err(BitWriteError);
    }
    out.try_reserve(need).map_err(|_| BitWriteError)?;
    // obu_forbidden_bit(0) | obu_type(4) | obu_extension_flag(0) | obu_has_size_field(1) | reserved(0)
    out.push(((obu_type & 0x0F) << 3) | 0x02);
    out.extend_from_slice(&leb[..leb_len]);
    out.extend_from_slice(payload);
    Ok(())
}
