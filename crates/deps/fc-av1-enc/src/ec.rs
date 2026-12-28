//! AV1 multi-symbol range encoder (exact inverse of AV1 Spec §8.2).
//!
//! Uses fallible `try_reserve` buffer growth and latches any overflow/OOM so
//! encoding fails cleanly at `finish()` instead of panicking.

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;
const CDF_PROB_TOP: u32 = 1 << 15;
const MAX_COUNT: u16 = 32;

/// Updates a 15-bit AV1 CDF array in place (Spec §8.2.5).
///
/// `cdf` has length `N + 1` where `cdf[N - 1] == 32768` and `cdf[N]` is the
/// adaptation counter clamped to `0..=32`.
#[inline]
pub(crate) fn update_cdf(cdf: &mut [u16], symbol: usize) {
    let n = cdf.len().saturating_sub(1);
    if n < 2 {
        return;
    }
    let count = cdf[n];
    let log2_n = (usize::BITS - 1 - n.leading_zeros()).min(2);
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + log2_n;
    let mut tmp = 0_u32;
    for (i, slot) in cdf.iter_mut().take(n - 1).enumerate() {
        if i == symbol {
            tmp = CDF_PROB_TOP;
        }
        let val = u32::from(*slot);
        let updated = if tmp < val {
            val - ((val - tmp) >> rate)
        } else {
            val + ((tmp - val) >> rate)
        };
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = updated as u16;
        }
    }
    if count < MAX_COUNT {
        cdf[n] = count + 1;
    }
}

/// Multi-symbol arithmetic encoder producing bytes decodable by AV1's
/// `init_symbol` / `read_symbol` / `read_bool` / `exit_symbol`.
pub(crate) struct EcWriter {
    precarry: Vec<u16>,
    low: u64,
    rng: u32,
    cnt: i32,
    cap: usize,
    failed: bool,
}

impl EcWriter {
    /// Creates a new encoder with a fallible initial reservation and byte cap.
    pub(crate) fn with_capacity(initial: usize, cap: usize) -> Self {
        let mut precarry = Vec::new();
        let reserve = initial.min(cap);
        let failed = reserve > 0 && precarry.try_reserve(reserve).is_err();
        Self {
            precarry,
            low: 0,
            rng: CDF_PROB_TOP,
            cnt: -9,
            cap,
            failed,
        }
    }

    #[inline]
    fn push_precarry(&mut self, value: u16) {
        if self.failed {
            return;
        }
        if self.precarry.len() == self.precarry.capacity() {
            let next_len = self.precarry.len().saturating_add(1);
            if next_len > self.cap {
                self.failed = true;
                return;
            }
            let grow = self.precarry.capacity().clamp(128, 1024 * 1024);
            let target = self
                .precarry
                .len()
                .saturating_add(grow)
                .min(self.cap)
                .max(next_len);
            if self
                .precarry
                .try_reserve(target.saturating_sub(self.precarry.len()))
                .is_err()
            {
                self.failed = true;
                return;
            }
        }
        self.precarry.push(value);
    }

    /// Encodes a symbol `s` with CDF `cdf` (length `N + 1`) and updates `cdf`
    /// unless `disable_update` is true.
    #[inline]
    pub(crate) fn encode_symbol(&mut self, s: usize, cdf: &mut [u16], disable_update: bool) {
        let n = cdf.len().saturating_sub(1);
        debug_assert!(n >= 2 && s < n);
        self.encode_symbol_no_update(s, cdf);
        if !disable_update {
            update_cdf(cdf, s);
        }
    }

    /// Encodes a symbol `s` with CDF `cdf` without adapting `cdf`.
    #[inline]
    pub(crate) fn encode_symbol_no_update(&mut self, s: usize, cdf: &[u16]) {
        if self.failed {
            return;
        }
        let n = cdf.len().saturating_sub(1);
        if n < 2 || s >= n {
            self.failed = true;
            return;
        }
        let rng = self.rng;
        let prev = if s == 0 {
            rng
        } else {
            let f = CDF_PROB_TOP.saturating_sub(u32::from(cdf[s - 1]));
            let base = ((rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            #[allow(clippy::cast_possible_truncation)]
            let min_p = EC_MIN_PROB * (n - s) as u32;
            base + min_p
        };
        let cur = if s == n - 1 {
            0
        } else {
            let f = CDF_PROB_TOP.saturating_sub(u32::from(cdf[s]));
            let base = ((rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            #[allow(clippy::cast_possible_truncation)]
            let min_p = EC_MIN_PROB * (n - s - 1) as u32;
            base + min_p
        };
        if prev <= cur {
            self.failed = true;
            return;
        }
        self.low += u64::from(rng - prev);
        self.rng = prev - cur;
        self.normalize();
    }

    /// Encodes an equiprobable boolean (`read_bool()`).
    #[inline]
    pub(crate) fn write_bool(&mut self, bit: bool) {
        const BOOL_CDF: [u16; 3] = [1 << 14, 1 << 15, 0];
        self.encode_symbol_no_update(usize::from(bit), &BOOL_CDF);
    }

    /// Encodes an `n`-bit equiprobable unsigned literal (`read_literal(n)`), MSB-first.
    #[cfg(test)]
    #[inline]
    pub(crate) fn write_literal(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            self.write_bool(((value >> i) & 1) != 0);
        }
    }

    #[inline]
    fn normalize(&mut self) {
        // Shift range back into [0x8000, 0xFFFF].
        let d = self.rng.leading_zeros().saturating_sub(16);
        if d > 0 {
            self.rng <<= d;
            self.low <<= d;
            #[allow(clippy::cast_possible_wrap)]
            {
                self.cnt += d as i32;
            }
        }
        while self.cnt >= 0 {
            #[allow(clippy::cast_sign_loss)]
            let shift = (self.cnt + 16) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let c = (self.low >> shift) as u16;
            self.low &= (1_u64 << shift) - 1;
            self.cnt -= 8;
            self.push_precarry(c);
        }
    }

    /// Finalizes the AV1 symbol stream so every encoded symbol decodes
    /// identically and `exit_symbol()` observes a `1` bit at
    /// `trailingBitPosition` followed by zero padding to a byte boundary.
    pub(crate) fn finish(mut self) -> Option<Vec<u8>> {
        if self.failed {
            return None;
        }
        // Invariant: `rng` in [0x8000, 0xFFFF], `cnt` in -9..=-1,
        // `shift = cnt + 16` in 7..=15. Stream bit `trailing_pos` sits at bit
        // 14 (`0x4000`) of `low`. Because `rng >= 2 * 0x4000`, `[l, l + rng)`
        // always contains an odd multiple of `0x4000` (bit 14 = 1, bits 0..14 = 0).
        let l = self.low;
        let r = l + u64::from(self.rng);
        let mut k = l.div_ceil(0x4000);
        if (k & 1) == 0 {
            k += 1;
        }
        let val = k * 0x4000;
        debug_assert!(val >= l && val < r && (val & 0x7FFF) == 0x4000);

        #[allow(clippy::cast_sign_loss)]
        let shift = (self.cnt + 16) as u32;
        debug_assert!((7..=15).contains(&shift));
        #[allow(clippy::cast_possible_truncation)]
        let top = (val >> shift) as u16;
        self.push_precarry(top);
        if shift == 15 {
            // Bit 14 lands at MSB of the next byte.
            #[allow(clippy::cast_possible_truncation)]
            let extra = ((val >> 7) & 0xFF) as u16;
            self.push_precarry(extra);
        }
        if self.failed {
            return None;
        }

        // Propagate carries backward across precarry (u32 accumulator so a
        // 0xFFFF slot plus carry cannot overflow/wrap).
        let mut carry = 0_u32;
        for slot in self.precarry.iter_mut().rev() {
            let sum = u32::from(*slot) + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = (sum & 0xFF) as u16;
            }
            carry = sum >> 8;
        }
        if carry != 0 {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(self.precarry.len()).ok()?;
        for &b in &self.precarry {
            #[allow(clippy::cast_possible_truncation)]
            out.push(b as u8);
        }
        Some(out)
    }
}

#[cfg(test)]
pub(crate) mod test_dec {
    use super::{CDF_PROB_TOP, EC_MIN_PROB, EC_PROB_SHIFT, update_cdf};

    /// Direct transcription of AV1 Spec §8.2 symbol decoder for unit testing
    /// `EcWriter` (never used in encoding).
    pub(crate) struct SpecEcReader<'a> {
        data: &'a [u8],
        bit_pos: usize,
        sym_val: u32,
        sym_rng: u32,
        sym_max_bits: i32,
    }

    impl<'a> SpecEcReader<'a> {
        pub(crate) fn new(data: &'a [u8]) -> Self {
            let sz = data.len();
            let num_bits = (sz * 8).min(15);
            let mut r = Self {
                data,
                bit_pos: 0,
                sym_val: 0,
                sym_rng: CDF_PROB_TOP,
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                sym_max_bits: (sz * 8) as i32 - 15,
            };
            let buf = r.f(num_bits);
            let padded = buf << (15 - num_bits);
            r.sym_val = (CDF_PROB_TOP - 1) ^ padded;
            r
        }

        fn read_bit(&mut self) -> u32 {
            let byte_idx = self.bit_pos / 8;
            let bit_in_byte = 7 - (self.bit_pos % 8);
            self.bit_pos += 1;
            self.data
                .get(byte_idx)
                .map_or(0, |&b| u32::from((b >> bit_in_byte) & 1))
        }

        fn f(&mut self, n: usize) -> u32 {
            let mut x = 0_u32;
            for _ in 0..n {
                x = (x << 1) | self.read_bit();
            }
            x
        }

        pub(crate) fn read_symbol(&mut self, cdf: &mut [u16], disable_update: bool) -> usize {
            let n = cdf.len() - 1;
            let mut cur = self.sym_rng;
            let mut prev;
            let mut sym = 0_usize;
            loop {
                prev = cur;
                let f = CDF_PROB_TOP - u32::from(cdf[sym]);
                cur = ((self.sym_rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
                #[allow(clippy::cast_possible_truncation)]
                {
                    cur += EC_MIN_PROB * (n - sym - 1) as u32;
                }
                if self.sym_val >= cur || sym + 1 == n {
                    break;
                }
                sym += 1;
            }
            self.sym_rng = prev - cur;
            self.sym_val -= cur;
            let bits = self.sym_rng.leading_zeros() - 16;
            self.sym_rng <<= bits;
            let max_b = self.sym_max_bits.max(0);
            #[allow(clippy::cast_sign_loss)]
            let num_bits = bits.min(max_b as u32);
            let new_data = self.f(num_bits as usize);
            let padded_data = new_data << (bits - num_bits);
            self.sym_val = padded_data ^ (((self.sym_val + 1) << bits) - 1);
            #[allow(clippy::cast_possible_wrap)]
            {
                self.sym_max_bits -= bits as i32;
            }
            if !disable_update {
                update_cdf(cdf, sym);
            }
            sym
        }

        pub(crate) fn read_bool(&mut self) -> bool {
            let mut cdf = [1_u16 << 14, 1_u16 << 15, 0];
            self.read_symbol(&mut cdf, true) != 0
        }

        pub(crate) fn read_literal(&mut self, n: u32) -> u32 {
            let mut x = 0_u32;
            for _ in 0..n {
                x = (x << 1) | u32::from(self.read_bool());
            }
            x
        }

        pub(crate) fn exit_ok(&self) -> bool {
            if self.sym_max_bits < -14 {
                return false;
            }
            let back = (self.sym_max_bits + 15).min(15);
            #[allow(clippy::cast_sign_loss)]
            let trailing_pos = self.bit_pos.saturating_sub(back as usize);
            let end_pos = self.data.len() * 8;
            if trailing_pos >= end_pos {
                return false;
            }
            let bit_at = |pos: usize| -> u8 {
                let byte = self.data[pos / 8];
                (byte >> (7 - (pos % 8))) & 1
            };
            if bit_at(trailing_pos) != 1 {
                return false;
            }
            (trailing_pos + 1..end_pos).all(|p| bit_at(p) == 0)
        }
    }
}
