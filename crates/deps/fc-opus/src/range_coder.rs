//! Bit-exact RFC 6716 range coder and Laplace energy coder (`entdec.c`, `entenc.c`, `entcode.c`, `laplace.c`).
//!
//! Derived from RFC 6716 Appendix A (Simplified BSD License; Copyright (c)
//! 2001-2012 IETF Trust, Timothy B. Terriberry, Jean-Marc Valin, Xiph.Org
//! Foundation).

use crate::{Error, Result};

pub(crate) const BITRES: i32 = 3;
const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_SYM_MAX: u32 = (1_u32 << EC_SYM_BITS) - 1;
const EC_CODE_SHIFT: u32 = EC_CODE_BITS - EC_SYM_BITS - 1;
const EC_CODE_TOP: u32 = 1_u32 << (EC_CODE_BITS - 1);
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS;
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;
const EC_UINT_BITS: u32 = 8;
const EC_WINDOW_SIZE: i32 = 32;

const LAPLACE_LOG_MINP: u32 = 0;
const LAPLACE_MINP: u32 = 1_u32 << LAPLACE_LOG_MINP;
const LAPLACE_NMIN: u32 = 16;

/// Returns `0` for `0`, else `floor(log2(v)) + 1`.
#[inline]
#[must_use]
pub(crate) const fn ec_ilog(v: u32) -> i32 {
    (32 - v.leading_zeros()).cast_signed()
}

/// Computes `floor(sqrt(val))` exactly for all `u32` inputs (RFC 6716 `mathops.c`).
#[inline]
#[must_use]
pub(crate) fn isqrt32(mut val: u32) -> u32 {
    if val == 0 {
        return 0;
    }
    let mut g = 0_u32;
    let mut bshift = (ec_ilog(val) - 1) >> 1;
    let mut b = 1_u32 << bshift;
    while bshift >= 0 {
        let t = ((g << 1) + b) << bshift;
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
    }
    g
}

#[inline]
const fn laplace_get_freq1(fs0: u32, decay: i32) -> u32 {
    let ft = 32_768_u32.saturating_sub(LAPLACE_MINP * (2 * LAPLACE_NMIN) + fs0);
    let d = (16_384 - decay).cast_unsigned();
    (ft.wrapping_mul(d)) >> 15
}

#[inline]
fn tell_frac_impl(nbits_total: i32, rng: u32) -> i32 {
    let nbits = nbits_total << BITRES;
    let mut l = ec_ilog(rng);
    let shift = l - 16;
    let mut r = if shift >= 0 {
        rng >> shift
    } else {
        rng << (-shift)
    };
    for _ in 0..BITRES {
        r = (r.wrapping_mul(r)) >> 15;
        let b = (r >> 16).cast_signed();
        l = (l << 1) | b;
        r >>= b;
    }
    nbits - l
}

/// Range decoder implementing RFC 6716 §4.1.
#[derive(Debug, Clone)]
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    storage: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    offs: usize,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: bool,
}

impl<'a> RangeDecoder<'a> {
    /// Initializes a range decoder over `buf`.
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            storage: buf.len(),
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS.cast_signed() + 1
                - (((EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS) * EC_SYM_BITS).cast_signed(),
            offs: 0,
            rng: 1_u32 << EC_CODE_EXTRA,
            val: 0,
            ext: 0,
            rem: 0,
            error: false,
        };
        let first = i32::from(dec.read_byte());
        dec.rem = first;
        dec.val = dec.rng - 1 - (first.cast_unsigned() >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    #[inline]
    fn read_byte(&mut self) -> u8 {
        if self.offs < self.storage {
            let b = self.buf[self.offs];
            self.offs += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u8 {
        if self.end_offs < self.storage {
            self.end_offs += 1;
            self.buf[self.storage - self.end_offs]
        } else {
            0
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS.cast_signed();
            self.rng <<= EC_SYM_BITS;
            let mut sym = self.rem.cast_unsigned();
            let next = u32::from(self.read_byte());
            self.rem = next.cast_signed();
            sym = ((sym << EC_SYM_BITS) | next) >> (EC_SYM_BITS - EC_CODE_EXTRA);
            self.val =
                ((self.val << EC_SYM_BITS).wrapping_add(EC_SYM_MAX & !sym)) & (EC_CODE_TOP - 1);
        }
    }

    /// Buffer length in bytes.
    #[must_use]
    pub const fn storage(&self) -> usize {
        self.storage
    }

    /// Current final range state (used by `OPUS_GET_FINAL_RANGE` / anti-collapse seed).
    #[must_use]
    pub const fn rng(&self) -> u32 {
        self.rng
    }

    /// Whether a decoding error was latched.
    #[must_use]
    pub const fn error(&self) -> bool {
        self.error
    }

    /// Upper bound on whole bits read so far.
    #[must_use]
    pub const fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    /// Upper bound on bits read so far, scaled by `2^BITRES = 8` (1/8-bit units).
    #[must_use]
    pub fn tell_frac(&self) -> i32 {
        tell_frac_impl(self.nbits_total, self.rng)
    }

    /// Decodes a cumulative frequency value in `0..ft`.
    pub fn decode(&mut self, ft: u32) -> u32 {
        let ext = self.rng / ft;
        self.ext = ext;
        if ext == 0 {
            self.error = true;
            return 0;
        }
        let s = self.val / ext;
        ft - (s.saturating_add(1)).min(ft)
    }

    /// Decodes a cumulative frequency value in `0..(1 << bits)`.
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        let ext = self.rng >> bits;
        self.ext = ext;
        if ext == 0 {
            self.error = true;
            return 0;
        }
        let s = self.val / ext;
        let ft = 1_u32 << bits;
        ft - (s.saturating_add(1)).min(ft)
    }

    /// Updates the range decoder after [`Self::decode`] or [`Self::decode_bin`].
    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        let s = self.ext.wrapping_mul(ft.wrapping_sub(fh));
        self.val = self.val.wrapping_sub(s);
        self.rng = if fl > 0 {
            self.ext.wrapping_mul(fh.wrapping_sub(fl))
        } else {
            self.rng.wrapping_sub(s)
        };
        self.normalize();
    }

    /// Decodes a binary flag whose probability of `1` is `2^-logp`.
    pub fn bit_logp(&mut self, logp: u32) -> i32 {
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        let ret = d < s;
        if !ret {
            self.val = d - s;
        }
        self.rng = if ret { s } else { r - s };
        self.normalize();
        i32::from(ret)
    }

    /// Decodes a symbol from an inverse CDF table with denominator `1 << ftb`.
    pub fn icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let mut s = self.rng;
        let d = self.val;
        let r = s >> ftb;
        let mut ret = 0_usize;
        let mut t;
        loop {
            t = s;
            let entry = u32::from(icdf.get(ret).copied().unwrap_or(0));
            s = r.wrapping_mul(entry);
            if d >= s || ret + 1 >= icdf.len() {
                break;
            }
            ret += 1;
        }
        self.val = d.wrapping_sub(s);
        self.rng = t.wrapping_sub(s);
        self.normalize();
        ret
    }

    /// Decodes a uniformly distributed integer in `0..ft` (`ft > 1`).
    pub fn uint(&mut self, ft_in: u32) -> u32 {
        if ft_in <= 1 {
            return 0;
        }
        let ft_m1 = ft_in - 1;
        let ftb = ec_ilog(ft_m1);
        if ftb > EC_UINT_BITS.cast_signed() {
            let extra = (ftb - EC_UINT_BITS.cast_signed()).cast_unsigned();
            let ft = (ft_m1 >> extra) + 1;
            let s = self.decode(ft);
            self.update(s, s + 1, ft);
            let t = (s << extra) | self.bits(extra);
            if t <= ft_m1 {
                t
            } else {
                self.error = true;
                ft_m1
            }
        } else {
            let s = self.decode(ft_in);
            self.update(s, s + 1, ft_in);
            s
        }
    }

    /// Reads `bits` raw bits (1..=25) from the tail of the packet buffer.
    pub fn bits(&mut self, bits: u32) -> u32 {
        if bits == 0 {
            return 0;
        }
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        if available.cast_unsigned() < bits {
            while available <= EC_WINDOW_SIZE - EC_SYM_BITS.cast_signed() {
                window |= u32::from(self.read_byte_from_end()) << available;
                available += EC_SYM_BITS.cast_signed();
            }
        }
        let mask = (1_u32 << bits) - 1;
        let ret = window & mask;
        window >>= bits;
        available -= bits.cast_signed();
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits.cast_signed();
        ret
    }

    /// Decodes a coarse energy delta using the RFC 6716 Laplace-like model.
    pub fn laplace_decode(&mut self, mut fs: u32, decay: i32) -> i32 {
        let mut val = 0_i32;
        let fm = self.decode_bin(15);
        let mut fl = 0_u32;
        if fm >= fs {
            val += 1;
            fl = fs;
            fs = laplace_get_freq1(fs, decay) + LAPLACE_MINP;
            while fs > LAPLACE_MINP && fm >= fl.saturating_add(2 * fs) {
                fs *= 2;
                fl += fs;
                fs = ((fs - 2 * LAPLACE_MINP).wrapping_mul(decay.cast_unsigned())) >> 15;
                fs += LAPLACE_MINP;
                val += 1;
            }
            if fs <= LAPLACE_MINP {
                let di = (fm - fl) >> (LAPLACE_LOG_MINP + 1);
                val += di.cast_signed();
                fl += 2 * di * LAPLACE_MINP;
            }
            if fm < fl.saturating_add(fs) {
                val = -val;
            } else {
                fl += fs;
            }
        }
        let fh = fl.saturating_add(fs).min(32_768);
        self.update(fl.min(fh), fh, 32_768);
        val
    }
}

/// Fixed-capacity range encoder implementing RFC 6716 §5.1.
///
/// The backing buffer is reserved once via `try_reserve_exact` and never grows
/// mid-write (`R-MEM-02`). Any capacity or framing overflow latches `error`.
#[derive(Debug, Clone)]
pub struct RangeEncoder {
    buf: Vec<u8>,
    storage: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    offs: usize,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: bool,
}

impl RangeEncoder {
    /// Creates a range encoder with a fixed buffer of `size` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `size` cannot be allocated.
    pub fn new(size: usize) -> Result<Self> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(size)
            .map_err(|_| Error::InvalidArgument("failed to allocate range encoder buffer"))?;
        buf.resize(size, 0);
        Ok(Self {
            buf,
            storage: size,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS.cast_signed() + 1,
            offs: 0,
            rng: EC_CODE_TOP,
            val: 0,
            ext: 0,
            rem: -1,
            error: false,
        })
    }

    #[inline]
    fn write_byte(&mut self, value: u32) -> bool {
        if self.offs + self.end_offs >= self.storage {
            return true;
        }
        #[allow(clippy::cast_possible_truncation)]
        let byte = (value & 0xFF) as u8;
        self.buf[self.offs] = byte;
        self.offs += 1;
        false
    }

    #[inline]
    fn write_byte_at_end(&mut self, value: u32) -> bool {
        if self.offs + self.end_offs >= self.storage {
            return true;
        }
        self.end_offs += 1;
        #[allow(clippy::cast_possible_truncation)]
        let byte = (value & 0xFF) as u8;
        self.buf[self.storage - self.end_offs] = byte;
        false
    }

    fn carry_out(&mut self, c: i32) {
        if c.cast_unsigned() == EC_SYM_MAX {
            self.ext += 1;
        } else {
            let carry = c >> EC_SYM_BITS;
            if self.rem >= 0 {
                self.error |= self.write_byte((self.rem + carry).cast_unsigned());
            }
            if self.ext > 0 {
                let sym = (EC_SYM_MAX.wrapping_add(carry.cast_unsigned())) & EC_SYM_MAX;
                while self.ext > 0 {
                    self.error |= self.write_byte(sym);
                    self.ext -= 1;
                }
            }
            self.rem = c & EC_SYM_MAX.cast_signed();
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT).cast_signed());
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS.cast_signed();
        }
    }

    /// Number of bytes written to the front (range-coded) portion so far.
    #[must_use]
    pub const fn range_bytes(&self) -> usize {
        self.offs
    }

    /// Current encoder buffer capacity in bytes.
    #[must_use]
    pub const fn storage(&self) -> usize {
        self.storage
    }

    /// Current final range state.
    #[must_use]
    pub const fn rng(&self) -> u32 {
        self.rng
    }

    /// Whether an encoding overflow or error occurred.
    #[must_use]
    pub const fn error(&self) -> bool {
        self.error
    }

    /// Whole bits used so far.
    #[must_use]
    pub const fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    /// Fractional bits used so far, scaled by `2^BITRES = 8`.
    #[must_use]
    pub fn tell_frac(&self) -> i32 {
        tell_frac_impl(self.nbits_total, self.rng)
    }

    /// Reads the currently written range bytes starting at `start`.
    #[must_use]
    pub fn range_slice(&self, start: usize) -> &[u8] {
        self.buf.get(start..self.offs).unwrap_or(&[])
    }

    /// Overwrites range bytes at `start` (used by two-pass coarse energy selection).
    pub fn copy_range_bytes(&mut self, start: usize, bytes: &[u8]) {
        if let Some(dst) = self.buf.get_mut(start..start + bytes.len()) {
            dst.copy_from_slice(bytes);
        } else {
            self.error = true;
        }
    }

    /// Encodes a symbol with cumulative range `[fl, fh)` out of `ft`.
    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        if ft == 0 || fl > fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(r.wrapping_mul(ft - fl)));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(ft - fh));
        }
        self.normalize();
    }

    /// Encodes a symbol with cumulative range `[fl, fh)` out of `1 << bits`.
    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let ft = 1_u32 << bits;
        if fl > fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng >> bits;
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(r.wrapping_mul(ft - fl)));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(ft - fh));
        }
        self.normalize();
    }

    /// Encodes a binary flag with `P(1) = 2^-logp`.
    pub fn bit_logp(&mut self, val: i32, logp: u32) {
        let mut r = self.rng;
        let l = self.val;
        let s = r >> logp;
        r -= s;
        if val != 0 {
            self.val = l.wrapping_add(r);
        }
        self.rng = if val != 0 { s } else { r };
        self.normalize();
    }

    /// Encodes a symbol using an inverse CDF table with denominator `1 << ftb`.
    pub fn icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let Some(&cur) = icdf.get(s) else {
            self.error = true;
            return;
        };
        let r = self.rng >> ftb;
        if s > 0 {
            let prev = u32::from(icdf[s - 1]);
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(r.wrapping_mul(prev)));
            self.rng = r.wrapping_mul(prev - u32::from(cur));
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(u32::from(cur)));
        }
        self.normalize();
    }

    /// Encodes a uniformly distributed integer `fl` in `0..ft` (`ft > 1`).
    pub fn uint(&mut self, fl: u32, ft_in: u32) {
        if ft_in <= 1 {
            return;
        }
        let ft_m1 = ft_in - 1;
        let ftb = ec_ilog(ft_m1);
        if ftb > EC_UINT_BITS.cast_signed() {
            let extra = (ftb - EC_UINT_BITS.cast_signed()).cast_unsigned();
            let ft = (ft_m1 >> extra) + 1;
            let hi = fl >> extra;
            self.encode(hi, hi + 1, ft);
            self.bits(fl & ((1_u32 << extra) - 1), extra);
        } else {
            self.encode(fl, fl + 1, ft_in);
        }
    }

    /// Writes `bits` raw bits (1..=25) at the tail of the packet buffer.
    pub fn bits(&mut self, fl: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used + bits.cast_signed() > EC_WINDOW_SIZE {
            while used >= EC_SYM_BITS.cast_signed() {
                self.error |= self.write_byte_at_end(window & EC_SYM_MAX);
                window >>= EC_SYM_BITS;
                used -= EC_SYM_BITS.cast_signed();
            }
        }
        window |= fl << used;
        used += bits.cast_signed();
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits.cast_signed();
    }

    /// Shrinks the target buffer size (moving already-written tail bits inward).
    pub fn shrink(&mut self, size: usize) {
        if self.offs + self.end_offs > size || size > self.buf.len() {
            self.error = true;
            return;
        }
        let src_start = self.storage - self.end_offs;
        let dst_start = size - self.end_offs;
        self.buf.copy_within(src_start..self.storage, dst_start);
        self.storage = size;
    }

    /// Encodes a coarse energy delta using the RFC 6716 Laplace-like model.
    pub fn laplace_encode(&mut self, value: &mut i32, mut fs: u32, decay: i32) {
        let mut val = *value;
        let mut fl = 0_u32;
        if val != 0 {
            let s = if val < 0 { -1_i32 } else { 0_i32 };
            val = (val.wrapping_add(s)) ^ s;
            fl = fs;
            fs = laplace_get_freq1(fs, decay);
            let mut i = 1_i32;
            while fs > 0 && i < val {
                fs *= 2;
                fl += fs + 2 * LAPLACE_MINP;
                fs = (fs.wrapping_mul(decay.cast_unsigned())) >> 15;
                i += 1;
            }
            if fs == 0 {
                let mut ndi_max = (32_768_i32 - fl.cast_signed() + LAPLACE_MINP.cast_signed() - 1)
                    >> LAPLACE_LOG_MINP;
                ndi_max = (ndi_max - s) >> 1;
                let di = (val - i).min((ndi_max - 1).max(0));
                let add = (2 * di + 1 + s).cast_unsigned() * LAPLACE_MINP;
                fl = fl.saturating_add(add);
                fs = LAPLACE_MINP.min(32_768_u32.saturating_sub(fl));
                *value = ((i + di).wrapping_add(s)) ^ s;
            } else {
                fs += LAPLACE_MINP;
                fl += fs & (!s).cast_unsigned();
            }
        }
        let fh = fl.saturating_add(fs).min(32_768);
        self.encode_bin(fl.min(fh), fh, 15);
    }

    /// Finalizes the bitstream into `out[..self.storage]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EncodeFailed`] if any overflow or framing error occurred.
    pub fn done(&mut self) -> Result<&[u8]> {
        let mut l = EC_CODE_BITS.cast_signed() - ec_ilog(self.rng);
        let mut msk = (EC_CODE_TOP - 1) >> l;
        let mut end = (self.val.wrapping_add(msk)) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = (self.val.wrapping_add(msk)) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT).cast_signed());
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS.cast_signed();
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= EC_SYM_BITS.cast_signed() {
            self.error |= self.write_byte_at_end(window & EC_SYM_MAX);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS.cast_signed();
        }
        if !self.error {
            let zero_end = self.storage.saturating_sub(self.end_offs);
            if self.offs < zero_end {
                self.buf[self.offs..zero_end].fill(0);
            }
            if used > 0 {
                if self.end_offs >= self.storage {
                    self.error = true;
                } else {
                    let avail = -l;
                    if self.offs + self.end_offs >= self.storage && avail < used {
                        window &= (1_u32 << avail.max(0)) - 1;
                        self.error = true;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let tail = (window & 0xFF) as u8;
                    self.buf[self.storage - self.end_offs - 1] |= tail;
                }
            }
        }
        if self.error {
            return Err(Error::EncodeFailed("Opus range encoder overflow"));
        }
        Ok(&self.buf[..self.storage])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_and_laplace_roundtrip_exact_tell() -> Result<()> {
        let mut enc = RangeEncoder::new(128)?;
        let mut tells = Vec::new();
        enc.bit_logp(1, 3);
        tells.push(enc.tell_frac());
        enc.uint(17, 42);
        tells.push(enc.tell_frac());
        enc.uint(300, 1234);
        tells.push(enc.tell_frac());
        enc.bits(0b10_1101, 6);
        tells.push(enc.tell_frac());
        let mut v1 = -5;
        let mut v2 = 19;
        let mut v3 = 0;
        enc.laplace_encode(&mut v1, 42 << 7, 121 << 6);
        tells.push(enc.tell_frac());
        enc.laplace_encode(&mut v2, 120 << 7, 36 << 6);
        tells.push(enc.tell_frac());
        enc.laplace_encode(&mut v3, 184 << 7, 13 << 6);
        tells.push(enc.tell_frac());
        let buf = enc.done()?.to_vec();

        let mut dec = RangeDecoder::new(&buf);
        assert_eq!(dec.bit_logp(3), 1);
        assert_eq!(dec.tell_frac(), tells[0]);
        assert_eq!(dec.uint(42), 17);
        assert_eq!(dec.tell_frac(), tells[1]);
        assert_eq!(dec.uint(1234), 300);
        assert_eq!(dec.tell_frac(), tells[2]);
        assert_eq!(dec.bits(6), 0b10_1101);
        assert_eq!(dec.tell_frac(), tells[3]);
        assert_eq!(dec.laplace_decode(42 << 7, 121 << 6), v1);
        assert_eq!(dec.tell_frac(), tells[4]);
        assert_eq!(dec.laplace_decode(120 << 7, 36 << 6), v2);
        assert_eq!(dec.tell_frac(), tells[5]);
        assert_eq!(dec.laplace_decode(184 << 7, 13 << 6), v3);
        assert_eq!(dec.tell_frac(), tells[6]);
        assert!(!dec.error());
        Ok(())
    }

    #[test]
    fn encoder_latches_overflow_error() -> Result<()> {
        let mut enc = RangeEncoder::new(2)?;
        for i in 0..16_u32 {
            enc.uint(i % 255, 255);
        }
        assert!(matches!(enc.done(), Err(Error::EncodeFailed(_))));
        Ok(())
    }
}
