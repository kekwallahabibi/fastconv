//! Separable integer AV1 forward & inverse butterfly transforms (Spec §7.13.2)
//! and quantization/dequantization (Spec §7.12).
//!
//! Uses only the 65-entry `COS128_LOOKUP` table — zero dense $N \times N$
//! transform matrices (R-MEM-07). The inverse path mirrors the normative AV1
//! specification bit-for-bit so reconstructed reference frames match compliant
//! decoders without drift.

use crate::tables::{AC_Q_LOOKUP, COS128_LOOKUP, DC_Q_LOOKUP};

/// Square transform size indices matching AV1's `TX_SIZES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub(crate) enum TxSize {
    Tx4x4 = 0,
    Tx8x8 = 1,
    Tx16x16 = 2,
    Tx32x32 = 3,
    Tx64x64 = 4,
}

impl TxSize {
    pub(crate) const fn from_log2(log2: usize) -> Self {
        match log2 {
            0..=2 => Self::Tx4x4,
            3 => Self::Tx8x8,
            4 => Self::Tx16x16,
            5 => Self::Tx32x32,
            _ => Self::Tx64x64,
        }
    }

    pub(crate) const fn log2(self) -> usize {
        self as usize + 2
    }

    pub(crate) const fn dim(self) -> usize {
        1 << self.log2()
    }

    pub(crate) const fn eob_dim(self) -> usize {
        if matches!(self, Self::Tx64x64) {
            32
        } else {
            self.dim()
        }
    }

    pub(crate) const fn row_shift(self) -> u32 {
        match self {
            Self::Tx4x4 => 0,
            Self::Tx8x8 => 1,
            Self::Tx16x16 | Self::Tx32x32 | Self::Tx64x64 => 2,
        }
    }

    pub(crate) const fn seg_eob(self) -> usize {
        let d = self.eob_dim();
        d * d
    }
}

/// AV1 transform types used by this encoder (subset of spec enum values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TxType {
    DctDct = 0,
    #[cfg_attr(not(test), allow(dead_code, reason = "supported by transform engine"))]
    AdstDct = 1,
    #[cfg_attr(not(test), allow(dead_code, reason = "supported by transform engine"))]
    DctAdst = 2,
    #[cfg_attr(not(test), allow(dead_code, reason = "supported by transform engine"))]
    AdstAdst = 3,
    #[allow(dead_code, reason = "AV1 identity transform variant")]
    Idtx = 9,
}

/// `Round2(x, n)` from AV1 Spec §4.3 (arithmetic right shift with half-up bias).
#[inline]
pub(crate) const fn round2(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1_i64 << (n - 1))) >> n
    }
}

#[inline]
const fn clamp_signed(x: i64, bits: u32) -> i64 {
    let min_v = -(1_i64 << (bits - 1));
    let max_v = (1_i64 << (bits - 1)) - 1;
    if x < min_v {
        min_v
    } else if x > max_v {
        max_v
    } else {
        x
    }
}

#[inline]
const fn brev(num_bits: u32, x: usize) -> usize {
    let mut t = 0_usize;
    let mut i = 0_u32;
    while i < num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
        i += 1;
    }
    t
}

#[inline]
const fn cos128(angle: i32) -> i64 {
    let a = (angle & 255).unsigned_abs() as usize;
    if a <= 64 {
        COS128_LOOKUP[a] as i64
    } else if a <= 128 {
        -(COS128_LOOKUP[128 - a] as i64)
    } else if a <= 192 {
        -(COS128_LOOKUP[a - 128] as i64)
    } else {
        COS128_LOOKUP[256 - a] as i64
    }
}

#[inline]
const fn sin128(angle: i32) -> i64 {
    cos128(angle - 64)
}

/// Forward butterfly `B^T` (transpose of AV1 inverse butterfly `B`).
#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2.1 butterfly variables"
)]
#[inline]
fn bf_inv(t: &mut [i64], a: usize, b: usize, angle: i32, flip: bool, r: u32) {
    let ta = t[a];
    let tb = t[b];
    let c = cos128(angle);
    let s = sin128(angle);
    let x = round2(ta * c - tb * s, 12);
    let y = round2(ta * s + tb * c, 12);
    let x = clamp_signed(x, r);
    let y = clamp_signed(y, r);
    if flip {
        t[a] = y;
        t[b] = x;
    } else {
        t[a] = x;
        t[b] = y;
    }
}

/// Forward butterfly (exact inverse-angle rotation of `bf_inv`).
#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2.1 butterfly variables"
)]
#[inline]
fn bf_fwd(t: &mut [i64], a: usize, b: usize, angle: i32, flip: bool) {
    if flip {
        t.swap(a, b);
    }
    let ta = t[a];
    let tb = t[b];
    let c = cos128(angle);
    let s = sin128(angle);
    let x = round2(ta * c + tb * s, 12);
    let y = round2(-ta * s + tb * c, 12);
    t[a] = x;
    t[b] = y;
}

#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2.1 butterfly variables"
)]
#[inline]
fn hf_inv(t: &mut [i64], a: usize, b: usize, flip: bool, r: u32) {
    // Per AV1 Spec §7.13.2.1: H(a, b, 1, r) invokes H(b, a, 0, r).
    let (i0, i1) = if flip { (b, a) } else { (a, b) };
    let x = t[i0];
    let y = t[i1];
    t[i0] = clamp_signed(x + y, r);
    t[i1] = clamp_signed(x - y, r);
}

/// Exact reverse-stage butterfly transpose of `hf_inv`.
#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2.1 butterfly variables"
)]
#[inline]
fn hf_fwd(t: &mut [i64], a: usize, b: usize, flip: bool) {
    let (i0, i1) = if flip { (b, a) } else { (a, b) };
    let x = t[i0];
    let y = t[i1];
    t[i0] = x + y;
    t[i1] = x - y;
}

/// AV1 Spec §7.13.2.3 1D inverse DCT (`2 <= n <= 6`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    reason = "AV1 Spec §7.13.2.3 DCT butterfly stages over indices <= 64"
)]
pub(crate) fn idct_1d(t: &mut [i64], n: usize, r: u32) {
    let len = 1_usize << n;
    let mut copy = [0_i64; 64];
    copy[..len].copy_from_slice(&t[..len]);
    for i in 0..len {
        t[i] = copy[brev(n as u32, i)];
    }
    if n == 6 {
        for i in 0..16 {
            bf_inv(t, 32 + i, 63 - i, 63 - 4 * brev(4, i) as i32, false, r);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            bf_inv(
                t,
                16 + i,
                31 - i,
                6 + ((brev(3, 7 - i) << 3) as i32),
                false,
                r,
            );
        }
    }
    if n == 6 {
        for i in 0..16 {
            hf_inv(t, 32 + i * 2, 33 + i * 2, (i & 1) != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            bf_inv(
                t,
                8 + i,
                15 - i,
                12 + ((brev(2, 3 - i) << 4) as i32),
                false,
                r,
            );
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hf_inv(t, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                bf_inv(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * brev(2, i) as i32 + 64 * j as i32,
                    true,
                    r,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            bf_inv(t, 4 + i, 7 - i, 56 - 32 * i as i32, false, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hf_inv(t, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                bf_inv(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j << 6) as i32) + (((1 - i) << 5) as i32),
                    true,
                    r,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hf_inv(t, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, r);
            }
        }
    }
    for i in 0..2 {
        bf_inv(t, 2 * i, 2 * i + 1, 32 + 16 * i as i32, i == 0, r);
    }
    if n >= 3 {
        for i in 0..2 {
            hf_inv(t, 4 + 2 * i, 5 + 2 * i, i != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bf_inv(t, 14 - i, 9 + i, 48 + 64 * i as i32, true, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hf_inv(t, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                bf_inv(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - i as i32 * 32 + ((j >> 1) as i32) * 64,
                    true,
                    r,
                );
            }
        }
    }
    for i in 0..2 {
        hf_inv(t, i, 3 - i, false, r);
    }
    if n >= 3 {
        bf_inv(t, 6, 5, 32, true, r);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hf_inv(t, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bf_inv(t, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hf_inv(t, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hf_inv(t, i, 7 - i, false, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bf_inv(t, 13 - i, 10 + i, 32, true, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hf_inv(t, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            bf_inv(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true, r);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hf_inv(t, i, 15 - i, false, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bf_inv(t, 27 - i, 20 + i, 32, true, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hf_inv(t, 32 + i, 47 - i, false, r);
            hf_inv(t, 48 + i, 63 - i, true, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hf_inv(t, i, 31 - i, false, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            bf_inv(t, 55 - i, 40 + i, 32, true, r);
        }
    }
    if n == 6 {
        for i in 0..32 {
            hf_inv(t, i, 63 - i, false, r);
        }
    }
}

/// Exact reverse-stage butterfly transpose of `idct_1d`.
/// Forward 1D DCT (exact reverse-order butterfly transpose of `idct_1d`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    reason = "AV1 Spec §7.13.2.3 forward DCT butterfly stages over indices <= 64"
)]
pub(crate) fn fdct_1d(t: &mut [i64], n: usize) {
    let len = 1_usize << n;
    if n == 6 {
        for i in 0..32 {
            hf_fwd(t, i, 63 - i, false);
        }
        for i in 0..8 {
            bf_fwd(t, 55 - i, 40 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hf_fwd(t, i, 31 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hf_fwd(t, 48 + i, 63 - i, true);
            hf_fwd(t, 32 + i, 47 - i, false);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bf_fwd(t, 27 - i, 20 + i, 32, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hf_fwd(t, i, 15 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            bf_fwd(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hf_fwd(t, 16 + i * 8 + j, 23 + i * 8 - j, i != 0);
            }
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bf_fwd(t, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hf_fwd(t, i, 7 - i, false);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hf_fwd(t, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bf_fwd(t, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hf_fwd(t, 8 + 4 * i + j, 11 + 4 * i - j, i != 0);
            }
        }
    }
    if n >= 3 {
        bf_fwd(t, 6, 5, 32, true);
    }
    for i in 0..2 {
        hf_fwd(t, i, 3 - i, false);
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                bf_fwd(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - i as i32 * 32 + ((j >> 1) as i32) * 64,
                    true,
                );
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hf_fwd(t, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
            }
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bf_fwd(t, 14 - i, 9 + i, 48 + 64 * i as i32, true);
        }
    }
    if n >= 3 {
        for i in 0..2 {
            hf_fwd(t, 4 + 2 * i, 5 + 2 * i, i != 0);
        }
    }
    for i in 0..2 {
        bf_fwd(t, 2 * i, 2 * i + 1, 32 + 16 * i as i32, i == 0);
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hf_fwd(t, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0);
            }
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                bf_fwd(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j << 6) as i32) + (((1 - i) << 5) as i32),
                    true,
                );
            }
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hf_fwd(t, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
        }
    }
    if n >= 3 {
        for i in 0..2 {
            bf_fwd(t, 4 + i, 7 - i, 56 - 32 * i as i32, false);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                bf_fwd(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * brev(2, i) as i32 + 64 * j as i32,
                    true,
                );
            }
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hf_fwd(t, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            bf_fwd(t, 8 + i, 15 - i, 12 + ((brev(2, 3 - i) << 4) as i32), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            hf_fwd(t, 32 + i * 2, 33 + i * 2, (i & 1) != 0);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            bf_fwd(t, 16 + i, 31 - i, 6 + ((brev(3, 7 - i) << 3) as i32), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            bf_fwd(t, 32 + i, 63 - i, 63 - 4 * brev(4, i) as i32, false);
        }
    }
    let mut copy = [0_i64; 64];
    copy[..len].copy_from_slice(&t[..len]);
    for i in 0..len {
        t[brev(n as u32, i)] = copy[i];
    }
}

fn adst_in_perm(t: &mut [i64], n: usize) {
    let n0 = 1_usize << n;
    let mut copy = [0_i64; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for (i, dst) in t[..n0].iter_mut().enumerate() {
        let idx = if (i & 1) != 0 { i - 1 } else { n0 - i - 1 };
        *dst = copy[idx];
    }
}

fn adst_in_perm_inv(t: &mut [i64], n: usize) {
    let n0 = 1_usize << n;
    let mut copy = [0_i64; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for (i, &val) in copy[..n0].iter().enumerate() {
        let idx = if (i & 1) != 0 { i - 1 } else { n0 - i - 1 };
        t[idx] = val;
    }
}

#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2 bit-permutation variables"
)]
fn adst_out_perm(t: &mut [i64], n: usize) {
    let n0 = 1_usize << n;
    let mut copy = [0_i64; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for (i, dst) in t[..n0].iter_mut().enumerate() {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        *dst = if (i & 1) != 0 { -copy[idx] } else { copy[idx] };
    }
}

#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2 bit-permutation variables"
)]
fn adst_out_perm_inv(t: &mut [i64], n: usize) {
    let n0 = 1_usize << n;
    let mut copy = [0_i64; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for (i, &val) in copy[..n0].iter().enumerate() {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        t[idx] = if (i & 1) != 0 { -val } else { val };
    }
}

const SINPI_1_9: i64 = 1321;
const SINPI_2_9: i64 = 2482;
const SINPI_3_9: i64 = 3344;
const SINPI_4_9: i64 = 3803;

/// AV1 Spec §7.13.2.6–7.13.2.9 1D inverse ADST (`2 <= n <= 4`).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn iadst_1d(t: &mut [i64], n: usize, r: u32) {
    match n {
        2 => {
            let s0 = SINPI_1_9 * t[0];
            let s1 = SINPI_2_9 * t[0];
            let s2 = SINPI_3_9 * t[1];
            let s3 = SINPI_4_9 * t[2];
            let s4 = SINPI_1_9 * t[2];
            let s5 = SINPI_2_9 * t[3];
            let s6 = SINPI_4_9 * t[3];
            let b7 = (t[0] - t[2]) + t[3];
            let a0 = s0 + s3 + s5;
            let a1 = s1 - s4 - s6;
            t[0] = round2(a0 + s2, 12);
            t[1] = round2(a1 + s2, 12);
            t[2] = round2(SINPI_3_9 * b7, 12);
            t[3] = round2(a0 + a1 - s2, 12);
        }
        3 => {
            adst_in_perm(t, 3);
            for i in 0..4 {
                bf_inv(t, 2 * i, 2 * i + 1, 60 - 16 * i as i32, true, r);
            }
            for i in 0..4 {
                hf_inv(t, i, 4 + i, false, r);
            }
            for i in 0..2 {
                bf_inv(t, 4 + 3 * i, 5 + i, 48 - 32 * i as i32, true, r);
            }
            for i in 0..2 {
                for j in 0..2 {
                    hf_inv(t, 4 * j + i, 2 + 4 * j + i, false, r);
                }
            }
            for i in 0..2 {
                bf_inv(t, 2 + 4 * i, 3 + 4 * i, 32, true, r);
            }
            adst_out_perm(t, 3);
        }
        4 => {
            adst_in_perm(t, 4);
            for i in 0..8 {
                bf_inv(t, 2 * i, 2 * i + 1, 62 - 8 * i as i32, true, r);
            }
            for i in 0..8 {
                hf_inv(t, i, 8 + i, false, r);
            }
            for i in 0..2 {
                bf_inv(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, true, r);
                bf_inv(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, true, r);
            }
            for i in 0..4 {
                for j in 0..2 {
                    hf_inv(t, 8 * j + i, 4 + 8 * j + i, false, r);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    bf_inv(
                        t,
                        4 + 8 * j + 3 * i,
                        5 + 8 * j + i,
                        48 - 32 * i as i32,
                        true,
                        r,
                    );
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    hf_inv(t, 4 * j + i, 2 + 4 * j + i, false, r);
                }
            }
            for i in 0..4 {
                bf_inv(t, 2 + 4 * i, 3 + 4 * i, 32, true, r);
            }
            adst_out_perm(t, 4);
        }
        _ => {}
    }
}

/// Exact forward transpose of `iadst_1d`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn fadst_1d(t: &mut [i64], n: usize) {
    match n {
        2 => {
            // Exact orthogonal transpose of the 4x4 ADST4 matrix.
            let x0 = t[0];
            let x1 = t[1];
            let x2 = t[2];
            let x3 = t[3];
            let s0 = x0 + x3;
            let s1 = x1 + x3;
            let s2 = x0 + x1 - x3;
            t[0] = round2(SINPI_1_9 * s0 + SINPI_2_9 * s1 + SINPI_3_9 * x2, 12);
            t[1] = round2(SINPI_3_9 * s2, 12);
            t[2] = round2(SINPI_4_9 * s0 - SINPI_1_9 * s1 - SINPI_3_9 * x2, 12);
            t[3] = round2(SINPI_2_9 * s0 - SINPI_4_9 * s1 + SINPI_3_9 * x2, 12);
        }
        3 => {
            adst_out_perm_inv(t, 3);
            for i in 0..2 {
                bf_fwd(t, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            for i in 0..2 {
                for j in 0..2 {
                    hf_fwd(t, 4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..2 {
                bf_fwd(t, 4 + 3 * i, 5 + i, 48 - 32 * i as i32, true);
            }
            for i in 0..4 {
                hf_fwd(t, i, 4 + i, false);
            }
            for i in 0..4 {
                bf_fwd(t, 2 * i, 2 * i + 1, 60 - 16 * i as i32, true);
            }
            adst_in_perm_inv(t, 3);
        }
        4 => {
            adst_out_perm_inv(t, 4);
            for i in 0..4 {
                bf_fwd(t, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            for i in 0..2 {
                for j in 0..4 {
                    hf_fwd(t, 4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    bf_fwd(
                        t,
                        4 + 8 * j + 3 * i,
                        5 + 8 * j + i,
                        48 - 32 * i as i32,
                        true,
                    );
                }
            }
            for i in 0..4 {
                for j in 0..2 {
                    hf_fwd(t, 8 * j + i, 4 + 8 * j + i, false);
                }
            }
            for i in 0..2 {
                bf_fwd(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, true);
                bf_fwd(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, true);
            }
            for i in 0..8 {
                hf_fwd(t, i, 8 + i, false);
            }
            for i in 0..8 {
                bf_fwd(t, 2 * i, 2 * i + 1, 62 - 8 * i as i32, true);
            }
            adst_in_perm_inv(t, 4);
        }
        _ => {}
    }
}

/// AV1 Spec §7.13.2.10 inverse 4-point Walsh-Hadamard transform (lossless mode).
#[allow(
    clippy::many_single_char_names,
    reason = "matches AV1 Spec §7.13.2.10 WHT lifting variables"
)]
pub(crate) fn iwht4(t: &mut [i64], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    t[0] = a;
    t[1] = b;
    t[2] = c;
    t[3] = d;
}

/// Exact integer inverse of `iwht4` (AV1 Spec §7.13.2.10 lossless WHT 4x4).
pub(crate) fn fwht4(t: &mut [i64], shift: u32) {
    let out0 = t[0];
    let out1 = t[1];
    let out2 = t[2];
    let out3 = t[3];
    let a1 = out0 + out1;
    let d1 = out3 - out2;
    let e = (a1 - d1) >> 1;
    let b0 = e - out1;
    let c0 = e - out2;
    let a0 = a1 - c0;
    let d0 = d1 + b0;
    t[0] = a0 << shift;
    t[1] = c0 << shift;
    t[2] = d0 << shift;
    t[3] = b0 << shift;
}

fn idtx_inv_1d(t: &mut [i64], n: usize) {
    let len = 1_usize << n;
    for v in &mut t[..len] {
        *v = match n {
            2 => round2(*v * 5793, 12),
            3 => *v * 2,
            4 => round2(*v * 11_586, 12),
            5 => *v * 4,
            _ => *v,
        };
    }
}

fn idtx_fwd_1d(t: &mut [i64], n: usize) {
    let len = 1_usize << n;
    for v in &mut t[..len] {
        *v = match n {
            2 => round2(*v * 5793, 12),
            3 => *v * 2,
            4 => round2(*v * 11_586, 12),
            5 => *v * 4,
            _ => *v,
        };
    }
}

/// Performs the 2D forward transform on `residual` (stride `dim`, length
/// `dim * dim`), producing `coeffs` in row-major `[eob_dim][eob_dim]` layout
/// scaled to match `itx2d` (dequantized domain). `tmp` must hold at least
/// `dim * dim` scratch elements.
pub(crate) fn ftx2d(
    residual: &[i64],
    tx_sz: TxSize,
    tx_type: TxType,
    lossless: bool,
    tmp: &mut [i64],
    coeffs_out: &mut [i64],
) {
    let n = tx_sz.log2();
    let dim = tx_sz.dim();
    let eob_dim = tx_sz.eob_dim();
    let mut line = [0_i64; 64];

    if lossless {
        debug_assert_eq!(dim, 4);
        // Columns then rows matching `itx2d` inverse order (row then col).
        for j in 0..4 {
            for i in 0..4 {
                line[i] = residual[i * 4 + j];
            }
            fwht4(&mut line[..4], 0);
            for i in 0..4 {
                tmp[i * 4 + j] = line[i];
            }
        }
        for i in 0..4 {
            line[..4].copy_from_slice(&tmp[i * 4..i * 4 + 4]);
            fwht4(&mut line[..4], 2);
            coeffs_out[i * 4..i * 4 + 4].copy_from_slice(&line[..4]);
        }
        return;
    }

    // `itx2d` applies row_tx (scale s_d / 2^row_shift) then col_tx (scale s_d / 16).
    // Orthogonal forward `fdct`/`fadst` has scale s_d per 1D pass (total s_d^2).
    // Since `idct_1d` scales by 2^(n/2) or 2^((n-1)/2) — wait:
    // Let's check exact gain:
    //   n=2 (4):  1 H + 1 B(32) -> gain = 2 * 1 = 2 (WAIT: 1/sqrt(2)? No, B preserves norm, H multiplies norm by sqrt(2)! Wait: dct4 has 1 H? No: 2 H's -> gain = 2? Check `fdct_1d([1,1,1,1],2)`: stage1 H(0,3),H(1,2) -> [2,2,0,0]; stage2 B(0,1,32) -> [2*sqrt(2),0,0,0]! So 1D gain = 2*sqrt(2) = 2^(3/2), norm^2 = 8 = 2^(n+1)!)
    //   n=3 (8):  gain = 4 = 2^2, norm^2 = 16 = 2^(n+1)!
    //   n=4 (16): gain = 4*sqrt(2) = 2^(5/2), norm^2 = 32 = 2^(n+1)!
    //   n=5 (32): gain = 8 = 2^3, norm^2 = 64 = 2^(n+1)!
    //   n=6 (64): gain = 8*sqrt(2) = 2^(7/2), norm^2 = 128 = 2^(n+1)!
    // Therefore 2D `ftx2d` * `itx2d` = 2^(2n + 2) / 2^(row_shift + 4) = 2^(2n - row_shift - 2).
    // Wait: we want `dequant * (s_d^2 / 2^(row_shift + 4)) = residual`,
    // so `dequant = ftx2d_raw(residual) * 2^(row_shift + 4) / 2^(2n + 2)` =
    //             `round2(ftx2d_raw, 2*n - row_shift - 2)`!
    // Check:
    //   TX_4X4  (n=2, rs=0): shift = 4 - 0 - 2 = 2 (wait: 8*8 / 16 = 4 = 2^2 ✓!)
    //   TX_8X8  (n=3, rs=1): shift = 6 - 1 - 2 = 3 (16*16 / 32 = 8 = 2^3 ✓!)
    //   TX_16X16(n=4, rs=2): shift = 8 - 2 - 2 = 4 (32*32 / 64 = 16 = 2^4 ✓!)
    //   TX_32X32(n=5, rs=2): shift = 10 - 2 - 2 = 6 (64*64 / 64 = 64 = 2^6 ✓!)
    //   TX_64X64(n=6, rs=2): shift = 12 - 2 - 2 = 8 (128*128 / 64 = 256 = 2^8 ✓!)
    // Wait: let's split the shift cleanly across col and row so intermediates stay well within i64!
    // Note: i64 handles up to +/-9e18, so even unshifted 64x64 residuals (+/-255 * 128^2 = +/-4e6) never overflow!
    // Columns first (matching inverse col second).
    for j in 0..dim {
        for i in 0..dim {
            line[i] = residual[i * dim + j];
        }
        match tx_type {
            TxType::DctDct | TxType::DctAdst => fdct_1d(&mut line, n),
            TxType::AdstDct | TxType::AdstAdst => fadst_1d(&mut line, n),
            TxType::Idtx => idtx_fwd_1d(&mut line, n),
        }
        for i in 0..dim {
            tmp[i * dim + j] = line[i];
        }
    }
    // Net gain of `ftx2d_raw` followed by `itx2d` is `2^(2n - row_shift - 6)`:
    //   TX_4X4:   -2 (shift left by 2)
    //   TX_8X8:   -1 (shift left by 1)
    //   TX_16X16:  0
    //   TX_32X32: +2 (shift right by 2)
    //   TX_64X64: +4 (shift right by 4)
    let net_shift: i32 =
        i32::try_from(n).unwrap_or(0) * 2 - i32::try_from(tx_sz.row_shift()).unwrap_or(0) - 6;
    for i in 0..eob_dim {
        for j in 0..dim {
            line[j] = tmp[i * dim + j];
        }
        match tx_type {
            TxType::DctDct | TxType::AdstDct => fdct_1d(&mut line, n),
            TxType::DctAdst | TxType::AdstAdst => fadst_1d(&mut line, n),
            TxType::Idtx => idtx_fwd_1d(&mut line, n),
        }
        for j in 0..eob_dim {
            let v = if net_shift < 0 {
                line[j] << net_shift.unsigned_abs()
            } else {
                round2(line[j], net_shift.unsigned_abs())
            };
            coeffs_out[i * eob_dim + j] = v;
        }
    }
}

/// AV1 Spec §7.13.3 normative 2D inverse transform (8-bit).
/// `dequant` is row-major `[eob_dim][eob_dim]`; output `residual` is row-major
/// `[dim][dim]`.
pub(crate) fn itx2d(
    dequant: &[i64],
    tx_sz: TxSize,
    tx_type: TxType,
    lossless: bool,
    residual_out: &mut [i64],
) {
    let n = tx_sz.log2();
    let dim = tx_sz.dim();
    let eob_dim = tx_sz.eob_dim();
    let row_shift = if lossless { 0 } else { tx_sz.row_shift() };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp = 16_u32; // BitDepth(8) + 8
    let col_clamp = 16_u32; // Max(BitDepth(8) + 6, 16)
    let mut line = [0_i64; 64];

    for i in 0..dim {
        if i < eob_dim {
            line[..eob_dim].copy_from_slice(&dequant[i * eob_dim..(i + 1) * eob_dim]);
            line[eob_dim..dim].fill(0);
        } else {
            line[..dim].fill(0);
        }
        if lossless {
            iwht4(&mut line[..4], 2);
        } else {
            match tx_type {
                TxType::DctDct | TxType::AdstDct => idct_1d(&mut line, n, row_clamp),
                TxType::DctAdst | TxType::AdstAdst => iadst_1d(&mut line, n, row_clamp),
                TxType::Idtx => idtx_inv_1d(&mut line, n),
            }
        }
        for j in 0..dim {
            residual_out[i * dim + j] = clamp_signed(round2(line[j], row_shift), col_clamp);
        }
    }

    for j in 0..dim {
        for i in 0..dim {
            line[i] = residual_out[i * dim + j];
        }
        if lossless {
            iwht4(&mut line[..4], 0);
        } else {
            match tx_type {
                TxType::DctDct | TxType::DctAdst => idct_1d(&mut line, n, col_clamp),
                TxType::AdstDct | TxType::AdstAdst => iadst_1d(&mut line, n, col_clamp),
                TxType::Idtx => idtx_inv_1d(&mut line, n),
            }
        }
        for i in 0..dim {
            residual_out[i * dim + j] = round2(line[i], col_shift);
        }
    }
}

/// Returns `(dc_quant, ac_quant)` for 8-bit `q_idx` (Spec §7.12.2).
#[inline]
pub(crate) const fn quant_step(q_idx: u8) -> (i32, i32) {
    (DC_Q_LOOKUP[q_idx as usize], AC_Q_LOOKUP[q_idx as usize])
}

/// Quantizes `raw_coeffs` (row-major `[eob_dim][eob_dim]`) into `quant` (with
/// `quant[i]` matching decoder `Quant[i]` magnitude/sign) and `dequant`
/// (exact AV1 decoder dequantized values!).
/// Returns `eob` (1-based count in `scan`, or `0` if all zero).
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "quantized AV1 coefficients are clamped to 0xF_FFFF (20-bit signed)"
)]
pub(crate) fn quantize_block(
    raw_coeffs: &[i64],
    tx_sz: TxSize,
    q_idx: u8,
    scan: &[u16],
    lossless: bool,
    is_inter: bool,
    quant_out: &mut [i32],
    dequant_out: &mut [i64],
) -> usize {
    let seg_eob = tx_sz.seg_eob();
    let (dc_q, ac_q) = quant_step(q_idx);
    let q_shift = match tx_sz {
        TxSize::Tx32x32 => 1_u32,
        TxSize::Tx64x64 => 2_u32,
        TxSize::Tx4x4 | TxSize::Tx8x8 | TxSize::Tx16x16 => 0_u32,
    };
    // Deadzone rounding: intra slightly tighter than inter for crisp detail & PSNR.
    let bias_num = if lossless {
        2
    } else if is_inter {
        3
    } else {
        4
    };
    let mut eob = 0_usize;
    for (c, &pos_u16) in scan[..seg_eob].iter().enumerate() {
        let pos = pos_u16 as usize;
        let val = raw_coeffs[pos];
        if val == 0 {
            quant_out[pos] = 0;
            dequant_out[pos] = 0;
            continue;
        }
        let step = i64::from(if pos == 0 { dc_q } else { ac_q });
        // Effective quant step in `dequant` domain accounts for TX_64X64 `/ 2` shift!
        let abs_v = val.abs();
        let q = if lossless {
            // `dequant = (q * 4) >> 0` when dc_q = ac_q = 4.
            (abs_v + (step >> 1)) / step
        } else {
            let eff_num = abs_v << q_shift;
            let rounded = (eff_num + (step * bias_num) / 10) / step;
            rounded.min(0xF_FFFF)
        };
        if q == 0 {
            quant_out[pos] = 0;
            dequant_out[pos] = 0;
        } else {
            let signed_q = if val < 0 { -q } else { q };
            quant_out[pos] = signed_q as i32;
            // Exact AV1 Spec §7.12.3 dequantization (without qmatrix).
            let dq_mag = (q * step) >> q_shift;
            dequant_out[pos] = if val < 0 { -dq_mag } else { dq_mag };
            eob = c + 1;
        }
    }
    eob
}
