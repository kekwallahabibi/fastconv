//! AV1 Section 7.12 & 7.13 dequantization, quantizer matrices, and exact 1D/2D
//! inverse transforms (DCT, ADST, FLIPADST, IDTX, and WHT).

use crate::bits::{clip1, clip3_i32, round2_i32, round2_i64};
use crate::enums::{
    ADST_ADST, ADST_DCT, ADST_FLIPADST, DCT_ADST, DCT_DCT, DCT_FLIPADST, FLIPADST_ADST,
    FLIPADST_DCT, FLIPADST_FLIPADST, H_ADST, H_DCT, H_FLIPADST, IDTX, TX_16X32, TX_16X64, TX_32X16,
    TX_32X32, TX_32X64, TX_64X16, TX_64X32, TX_64X64, V_ADST, V_DCT, V_FLIPADST,
};
use crate::qm_tables::{AC_QLOOKUP, DC_QLOOKUP, QM_OFFSET, QUANTIZER_MATRIX};
use crate::tables_gen::{TRANSFORM_ROW_SHIFT, TX_HEIGHT_LOG2, TX_WIDTH_LOG2};

#[must_use]
pub(crate) fn dc_q(b: i32, bit_depth: u8) -> i32 {
    let bd_idx = usize::from((bit_depth - 8) >> 1);
    #[allow(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
    let q_idx = clip3_i32(b, 0, 255) as usize;
    i32::from(DC_QLOOKUP[bd_idx][q_idx])
}

#[must_use]
pub(crate) fn ac_q(b: i32, bit_depth: u8) -> i32 {
    let bd_idx = usize::from((bit_depth - 8) >> 1);
    #[allow(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
    let q_idx = clip3_i32(b, 0, 255) as usize;
    i32::from(AC_QLOOKUP[bd_idx][q_idx])
}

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

const fn cos128(angle: i32) -> i64 {
    let a = angle & 255;
    if a <= 64 {
        #[allow(clippy::cast_sign_loss, reason = "0..=64")]
        let v = crate::tables_gen::COS128_LOOKUP[a as usize] as i64;
        v
    } else if a <= 128 {
        #[allow(clippy::cast_sign_loss, reason = "0..=64")]
        let v = -(crate::tables_gen::COS128_LOOKUP[(128 - a) as usize] as i64);
        v
    } else if a <= 192 {
        #[allow(clippy::cast_sign_loss, reason = "0..=64")]
        let v = -(crate::tables_gen::COS128_LOOKUP[(a - 128) as usize] as i64);
        v
    } else {
        #[allow(clippy::cast_sign_loss, reason = "0..=64")]
        let v = crate::tables_gen::COS128_LOOKUP[(256 - a) as usize] as i64;
        v
    }
}

const fn sin128(angle: i32) -> i64 {
    cos128(angle - 64)
}

#[inline]
fn butterfly(t: &mut [i32], a: usize, b: usize, angle: i32, flip: bool) {
    let ta = i64::from(t[a]);
    let tb = i64::from(t[b]);
    let c = cos128(angle);
    let s = sin128(angle);
    let x = round2_i64(ta * c - tb * s, 12);
    let y = round2_i64(ta * s + tb * c, 12);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "conformance range fits i32"
    )]
    let xi = x as i32;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "conformance range fits i32"
    )]
    let yi = y as i32;
    if flip {
        t[a] = yi;
        t[b] = xi;
    } else {
        t[a] = xi;
        t[b] = yi;
    }
}

#[inline]
fn hadamard(t: &mut [i32], a: usize, b: usize, flip: bool, r: u32) {
    let (ai, bi) = if flip { (b, a) } else { (a, b) };
    let lo = -(1_i32 << (r - 1));
    let hi = (1_i32 << (r - 1)) - 1;
    let x = t[ai];
    let y = t[bi];
    t[ai] = clip3_i32(x.wrapping_add(y), lo, hi);
    t[bi] = clip3_i32(x.wrapping_sub(y), lo, hi);
}

#[allow(clippy::cast_possible_wrap, reason = "loop indices <= 64")]
fn idct(t: &mut [i32], n: u32, r: u32) {
    let len = 1_usize << n;
    let mut copy = [0_i32; 64];
    copy[..len].copy_from_slice(&t[..len]);
    for i in 0..len {
        t[i] = copy[brev(n, i)];
    }
    if n == 6 {
        for i in 0..16 {
            butterfly(t, 32 + i, 63 - i, 63 - 4 * (brev(4, i) as i32), false);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            butterfly(t, 16 + i, 31 - i, 6 + ((brev(3, 7 - i) as i32) << 3), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            hadamard(t, 32 + i * 2, 33 + i * 2, (i & 1) != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            butterfly(t, 8 + i, 15 - i, 12 + ((brev(2, 3 - i) as i32) << 4), false);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hadamard(t, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                butterfly(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * (brev(2, i) as i32) + 64 * (j as i32),
                    true,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            butterfly(t, 4 + i, 7 - i, 56 - 32 * (i as i32), false);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hadamard(t, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + ((1 - i as i32) << 5),
                    true,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hadamard(t, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, r);
            }
        }
    }
    for i in 0..2 {
        butterfly(t, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0);
    }
    if n >= 3 {
        for i in 0..2 {
            hadamard(t, 4 + 2 * i, 5 + 2 * i, i != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly(t, 14 - i, 9 + i, 48 + 64 * (i as i32), true);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hadamard(t, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                butterfly(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - (i as i32) * 32 + ((j as i32) >> 1) * 64,
                    true,
                );
            }
        }
    }
    for i in 0..2 {
        hadamard(t, i, 3 - i, false, r);
    }
    if n >= 3 {
        butterfly(t, 6, 5, 32, true);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hadamard(t, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly(t, 29 - i, 18 + i, 48 + ((i as i32) >> 1) * 64, true);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hadamard(t, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hadamard(t, i, 7 - i, false, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly(t, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hadamard(t, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hadamard(t, i, 15 - i, false, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly(t, 27 - i, 20 + i, 32, true);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hadamard(t, 32 + i, 47 - i, false, r);
            hadamard(t, 48 + i, 63 - i, true, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hadamard(t, i, 31 - i, false, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly(t, 55 - i, 40 + i, 32, true);
        }
    }
    if n == 6 {
        for i in 0..32 {
            hadamard(t, i, 63 - i, false, r);
        }
    }
}

fn adst_in_perm(t: &mut [i32], n: u32) {
    let n0 = 1_usize << n;
    let mut copy = [0_i32; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let idx = if (i & 1) != 0 { i - 1 } else { n0 - i - 1 };
        t[i] = copy[idx];
    }
}

fn adst_out_perm(t: &mut [i32], n: u32) {
    let n0 = 1_usize << n;
    let mut copy = [0_i32; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        t[i] = if (i & 1) != 0 { -copy[idx] } else { copy[idx] };
    }
}

fn iadst4(t: &mut [i32]) {
    const SINPI_1_9: i64 = 1321;
    const SINPI_2_9: i64 = 2482;
    const SINPI_3_9: i64 = 3344;
    const SINPI_4_9: i64 = 3803;
    let t0 = i64::from(t[0]);
    let t1 = i64::from(t[1]);
    let t2 = i64::from(t[2]);
    let t3 = i64::from(t[3]);
    let mut s0 = SINPI_1_9 * t0 + SINPI_4_9 * t2 + SINPI_2_9 * t3;
    let mut s1 = SINPI_2_9 * t0 - SINPI_1_9 * t2 - SINPI_4_9 * t3;
    let s3 = SINPI_3_9 * t1;
    let s2 = SINPI_3_9 * (t0 - t2 + t3);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "conformance range fits i32"
    )]
    {
        t[0] = round2_i64(s0 + s3, 12) as i32;
        t[1] = round2_i64(s1 + s3, 12) as i32;
        t[2] = round2_i64(s2, 12) as i32;
        t[3] = round2_i64(s0 + s1 - s3, 12) as i32;
    }
    let _ = (&mut s0, &mut s1);
}

#[allow(clippy::cast_possible_wrap, reason = "loop indices <= 8")]
fn iadst(t: &mut [i32], n: u32, r: u32) {
    if n == 2 {
        iadst4(t);
    } else if n == 3 {
        adst_in_perm(t, 3);
        for i in 0..4 {
            butterfly(t, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
        }
        for i in 0..4 {
            hadamard(t, i, 4 + i, false, r);
        }
        for i in 0..2 {
            butterfly(t, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true);
        }
        for i in 0..2 {
            for j in 0..2 {
                hadamard(t, 4 * j + i, 2 + 4 * j + i, false, r);
            }
        }
        for i in 0..2 {
            butterfly(t, 2 + 4 * i, 3 + 4 * i, 32, true);
        }
        adst_out_perm(t, 3);
    } else {
        adst_in_perm(t, 4);
        for i in 0..8 {
            butterfly(t, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
        }
        for i in 0..8 {
            hadamard(t, i, 8 + i, false, r);
        }
        for i in 0..2 {
            butterfly(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
            butterfly(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
        }
        for i in 0..4 {
            for j in 0..2 {
                hadamard(t, 8 * j + i, 4 + 8 * j + i, false, r);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                butterfly(
                    t,
                    4 + 8 * j + 3 * i,
                    5 + 8 * j + i,
                    48 - 32 * (i as i32),
                    true,
                );
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                hadamard(t, 4 * j + i, 2 + 4 * j + i, false, r);
            }
        }
        for i in 0..4 {
            butterfly(t, 2 + 4 * i, 3 + 4 * i, 32, true);
        }
        adst_out_perm(t, 4);
    }
}

fn iwht4(t: &mut [i32], shift: u8) {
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

fn iidtx(t: &mut [i32], n: u32) {
    let len = 1_usize << n;
    match n {
        2 => {
            for v in &mut t[..len] {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "|v| <= 524288 -> result fits i32"
                )]
                {
                    *v = round2_i64(i64::from(*v) * 5793, 12) as i32;
                }
            }
        }
        3 => {
            for v in &mut t[..len] {
                *v *= 2;
            }
        }
        4 => {
            for v in &mut t[..len] {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "|v| <= 524288 -> result fits i32"
                )]
                {
                    *v = round2_i64(i64::from(*v) * 11586, 12) as i32;
                }
            }
        }
        _ => {
            for v in &mut t[..len] {
                *v *= 4;
            }
        }
    }
}

/// Dequantizes `quant` (length `tw * th`), executes the 2D inverse transform,
/// and adds the residual directly into `dst` (display-padded plane).
#[allow(
    clippy::too_many_arguments,
    reason = "explicit AV1 Section 7.12/7.13 inputs"
)]
pub(crate) fn reconstruct_tx_block(
    quant: &[i32],
    tx_sz: u8,
    tx_type: u8,
    lossless: bool,
    dc_quant: i32,
    ac_quant: i32,
    using_qmatrix: bool,
    qm_level: u8,
    is_chroma: bool,
    bit_depth: u8,
    dst: &mut [u16],
    dst_stride: usize,
    x0: usize,
    y0: usize,
    residual_scratch: &mut [i32],
) {
    let log2_w = u32::from(TX_WIDTH_LOG2[tx_sz as usize]);
    let log2_h = u32::from(TX_HEIGHT_LOG2[tx_sz as usize]);
    let w = 1_usize << log2_w;
    let h = 1_usize << log2_h;
    let tw = w.min(32);
    let th = h.min(32);
    let dq_denom = match tx_sz {
        TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 2_i64,
        TX_64X64 | TX_32X64 | TX_64X32 => 4_i64,
        _ => 1_i64,
    };
    let use_qm = using_qmatrix && tx_type < IDTX && qm_level < 15;
    let qm_base = QM_OFFSET[tx_sz as usize];
    let qm_plane = usize::from(is_chroma);
    let qm_lvl = usize::from(qm_level);

    let row_shift = if lossless {
        0
    } else {
        TRANSFORM_ROW_SHIFT[tx_sz as usize]
    };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp = u32::from(bit_depth) + 8;
    let col_clamp = (u32::from(bit_depth) + 6).max(16);
    let col_lo = -(1_i32 << (col_clamp - 1));
    let col_hi = (1_i32 << (col_clamp - 1)) - 1;
    let rect_scale = log2_w.abs_diff(log2_h) == 1;

    let flip_ud = matches!(
        tx_type,
        FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
    );
    let flip_lr = matches!(
        tx_type,
        DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
    );
    let dq_lim = 1_i32 << (7 + u32::from(bit_depth));

    let mut t = [0_i32; 64];
    for i in 0..h {
        t[..w].fill(0);
        if i < th {
            for j in 0..tw {
                let c = quant[i * tw + j];
                if c == 0 {
                    continue;
                }
                let q = if i == 0 && j == 0 { dc_quant } else { ac_quant };
                let q2 = if use_qm {
                    let wq = i32::from(QUANTIZER_MATRIX[qm_lvl][qm_plane][qm_base + i * tw + j]);
                    round2_i32(q * wq, 5)
                } else {
                    q
                };
                let dq = i64::from(c) * i64::from(q2);
                let sign = if dq < 0 { -1_i64 } else { 1_i64 };
                #[allow(clippy::cast_possible_truncation, reason = "masked to 24 bits")]
                let dq2 = clip3_i32(
                    (sign * ((dq.abs() & 0x00FF_FFFF) / dq_denom)) as i32,
                    -dq_lim,
                    dq_lim - 1,
                );
                t[j] = if rect_scale {
                    round2_i32(dq2 * 2896, 12)
                } else {
                    dq2
                };
            }
        }
        if lossless {
            iwht4(&mut t, 2);
        } else {
            match tx_type {
                DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT => idct(&mut t, log2_w, row_clamp),
                DCT_ADST | ADST_ADST | DCT_FLIPADST | FLIPADST_FLIPADST | ADST_FLIPADST
                | FLIPADST_ADST | H_ADST | H_FLIPADST => iadst(&mut t, log2_w, row_clamp),
                _ => iidtx(&mut t, log2_w),
            }
        }
        let row_dst = &mut residual_scratch[i * w..(i + 1) * w];
        for j in 0..w {
            row_dst[j] = clip3_i32(round2_i32(t[j], row_shift), col_lo, col_hi);
        }
    }

    for j in 0..w {
        for i in 0..h {
            t[i] = residual_scratch[i * w + j];
        }
        if lossless {
            iwht4(&mut t, 0);
        } else {
            match tx_type {
                DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT => idct(&mut t, log2_h, col_clamp),
                ADST_DCT | ADST_ADST | FLIPADST_DCT | FLIPADST_FLIPADST | ADST_FLIPADST
                | FLIPADST_ADST | V_ADST | V_FLIPADST => iadst(&mut t, log2_h, col_clamp),
                _ => iidtx(&mut t, log2_h),
            }
        }
        let xx = if flip_lr { w - j - 1 } else { j };
        for i in 0..h {
            let res = round2_i32(t[i], col_shift);
            let yy = if flip_ud { h - i - 1 } else { i };
            let idx = (y0 + yy) * dst_stride + (x0 + xx);
            dst[idx] = clip1(i32::from(dst[idx]) + res, bit_depth);
        }
    }
}
