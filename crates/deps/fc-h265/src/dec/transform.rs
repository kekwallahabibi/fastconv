//! HEVC QP derivation (§8.6.1), scaling/dequantization (§8.6.3), separable
//! inverse transforms (4×4 DST-VII, 4/8/16/32 DCT-II, `transform_skip`,
//! §8.6.4), and residual reconstruction with widened intermediates
//! (R-CORE-01).

use crate::dec::tables::{CHROMA_QP_TABLE, DST_4, LEVEL_SCALE, dct_coeff};
use crate::ps::{Pps, ScalingLists, Sps};

/// Computes `QpY` from `qP_Y_PRED` and `cu_qp_delta_val` (§8.6.1, eq. 8-262).
#[must_use]
pub fn derive_qpy(qp_y_pred: i32, cu_qp_delta: i32, qp_bd_offset_y: i32) -> i32 {
    let modulus = 52 + qp_bd_offset_y;
    (qp_y_pred + cu_qp_delta + 52 + 2 * qp_bd_offset_y).rem_euclid(modulus) - qp_bd_offset_y
}

/// Computes `Qp'Cb` or `Qp'Cr` for 4:2:0 (`ChromaArrayType == 1`, §8.6.1).
#[must_use]
pub fn derive_qp_chroma_prime(
    qp_y: i32,
    pps_offset: i32,
    slice_offset: i32,
    cu_offset: i32,
    qp_bd_offset_c: i32,
) -> i32 {
    let q_pi = (qp_y + pps_offset + slice_offset + cu_offset).clamp(-qp_bd_offset_c, 57);
    let qp_c = if q_pi < 0 {
        q_pi
    } else {
        i32::from(CHROMA_QP_TABLE[usize::try_from(q_pi).unwrap_or(0)])
    };
    qp_c + qp_bd_offset_c
}

/// Looks up the active scaling factor `m[y][x]` for a TB of size
/// `1 << log2_n` (§8.6.3).
#[must_use]
pub fn scaling_factor(
    sps: &Sps,
    pps: &Pps,
    default_lists: &ScalingLists,
    ctx: TransformCtx,
    x: usize,
    y: usize,
) -> i32 {
    if !sps.scaling_list_enabled {
        return 16;
    }
    let lists = pps
        .scaling_lists
        .as_ref()
        .or(sps.scaling_lists.as_ref())
        .unwrap_or(default_lists);
    let matrix_id = ctx.c_idx + if ctx.is_intra { 0 } else { 3 };
    let val = match ctx.log2_n {
        2 => lists.list_4x4[matrix_id][y * 4 + x],
        3 => lists.list_8x8[matrix_id][y * 8 + x],
        4 => {
            if x == 0 && y == 0 {
                lists.dc_16x16[matrix_id]
            } else {
                lists.list_16x16[matrix_id][(y / 2) * 8 + (x / 2)]
            }
        }
        _ => {
            let slot = usize::from(!ctx.is_intra);
            if x == 0 && y == 0 {
                lists.dc_32x32[slot]
            } else {
                lists.list_32x32[slot][(y / 4) * 8 + (x / 4)]
            }
        }
    };
    i32::from(val)
}

/// Parameters controlling dequantization and inverse transform for one TB.
#[derive(Debug, Clone, Copy)]
pub struct TransformCtx {
    pub log2_n: u8,
    pub c_idx: usize,
    pub is_intra: bool,
    pub bit_depth: u8,
    pub qp_prime: i32,
    pub transquant_bypass: bool,
    pub transform_skip: bool,
}

/// Dequantizes `coeffs[0..n*n]` (row-major `[y*n + x]`), runs the inverse
/// transform (or `transform_skip` / `transquant_bypass`), adds the residual to
/// `pred[0..n*n]`, and clamps to `[0, (1 << bit_depth) - 1]`.
pub fn reconstruct_tb(
    sps: &Sps,
    pps: &Pps,
    default_lists: &ScalingLists,
    ctx: TransformCtx,
    coeffs: &[i32],
    pred: &[u16],
    dst: &mut [u16],
) {
    let n = 1_usize << ctx.log2_n;
    let max_val = (1_i32 << ctx.bit_depth) - 1;
    let count = n * n;
    if ctx.transquant_bypass {
        for i in 0..count {
            let v = (i32::from(pred[i]) + coeffs[i]).clamp(0, max_val);
            dst[i] = u16::try_from(v).unwrap_or(0);
        }
        return;
    }

    let mut dequant = [0_i32; 1024];
    dequantize_block(sps, pps, default_lists, ctx, coeffs, &mut dequant[..count]);

    let mut residual = [0_i32; 1024];
    if ctx.transform_skip {
        // §8.6.4.1 / RExt: shift is 15 - bit_depth - log2_n (0 for 10-bit 32×32).
        let bd_shift = 15_u32.saturating_sub(u32::from(ctx.bit_depth) + u32::from(ctx.log2_n));
        if bd_shift == 0 {
            residual[..count].copy_from_slice(&dequant[..count]);
        } else {
            let offset = 1_i64 << (bd_shift - 1);
            for i in 0..count {
                let r = (i64::from(dequant[i]) + offset) >> bd_shift;
                residual[i] = i32::try_from(r).unwrap_or(0);
            }
        }
    } else {
        inverse_transform(ctx, &dequant[..count], &mut residual[..count]);
    }

    for i in 0..count {
        let v = (i32::from(pred[i]) + residual[i]).clamp(0, max_val);
        dst[i] = u16::try_from(v).unwrap_or(0);
    }
}

fn dequantize_block(
    sps: &Sps,
    pps: &Pps,
    default_lists: &ScalingLists,
    ctx: TransformCtx,
    coeffs: &[i32],
    out: &mut [i32],
) {
    let n = 1_usize << ctx.log2_n;
    let bd_shift = u32::from(ctx.bit_depth) + u32::from(ctx.log2_n) - 5;
    let offset = 1_i64 << (bd_shift - 1);
    let qp = ctx.qp_prime.max(0);
    let qp_div6 = u32::try_from(qp / 6).unwrap_or(0);
    let level_scale = i64::from(LEVEL_SCALE[usize::try_from(qp % 6).unwrap_or(0)]);
    let flat = !sps.scaling_list_enabled || (ctx.transform_skip && ctx.log2_n > 2);

    for y in 0..n {
        let row = y * n;
        for x in 0..n {
            let c = coeffs[row + x];
            if c == 0 {
                out[row + x] = 0;
                continue;
            }
            let m = if flat {
                16_i64
            } else {
                i64::from(scaling_factor(sps, pps, default_lists, ctx, x, y))
            };
            let scaled = (i64::from(c) * m * level_scale) << qp_div6;
            let dq = ((scaled + offset) >> bd_shift).clamp(-32768, 32767);
            out[row + x] = i32::try_from(dq).unwrap_or(0);
        }
    }
}

fn inverse_transform(ctx: TransformCtx, d: &[i32], out: &mut [i32]) {
    let n = 1_usize << ctx.log2_n;
    let shift2 = 20_u32.saturating_sub(u32::from(ctx.bit_depth));
    let add2 = 1_i64 << (shift2 - 1);
    let use_dst = ctx.log2_n == 2 && ctx.c_idx == 0 && ctx.is_intra;

    if use_dst {
        idst4_2d(d, out, shift2, add2);
        return;
    }

    // Separable column-then-row inverse DCT-II (§8.6.4.2):
    // Pass 1 (vertical): g[y][x] = clip_i16((sum_k d[k][x] * T[k][y] + 64) >> 7)
    // Pass 2 (horizontal): r[y][x] = (sum_k g[y][k] * T[k][x] + add2) >> shift2
    let mut g = [0_i32; 1024];
    for x in 0..n {
        let mut has_nz = false;
        for k in 0..n {
            if d[k * n + x] != 0 {
                has_nz = true;
                break;
            }
        }
        if !has_nz {
            continue;
        }
        for y in 0..n {
            let mut sum = 64_i64;
            for k in 0..n {
                let dk = d[k * n + x];
                if dk != 0 {
                    sum += i64::from(dk) * i64::from(dct_coeff(n, k, y));
                }
            }
            let val = (sum >> 7).clamp(-32768, 32767);
            g[y * n + x] = i32::try_from(val).unwrap_or(0);
        }
    }

    for y in 0..n {
        let row = y * n;
        let mut has_nz = false;
        for k in 0..n {
            if g[row + k] != 0 {
                has_nz = true;
                break;
            }
        }
        if !has_nz {
            continue;
        }
        for x in 0..n {
            let mut sum = add2;
            for k in 0..n {
                let gk = g[row + k];
                if gk != 0 {
                    sum += i64::from(gk) * i64::from(dct_coeff(n, k, x));
                }
            }
            out[row + x] = i32::try_from(sum >> shift2).unwrap_or(0);
        }
    }
}

fn idst4_2d(d: &[i32], out: &mut [i32], shift2: u32, add2: i64) {
    let mut g = [0_i32; 16];
    for x in 0..4 {
        for y in 0..4 {
            let mut sum = 64_i64;
            for k in 0..4 {
                sum += i64::from(d[k * 4 + x]) * i64::from(DST_4[k][y]);
            }
            g[y * 4 + x] = i32::try_from((sum >> 7).clamp(-32768, 32767)).unwrap_or(0);
        }
    }
    for y in 0..4 {
        let row = y * 4;
        for x in 0..4 {
            let mut sum = add2;
            for k in 0..4 {
                sum += i64::from(g[row + k]) * i64::from(DST_4[k][x]);
            }
            out[row + x] = i32::try_from(sum >> shift2).unwrap_or(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{TransformCtx, derive_qp_chroma_prime, derive_qpy, reconstruct_tb};
    use crate::ps::{Pps, ScalingLists, Sps};

    #[test]
    fn qp_and_transform_skip_unit_gain() {
        assert_eq!(derive_qpy(26, -27, 0), 51);
        assert_eq!(derive_qpy(26, -39, 12), 51);
        assert_eq!(derive_qp_chroma_prime(30, 0, 0, 0, 0), 29);
        assert_eq!(derive_qp_chroma_prime(51, 0, 0, 0, 0), 45);

        let sps = Sps::default();
        let pps = Pps::default();
        let lists = ScalingLists::default();
        let mut coeffs = [0_i32; 16];
        coeffs[0] = 1;
        let pred = [100_u16; 16];
        let mut dst = [0_u16; 16];
        reconstruct_tb(
            &sps,
            &pps,
            &lists,
            TransformCtx {
                log2_n: 2,
                c_idx: 0,
                is_intra: true,
                bit_depth: 8,
                qp_prime: 0,
                transquant_bypass: false,
                transform_skip: true,
            },
            &coeffs,
            &pred,
            &mut dst,
        );
        assert_eq!(dst[0], 101);
        assert_eq!(dst[1], 100);
    }

    #[test]
    fn inverse_dst_and_dct_handle_extreme_coeffs_without_overflow() {
        let sps = Sps::default();
        let pps = Pps::default();
        let lists = ScalingLists::default();
        let coeffs = [i32::MAX / 4; 16];
        let pred = [128_u16; 16];
        let mut dst = [0_u16; 16];
        reconstruct_tb(
            &sps,
            &pps,
            &lists,
            TransformCtx {
                log2_n: 2,
                c_idx: 0,
                is_intra: true,
                bit_depth: 8,
                qp_prime: 51,
                transquant_bypass: false,
                transform_skip: false,
            },
            &coeffs,
            &pred,
            &mut dst,
        );
        assert!(dst.iter().all(|&v| v <= 255));
    }

    #[test]
    fn transform_skip_scales_by_block_size_and_forces_flat_above_4x4() {
        let sps = Sps {
            scaling_list_enabled: true,
            ..Sps::default()
        };
        let pps = Pps::default();
        let mut lists = ScalingLists::default();
        lists.list_8x8[0] = [64; 64]; // non-flat matrix must be ignored for 8x8 tskip

        let mut coeffs = [0_i32; 64];
        coeffs[0] = 64;
        let pred = [100_u16; 64];
        let mut dst = [0_u16; 64];
        reconstruct_tb(
            &sps,
            &pps,
            &lists,
            TransformCtx {
                log2_n: 3,
                c_idx: 0,
                is_intra: true,
                bit_depth: 8,
                qp_prime: 0,
                transquant_bypass: false,
                transform_skip: true,
            },
            &coeffs,
            &pred,
            &mut dst,
        );
        // 8-bit 8x8 QP 0 flat(16): dq = (64*16*40 + 32) >> 6 = 640; shift = 15-8-3 = 4 -> 40.
        assert_eq!(dst[0], 140);
        assert_eq!(dst[1], 100);

        // 10-bit 32x32 tskip has shift = 15 - 10 - 5 = 0 (must not underflow).
        let mut coeffs32 = [0_i32; 1024];
        coeffs32[0] = 1;
        let pred32 = [512_u16; 1024];
        let mut dst32 = [0_u16; 1024];
        reconstruct_tb(
            &sps,
            &pps,
            &lists,
            TransformCtx {
                log2_n: 5,
                c_idx: 0,
                is_intra: true,
                bit_depth: 10,
                qp_prime: 0,
                transquant_bypass: false,
                transform_skip: true,
            },
            &coeffs32,
            &pred32,
            &mut dst32,
        );
        // 10-bit 32x32 QP 0 flat(16): bd_shift_dq = 10+5-5 = 10; (1*16*40 + 512) >> 10 = 1.
        assert_eq!(dst32[0], 513);
        assert_eq!(dst32[1], 512);
    }
}
