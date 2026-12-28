//! AV1 Spec §5.11.39 coefficient block entropy writer and transform-type
//! selection (`coeffs()` + `transform_type()`).

use std::cmp::Ordering;

use crate::cdf::CdfContext;
use crate::ec::EcWriter;
use crate::tables::{
    COEFF_BASE_CTX_OFFSET_SQR, DEFAULT_SCAN_4X4, DEFAULT_SCAN_8X8, DEFAULT_SCAN_16X16,
    DEFAULT_SCAN_32X32,
};
use crate::tx::{TxSize, TxType};

const NUM_BASE_LEVELS: u32 = 2;
const COEFF_BASE_RANGE: u32 = 12;
const BR_CDF_SIZE: u32 = 4;
const SIG_COEF_CONTEXTS: usize = 42;
const SIG_COEF_CONTEXTS_EOB: usize = 4;

/// Normative `Sig_Ref_Diff_Offset[TX_CLASS_2D]` (Spec §8.3.2).
const SIG_REF_DIFF_OFFSET_2D: [(isize, isize); 5] = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)];
/// Normative `Mag_Ref_Offset_With_Tx_Class[TX_CLASS_2D]` (Spec §8.3.2).
const MAG_REF_OFFSET_2D: [(isize, isize); 3] = [(0, 1), (1, 0), (1, 1)];

/// Returns the normative scan order for a square transform size.
pub(crate) fn scan_for_tx_size(tx_sz: TxSize) -> &'static [u16] {
    match tx_sz {
        TxSize::Tx4x4 => &DEFAULT_SCAN_4X4,
        TxSize::Tx8x8 => &DEFAULT_SCAN_8X8,
        TxSize::Tx16x16 => &DEFAULT_SCAN_16X16,
        TxSize::Tx32x32 | TxSize::Tx64x64 => &DEFAULT_SCAN_32X32,
    }
}

/// Computes `all_zero` (`txb_skip`) CDF context (Spec §8.3.2).
/// Assumes `tx_dim == residual_block_dim` for luma (single transform per block).
#[allow(
    clippy::too_many_arguments,
    reason = "AV1 §8.3.2 txb_skip_ctx neighbor context inputs"
)]
pub(crate) fn txb_skip_ctx(
    plane: usize,
    x4: usize,
    y4: usize,
    w4: usize,
    h4: usize,
    col_lim4: usize,
    row_lim4: usize,
    bw_eq_txw: bool,
    above_level: &[u8],
    left_level: &[u8],
    above_dc: &[u8],
    left_dc: &[u8],
) -> usize {
    if plane == 0 {
        if bw_eq_txw {
            return 0;
        }
        let mut top = 0_u8;
        for k in 0..w4 {
            if x4 + k < col_lim4 {
                top = top.max(above_level[x4 + k]);
            }
        }
        let mut left = 0_u8;
        for k in 0..h4 {
            if y4 + k < row_lim4 {
                left = left.max(left_level[y4 + k]);
            }
        }
        if top == 0 && left == 0 {
            1
        } else if top == 0 || left == 0 {
            2 + usize::from(top.max(left) > 3)
        } else if top.max(left) <= 3 {
            4
        } else if top.min(left) <= 3 {
            5
        } else {
            6
        }
    } else {
        let mut above = 0_u8;
        for i in 0..w4 {
            if x4 + i < col_lim4 {
                above |= above_level[x4 + i] | above_dc[x4 + i];
            }
        }
        let mut left = 0_u8;
        for i in 0..h4 {
            if y4 + i < row_lim4 {
                left |= left_level[y4 + i] | left_dc[y4 + i];
            }
        }
        let mut ctx = usize::from(above != 0) + usize::from(left != 0) + 7;
        if !bw_eq_txw {
            ctx += 3;
        }
        ctx
    }
}

fn coeff_base_ctx_2d(tx_sz: TxSize, pos: usize, c: usize, is_eob: bool, quant: &[i32]) -> usize {
    let eob_dim = tx_sz.eob_dim();
    let bwl = eob_dim.trailing_zeros() as usize;
    if is_eob {
        let area = eob_dim * eob_dim;
        let base = if c == 0 {
            SIG_COEF_CONTEXTS - 4
        } else if c <= area / 8 {
            SIG_COEF_CONTEXTS - 3
        } else if c <= area / 4 {
            SIG_COEF_CONTEXTS - 2
        } else {
            SIG_COEF_CONTEXTS - 1
        };
        return base + SIG_COEF_CONTEXTS_EOB - SIG_COEF_CONTEXTS;
    }
    let row = pos >> bwl;
    let col = pos & (eob_dim - 1);
    if row == 0 && col == 0 {
        return 0;
    }
    let mut mag = 0_u32;
    for &(dr, dc) in &SIG_REF_DIFF_OFFSET_2D {
        if let (Some(rr), Some(rc)) = (row.checked_add_signed(dr), col.checked_add_signed(dc))
            && rr < eob_dim
            && rc < eob_dim
        {
            mag += quant[rr * eob_dim + rc].unsigned_abs().min(3);
        }
    }
    let ctx = ((mag + 1) >> 1).min(4) as usize;
    ctx + usize::from(COEFF_BASE_CTX_OFFSET_SQR[tx_sz as usize][row.min(4)][col.min(4)])
}

fn coeff_br_ctx_2d(tx_sz: TxSize, pos: usize, quant: &[i32]) -> usize {
    let eob_dim = tx_sz.eob_dim();
    let bwl = eob_dim.trailing_zeros() as usize;
    let row = pos >> bwl;
    let col = pos & (eob_dim - 1);
    let mut mag = 0_u32;
    for &(dr, dc) in &MAG_REF_OFFSET_2D {
        if let (Some(rr), Some(rc)) = (row.checked_add_signed(dr), col.checked_add_signed(dc))
            && rr < eob_dim
            && rc < eob_dim
        {
            mag += quant[rr * eob_dim + rc]
                .unsigned_abs()
                .min(COEFF_BASE_RANGE + NUM_BASE_LEVELS + 1);
        }
    }
    let mag_ctx = ((mag + 1) >> 1).min(6) as usize;
    if pos == 0 {
        mag_ctx
    } else if row < 2 && col < 2 {
        mag_ctx + 7
    } else {
        mag_ctx + 14
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "AV1 §8.3.2 dc_sign_ctx neighbor context inputs"
)]
fn dc_sign_ctx(
    x4: usize,
    y4: usize,
    w4: usize,
    h4: usize,
    col_lim4: usize,
    row_lim4: usize,
    above_dc: &[u8],
    left_dc: &[u8],
) -> usize {
    let mut dc_sign = 0_i32;
    for k in 0..w4 {
        if x4 + k < col_lim4 {
            match above_dc[x4 + k] {
                1 => dc_sign -= 1,
                2 => dc_sign += 1,
                _ => {}
            }
        }
    }
    for k in 0..h4 {
        if y4 + k < row_lim4 {
            match left_dc[y4 + k] {
                1 => dc_sign -= 1,
                2 => dc_sign += 1,
                _ => {}
            }
        }
    }
    match dc_sign.cmp(&0) {
        Ordering::Less => 1,
        Ordering::Greater => 2,
        Ordering::Equal => 0,
    }
}

/// Encodes `transform_type()` for `plane == 0` when `!lossless && eob > 0`.
/// With `reduced_tx_set = 1`:
/// - `is_inter == true`: `TX_SET_INTER_3` (`[IDTX, DCT_DCT]`), symbol `1` = `DCT_DCT`.
/// - `is_inter == false && tx_sz <= TX_16X16`: `TX_SET_INTRA_2` (`[IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST]`).
/// - `is_inter == false && tx_sz >= TX_32X32`: `TX_SET_DCTONLY` (no symbol written).
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "AV1 §5.11.40 transform_type() coding parameters"
)]
fn write_tx_type(
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    disable_cdf_update: bool,
    tx_sz: TxSize,
    tx_type: TxType,
    y_mode: usize,
    is_inter: bool,
    reduced_tx_set: bool,
    lossless: bool,
) {
    if lossless {
        return;
    }
    if is_inter {
        if reduced_tx_set || tx_sz >= TxSize::Tx32x32 {
            // TX_SET_INTER_3: 0 = IDTX, 1 = DCT_DCT
            if tx_sz <= TxSize::Tx32x32 {
                let sym = usize::from(matches!(tx_type, TxType::DctDct));
                ec.encode_symbol(
                    sym,
                    &mut cdf.inter_tx_type_set3[tx_sz as usize],
                    disable_cdf_update,
                );
            }
        }
        return;
    }
    if tx_sz >= TxSize::Tx32x32 {
        return; // TX_SET_DCTONLY
    }
    let sym = match tx_type {
        TxType::Idtx => 0,
        TxType::DctDct => 1,
        TxType::AdstAdst => 2,
        TxType::AdstDct => 3,
        TxType::DctAdst => 4,
    };
    if reduced_tx_set || tx_sz == TxSize::Tx16x16 {
        ec.encode_symbol(
            sym,
            &mut cdf.intra_tx_type_set2[tx_sz as usize][y_mode],
            disable_cdf_update,
        );
    } else {
        // TX_SET_INTRA_1: 0=IDTX, 1=DCT_DCT, 2=V_DCT, 3=H_DCT, 4=ADST_ADST, 5=ADST_DCT, 6=DCT_ADST
        let s1 = match tx_type {
            TxType::Idtx => 0,
            TxType::DctDct => 1,
            TxType::AdstAdst => 4,
            TxType::AdstDct => 5,
            TxType::DctAdst => 6,
        };
        ec.encode_symbol(
            s1,
            &mut cdf.intra_tx_type_set1[tx_sz as usize][y_mode],
            disable_cdf_update,
        );
    }
}

/// Encodes one transform block's coefficients (AV1 Spec §5.11.39) and updates
/// the tile's `AboveLevelContext`, `LeftLevelContext`, `AboveDcContext`, and
/// `LeftDcContext`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "AV1 §5.11.39 coeffs() coding loop and context updates"
)]
pub(crate) fn write_coeffs(
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    disable_cdf_update: bool,
    plane: usize,
    x4: usize,
    y4: usize,
    col_lim4: usize,
    row_lim4: usize,
    bw_eq_txw: bool,
    tx_sz: TxSize,
    tx_type: TxType,
    y_mode: usize,
    is_inter: bool,
    reduced_tx_set: bool,
    lossless: bool,
    quant: &[i32],
    eob: usize,
    above_level: &mut [u8],
    left_level: &mut [u8],
    above_dc: &mut [u8],
    left_dc: &mut [u8],
) {
    let w4 = tx_sz.dim() >> 2;
    let h4 = tx_sz.dim() >> 2;
    let tx_sz_ctx = tx_sz as usize;
    let ptype = usize::from(plane > 0);

    let skip_ctx = txb_skip_ctx(
        plane,
        x4,
        y4,
        w4,
        h4,
        col_lim4,
        row_lim4,
        bw_eq_txw,
        above_level,
        left_level,
        above_dc,
        left_dc,
    );
    let all_zero = eob == 0;
    ec.encode_symbol(
        usize::from(all_zero),
        &mut cdf.txb_skip[tx_sz_ctx][skip_ctx],
        disable_cdf_update,
    );

    let mut cul_level = 0_u32;
    let mut dc_cat = 0_u8;

    if !all_zero {
        if plane == 0 {
            write_tx_type(
                ec,
                cdf,
                disable_cdf_update,
                tx_sz,
                tx_type,
                y_mode,
                is_inter,
                reduced_tx_set,
                lossless,
            );
        }
        let scan = scan_for_tx_size(tx_sz);

        // Encode eob_pt (TX_CLASS_2D => eob context 0).
        let (eob_pt, eob_extra_bits, eob_extra_count) = if eob <= 2 {
            (eob, 0_u32, 0_u32)
        } else {
            let v = u32::try_from(eob - 1).unwrap_or(u32::MAX);
            let msb = u32::BITS - 1 - v.leading_zeros();
            let pt = (msb + 2) as usize;
            let extra = v - (1_u32 << msb);
            (pt, extra, msb)
        };
        let eob_sym = eob_pt - 1;
        match tx_sz {
            TxSize::Tx4x4 => {
                ec.encode_symbol(eob_sym, &mut cdf.eob_pt_16[ptype][0], disable_cdf_update);
            }
            TxSize::Tx8x8 => {
                ec.encode_symbol(eob_sym, &mut cdf.eob_pt_64[ptype][0], disable_cdf_update);
            }
            TxSize::Tx16x16 => {
                ec.encode_symbol(eob_sym, &mut cdf.eob_pt_256[ptype][0], disable_cdf_update);
            }
            TxSize::Tx32x32 | TxSize::Tx64x64 => {
                ec.encode_symbol(eob_sym, &mut cdf.eob_pt_1024[ptype], disable_cdf_update);
            }
        }
        if eob_extra_count > 0 {
            let top_bit = (eob_extra_bits >> (eob_extra_count - 1)) & 1;
            ec.encode_symbol(
                top_bit as usize,
                &mut cdf.eob_extra[tx_sz_ctx][ptype][eob_pt - 3],
                disable_cdf_update,
            );
            for i in 1..eob_extra_count {
                let shift = eob_extra_count - 1 - i;
                ec.write_bool(((eob_extra_bits >> shift) & 1) != 0);
            }
        }

        // Reverse scan: base levels + base range.
        for c in (0..eob).rev() {
            let pos = scan[c] as usize;
            let abs_q = quant[pos].unsigned_abs();
            if c == eob - 1 {
                debug_assert!(abs_q >= 1);
                let base_sym = (abs_q - 1).min(NUM_BASE_LEVELS) as usize;
                let ctx = coeff_base_ctx_2d(tx_sz, pos, c, true, quant);
                ec.encode_symbol(
                    base_sym,
                    &mut cdf.coeff_base_eob[tx_sz_ctx][ptype][ctx],
                    disable_cdf_update,
                );
            } else {
                let base_sym = abs_q.min(NUM_BASE_LEVELS + 1) as usize;
                let ctx = coeff_base_ctx_2d(tx_sz, pos, c, false, quant);
                ec.encode_symbol(
                    base_sym,
                    &mut cdf.coeff_base[tx_sz_ctx][ptype][ctx],
                    disable_cdf_update,
                );
            }
            if abs_q > NUM_BASE_LEVELS {
                let mut rem = abs_q - (NUM_BASE_LEVELS + 1);
                let br_tx = tx_sz_ctx.min(TxSize::Tx32x32 as usize);
                for _ in 0..(COEFF_BASE_RANGE / (BR_CDF_SIZE - 1)) {
                    let br_sym = rem.min(BR_CDF_SIZE - 1);
                    let ctx = coeff_br_ctx_2d(tx_sz, pos, quant);
                    ec.encode_symbol(
                        br_sym as usize,
                        &mut cdf.coeff_br[br_tx][ptype][ctx],
                        disable_cdf_update,
                    );
                    rem -= br_sym;
                    if br_sym < (BR_CDF_SIZE - 1) {
                        break;
                    }
                }
            }
        }

        // Forward scan: signs + Exp-Golomb remainder.
        let dc_ctx = dc_sign_ctx(x4, y4, w4, h4, col_lim4, row_lim4, above_dc, left_dc);
        for (c, &pos_u16) in scan[..eob].iter().enumerate() {
            let pos = pos_u16 as usize;
            let q = quant[pos];
            if q == 0 {
                continue;
            }
            let sign = q < 0;
            if c == 0 {
                ec.encode_symbol(
                    usize::from(sign),
                    &mut cdf.dc_sign[ptype][dc_ctx],
                    disable_cdf_update,
                );
            } else {
                ec.write_bool(sign);
            }
            let abs_q = q.unsigned_abs();
            if abs_q > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
                let x = abs_q - (NUM_BASE_LEVELS + COEFF_BASE_RANGE);
                let bit_len = x.ilog2() + 1;
                for _ in 0..(bit_len - 1) {
                    ec.write_bool(false);
                }
                ec.write_bool(true);
                for i in (0..(bit_len - 1)).rev() {
                    ec.write_bool(((x >> i) & 1) != 0);
                }
            }
            if pos == 0 {
                dc_cat = if sign { 1 } else { 2 };
            }
            cul_level = cul_level.saturating_add(abs_q & 0xF_FFFF);
        }
        cul_level = cul_level.min(63);
    }

    let level_u8 = u8::try_from(cul_level).unwrap_or(63);
    for i in 0..w4 {
        if x4 + i < col_lim4 && x4 + i < above_level.len() {
            above_level[x4 + i] = level_u8;
            above_dc[x4 + i] = dc_cat;
        }
    }
    for i in 0..h4 {
        if y4 + i < row_lim4 && y4 + i < left_level.len() {
            left_level[y4 + i] = level_u8;
            left_dc[y4 + i] = dc_cat;
        }
    }
}
