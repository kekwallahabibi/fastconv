//! HEVC inter prediction (ITU-T H.265 §8.5.3): partition geometry (including
//! AMP), merge candidate list, AMVP candidate list, temporal MVP (TMVP)
//! scaling, MVD decoding, 8-tap luma / 4-tap chroma separable fractional
//! interpolation, and default/explicit weighted prediction.

use crate::dec::cabac::{CabacContexts, CabacDecoder};
use crate::dec::dpb::{BlockPredMode, DBF_DECODED, Mv, MvField, Picture};
use crate::dec::slice::{RefPicLists, SliceHeader, SliceType};
use crate::dec::tables::{CHROMA_FILTER, LUMA_FILTER, ctx};
use crate::dec::{DecodeError, DecodeResult};
use crate::ps::{Pps, Sps};

/// Maximum Exp-Golomb order suffix bits allowed for `abs_mvd_minus2`.
const MAX_MVD_K: u32 = 18;

/// HEVC coding-unit partition modes (`PartMode`, Table 7-10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartMode {
    P2Nx2N,
    P2NxN,
    PNx2N,
    PNxN,
    P2NxnU,
    P2NxnD,
    PnLx2N,
    PnRx2N,
}

impl PartMode {
    /// Number of prediction units in a CU with this partition mode.
    #[must_use]
    pub const fn pu_count(self) -> usize {
        match self {
            Self::P2Nx2N => 1,
            Self::PNxN => 4,
            _ => 2,
        }
    }

    /// Returns `(x, y, w, h)` in luma samples for prediction unit `part_idx`.
    #[must_use]
    pub const fn pu_rect(
        self,
        x0: usize,
        y0: usize,
        cb_size: usize,
        part_idx: usize,
    ) -> (usize, usize, usize, usize) {
        let half = cb_size / 2;
        let qtr = cb_size / 4;
        match self {
            Self::P2Nx2N => (x0, y0, cb_size, cb_size),
            Self::P2NxN => {
                if part_idx == 0 {
                    (x0, y0, cb_size, half)
                } else {
                    (x0, y0 + half, cb_size, half)
                }
            }
            Self::PNx2N => {
                if part_idx == 0 {
                    (x0, y0, half, cb_size)
                } else {
                    (x0 + half, y0, half, cb_size)
                }
            }
            Self::PNxN => (
                x0 + if part_idx & 1 != 0 { half } else { 0 },
                y0 + if part_idx & 2 != 0 { half } else { 0 },
                half,
                half,
            ),
            Self::P2NxnU => {
                if part_idx == 0 {
                    (x0, y0, cb_size, qtr)
                } else {
                    (x0, y0 + qtr, cb_size, cb_size - qtr)
                }
            }
            Self::P2NxnD => {
                if part_idx == 0 {
                    (x0, y0, cb_size, cb_size - qtr)
                } else {
                    (x0, y0 + cb_size - qtr, cb_size, qtr)
                }
            }
            Self::PnLx2N => {
                if part_idx == 0 {
                    (x0, y0, qtr, cb_size)
                } else {
                    (x0 + qtr, y0, cb_size - qtr, cb_size)
                }
            }
            Self::PnRx2N => {
                if part_idx == 0 {
                    (x0, y0, cb_size - qtr, cb_size)
                } else {
                    (x0 + cb_size - qtr, y0, qtr, cb_size)
                }
            }
        }
    }
}

/// Decodes inter `part_mode` binarization (§9.3.3.5, Table 9-34/9-37).
///
/// # Errors
///
/// Propagates [`DecodeError::Truncated`].
pub fn decode_inter_part_mode(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    log2_cb_size: u8,
) -> DecodeResult<PartMode> {
    if cabac.decode_bin(&mut ctxs.models[ctx::PART_MODE])? != 0 {
        return Ok(PartMode::P2Nx2N);
    }
    let is_hor = cabac.decode_bin(&mut ctxs.models[ctx::PART_MODE + 1])? != 0;
    if log2_cb_size == sps.log2_min_cb_size {
        if is_hor {
            return Ok(PartMode::P2NxN);
        }
        if log2_cb_size == 3 {
            return Ok(PartMode::PNx2N);
        }
        let is_nx2n = cabac.decode_bin(&mut ctxs.models[ctx::PART_MODE + 2])? != 0;
        return Ok(if is_nx2n {
            PartMode::PNx2N
        } else {
            PartMode::PNxN
        });
    }
    if sps.amp_enabled {
        let is_sym = cabac.decode_bin(&mut ctxs.models[ctx::PART_MODE + 3])? != 0;
        if is_sym {
            return Ok(if is_hor {
                PartMode::P2NxN
            } else {
                PartMode::PNx2N
            });
        }
        let is_second = cabac.decode_bypass()? != 0;
        return Ok(match (is_hor, is_second) {
            (true, false) => PartMode::P2NxnU,
            (true, true) => PartMode::P2NxnD,
            (false, false) => PartMode::PnLx2N,
            (false, true) => PartMode::PnRx2N,
        });
    }
    Ok(if is_hor {
        PartMode::P2NxN
    } else {
        PartMode::PNx2N
    })
}

/// Decodes `mvd_coding(x0, y0, refList)` (§7.3.8.7).
///
/// # Errors
///
/// Propagates [`DecodeError::Truncated`] or [`DecodeError::Invalid`] on
/// overlong Exp-Golomb suffixes.
pub fn decode_mvd(cabac: &mut CabacDecoder<'_>, ctxs: &mut CabacContexts) -> DecodeResult<Mv> {
    let gt0_x = cabac.decode_bin(&mut ctxs.models[ctx::ABS_MVD_GREATER0])? != 0;
    let gt0_y = cabac.decode_bin(&mut ctxs.models[ctx::ABS_MVD_GREATER0])? != 0;
    let gt1_x = if gt0_x {
        cabac.decode_bin(&mut ctxs.models[ctx::ABS_MVD_GREATER1])? != 0
    } else {
        false
    };
    let gt1_y = if gt0_y {
        cabac.decode_bin(&mut ctxs.models[ctx::ABS_MVD_GREATER1])? != 0
    } else {
        false
    };
    let x = decode_mvd_comp(cabac, gt0_x, gt1_x)?;
    let y = decode_mvd_comp(cabac, gt0_y, gt1_y)?;
    Ok(Mv { x, y })
}

fn decode_mvd_comp(cabac: &mut CabacDecoder<'_>, gt0: bool, gt1: bool) -> DecodeResult<i32> {
    if !gt0 {
        return Ok(0);
    }
    let abs = if gt1 {
        let mut k = 1_u32;
        while cabac.decode_bypass()? != 0 {
            k += 1;
            if k > MAX_MVD_K {
                return Err(DecodeError::Invalid("abs_mvd_minus2 overflow"));
            }
        }
        let suffix = cabac.decode_bypass_bins(k)?;
        let minus2 = ((1_i32 << k) - 2)
            .checked_add(i32::try_from(suffix).unwrap_or(0))
            .ok_or(DecodeError::Overflow("mvd overflow"))?;
        minus2
            .checked_add(2)
            .ok_or(DecodeError::Overflow("mvd overflow"))?
    } else {
        1
    };
    let sign = cabac.decode_bypass()?;
    Ok(if sign != 0 { -abs } else { abs })
}

/// Shared geometry/slice context passed into merge/AMVP derivation.
#[derive(Debug, Clone, Copy)]
pub struct PuCtx {
    pub cu_x0: usize,
    pub cu_y0: usize,
    pub cb_size: usize,
    pub part_mode: PartMode,
    pub part_idx: usize,
    pub xp: usize,
    pub yp: usize,
    pub pw: usize,
    pub ph: usize,
    pub ctb_size: usize,
    pub slice_id: u32,
    pub tile_id: u32,
    pub log2_par_merge: u8,
}

/// Returns whether neighbor `(nx, ny)` is available and inter-predicted
/// inside the same slice/tile and outside the same parallel-merge region.
fn avail_inter_neighbor(
    pic: &Picture,
    pu: PuCtx,
    nx: isize,
    ny: isize,
    check_merge_region: bool,
) -> Option<MvField> {
    if nx < 0 || ny < 0 {
        return None;
    }
    let ux = usize::try_from(nx).ok()?;
    let uy = usize::try_from(ny).ok()?;
    if check_merge_region && pu.log2_par_merge > 2 {
        let m = usize::from(pu.log2_par_merge);
        if (pu.xp >> m) == (ux >> m) && (pu.yp >> m) == (uy >> m) {
            return None;
        }
    }
    let idx = pic.grid4_idx(ux, uy)?;
    let dbf = pic.deblock[idx];
    if !dbf.has(DBF_DECODED)
        || dbf.slice_addr != pu.slice_id
        || dbf.tile_id != pu.tile_id
        || pic.pred_mode[idx] != BlockPredMode::Inter
    {
        return None;
    }
    Some(pic.mv_field[idx])
}

/// Derives the merge candidate list (`max_num_merge_cand` entries, §8.5.3.2.2)
/// and returns candidate `merge_idx`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn derive_merge_candidate(
    pic: &Picture,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    pu: PuCtx,
    merge_idx: usize,
) -> MvField {
    let max_cand = usize::from(sh.max_num_merge_cand).clamp(1, 5);
    let mut cands = [MvField::default(); 5];
    let mut count = 0_usize;
    // Per §8.5.3.2.2, when Log2ParMrgLevel > 2 and the CU is 8×8, all PUs in
    // the CU share the CU's outer geometry for merge candidate derivation.
    let (base_x, base_y, width, height, eff_part_idx) = if pu.log2_par_merge > 2 && pu.cb_size == 8
    {
        (pu.cu_x0, pu.cu_y0, pu.cb_size, pu.cb_size, 0)
    } else {
        (pu.xp, pu.yp, pu.pw, pu.ph, pu.part_idx)
    };
    let xp = isize::try_from(base_x).unwrap_or(0);
    let yp = isize::try_from(base_y).unwrap_or(0);
    let pw = isize::try_from(width).unwrap_or(0);
    let ph = isize::try_from(height).unwrap_or(0);
    let single_pu_excl = eff_part_idx == 1
        && matches!(
            pu.part_mode,
            PartMode::P2NxN
                | PartMode::P2NxnU
                | PartMode::P2NxnD
                | PartMode::PNx2N
                | PartMode::PnLx2N
                | PartMode::PnRx2N
        );
    let is_hor_split = matches!(
        pu.part_mode,
        PartMode::P2NxN | PartMode::P2NxnU | PartMode::P2NxnD
    );

    // Spatial A1 (left-bottom).
    let a1 = if single_pu_excl && !is_hor_split {
        None
    } else {
        avail_inter_neighbor(pic, pu, xp - 1, yp + ph - 1, true)
    };
    if let Some(m) = a1
        && count < max_cand
    {
        cands[count] = m;
        count += 1;
    }

    // Spatial B1 (top-right).
    let b1 = if single_pu_excl && is_hor_split {
        None
    } else {
        avail_inter_neighbor(pic, pu, xp + pw - 1, yp - 1, true)
    };
    if let Some(m) = b1
        && count < max_cand
        && a1.is_none_or(|a| !same_motion(a, m))
    {
        cands[count] = m;
        count += 1;
    }

    // Spatial B0 (above top-right corner).
    let b0 = avail_inter_neighbor(pic, pu, xp + pw, yp - 1, true);
    if let Some(m) = b0
        && count < max_cand
        && b1.is_none_or(|b| !same_motion(b, m))
    {
        cands[count] = m;
        count += 1;
    }

    // Spatial A0 (below left-bottom corner).
    let a0 = avail_inter_neighbor(pic, pu, xp - 1, yp + ph, true);
    if let Some(m) = a0
        && count < max_cand
        && a1.is_none_or(|a| !same_motion(a, m))
    {
        cands[count] = m;
        count += 1;
    }

    // Spatial B2 (top-left corner), only if fewer than 4 spatial candidates.
    if count < 4 && count < max_cand {
        let b2 = avail_inter_neighbor(pic, pu, xp - 1, yp - 1, true);
        if let Some(m) = b2
            && a1.is_none_or(|a| !same_motion(a, m))
            && b1.is_none_or(|b| !same_motion(b, m))
        {
            cands[count] = m;
            count += 1;
        }
    }

    // Temporal merge candidate (TMVP, §8.5.3.2.8).
    if count < max_cand && sh.slice_temporal_mvp_enabled {
        let eff_pu = PuCtx {
            xp: base_x,
            yp: base_y,
            pw: width,
            ph: height,
            part_idx: eff_part_idx,
            ..pu
        };
        let mut tmvp = MvField {
            ref_idx: [0, if sh.slice_type == SliceType::B { 0 } else { -1 }],
            pred_flag: [false, false],
            ..MvField::default()
        };
        let mut any_tmvp = false;
        if let Some(entry) = ref_lists.l0.first()
            && let Some(mv0) =
                derive_col_mv(pic, sh, ref_lists, eff_pu, 0, entry.poc, entry.is_long_term)
        {
            tmvp.pred_flag[0] = true;
            tmvp.ref_idx[0] = 0;
            tmvp.ref_poc[0] = entry.poc;
            tmvp.is_long_term[0] = entry.is_long_term;
            tmvp.mv[0] = mv0;
            any_tmvp = true;
        }
        if sh.slice_type == SliceType::B
            && let Some(entry) = ref_lists.l1.first()
            && let Some(mv1) =
                derive_col_mv(pic, sh, ref_lists, eff_pu, 1, entry.poc, entry.is_long_term)
        {
            tmvp.pred_flag[1] = true;
            tmvp.ref_idx[1] = 0;
            tmvp.ref_poc[1] = entry.poc;
            tmvp.is_long_term[1] = entry.is_long_term;
            tmvp.mv[1] = mv1;
            any_tmvp = true;
        }
        if any_tmvp {
            cands[count] = tmvp;
            count += 1;
        }
    }

    // Combined bi-predictive merge candidates (B-slices, §8.5.3.2.3).
    if sh.slice_type == SliceType::B && count > 1 && count < max_cand {
        const PAIRS: [(usize, usize); 12] = [
            (0, 1),
            (1, 0),
            (0, 2),
            (2, 0),
            (1, 2),
            (2, 1),
            (0, 3),
            (3, 0),
            (1, 3),
            (3, 1),
            (2, 3),
            (3, 2),
        ];
        let orig_count = count;
        let max_pairs = orig_count * (orig_count - 1);
        for &(l0_i, l1_i) in PAIRS.iter().take(max_pairs) {
            if count >= max_cand {
                break;
            }
            if l0_i >= orig_count || l1_i >= orig_count {
                continue;
            }
            let c0 = cands[l0_i];
            let c1 = cands[l1_i];
            if c0.pred_flag[0]
                && c1.pred_flag[1]
                && (c0.ref_poc[0] != c1.ref_poc[1] || c0.mv[0] != c1.mv[1])
            {
                cands[count] = MvField {
                    ref_poc: [c0.ref_poc[0], c1.ref_poc[1]],
                    ref_idx: [c0.ref_idx[0], c1.ref_idx[1]],
                    mv: [c0.mv[0], c1.mv[1]],
                    pred_flag: [true, true],
                    is_long_term: [c0.is_long_term[0], c1.is_long_term[1]],
                };
                count += 1;
            }
        }
    }

    // Zero-MV merge candidates (§8.5.3.2.4).
    let num_ref_comb = if sh.slice_type == SliceType::B {
        ref_lists.l0.len().min(ref_lists.l1.len())
    } else {
        ref_lists.l0.len()
    };
    let mut zero_idx = 0_usize;
    while count < max_cand {
        let r_idx = if zero_idx < num_ref_comb { zero_idx } else { 0 };
        let mut z = MvField {
            ref_idx: [-1, -1],
            ..MvField::default()
        };
        if let Some(e0) = ref_lists.l0.get(r_idx) {
            z.pred_flag[0] = true;
            z.ref_idx[0] = i8::try_from(r_idx).unwrap_or(0);
            z.ref_poc[0] = e0.poc;
            z.is_long_term[0] = e0.is_long_term;
        }
        if sh.slice_type == SliceType::B
            && let Some(e1) = ref_lists.l1.get(r_idx)
        {
            z.pred_flag[1] = true;
            z.ref_idx[1] = i8::try_from(r_idx).unwrap_or(0);
            z.ref_poc[1] = e1.poc;
            z.is_long_term[1] = e1.is_long_term;
        }
        cands[count] = z;
        count += 1;
        zero_idx += 1;
    }

    let mut chosen = cands[merge_idx.min(max_cand - 1)];
    // Per §8.5.3.2.1 eq. (8-87..8-90), 4×8 and 8×4 PUs (nPbW + nPbH == 12)
    // cannot use bi-prediction; drop L1 when both lists are active.
    if pu.pw + pu.ph == 12 && chosen.pred_flag[0] && chosen.pred_flag[1] {
        chosen.pred_flag[1] = false;
        chosen.ref_idx[1] = -1;
        chosen.ref_poc[1] = 0;
        chosen.is_long_term[1] = false;
        chosen.mv[1] = Mv::default();
    }
    chosen
}

/// Derives the 2-entry AMVP predictor list for `list` (`0=L0, 1=L1`) and
/// returns entry `mvp_idx` (§8.5.3.2.6).
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn derive_amvp_mv(
    pic: &Picture,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    pu: PuCtx,
    list: usize,
    ref_idx: usize,
    mvp_idx: usize,
) -> Mv {
    let target_list = if list == 0 {
        &ref_lists.l0
    } else {
        &ref_lists.l1
    };
    let Some(target) = target_list.get(ref_idx) else {
        return Mv::default();
    };
    let target_poc = target.poc;
    let target_lt = target.is_long_term;
    let xp = isize::try_from(pu.xp).unwrap_or(0);
    let yp = isize::try_from(pu.yp).unwrap_or(0);
    let pw = isize::try_from(pu.pw).unwrap_or(0);
    let ph = isize::try_from(pu.ph).unwrap_or(0);

    let mut preds = [Mv::default(); 2];
    let mut count = 0_usize;

    let a_coords = [(xp - 1, yp + ph), (xp - 1, yp + ph - 1)];
    let b_coords = [(xp + pw, yp - 1), (xp + pw - 1, yp - 1), (xp - 1, yp - 1)];

    // Spatial left (A0, A1): for each neighbor, check same-list exact-POC then
    // other-list exact-POC; if none found, scaled pass (§8.5.3.2.6).
    let mut is_scaled_a = false;
    let mut found_a = false;
    let other_list = 1 - list;
    for &(nx, ny) in &a_coords {
        if let Some(mf) = avail_inter_neighbor(pic, pu, nx, ny, false) {
            for l in [list, other_list] {
                if mf.pred_flag[l] && mf.ref_poc[l] == target_poc {
                    preds[count] = mf.mv[l];
                    count += 1;
                    found_a = true;
                    break;
                }
            }
            if found_a {
                break;
            }
        }
    }
    if !found_a {
        for &(nx, ny) in &a_coords {
            if let Some(mf) = avail_inter_neighbor(pic, pu, nx, ny, false) {
                for l in [list, other_list] {
                    if mf.pred_flag[l] && mf.is_long_term[l] == target_lt {
                        let mv = if target_lt {
                            mf.mv[l]
                        } else {
                            let td = pic.poc.wrapping_sub(mf.ref_poc[l]).clamp(-128, 127);
                            let tb = pic.poc.wrapping_sub(target_poc).clamp(-128, 127);
                            if td == 0 {
                                continue;
                            }
                            scale_mv(mf.mv[l], td, tb)
                        };
                        preds[count] = mv;
                        count += 1;
                        is_scaled_a = true;
                        break;
                    }
                }
                if is_scaled_a {
                    break;
                }
            }
        }
    }
    let any_a_avail = a_coords
        .iter()
        .any(|&(nx, ny)| avail_inter_neighbor(pic, pu, nx, ny, false).is_some());

    // Spatial top (B0, B1, B2): exact-POC first; scaled pass only if neither
    // A0 nor A1 was available (isScaledFlagLX == 0).
    let mut found_b = false;
    for &(nx, ny) in &b_coords {
        if let Some(mf) = avail_inter_neighbor(pic, pu, nx, ny, false) {
            for l in [list, other_list] {
                if mf.pred_flag[l] && mf.ref_poc[l] == target_poc {
                    let mv = mf.mv[l];
                    if count == 0 || preds[0] != mv {
                        preds[count] = mv;
                        count += 1;
                    }
                    found_b = true;
                    break;
                }
            }
            if found_b {
                break;
            }
        }
    }
    // Per §8.5.3.2.6, when neither A0 nor A1 is available (isScaledFlagLX == 0),
    // an unscaled B hit is promoted to slot A and the fallback B pass STILL runs
    // over B0, B1, B2 taking the first neighbor with matching long-term status
    // (long-term or same-POC copies unscaled and deduplicates against preds[0]).
    if !any_a_avail && count < 2 {
        let mut done_b = false;
        for &(nx, ny) in &b_coords {
            if let Some(mf) = avail_inter_neighbor(pic, pu, nx, ny, false) {
                for l in [list, other_list] {
                    if mf.pred_flag[l] && mf.is_long_term[l] == target_lt {
                        let mv = if target_lt || mf.ref_poc[l] == target_poc {
                            mf.mv[l]
                        } else {
                            let td = pic.poc.wrapping_sub(mf.ref_poc[l]).clamp(-128, 127);
                            let tb = pic.poc.wrapping_sub(target_poc).clamp(-128, 127);
                            if td == 0 {
                                continue;
                            }
                            scale_mv(mf.mv[l], td, tb)
                        };
                        if count == 0 || preds[0] != mv {
                            preds[count] = mv;
                            count += 1;
                        }
                        done_b = true;
                        break;
                    }
                }
                if done_b {
                    break;
                }
            }
        }
    }

    // Per §8.5.3.2.5, append the temporal candidate when fewer than 2 spatial
    // predictors exist without pruning it against slot 0.
    if count < 2
        && sh.slice_temporal_mvp_enabled
        && let Some(mv_col) = derive_col_mv(pic, sh, ref_lists, pu, list, target_poc, target_lt)
    {
        preds[count] = mv_col;
    }

    // Remaining slots are already zero MV (0, 0).
    preds[mvp_idx.min(1)]
}

/// Derives the collocated temporal MV for `pu` scaled to `target_poc`
/// (§8.5.3.2.8).
#[allow(clippy::too_many_arguments)]
fn derive_col_mv(
    pic: &Picture,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    pu: PuCtx,
    target_list: usize,
    target_poc: i32,
    target_lt: bool,
) -> Option<Mv> {
    let col_list = if sh.slice_type == SliceType::B && !sh.collocated_from_l0 {
        &ref_lists.l1
    } else {
        &ref_lists.l0
    };
    let col_entry = col_list.get(usize::from(sh.collocated_ref_idx))?;
    let col_pic = &col_entry.pic;
    let ctb_row = pu.yp / pu.ctb_size;
    let br_x = pu.xp + pu.pw;
    let br_y = pu.yp + pu.ph;

    let try_pos = |cx: usize, cy: usize| -> Option<Mv> {
        let chosen = col_pic
            .grid4_idx(cx, cy)
            .filter(|&i| col_pic.pred_mode[i] == BlockPredMode::Inter)?;
        let mf = col_pic.mv_field[chosen];
        // Pick listCol per §8.5.3.2.8 eq. (8-167):
        // - if only one list is used in col, use that list
        // - if both lists are used and NoBackwardPredFlag == 1, use target_list
        // - if both lists are used and NoBackwardPredFlag == 0, use list (collocated_from_l0_flag)
        let pref_list = if mf.pred_flag[0] && mf.pred_flag[1] {
            let all_past = ref_lists.l0.iter().all(|e| e.poc <= pic.poc)
                && ref_lists.l1.iter().all(|e| e.poc <= pic.poc);
            if all_past {
                target_list
            } else {
                usize::from(sh.collocated_from_l0)
            }
        } else if mf.pred_flag[0] {
            0
        } else if mf.pred_flag[1] {
            1
        } else {
            return None;
        };
        let col_ref_poc = mf.ref_poc[pref_list];
        let col_ref_lt = mf.is_long_term[pref_list];
        if col_ref_lt != target_lt {
            return None;
        }
        let mv = mf.mv[pref_list];
        if col_ref_lt || (col_pic.poc.wrapping_sub(col_ref_poc) == pic.poc.wrapping_sub(target_poc))
        {
            return Some(mv);
        }
        let td = col_pic.poc.wrapping_sub(col_ref_poc).clamp(-128, 127);
        let tb = pic.poc.wrapping_sub(target_poc).clamp(-128, 127);
        if td == 0 {
            return None;
        }
        Some(scale_mv(mv, td, tb))
    };

    if br_x < pic.width
        && br_y < pic.height
        && (br_y / pu.ctb_size) == ctb_row
        && let Some(mv) = try_pos(br_x & !15, br_y & !15)
    {
        return Some(mv);
    }
    try_pos((pu.xp + pu.pw / 2) & !15, (pu.yp + pu.ph / 2) & !15)
}

/// Scales a quarter-pel MV per ITU-T H.265 §8.5.3.2.8 eq. (8-140..8-144).
#[must_use]
pub fn scale_mv(mv: Mv, td: i32, tb: i32) -> Mv {
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dist_scale = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let scale_one = |v: i32| -> i32 {
        let prod = i64::from(dist_scale) * i64::from(v);
        // ITU-T H.265 §8.5.3.2.8 eq. (8-144): Sign(p) * ((Abs(p) + 127) >> 8)
        // which rounds half-way values toward zero.
        let mag = (prod.abs() + 127) >> 8;
        let signed = if prod < 0 { -mag } else { mag };
        i32::try_from(signed.clamp(-32768, 32767)).unwrap_or(0)
    };
    Mv {
        x: scale_one(mv.x),
        y: scale_one(mv.y),
    }
}

fn same_motion(a: MvField, b: MvField) -> bool {
    a.pred_flag == b.pred_flag
        && (!a.pred_flag[0] || (a.ref_idx[0] == b.ref_idx[0] && a.mv[0] == b.mv[0]))
        && (!a.pred_flag[1] || (a.ref_idx[1] == b.ref_idx[1] && a.mv[1] == b.mv[1]))
}

/// Worst-case simultaneously live heap bytes allocated inside [`mc_predict_pu`]
/// (two luma prediction buffers plus one 2D 8-tap temp buffer; 50,944 bytes at
/// 64×64 CTB).
#[must_use]
pub fn max_inter_scratch_bytes(ctb_size: usize) -> Option<usize> {
    let max_cb = ctb_size.min(64);
    let luma_len = max_cb.checked_mul(max_cb)?;
    let tmp_len = max_cb.checked_mul(max_cb.checked_add(7)?)?;
    luma_len
        .checked_mul(2)?
        .checked_add(tmp_len)?
        .checked_mul(size_of::<i32>())
}

/// Generates motion-compensated luma and chroma predictions directly into
/// `pic` for prediction unit `pu` (§8.5.3.3).
///
/// # Errors
///
/// Returns [`DecodeError::Invalid`] if `pu` is empty or exceeds the maximum
/// HEVC CTB dimension (64×64).
#[allow(clippy::too_many_lines)]
pub fn mc_predict_pu(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    pu: PuCtx,
    mf: MvField,
) -> DecodeResult<()> {
    if pu.pw == 0
        || pu.ph == 0
        || pu.pw > 64
        || pu.ph > 64
        || !pu.pw.is_multiple_of(2)
        || !pu.ph.is_multiple_of(2)
    {
        return Err(DecodeError::Invalid("inter PU dimensions out of range"));
    }
    let use_weight = (pps.weighted_pred && sh.slice_type == SliceType::P)
        || (pps.weighted_bipred && sh.slice_type == SliceType::B);
    let active_lists = [mf.pred_flag[0], mf.pred_flag[1]];
    let is_bi = active_lists[0] && active_lists[1];

    let luma_len = pu.pw * pu.ph;
    let mut luma_pred = [alloc_i32_scratch(luma_len)?, alloc_i32_scratch(luma_len)?];
    let mut chroma_pred = [[[0_i32; 1024]; 2]; 2];

    for (list, &active) in active_lists.iter().enumerate() {
        if !active {
            continue;
        }
        let entries = if list == 0 {
            &ref_lists.l0
        } else {
            &ref_lists.l1
        };
        let r_idx = usize::try_from(mf.ref_idx[list].max(0)).unwrap_or(0);
        let Some(ref_entry) = entries.get(r_idx) else {
            continue;
        };
        let ref_pic = &ref_entry.pic;
        let mv = mf.mv[list];
        interp_luma(
            &ref_pic.planes[0],
            pu.xp,
            pu.yp,
            pu.pw,
            pu.ph,
            mv,
            sps.bit_depth_luma,
            &mut luma_pred[list][..luma_len],
        )?;
        let cw = pu.pw / 2;
        let ch = pu.ph / 2;
        for c in 0..2 {
            interp_chroma(
                &ref_pic.planes[c + 1],
                pu.xp / 2,
                pu.yp / 2,
                cw,
                ch,
                mv,
                sps.bit_depth_chroma,
                &mut chroma_pred[list][c][..cw * ch],
            );
        }
    }

    // Write luma with default or explicit weighted prediction.
    let bd_y = sps.bit_depth_luma;
    let max_y = (1_i32 << bd_y) - 1;
    let shift1_y = 14_u32.saturating_sub(u32::from(bd_y));
    let shift2_y = 15_u32.saturating_sub(u32::from(bd_y));
    let off1_y = if shift1_y > 0 {
        1_i32 << (shift1_y - 1)
    } else {
        0
    };
    let off2_y = 1_i32 << (shift2_y - 1);
    let wt = sh.pred_weight.as_ref();

    let plane_y = &mut pic.planes[0];
    for y in 0..pu.ph {
        let dy = pu.yp + y;
        if dy >= plane_y.height {
            break;
        }
        let dst_row = dy * plane_y.stride + pu.xp;
        let row = y * pu.pw;
        let max_w = plane_y.width.saturating_sub(pu.xp).min(pu.pw);
        for x in 0..max_w {
            let val = if use_weight && let Some(t) = wt {
                if is_bi {
                    let i0 = usize::try_from(mf.ref_idx[0].max(0)).unwrap_or(0);
                    let i1 = usize::try_from(mf.ref_idx[1].max(0)).unwrap_or(0);
                    let log2_wd = u32::from(t.luma_log2_weight_denom);
                    let sh_w = log2_wd + shift1_y + 1;
                    let w0 = t.luma_weight[0][i0];
                    let w1 = t.luma_weight[1][i1];
                    let o0 = t.luma_offset[0][i0];
                    let o1 = t.luma_offset[1][i1];
                    ((luma_pred[0][row + x] * w0
                        + luma_pred[1][row + x] * w1
                        + ((o0 + o1 + 1) << (sh_w - 1)))
                        >> sh_w)
                        .clamp(0, max_y)
                } else {
                    let l = usize::from(!active_lists[0]);
                    let ri = usize::try_from(mf.ref_idx[l].max(0)).unwrap_or(0);
                    let log2_wd = u32::from(t.luma_log2_weight_denom);
                    let sh_w = log2_wd + shift1_y;
                    let w = t.luma_weight[l][ri];
                    let o = t.luma_offset[l][ri];
                    let add = if sh_w > 0 { 1_i32 << (sh_w - 1) } else { 0 };
                    (((luma_pred[l][row + x] * w + add) >> sh_w) + o).clamp(0, max_y)
                }
            } else if is_bi {
                ((luma_pred[0][row + x] + luma_pred[1][row + x] + off2_y) >> shift2_y)
                    .clamp(0, max_y)
            } else {
                let l = usize::from(!active_lists[0]);
                ((luma_pred[l][row + x] + off1_y) >> shift1_y).clamp(0, max_y)
            };
            plane_y.data[dst_row + x] = u16::try_from(val).unwrap_or(0);
        }
    }

    // Write chroma Cb, Cr with default or explicit weighted prediction.
    let bd_c = sps.bit_depth_chroma;
    let max_c = (1_i32 << bd_c) - 1;
    let shift1_c = 14_u32.saturating_sub(u32::from(bd_c));
    let shift2_c = 15_u32.saturating_sub(u32::from(bd_c));
    let off1_c = if shift1_c > 0 {
        1_i32 << (shift1_c - 1)
    } else {
        0
    };
    let off2_c = 1_i32 << (shift2_c - 1);
    let cw = pu.pw / 2;
    let ch = pu.ph / 2;
    let cx0 = pu.xp / 2;
    let cy0 = pu.yp / 2;
    for (c, plane_c) in pic.planes[1..=2].iter_mut().enumerate() {
        for y in 0..ch {
            let dy = cy0 + y;
            if dy >= plane_c.height {
                break;
            }
            let dst_row = dy * plane_c.stride + cx0;
            let row = y * cw;
            let max_w = plane_c.width.saturating_sub(cx0).min(cw);
            for x in 0..max_w {
                let val = if use_weight && let Some(t) = wt {
                    if is_bi {
                        let i0 = usize::try_from(mf.ref_idx[0].max(0)).unwrap_or(0);
                        let i1 = usize::try_from(mf.ref_idx[1].max(0)).unwrap_or(0);
                        let log2_wd = u32::from(t.chroma_log2_weight_denom);
                        let sh_w = log2_wd + shift1_c + 1;
                        let w0 = t.chroma_weight[0][i0][c];
                        let w1 = t.chroma_weight[1][i1][c];
                        let o0 = t.chroma_offset[0][i0][c];
                        let o1 = t.chroma_offset[1][i1][c];
                        ((chroma_pred[0][c][row + x] * w0
                            + chroma_pred[1][c][row + x] * w1
                            + ((o0 + o1 + 1) << (sh_w - 1)))
                            >> sh_w)
                            .clamp(0, max_c)
                    } else {
                        let l = usize::from(!active_lists[0]);
                        let ri = usize::try_from(mf.ref_idx[l].max(0)).unwrap_or(0);
                        let log2_wd = u32::from(t.chroma_log2_weight_denom);
                        let sh_w = log2_wd + shift1_c;
                        let w = t.chroma_weight[l][ri][c];
                        let o = t.chroma_offset[l][ri][c];
                        let add = if sh_w > 0 { 1_i32 << (sh_w - 1) } else { 0 };
                        (((chroma_pred[l][c][row + x] * w + add) >> sh_w) + o).clamp(0, max_c)
                    }
                } else if is_bi {
                    ((chroma_pred[0][c][row + x] + chroma_pred[1][c][row + x] + off2_c) >> shift2_c)
                        .clamp(0, max_c)
                } else {
                    let l = usize::from(!active_lists[0]);
                    ((chroma_pred[l][c][row + x] + off1_c) >> shift1_c).clamp(0, max_c)
                };
                plane_c.data[dst_row + x] = u16::try_from(val).unwrap_or(0);
            }
        }
    }
    Ok(())
}

fn alloc_i32_scratch(len: usize) -> DecodeResult<Vec<i32>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| DecodeError::Allocation("inter prediction scratch"))?;
    buf.resize(len, 0);
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn interp_luma(
    plane: &crate::dec::dpb::Plane,
    xp: usize,
    yp: usize,
    pw: usize,
    ph: usize,
    mv: Mv,
    bit_depth: u8,
    out: &mut [i32],
) -> DecodeResult<()> {
    let fx = usize::try_from(mv.x & 3).unwrap_or(0);
    let fy = usize::try_from(mv.y & 3).unwrap_or(0);
    let int_x = isize::try_from(xp).unwrap_or(0) + isize::try_from(mv.x >> 2).unwrap_or(0);
    let int_y = isize::try_from(yp).unwrap_or(0) + isize::try_from(mv.y >> 2).unwrap_or(0);
    let shift1 = u32::from(bit_depth.saturating_sub(8));
    let shift_full = 14_u32.saturating_sub(u32::from(bit_depth));

    if fx == 0 && fy == 0 {
        for y in 0..ph {
            let row = y * pw;
            let sy = int_y + isize::try_from(y).unwrap_or(0);
            for x in 0..pw {
                let s =
                    i32::from(plane.sample_clamped(int_x + isize::try_from(x).unwrap_or(0), sy));
                out[row + x] = s << shift_full;
            }
        }
        return Ok(());
    }

    let h_filt = LUMA_FILTER[fx];
    let v_filt = LUMA_FILTER[fy];
    if fy == 0 {
        for y in 0..ph {
            let row = y * pw;
            let sy = int_y + isize::try_from(y).unwrap_or(0);
            for x in 0..pw {
                let sx = int_x + isize::try_from(x).unwrap_or(0);
                let mut sum = 0_i32;
                for (t, &tap) in h_filt.iter().enumerate() {
                    if tap != 0 {
                        let ox = isize::try_from(t).unwrap_or(0) - 3;
                        sum += i32::from(plane.sample_clamped(sx + ox, sy)) * i32::from(tap);
                    }
                }
                out[row + x] = sum >> shift1;
            }
        }
        return Ok(());
    }
    if fx == 0 {
        for y in 0..ph {
            let row = y * pw;
            let sy = int_y + isize::try_from(y).unwrap_or(0);
            for x in 0..pw {
                let sx = int_x + isize::try_from(x).unwrap_or(0);
                let mut sum = 0_i32;
                for (t, &tap) in v_filt.iter().enumerate() {
                    if tap != 0 {
                        let oy = isize::try_from(t).unwrap_or(0) - 3;
                        sum += i32::from(plane.sample_clamped(sx, sy + oy)) * i32::from(tap);
                    }
                }
                out[row + x] = sum >> shift1;
            }
        }
        return Ok(());
    }

    // Separable 2D 8-tap luma filter: horizontal into temp (height ph+7), then vertical.
    let tmp_h = ph + 7;
    let mut tmp = alloc_i32_scratch(pw * tmp_h)?;
    for y in 0..tmp_h {
        let sy = int_y + isize::try_from(y).unwrap_or(0) - 3;
        let row = y * pw;
        for x in 0..pw {
            let sx = int_x + isize::try_from(x).unwrap_or(0);
            let mut sum = 0_i32;
            for (t, &tap) in h_filt.iter().enumerate() {
                if tap != 0 {
                    let ox = isize::try_from(t).unwrap_or(0) - 3;
                    sum += i32::from(plane.sample_clamped(sx + ox, sy)) * i32::from(tap);
                }
            }
            tmp[row + x] = sum >> shift1;
        }
    }
    for y in 0..ph {
        let row = y * pw;
        for x in 0..pw {
            let mut sum = 0_i32;
            for (t, &tap) in v_filt.iter().enumerate() {
                if tap != 0 {
                    sum += tmp[(y + t) * pw + x] * i32::from(tap);
                }
            }
            out[row + x] = sum >> 6;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn interp_chroma(
    plane: &crate::dec::dpb::Plane,
    xp: usize,
    yp: usize,
    pw: usize,
    ph: usize,
    mv: Mv,
    bit_depth: u8,
    out: &mut [i32],
) {
    let fx = usize::try_from(mv.x & 7).unwrap_or(0);
    let fy = usize::try_from(mv.y & 7).unwrap_or(0);
    let int_x = isize::try_from(xp).unwrap_or(0) + isize::try_from(mv.x >> 3).unwrap_or(0);
    let int_y = isize::try_from(yp).unwrap_or(0) + isize::try_from(mv.y >> 3).unwrap_or(0);
    let shift1 = u32::from(bit_depth.saturating_sub(8));
    let shift_full = 14_u32.saturating_sub(u32::from(bit_depth));

    if fx == 0 && fy == 0 {
        for y in 0..ph {
            let row = y * pw;
            let sy = int_y + isize::try_from(y).unwrap_or(0);
            for x in 0..pw {
                let s =
                    i32::from(plane.sample_clamped(int_x + isize::try_from(x).unwrap_or(0), sy));
                out[row + x] = s << shift_full;
            }
        }
        return;
    }

    let h_filt = CHROMA_FILTER[fx];
    let v_filt = CHROMA_FILTER[fy];
    if fy == 0 {
        for y in 0..ph {
            let row = y * pw;
            let sy = int_y + isize::try_from(y).unwrap_or(0);
            for x in 0..pw {
                let sx = int_x + isize::try_from(x).unwrap_or(0);
                let mut sum = 0_i32;
                for (t, &tap) in h_filt.iter().enumerate() {
                    let ox = isize::try_from(t).unwrap_or(0) - 1;
                    sum += i32::from(plane.sample_clamped(sx + ox, sy)) * i32::from(tap);
                }
                out[row + x] = sum >> shift1;
            }
        }
        return;
    }
    if fx == 0 {
        for y in 0..ph {
            let row = y * pw;
            let sy = int_y + isize::try_from(y).unwrap_or(0);
            for x in 0..pw {
                let sx = int_x + isize::try_from(x).unwrap_or(0);
                let mut sum = 0_i32;
                for (t, &tap) in v_filt.iter().enumerate() {
                    let oy = isize::try_from(t).unwrap_or(0) - 1;
                    sum += i32::from(plane.sample_clamped(sx, sy + oy)) * i32::from(tap);
                }
                out[row + x] = sum >> shift1;
            }
        }
        return;
    }

    let tmp_h = ph + 3;
    let mut tmp = [0_i32; 32 * 35];
    for y in 0..tmp_h {
        let sy = int_y + isize::try_from(y).unwrap_or(0) - 1;
        let row = y * pw;
        for x in 0..pw {
            let sx = int_x + isize::try_from(x).unwrap_or(0);
            let mut sum = 0_i32;
            for (t, &tap) in h_filt.iter().enumerate() {
                let ox = isize::try_from(t).unwrap_or(0) - 1;
                sum += i32::from(plane.sample_clamped(sx + ox, sy)) * i32::from(tap);
            }
            tmp[row + x] = sum >> shift1;
        }
    }
    for y in 0..ph {
        let row = y * pw;
        for x in 0..pw {
            let mut sum = 0_i32;
            for (t, &tap) in v_filt.iter().enumerate() {
                sum += tmp[(y + t) * pw + x] * i32::from(tap);
            }
            out[row + x] = sum >> 6;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dec::slice::RefPicListEntry;
    use std::sync::Arc;

    fn dummy_pic(poc: i32) -> DecodeResult<Picture> {
        let sps = Sps {
            width: 64,
            height: 64,
            ctb_size: 64,
            log2_ctb_size: 6,
            log2_min_cb_size: 3,
            chroma_format_idc: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            ..Sps::default()
        };
        Picture::try_new_from_sps(&sps, poc, None)
    }

    #[test]
    fn scale_mv_rounds_half_way_toward_zero() {
        // td=2, tb=1 gives dist_scale=128 (exact 0.5).
        assert_eq!(scale_mv(Mv { x: 1, y: -1 }, 2, 1), Mv { x: 0, y: 0 });
        assert_eq!(scale_mv(Mv { x: 3, y: -3 }, 2, 1), Mv { x: 1, y: -1 });
        assert_eq!(scale_mv(Mv { x: -3, y: 3 }, 2, 1), Mv { x: -1, y: 1 });
        // td=1, tb=-1 gives dist_scale=-256 (exact -1.0).
        assert_eq!(scale_mv(Mv { x: 3, y: -5 }, 1, -1), Mv { x: -3, y: 5 });
    }

    #[test]
    fn merge_4x8_drops_l1_when_bi_predicted() -> DecodeResult<()> {
        let pic = dummy_pic(1)?;
        let r0 = Arc::new(dummy_pic(0)?);
        let r2 = Arc::new(dummy_pic(2)?);
        let ref_lists = RefPicLists {
            l0: vec![RefPicListEntry {
                poc: 0,
                is_long_term: false,
                pic: r0,
            }],
            l1: vec![RefPicListEntry {
                poc: 2,
                is_long_term: false,
                pic: r2,
            }],
        };
        let sh = SliceHeader {
            slice_type: SliceType::B,
            max_num_merge_cand: 5,
            ..SliceHeader::default()
        };
        let pu = PuCtx {
            cu_x0: 0,
            cu_y0: 0,
            cb_size: 8,
            part_mode: PartMode::PNx2N,
            part_idx: 0,
            xp: 0,
            yp: 0,
            pw: 4,
            ph: 8,
            ctb_size: 64,
            slice_id: 0,
            tile_id: 0,
            log2_par_merge: 2,
        };
        let mf = derive_merge_candidate(&pic, &sh, &ref_lists, pu, 0);
        assert_eq!(mf.pred_flag, [true, false]);
        assert_eq!(mf.ref_idx, [0, -1]);
        Ok(())
    }

    fn stamp_neighbor(pic: &mut Picture, x: usize, y: usize, mf: MvField) {
        if let Some(idx) = pic.grid4_idx(x, y) {
            pic.pred_mode[idx] = BlockPredMode::Inter;
            pic.mv_field[idx] = mf;
            pic.deblock[idx].set(DBF_DECODED);
        }
    }

    #[test]
    fn merge_8x8_par_merge_tmvp_uses_cu_geometry() -> DecodeResult<()> {
        let pic = dummy_pic(2)?;
        let mut col = dummy_pic(1)?;
        let mf_0_0 = MvField {
            ref_poc: [0, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 11, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [false, false],
        };
        let mf_16_0 = MvField {
            ref_poc: [0, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 22, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [false, false],
        };
        stamp_neighbor(&mut col, 0, 0, mf_0_0);
        stamp_neighbor(&mut col, 16, 0, mf_16_0);
        let r0 = Arc::new(col);
        let ref_lists = RefPicLists {
            l0: vec![RefPicListEntry {
                poc: 1,
                is_long_term: false,
                pic: r0,
            }],
            l1: Vec::new(),
        };
        let sh = SliceHeader {
            slice_type: SliceType::P,
            max_num_merge_cand: 5,
            slice_temporal_mvp_enabled: true,
            ..SliceHeader::default()
        };
        let pu = PuCtx {
            cu_x0: 8,
            cu_y0: 0,
            cb_size: 8,
            part_mode: PartMode::PNx2N,
            part_idx: 0,
            xp: 8,
            yp: 0,
            pw: 4,
            ph: 8,
            ctb_size: 64,
            slice_id: 0,
            tile_id: 0,
            log2_par_merge: 3,
        };
        let mf = derive_merge_candidate(&pic, &sh, &ref_lists, pu, 0);
        assert_eq!(mf.mv[0], Mv { x: 22, y: 0 });
        Ok(())
    }

    #[test]
    fn amvp_retains_long_term_spatial_and_matching_temporal() -> DecodeResult<()> {
        let mut pic = dummy_pic(5)?;
        let mut col = dummy_pic(4)?;
        let lt_a = MvField {
            ref_poc: [1, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 4, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [true, false],
        };
        let lt_b = MvField {
            ref_poc: [2, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 8, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [true, false],
        };
        // A1 at (7, 15) has long-term POC 1 while target is long-term POC 3.
        stamp_neighbor(&mut pic, 7, 15, lt_a);
        stamp_neighbor(&mut col, 16, 16, lt_a);
        let r_lt = Arc::new(col);
        let ref_lists = RefPicLists {
            l0: vec![RefPicListEntry {
                poc: 3,
                is_long_term: true,
                pic: r_lt,
            }],
            l1: Vec::new(),
        };
        let sh = SliceHeader {
            slice_type: SliceType::P,
            slice_temporal_mvp_enabled: true,
            ..SliceHeader::default()
        };
        let pu = PuCtx {
            cu_x0: 8,
            cu_y0: 8,
            cb_size: 8,
            part_mode: PartMode::P2Nx2N,
            part_idx: 0,
            xp: 8,
            yp: 8,
            pw: 8,
            ph: 8,
            ctb_size: 64,
            slice_id: 0,
            tile_id: 0,
            log2_par_merge: 2,
        };
        // Slot 0 comes from unscaled long-term A1; slot 1 keeps identical TMVP.
        assert_eq!(
            derive_amvp_mv(&pic, &sh, &ref_lists, pu, 0, 0, 0),
            Mv { x: 4, y: 0 }
        );
        assert_eq!(
            derive_amvp_mv(&pic, &sh, &ref_lists, pu, 0, 0, 1),
            Mv { x: 4, y: 0 }
        );

        // With A unavailable, unscaled long-term B0 at (16, 7) populates slot 0.
        let mut pic_b = dummy_pic(5)?;
        stamp_neighbor(&mut pic_b, 16, 7, lt_b);
        assert_eq!(
            derive_amvp_mv(&pic_b, &sh, &ref_lists, pu, 0, 0, 0),
            Mv { x: 8, y: 0 }
        );
        Ok(())
    }

    #[test]
    fn merge_pruning_compares_ref_idx_not_poc() -> DecodeResult<()> {
        let mut pic = dummy_pic(2)?;
        let r0 = Arc::new(dummy_pic(0)?);
        let ref_lists = RefPicLists {
            l0: vec![
                RefPicListEntry {
                    poc: 0,
                    is_long_term: false,
                    pic: Arc::clone(&r0),
                },
                RefPicListEntry {
                    poc: 1,
                    is_long_term: false,
                    pic: Arc::clone(&r0),
                },
                RefPicListEntry {
                    poc: 0,
                    is_long_term: false,
                    pic: r0,
                },
            ],
            l1: Vec::new(),
        };
        let a1 = MvField {
            ref_poc: [0, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 4, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [false, false],
        };
        let b1 = MvField {
            ref_poc: [0, -1],
            ref_idx: [2, -1],
            mv: [Mv { x: 4, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [false, false],
        };
        stamp_neighbor(&mut pic, 7, 15, a1);
        stamp_neighbor(&mut pic, 15, 7, b1);
        let sh = SliceHeader {
            slice_type: SliceType::P,
            max_num_merge_cand: 5,
            ..SliceHeader::default()
        };
        let pu = PuCtx {
            cu_x0: 8,
            cu_y0: 8,
            cb_size: 8,
            part_mode: PartMode::P2Nx2N,
            part_idx: 0,
            xp: 8,
            yp: 8,
            pw: 8,
            ph: 8,
            ctb_size: 64,
            slice_id: 0,
            tile_id: 0,
            log2_par_merge: 2,
        };
        assert_eq!(
            derive_merge_candidate(&pic, &sh, &ref_lists, pu, 0).ref_idx[0],
            0
        );
        assert_eq!(
            derive_merge_candidate(&pic, &sh, &ref_lists, pu, 1).ref_idx[0],
            2
        );
        Ok(())
    }

    #[test]
    fn merge_tmvp_retries_center_when_br_ref_status_mismatches() -> DecodeResult<()> {
        let pic = dummy_pic(5)?;
        let mut col = dummy_pic(4)?;
        let st_br = MvField {
            ref_poc: [3, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 19, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [false, false],
        };
        let lt_ctr = MvField {
            ref_poc: [1, -1],
            ref_idx: [0, -1],
            mv: [Mv { x: 4, y: 0 }, Mv::default()],
            pred_flag: [true, false],
            is_long_term: [true, false],
        };
        // Bottom-right (16, 0) uses short-term while target is long-term;
        // center (0, 0) holds compatible long-term motion (4, 0).
        stamp_neighbor(&mut col, 16, 0, st_br);
        stamp_neighbor(&mut col, 0, 0, lt_ctr);
        let ref_lists = RefPicLists {
            l0: vec![RefPicListEntry {
                poc: 1,
                is_long_term: true,
                pic: Arc::new(col),
            }],
            l1: Vec::new(),
        };
        let sh = SliceHeader {
            slice_type: SliceType::P,
            max_num_merge_cand: 5,
            slice_temporal_mvp_enabled: true,
            ..SliceHeader::default()
        };
        let pu = PuCtx {
            cu_x0: 8,
            cu_y0: 0,
            cb_size: 8,
            part_mode: PartMode::PNx2N,
            part_idx: 0,
            xp: 8,
            yp: 0,
            pw: 4,
            ph: 8,
            ctb_size: 64,
            slice_id: 0,
            tile_id: 0,
            log2_par_merge: 3,
        };
        assert_eq!(
            derive_merge_candidate(&pic, &sh, &ref_lists, pu, 0).mv[0],
            Mv { x: 4, y: 0 }
        );
        Ok(())
    }
}
