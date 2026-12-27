//! MB prediction assembly and residual reconstruction shared by the CAVLC
//! and CABAC slice decoders (spec §8.3/§8.4/§8.5).

use crate::mb::{
    List, MbState, Picture, SliceCtx, apply_weight_chroma, apply_weight_luma, average_blocks,
    clip1, gather_neighbours, idct4, level_scale4, level_scale8, mc_chroma_block, mc_luma_block,
    predict_chroma, predict_intra4x4, predict_intra8x8, predict_intra16x16,
};

/// Prediction buffers for one macroblock.
#[derive(Debug, Clone)]
pub(crate) struct MbPrediction {
    pub luma: [u8; 256],
    pub u: [u8; 64],
    pub v: [u8; 64],
}

impl Default for MbPrediction {
    fn default() -> Self {
        Self {
            luma: [0; 256],
            u: [0; 64],
            v: [0; 64],
        }
    }
}

/// Fill inter prediction for the whole MB from per-4x4-block MV/ref fields
/// already stored in `st` (partitions are uniform per reference block).
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
pub(crate) fn predict_inter_mb(
    st: &MbState,
    dpb: &[Picture],
    ctx: &SliceCtx,
    mb_x: i32,
    mb_y: i32,
    pred: &mut MbPrediction,
) {
    let block_col = mb_x * 4;
    let block_row = mb_y * 4;
    // Luma: process per 4x4 block (MV uniform within partitions).
    let mut luma_l0 = [0_u8; 256];
    let mut luma_l1 = [0_u8; 256];
    let mut chroma_l0_u = [0_u8; 64];
    let mut chroma_l0_v = [0_u8; 64];
    let mut chroma_l1_u = [0_u8; 64];
    let mut chroma_l1_v = [0_u8; 64];
    let has_l1 = ctx.kind == crate::mb::SliceKind::B;
    for by in 0..4_i32 {
        for bx in 0..4_i32 {
            let blk = st.w4() * (block_row + by).cast_unsigned() as usize
                + (block_col + bx).cast_unsigned() as usize;
            let ox = mb_x * 16 + bx * 4;
            let oy = mb_y * 16 + by * 4;
            // L0
            if st.ref_l0[blk] >= 0 {
                let ridx = (st.ref_l0[blk]).cast_unsigned() as usize;
                if let Some(entry) = ctx.refs0.get(ridx)
                    && let Some(pic) = dpb.get(entry.dpb_index)
                {
                    let (mvx, mvy) = st.mv_l0[blk];
                    let mut tmp = [0_u8; 16];
                    mc_luma_block(pic, ox, oy, mvx, mvy, 4, 4, &mut tmp);
                    // Explicit weights: P via weighted_pred applies here.
                    // B explicit biprediction (weighted_bipred_idc == 1) is
                    // deferred to the combine phase (Eq. 8-281 blends the
                    // unclamped weighted samples in one rounding step).
                    let apply_w0 = ctx.weighted_pred && !has_l1;
                    if apply_w0 && let Some(ws) = ctx.pred_weight0.get(ridx) {
                        apply_weight_luma(&mut tmp, ws);
                    }
                    copy_block4(&mut luma_l0, bx, by, &tmp);
                    // Chroma per 4x4 luma block = 2x2 chroma samples.
                    let (chroma_mv_x, chroma_mv_y) = (mvx, mvy);
                    let mut cu = [0_u8; 4];
                    let mut cv = [0_u8; 4];
                    mc_chroma_block(
                        pic,
                        ox / 2,
                        oy / 2,
                        chroma_mv_x,
                        chroma_mv_y,
                        2,
                        2,
                        &mut cu,
                        &mut cv,
                    );
                    if apply_w0 && let Some(ws) = ctx.pred_weight0.get(ridx) {
                        apply_weight_chroma(&mut cu, &mut cv, ws);
                    }
                    copy_block2(&mut chroma_l0_u, bx, by, cu);
                    copy_block2(&mut chroma_l0_v, bx, by, cv);
                }
            }
            if has_l1 && st.ref_l1[blk] >= 0 {
                let ridx = (st.ref_l1[blk]).cast_unsigned() as usize;
                if let Some(entry) = ctx.refs1.get(ridx)
                    && let Some(pic) = dpb.get(entry.dpb_index)
                {
                    let (mvx, mvy) = st.mv_l1[blk];
                    let mut tmp = [0_u8; 16];
                    mc_luma_block(pic, ox, oy, mvx, mvy, 4, 4, &mut tmp);
                    copy_block4(&mut luma_l1, bx, by, &tmp);
                    let (chroma_mv_x, chroma_mv_y) = (mvx, mvy);
                    let mut cu = [0_u8; 4];
                    let mut cv = [0_u8; 4];
                    mc_chroma_block(
                        pic,
                        ox / 2,
                        oy / 2,
                        chroma_mv_x,
                        chroma_mv_y,
                        2,
                        2,
                        &mut cu,
                        &mut cv,
                    );
                    copy_block2(&mut chroma_l1_u, bx, by, cu);
                    copy_block2(&mut chroma_l1_v, bx, by, cv);
                }
            }
        }
    }
    // Combine lists.
    if has_l1 {
        // Per-block list usage: average where both lists contribute.
        for by in 0..4_i32 {
            for bx in 0..4_i32 {
                let blk = st.w4() * (block_row + by).cast_unsigned() as usize
                    + (block_col + bx).cast_unsigned() as usize;
                let use0 = st.ref_l0[blk] >= 0;
                let use1 = st.ref_l1[blk] >= 0;
                let mut a = [0_u8; 16];
                let mut b = [0_u8; 16];
                extract_block4(&luma_l0, bx, by, &mut a);
                extract_block4(&luma_l1, bx, by, &mut b);
                let mut out = [0_u8; 16];
                // Implicit weighted bipred (weighted_bipred_idc == 2): weights
                // derived from POC distances of the two references.
                let imp_w = if use0 && use1 && ctx.weighted_bipred == 2 {
                    implicit_bipred_weights(ctx, st.ref_l0[blk], st.ref_l1[blk])
                } else {
                    None
                };
                // Explicit weighted biprediction: single Eq. 8-281 blend
                // over the raw samples (no intermediate rounding/clipping).
                let mut exp_blend = |ws0: &crate::mb::WeightSet, ws1: &crate::mb::WeightSet| {
                    let lwd = ws0.luma_log2wd.min(7);
                    let round = 1_i32 << lwd;
                    let off = (ws0.luma_offset + ws1.luma_offset + 1) >> 1;
                    for i in 0..16 {
                        let v = ((ws0.luma_weight * i32::from(a[i])
                            + ws1.luma_weight * i32::from(b[i])
                            + round)
                            >> (lwd + 1))
                            + off;
                        out[i] = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
                    }
                };
                let wset0 = if ctx.weighted_bipred == 1 && use0 {
                    ctx.pred_weight0
                        .get((st.ref_l0[blk].max(0)).cast_unsigned() as usize)
                } else {
                    None
                };
                let wset1 = if ctx.weighted_bipred == 1 && use1 {
                    ctx.pred_weight1
                        .get((st.ref_l1[blk].max(0)).cast_unsigned() as usize)
                } else {
                    None
                };
                match (use0, use1) {
                    (true, true) => {
                        if let (Some(ws0), Some(ws1)) = (wset0, wset1) {
                            exp_blend(ws0, ws1);
                        } else {
                            blend_blocks(&mut out, &a, &b, imp_w);
                        }
                    }
                    (true, false) => {
                        out.copy_from_slice(&a);
                        if let Some(ws0) = wset0 {
                            apply_weight_luma(&mut out, ws0);
                        }
                    }
                    (false, true) => {
                        out.copy_from_slice(&b);
                        if let Some(ws1) = wset1 {
                            apply_weight_luma(&mut out, ws1);
                        }
                    }
                    (false, false) => {}
                }
                copy_block4(&mut pred.luma, bx, by, &out);
                let (mut ou, mut ov, mut au, mut av, mut bu, mut bv) = (
                    [0_u8; 4], [0_u8; 4], [0_u8; 4], [0_u8; 4], [0_u8; 4], [0_u8; 4],
                );
                extract_block2(&chroma_l0_u, bx, by, &mut au);
                extract_block2(&chroma_l0_v, bx, by, &mut av);
                extract_block2(&chroma_l1_u, bx, by, &mut bu);
                extract_block2(&chroma_l1_v, bx, by, &mut bv);
                match (use0, use1) {
                    (true, true) => {
                        if let (Some(ws0), Some(ws1)) = (wset0, wset1) {
                            let cwd = ws0.chroma_log2wd.min(7);
                            let round = 1_i32 << cwd;
                            let off_u = (ws0.chroma_offset_u + ws1.chroma_offset_u + 1) >> 1;
                            let off_v = (ws0.chroma_offset_v + ws1.chroma_offset_v + 1) >> 1;
                            for i in 0..4 {
                                let vu = ((ws0.chroma_weight_u * i32::from(au[i])
                                    + ws1.chroma_weight_u * i32::from(bu[i])
                                    + round)
                                    >> (cwd + 1))
                                    + off_u;
                                let vv = ((ws0.chroma_weight_v * i32::from(av[i])
                                    + ws1.chroma_weight_v * i32::from(bv[i])
                                    + round)
                                    >> (cwd + 1))
                                    + off_v;
                                ou[i] = u8::try_from(vu.clamp(0, 255)).unwrap_or(0);
                                ov[i] = u8::try_from(vv.clamp(0, 255)).unwrap_or(0);
                            }
                        } else {
                            blend_blocks(&mut ou, &au, &bu, imp_w);
                            blend_blocks(&mut ov, &av, &bv, imp_w);
                        }
                    }
                    (true, false) => {
                        ou = au;
                        ov = av;
                        if let Some(ws0) = wset0 {
                            apply_weight_chroma(&mut ou, &mut ov, ws0);
                        }
                    }
                    (false, true) => {
                        ou = bu;
                        ov = bv;
                        if let Some(ws1) = wset1 {
                            apply_weight_chroma(&mut ou, &mut ov, ws1);
                        }
                    }
                    (false, false) => {}
                }
                copy_block2(&mut pred.u, bx, by, ou);
                copy_block2(&mut pred.v, bx, by, ov);
            }
        }
        let _ = List::L0;
    } else {
        pred.luma.copy_from_slice(&luma_l0);
        pred.u.copy_from_slice(&chroma_l0_u);
        pred.v.copy_from_slice(&chroma_l0_v);
    }
}

/// Implicit weighted-biprediction weights (spec §8.4.2.3.1) for a block
/// whose list-0/1 references are `ref0`/`ref1`; `None` falls back to the
/// plain average (equidistant/out-of-range/long-term cases).
fn implicit_bipred_weights(ctx: &SliceCtx, ref0: i8, ref1: i8) -> Option<(i32, i32)> {
    let e0 = ctx.refs0.get((ref0.max(0)).cast_unsigned() as usize)?;
    let e1 = ctx.refs1.get((ref1.max(0)).cast_unsigned() as usize)?;
    if e0.is_long_term || e1.is_long_term {
        return None;
    }
    let td = e1.poc.saturating_sub(e0.poc).clamp(-128, 127);
    if td == 0 {
        return None;
    }
    let tb = ctx.poc_curr.saturating_sub(e0.poc).clamp(-128, 127);
    let tx = (16384 + td.abs() / 2) / td;
    let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
    let w1 = dsf >> 2;
    if !(-64..=128).contains(&w1) {
        return None;
    }
    Some((64 - w1, w1))
}

fn blend_blocks(dst: &mut [u8], a: &[u8], b: &[u8], imp_w: Option<(i32, i32)>) {
    match imp_w {
        Some((w0, w1)) => {
            for (i, d) in dst.iter_mut().enumerate() {
                let av = i32::from(a.get(i).copied().unwrap_or(0));
                let bv = i32::from(b.get(i).copied().unwrap_or(0));
                *d = u8::try_from(((w0 * av + w1 * bv + 32) >> 6).clamp(0, 255)).unwrap_or(0);
            }
        }
        None => average_blocks(dst, a, b),
    }
}

fn copy_block4(dst: &mut [u8; 256], bx: i32, by: i32, src: &[u8; 16]) {
    for y in 0..4_usize {
        for x in 0..4_usize {
            dst[((by).cast_unsigned() as usize * 4 + y) * 16
                + ((bx).cast_unsigned() as usize * 4 + x)] = src[y * 4 + x];
        }
    }
}

fn extract_block4(src: &[u8; 256], bx: i32, by: i32, dst: &mut [u8; 16]) {
    for y in 0..4_usize {
        for x in 0..4_usize {
            dst[y * 4 + x] = src[((by).cast_unsigned() as usize * 4 + y) * 16
                + ((bx).cast_unsigned() as usize * 4 + x)];
        }
    }
}

fn copy_block2(dst: &mut [u8; 64], bx: i32, by: i32, src: [u8; 4]) {
    for y in 0..2_usize {
        for x in 0..2_usize {
            dst[((by).cast_unsigned() as usize * 2 + y) * 8
                + ((bx).cast_unsigned() as usize * 2 + x)] = src[y * 2 + x];
        }
    }
}

fn extract_block2(src: &[u8; 64], bx: i32, by: i32, dst: &mut [u8; 4]) {
    for y in 0..2_usize {
        for x in 0..2_usize {
            dst[y * 2 + x] = src[((by).cast_unsigned() as usize * 2 + y) * 8
                + ((bx).cast_unsigned() as usize * 2 + x)];
        }
    }
}

/// Availability flags for intra DC modes (MB-level, same slice).
pub(crate) fn intra_avail(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32) -> (bool, bool) {
    let top = st.mb_available(mb_x, mb_y - 1, slice_id).is_some();
    let left = st.mb_available(mb_x - 1, mb_y, slice_id).is_some();
    (top, left)
}

/// Predict one 4x4 luma block (intra) using the current picture contents.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_intra_block4(
    pic: &Picture,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    out: &mut [u8; 16],
) {
    let mode = i32::from(st.intra4[st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0)]);
    let nb = gather_neighbours(
        pic,
        st,
        slice_id,
        mb_x,
        mb_y,
        mb_x * 16 + bx * 4,
        mb_y * 16 + by * 4,
        4,
        4,
        0,
    );
    let (top_avail, left_avail) = intra_avail(st, slice_id, mb_x, mb_y);
    // Within-MB neighbours count as available for DC when the block above /
    // left inside this MB exists (by > 0 / bx > 0).
    let top_avail = top_avail || by > 0;
    let left_avail = left_avail || bx > 0;
    predict_intra4x4(&nb, mode, top_avail, left_avail, out);
}

/// Predict one 8x8 luma block (intra, `transform_8x8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_intra_block8(
    pic: &Picture,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    qx: i32,
    qy: i32,
    out: &mut [u8; 64],
) {
    // Mode stored in the top-left 4x4 cell of the quadrant.
    let mode = i32::from(
        st.intra4[st
            .block4_index(mb_x * 4 + qx * 2, mb_y * 4 + qy * 2)
            .unwrap_or(0)],
    );
    let nb = gather_neighbours(
        pic,
        st,
        slice_id,
        mb_x,
        mb_y,
        mb_x * 16 + qx * 8,
        mb_y * 16 + qy * 8,
        8,
        8,
        0,
    );
    let (top_avail, left_avail) = intra_avail(st, slice_id, mb_x, mb_y);
    let top_avail = top_avail || qy > 0;
    let left_avail = left_avail || qx > 0;
    predict_intra8x8(&nb, mode, top_avail, left_avail, out);
}

/// Predict the whole MB for Intra16x16 into `pred` (luma only; chroma done
/// separately by the caller).
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_intra16_mb(
    pic: &Picture,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    out: &mut [u8; 256],
) {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    let mode = i32::from(st.intra16[mb_idx]);
    let nb = gather_neighbours(
        pic,
        st,
        slice_id,
        mb_x,
        mb_y,
        mb_x * 16,
        mb_y * 16,
        16,
        16,
        0,
    );
    let (top_avail, left_avail) = intra_avail(st, slice_id, mb_x, mb_y);
    predict_intra16x16(&nb, mode, top_avail, left_avail, out);
}

/// Predict chroma (one component) for the MB.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_chroma_mb(
    pic: &Picture,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    plane: u8,
    out: &mut [u8; 64],
) {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    let mode = i32::from(st.chroma_mode[mb_idx]);
    let nb = gather_neighbours(
        pic,
        st,
        slice_id,
        mb_x,
        mb_y,
        mb_x * 8,
        mb_y * 8,
        8,
        8,
        plane,
    );
    let (top_avail, left_avail) = intra_avail(st, slice_id, mb_x, mb_y);
    predict_chroma(&nb, mode, top_avail, left_avail, out);
}

// ---------------------------------------------------------------------------
// Dequantization.
// ---------------------------------------------------------------------------

/// Dequantize a 4x4 block in the reference split form:
/// `(level * LevelScale * scaling << (qp/6 + 2) + 32) >> 6`, then the
/// inverse core transform applies its own `>>6`.
pub(crate) fn dequant4(levels: &[i32; 16], qp: i32, scaling: &[u8; 16]) -> [i32; 16] {
    let shift = qp.div_euclid(6) + 2;
    let mut out = [0_i32; 16];
    for i in 0..16 {
        let v = (i64::from(levels[i]) * i64::from(level_scale4(qp, i)) * i64::from(scaling[i]))
            << shift;
        // Clamp magnitude so downstream inverse-transform additions
        // cannot overflow on malformed levels (valid levels are far
        // below 2^27).
        out[i] = i32::try_from(((v + 32) >> 6).clamp(-(1_i64 << 27), 1_i64 << 27)).unwrap_or(0);
    }
    out
}

/// Dequantize an 8x8 block: `(level * LevelScale * scaling << (qp/6) + 32) >> 6`.
pub(crate) fn dequant8(levels: &[i32; 64], qp: i32, scaling: &[u8; 64]) -> [i32; 64] {
    let shift = qp.div_euclid(6);
    let mut out = [0_i32; 64];
    for i in 0..64 {
        let v = (i64::from(levels[i]) * i64::from(level_scale8(qp, i)) * i64::from(scaling[i]))
            << shift;
        out[i] = i32::try_from(((v + 32) >> 6).clamp(-(1_i64 << 27), 1_i64 << 27)).unwrap_or(0);
    }
    out
}

/// Add an IDCT-transformed 4x4 residual block onto prediction samples in
/// the picture at MB-local position (via picture coordinates).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_residual4_to_pic(
    pic: &mut Picture,
    x0: usize,
    y0: usize,
    deq: &mut [i32; 16],
    pred: &[u8; 16],
    dc_value: i32,
    is_dc_block: bool,
) {
    if is_dc_block {
        deq[0] = dc_value;
    }
    // For pure-DC blocks (no AC), deq[0] carries the DC value and idct4's
    // +32 rounding spreads it uniformly after the transform.
    let mut out = [0_i32; 16];
    idct4(deq, &mut out);
    for y in 0..4_usize {
        for x in 0..4_usize {
            let idx = y * 4 + x;
            let v = i32::from(pred[idx]) + out[idx];
            pic.y[(y0 + y) * pic.stride + (x0 + x)] = clip1(v);
        }
    }
}

/// Scaling-list selection indices (Table 7-2 order).
pub(crate) fn scaling_list4_index(intra: bool, comp: usize) -> usize {
    // [I_Y, I_Cb, I_Cr, P_Y, P_Cb, P_Cr]; comp: 0=Y, 1=Cb, 2=Cr.
    comp + if intra { 0 } else { 3 }
}
