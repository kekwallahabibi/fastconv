//! HEVC in-loop deblocking filter (ITU-T H.265 §8.7.2).

use crate::dec::dpb::{
    BlockPredMode, DBF_HORIZ_PU_EDGE, DBF_HORIZ_TU_EDGE, DBF_NO_LOOP_FILTER, DBF_NON_ZERO_LUMA,
    DBF_VERT_PU_EDGE, DBF_VERT_TU_EDGE, MvField, Picture,
};
use crate::dec::sao::SliceFilterMeta;
use crate::dec::tables::{BETA_TABLE, CHROMA_QP_TABLE, TC_TABLE};
use crate::ps::{Pps, Sps};

/// Runs the normative two-pass deblocking filter (vertical edges first, then
/// horizontal edges) across `pic` (§8.7.2). Expects `slice_meta` sorted
/// ascending by `slice_addr`.
#[allow(clippy::too_many_lines)]
pub fn apply_deblock_picture(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    slice_meta: &[SliceFilterMeta],
) {
    if slice_meta.iter().all(|m| m.deblocking_disabled) {
        return;
    }
    let width = pic.width;
    let height = pic.height;
    let bd_y = sps.bit_depth_luma;
    let bd_c = sps.bit_depth_chroma;
    let shift_y = bd_y.saturating_sub(8);
    let shift_c = bd_c.saturating_sub(8);
    let max_y = (1_i32 << bd_y) - 1;
    let max_c = (1_i32 << bd_c) - 1;
    let across_tiles = pps.loop_filter_across_tiles_enabled;

    // Pass 1: Vertical edges at x = 8, 16, ...
    for x in (8..width).step_by(8) {
        for y in (0..height).step_by(4) {
            let Some((bs, meta, p_skip, q_skip, qp_p, qp_q)) =
                edge_decision(pic, x - 4, y, x, y, true, across_tiles, slice_meta)
            else {
                continue;
            };
            let qp_avg = (qp_p + qp_q + 1) >> 1;
            let q_beta = (qp_avg + meta.beta_offset_div2 * 2).clamp(0, 51);
            let q_tc = (qp_avg + 2 * (i32::from(bs) - 1) + meta.tc_offset_div2 * 2).clamp(0, 53);
            let beta = i32::from(BETA_TABLE[usize::try_from(q_beta).unwrap_or(0)]) << shift_y;
            let tc = i32::from(TC_TABLE[usize::try_from(q_tc).unwrap_or(0)]) << shift_y;
            if beta != 0 || tc != 0 {
                filter_luma_edge(
                    &mut pic.planes[0],
                    x,
                    y,
                    true,
                    beta,
                    tc,
                    max_y,
                    p_skip,
                    q_skip,
                );
            }
            if bs == 2 && x.is_multiple_of(16) && y.is_multiple_of(8) {
                let chroma_offsets = [pps.cb_qp_offset, pps.cr_qp_offset];
                for (ci, &off) in chroma_offsets.iter().enumerate() {
                    let qp_c = map_deblock_chroma_qp(qp_avg + off);
                    let q_tc_c = (qp_c + 2 + meta.tc_offset_div2 * 2).clamp(0, 53);
                    let tc_c = i32::from(TC_TABLE[usize::try_from(q_tc_c).unwrap_or(0)]) << shift_c;
                    if tc_c != 0 {
                        filter_chroma_edge(
                            &mut pic.planes[ci + 1],
                            x / 2,
                            y / 2,
                            true,
                            tc_c,
                            max_c,
                            p_skip,
                            q_skip,
                        );
                    }
                }
            }
        }
    }

    // Pass 2: Horizontal edges at y = 8, 16, ...
    for y in (8..height).step_by(8) {
        for x in (0..width).step_by(4) {
            let Some((bs, meta, p_skip, q_skip, qp_p, qp_q)) =
                edge_decision(pic, x, y - 4, x, y, false, across_tiles, slice_meta)
            else {
                continue;
            };
            let qp_avg = (qp_p + qp_q + 1) >> 1;
            let q_beta = (qp_avg + meta.beta_offset_div2 * 2).clamp(0, 51);
            let q_tc = (qp_avg + 2 * (i32::from(bs) - 1) + meta.tc_offset_div2 * 2).clamp(0, 53);
            let beta = i32::from(BETA_TABLE[usize::try_from(q_beta).unwrap_or(0)]) << shift_y;
            let tc = i32::from(TC_TABLE[usize::try_from(q_tc).unwrap_or(0)]) << shift_y;
            if beta != 0 || tc != 0 {
                filter_luma_edge(
                    &mut pic.planes[0],
                    x,
                    y,
                    false,
                    beta,
                    tc,
                    max_y,
                    p_skip,
                    q_skip,
                );
            }
            if bs == 2 && y.is_multiple_of(16) && x.is_multiple_of(8) {
                let chroma_offsets = [pps.cb_qp_offset, pps.cr_qp_offset];
                for (ci, &off) in chroma_offsets.iter().enumerate() {
                    let qp_c = map_deblock_chroma_qp(qp_avg + off);
                    let q_tc_c = (qp_c + 2 + meta.tc_offset_div2 * 2).clamp(0, 53);
                    let tc_c = i32::from(TC_TABLE[usize::try_from(q_tc_c).unwrap_or(0)]) << shift_c;
                    if tc_c != 0 {
                        filter_chroma_edge(
                            &mut pic.planes[ci + 1],
                            x / 2,
                            y / 2,
                            false,
                            tc_c,
                            max_c,
                            p_skip,
                            q_skip,
                        );
                    }
                }
            }
        }
    }
}

/// Maps unclamped `qPi` to `QpC` for chroma deblocking (§8.7.2.5.2, Table 8-10).
fn map_deblock_chroma_qp(q_pi: i32) -> i32 {
    if q_pi < 30 {
        q_pi
    } else if q_pi <= 57 {
        i32::from(CHROMA_QP_TABLE[usize::try_from(q_pi).unwrap_or(0)])
    } else {
        q_pi - 6
    }
}

#[allow(clippy::too_many_arguments)]
fn edge_decision(
    pic: &Picture,
    px: usize,
    py: usize,
    qx: usize,
    qy: usize,
    vertical: bool,
    across_tiles: bool,
    slice_meta: &[SliceFilterMeta],
) -> Option<(u8, SliceFilterMeta, bool, bool, i32, i32)> {
    let p_idx = pic.grid4_idx(px, py)?;
    let q_idx = pic.grid4_idx(qx, qy)?;
    let p_dbf = pic.deblock[p_idx];
    let q_dbf = pic.deblock[q_idx];
    let edge_mask = if vertical {
        DBF_VERT_TU_EDGE | DBF_VERT_PU_EDGE
    } else {
        DBF_HORIZ_TU_EDGE | DBF_HORIZ_PU_EDGE
    };
    if (q_dbf.flags & edge_mask) == 0 {
        return None;
    }
    let meta = SliceFilterMeta::lookup(slice_meta, q_dbf.slice_addr)?;
    if meta.deblocking_disabled {
        return None;
    }
    if p_dbf.tile_id != q_dbf.tile_id && !across_tiles {
        return None;
    }
    if p_dbf.slice_addr != q_dbf.slice_addr && !meta.loop_filter_across_slices {
        return None;
    }
    let p_skip = p_dbf.has(DBF_NO_LOOP_FILTER);
    let q_skip = q_dbf.has(DBF_NO_LOOP_FILTER);
    if p_skip && q_skip {
        return None;
    }

    let p_intra = pic.pred_mode[p_idx] == BlockPredMode::Intra;
    let q_intra = pic.pred_mode[q_idx] == BlockPredMode::Intra;
    let tu_mask = if vertical {
        DBF_VERT_TU_EDGE
    } else {
        DBF_HORIZ_TU_EDGE
    };
    let bs = if p_intra || q_intra {
        2_u8
    } else {
        let tu_nz = (q_dbf.flags & tu_mask) != 0
            && (p_dbf.has(DBF_NON_ZERO_LUMA) || q_dbf.has(DBF_NON_ZERO_LUMA));
        u8::from(tu_nz || mv_diff_triggers_bs1(pic.mv_field[p_idx], pic.mv_field[q_idx]))
    };
    if bs == 0 {
        return None;
    }
    Some((
        bs,
        meta,
        p_skip,
        q_skip,
        i32::from(p_dbf.qp_y),
        i32::from(q_dbf.qp_y),
    ))
}

fn mv_diff_triggers_bs1(p: MvField, q: MvField) -> bool {
    let p0 = p.pred_flag[0];
    let p1 = p.pred_flag[1];
    let q0 = q.pred_flag[0];
    let q1 = q.pred_flag[1];
    let p_cnt = usize::from(p0) + usize::from(p1);
    let q_cnt = usize::from(q0) + usize::from(q1);
    if p_cnt != q_cnt {
        return true;
    }
    if p_cnt == 0 {
        return false;
    }
    if p_cnt == 1 {
        let (pr, pm) = if p0 {
            (p.ref_poc[0], p.mv[0])
        } else {
            (p.ref_poc[1], p.mv[1])
        };
        let (qr, qm) = if q0 {
            (q.ref_poc[0], q.mv[0])
        } else {
            (q.ref_poc[1], q.mv[1])
        };
        return pr != qr || (pm.x - qm.x).abs() >= 4 || (pm.y - qm.y).abs() >= 4;
    }
    // Bi-pred: check direct pairing OR swapped pairing (§8.7.2.4).
    let same_refs = p.ref_poc[0] == q.ref_poc[0] && p.ref_poc[1] == q.ref_poc[1];
    let swap_refs = p.ref_poc[0] == q.ref_poc[1] && p.ref_poc[1] == q.ref_poc[0];
    if p.ref_poc[0] == p.ref_poc[1] && same_refs {
        let direct_ok = (p.mv[0].x - q.mv[0].x).abs() < 4
            && (p.mv[0].y - q.mv[0].y).abs() < 4
            && (p.mv[1].x - q.mv[1].x).abs() < 4
            && (p.mv[1].y - q.mv[1].y).abs() < 4;
        let swap_ok = (p.mv[0].x - q.mv[1].x).abs() < 4
            && (p.mv[0].y - q.mv[1].y).abs() < 4
            && (p.mv[1].x - q.mv[0].x).abs() < 4
            && (p.mv[1].y - q.mv[0].y).abs() < 4;
        return !direct_ok && !swap_ok;
    }
    if same_refs {
        return (p.mv[0].x - q.mv[0].x).abs() >= 4
            || (p.mv[0].y - q.mv[0].y).abs() >= 4
            || (p.mv[1].x - q.mv[1].x).abs() >= 4
            || (p.mv[1].y - q.mv[1].y).abs() >= 4;
    }
    if swap_refs {
        return (p.mv[0].x - q.mv[1].x).abs() >= 4
            || (p.mv[0].y - q.mv[1].y).abs() >= 4
            || (p.mv[1].x - q.mv[0].x).abs() >= 4
            || (p.mv[1].y - q.mv[0].y).abs() >= 4;
    }
    true
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "§8.7.2.5.3–4 luma edge strong/weak decision and filtering with p0..p3/q0..q3"
)]
fn filter_luma_edge(
    plane: &mut crate::dec::dpb::Plane,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    max_val: i32,
    p_skip: bool,
    q_skip: bool,
) {
    let stride = plane.stride;
    let load = |data: &[u16], i: usize, d: isize| -> i32 {
        let idx = if vertical {
            let col = usize::try_from(isize::try_from(x).unwrap_or(0) + d).unwrap_or(0);
            (y + i) * stride + col
        } else {
            let row = usize::try_from(isize::try_from(y).unwrap_or(0) + d).unwrap_or(0);
            row * stride + (x + i)
        };
        i32::from(data[idx])
    };
    let store = |data: &mut [u16], i: usize, d: isize, val: i32| {
        let idx = if vertical {
            let col = usize::try_from(isize::try_from(x).unwrap_or(0) + d).unwrap_or(0);
            (y + i) * stride + col
        } else {
            let row = usize::try_from(isize::try_from(y).unwrap_or(0) + d).unwrap_or(0);
            row * stride + (x + i)
        };
        data[idx] = u16::try_from(val.clamp(0, max_val)).unwrap_or(0);
    };

    let p0_0 = load(&plane.data, 0, -1);
    let p1_0 = load(&plane.data, 0, -2);
    let p2_0 = load(&plane.data, 0, -3);
    let p3_0 = load(&plane.data, 0, -4);
    let q0_0 = load(&plane.data, 0, 0);
    let q1_0 = load(&plane.data, 0, 1);
    let q2_0 = load(&plane.data, 0, 2);
    let q3_0 = load(&plane.data, 0, 3);

    let p0_3 = load(&plane.data, 3, -1);
    let p1_3 = load(&plane.data, 3, -2);
    let p2_3 = load(&plane.data, 3, -3);
    let p3_3 = load(&plane.data, 3, -4);
    let q0_3 = load(&plane.data, 3, 0);
    let q1_3 = load(&plane.data, 3, 1);
    let q2_3 = load(&plane.data, 3, 2);
    let q3_3 = load(&plane.data, 3, 3);

    let dp0 = (p2_0 - 2 * p1_0 + p0_0).abs();
    let dq0 = (q2_0 - 2 * q1_0 + q0_0).abs();
    let dp3 = (p2_3 - 2 * p1_3 + p0_3).abs();
    let dq3 = (q2_3 - 2 * q1_3 + q0_3).abs();
    let dpq0 = dp0 + dq0;
    let dpq3 = dp3 + dq3;
    let dp = dp0 + dp3;
    let dq = dq0 + dq3;
    let d_all = dpq0 + dpq3;
    if d_all >= beta {
        return;
    }

    let strong_0 = 2 * dpq0 < (beta >> 2)
        && (p3_0 - p0_0).abs() + (q0_0 - q3_0).abs() < (beta >> 3)
        && (p0_0 - q0_0).abs() < ((5 * tc + 1) >> 1);
    let strong_3 = 2 * dpq3 < (beta >> 2)
        && (p3_3 - p0_3).abs() + (q0_3 - q3_3).abs() < (beta >> 3)
        && (p0_3 - q0_3).abs() < ((5 * tc + 1) >> 1);

    if strong_0 && strong_3 {
        let tc2 = 2 * tc;
        for i in 0..4 {
            let p0 = load(&plane.data, i, -1);
            let p1 = load(&plane.data, i, -2);
            let p2 = load(&plane.data, i, -3);
            let p3 = load(&plane.data, i, -4);
            let q0 = load(&plane.data, i, 0);
            let q1 = load(&plane.data, i, 1);
            let q2 = load(&plane.data, i, 2);
            let q3 = load(&plane.data, i, 3);
            if !p_skip {
                let np0 =
                    p0 + (((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) - p0).clamp(-tc2, tc2);
                let np1 = p1 + (((p2 + p1 + p0 + q0 + 2) >> 2) - p1).clamp(-tc2, tc2);
                let np2 = p2 + (((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) - p2).clamp(-tc2, tc2);
                store(&mut plane.data, i, -1, np0);
                store(&mut plane.data, i, -2, np1);
                store(&mut plane.data, i, -3, np2);
            }
            if !q_skip {
                let nq0 =
                    q0 + (((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) - q0).clamp(-tc2, tc2);
                let nq1 = q1 + (((p0 + q0 + q1 + q2 + 2) >> 2) - q1).clamp(-tc2, tc2);
                let nq2 = q2 + (((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3) - q2).clamp(-tc2, tc2);
                store(&mut plane.data, i, 0, nq0);
                store(&mut plane.data, i, 1, nq1);
                store(&mut plane.data, i, 2, nq2);
            }
        }
    } else {
        let th_p = dp < ((beta + (beta >> 1)) >> 3);
        let th_q = dq < ((beta + (beta >> 1)) >> 3);
        for i in 0..4 {
            let p0 = load(&plane.data, i, -1);
            let p1 = load(&plane.data, i, -2);
            let p2 = load(&plane.data, i, -3);
            let q0 = load(&plane.data, i, 0);
            let q1 = load(&plane.data, i, 1);
            let q2 = load(&plane.data, i, 2);
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() < 10 * tc {
                let d_clip = delta.clamp(-tc, tc);
                if !p_skip {
                    store(&mut plane.data, i, -1, p0 + d_clip);
                    if th_p {
                        let d_p = (((p2 + p0 + 1) >> 1) - p1 + d_clip) >> 1;
                        store(&mut plane.data, i, -2, p1 + d_p.clamp(-(tc >> 1), tc >> 1));
                    }
                }
                if !q_skip {
                    store(&mut plane.data, i, 0, q0 - d_clip);
                    if th_q {
                        let d_q = (((q2 + q0 + 1) >> 1) - q1 - d_clip) >> 1;
                        store(&mut plane.data, i, 1, q1 + d_q.clamp(-(tc >> 1), tc >> 1));
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn filter_chroma_edge(
    plane: &mut crate::dec::dpb::Plane,
    x: usize,
    y: usize,
    vertical: bool,
    tc: i32,
    max_val: i32,
    p_skip: bool,
    q_skip: bool,
) {
    let stride = plane.stride;
    for i in 0..4 {
        let (p1_idx, p0_idx, q0_idx, q1_idx) = if vertical {
            let row = (y + i) * stride;
            (row + x - 2, row + x - 1, row + x, row + x + 1)
        } else {
            (
                (y - 2) * stride + x + i,
                (y - 1) * stride + x + i,
                y * stride + x + i,
                (y + 1) * stride + x + i,
            )
        };
        let p1 = i32::from(plane.data[p1_idx]);
        let p0 = i32::from(plane.data[p0_idx]);
        let q0 = i32::from(plane.data[q0_idx]);
        let q1 = i32::from(plane.data[q1_idx]);
        let delta = (((q0 - p0) << 2) + p1 - q1 + 4) >> 3;
        let d_clip = delta.clamp(-tc, tc);
        if !p_skip {
            plane.data[p0_idx] = u16::try_from((p0 + d_clip).clamp(0, max_val)).unwrap_or(0);
        }
        if !q_skip {
            plane.data[q0_idx] = u16::try_from((q0 - d_clip).clamp(0, max_val)).unwrap_or(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::map_deblock_chroma_qp;

    #[test]
    fn chroma_qp_mapping_preserves_negative_and_above_57() {
        assert_eq!(map_deblock_chroma_qp(-6), -6);
        assert_eq!(map_deblock_chroma_qp(0), 0);
        assert_eq!(map_deblock_chroma_qp(29), 29);
        assert_eq!(map_deblock_chroma_qp(30), 29);
        assert_eq!(map_deblock_chroma_qp(57), 51);
        assert_eq!(map_deblock_chroma_qp(63), 57);
    }
}
