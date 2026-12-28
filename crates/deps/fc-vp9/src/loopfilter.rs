//! Loop filter (spec §8.8). Operates in place on the padded current frame;
//! mode-info arrays are indexed by 8x8 row/col.

use crate::consts::{
    BLOCK_8X8, BLOCK_16X16, BLOCK_DIMS, BLOCK_INVALID, DC_PRED, INTRA_FRAME, LAST_FRAME,
    MAX_LOOP_FILTER, MAX_SEGMENTS, MAX_TXSIZE_LOOKUP, NEARESTMV, NEARMV, NEWMV, NUM_8X8_H,
    NUM_8X8_W, SEG_LVL_ALT_L, SEG_LVL_MAX, TX_4X4, TX_8X8, TX_16X16, block_size_from_log2,
};
use crate::predict::FrameBuf;

/// Per-8x8-block mode info needed by the loop filter.
#[derive(Debug, Clone)]
pub(crate) struct LfModeInfo {
    pub(crate) mi_sizes: Vec<usize>,
    pub(crate) tx_sizes: Vec<usize>,
    pub(crate) skips: Vec<u8>,
    pub(crate) y_modes: Vec<usize>,
    pub(crate) ref_frames: Vec<[u8; 2]>,
    pub(crate) segment_ids: Vec<u8>,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
}

impl LfModeInfo {
    pub(crate) fn idx(&self, row: usize, col: usize) -> usize {
        row.saturating_mul(self.mi_cols).saturating_add(col)
    }
}

/// `get_uv_tx_size` for a block of the given mi size (spec §6.4.22).
#[must_use]
pub(crate) fn uv_tx_size(mi_size: usize, tx_size: usize, sub_x: u32, sub_y: u32) -> usize {
    if mi_size < BLOCK_8X8 {
        return TX_4X4;
    }
    let plane_block = plane_block_size(mi_size, sub_x, sub_y);
    let max_tx = if plane_block == BLOCK_INVALID {
        TX_4X4
    } else {
        MAX_TXSIZE_LOOKUP[plane_block]
    };
    tx_size.min(max_tx)
}

/// `get_plane_block_size` (spec §6.4.23) via dimension halving.
#[must_use]
pub(crate) fn plane_block_size(bsize: usize, sub_x: u32, sub_y: u32) -> usize {
    let (w, h) = BLOCK_DIMS.get(bsize).copied().unwrap_or((4, 4));
    let wl = (i32::try_from(w.trailing_zeros()).unwrap_or(0)) - i32::try_from(sub_x).unwrap_or(0);
    let hl = (i32::try_from(h.trailing_zeros()).unwrap_or(0)) - i32::try_from(sub_y).unwrap_or(0);
    if wl < 2 || hl < 2 {
        return BLOCK_INVALID;
    }
    block_size_from_log2(wl, hl)
}

/// Loop-filter level lookup (spec §8.8.1): [segment][ref][modeType].
pub(crate) struct LevelLookup {
    pub(crate) levels: [[[i32; 2]; 4]; MAX_SEGMENTS],
}

impl LevelLookup {
    #[allow(clippy::too_many_arguments)]
    // The loop-filter level inputs mirror the spec §8.8.1 header fields.
    #[allow(clippy::fn_params_excessive_bools)]
    pub(crate) fn build(
        loop_filter_level: i32,
        seg_enabled: bool,
        feature_enabled: &[[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
        feature_data: &[[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
        abs_or_delta: bool,
        delta_enabled: bool,
        delta_update: bool,
        ref_deltas: &[i32; 4],
        mode_deltas: [i32; 2],
    ) -> Self {
        let n_shift = loop_filter_level >> 5;
        let mut levels = [[[0_i32; 2]; 4]; MAX_SEGMENTS];
        for segment_id in 0..MAX_SEGMENTS {
            let mut lvl_seg = loop_filter_level;
            if seg_enabled && feature_enabled[segment_id][SEG_LVL_ALT_L] {
                let data = feature_data[segment_id][SEG_LVL_ALT_L];
                lvl_seg = if abs_or_delta {
                    data
                } else {
                    data + loop_filter_level
                };
                lvl_seg = lvl_seg.clamp(0, MAX_LOOP_FILTER);
            }
            if !delta_update {
                for row in &mut levels[segment_id] {
                    row.fill(lvl_seg);
                }
            }
            if delta_enabled {
                let intra_lvl = lvl_seg + (ref_deltas[usize::from(INTRA_FRAME)] << n_shift);
                levels[segment_id][usize::from(INTRA_FRAME)][0] =
                    intra_lvl.clamp(0, MAX_LOOP_FILTER);
                for refr in LAST_FRAME..4 {
                    for mode in 0..2 {
                        let lvl = lvl_seg
                            + (ref_deltas[usize::from(refr)] << n_shift)
                            + (mode_deltas[mode] << n_shift);
                        levels[segment_id][usize::from(refr)][mode] = lvl.clamp(0, MAX_LOOP_FILTER);
                    }
                }
            }
        }
        Self { levels }
    }
}

fn get_px(frame: &FrameBuf, plane: usize, x: i64, y: i64) -> i32 {
    let xx = usize::try_from(x).unwrap_or(0);
    let yy = usize::try_from(y).unwrap_or(0);
    i32::from(frame.px(plane, xx, yy))
}

/// Filter mask process (§8.8.5.1). Returns (hev, filter, flat, flat2).
#[allow(clippy::too_many_arguments)]
fn filter_masks(
    frame: &FrameBuf,
    plane: usize,
    x: i64,
    y: i64,
    dx: i64,
    dy: i64,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
    bit_depth: u32,
) -> (bool, bool, bool, bool) {
    let bd_shift = bit_depth.saturating_sub(8);
    let thresh_bd = thresh << bd_shift;
    let limit_bd = limit << bd_shift;
    let blimit_bd = blimit << bd_shift;
    let q = |k: i64| get_px(frame, plane, x + dx * k, y + dy * k);
    // Spec §8.8.5.1: p0 is one sample left of the edge (x-dx), p1 at x-2dx.
    let p = |k: i64| get_px(frame, plane, x - dx * (k + 1), y - dy * (k + 1));
    let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
    let (p0, p1, p2, p3) = (p(0), p(1), p(2), p(3));
    let hev = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
    let mask = (p3 - p2).abs() > limit_bd
        || (p2 - p1).abs() > limit_bd
        || (p1 - p0).abs() > limit_bd
        || (q1 - q0).abs() > limit_bd
        || (q2 - q1).abs() > limit_bd
        || (q3 - q2).abs() > limit_bd
        || (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd;
    let filter = !mask;
    let threshold_bd = 1_i32 << bd_shift;
    let flat = if filter_size >= TX_8X8 {
        !((p1 - p0).abs() > threshold_bd
            || (q1 - q0).abs() > threshold_bd
            || (p2 - p0).abs() > threshold_bd
            || (q2 - q0).abs() > threshold_bd
            || (p3 - p0).abs() > threshold_bd
            || (q3 - q0).abs() > threshold_bd)
    } else {
        false
    };
    let flat2 = if filter_size >= TX_16X16 {
        let (q4, q5, q6, q7) = (q(4), q(5), q(6), q(7));
        let (p4, p5, p6, p7) = (p(4), p(5), p(6), p(7));
        !((p7 - p0).abs() > threshold_bd
            || (q7 - q0).abs() > threshold_bd
            || (p6 - p0).abs() > threshold_bd
            || (q6 - q0).abs() > threshold_bd
            || (p5 - p0).abs() > threshold_bd
            || (q5 - q0).abs() > threshold_bd
            || (p4 - p0).abs() > threshold_bd
            || (q4 - q0).abs() > threshold_bd)
    } else {
        false
    };
    (hev, filter, flat, flat2)
}

#[allow(clippy::too_many_arguments)]
fn narrow_filter(
    frame: &mut FrameBuf,
    plane: usize,
    x: i64,
    y: i64,
    dx: i64,
    dy: i64,
    hev: bool,
    bit_depth: u32,
) {
    let offset = 0x80_i32 << bit_depth.saturating_sub(8);
    let lo = -(1_i32 << (bit_depth - 1));
    let hi = (1_i32 << (bit_depth - 1)) - 1;
    let clamp = |v: i32| v.clamp(lo, hi);
    let q0 = get_px(frame, plane, x, y);
    let q1 = get_px(frame, plane, x + dx, y + dy);
    let p0 = get_px(frame, plane, x - dx, y - dy);
    let p1 = get_px(frame, plane, x - 2 * dx, y - 2 * dy);
    let (ps1, ps0, qs0, qs1) = (p1 - offset, p0 - offset, q0 - offset, q1 - offset);
    let mut filter = if hev { clamp(ps1 - qs1) } else { 0 };
    filter = clamp(filter + 3 * (qs0 - ps0));
    let filter1 = clamp(filter + 4) >> 3;
    let filter2 = clamp(filter + 3) >> 3;
    let set = |frame: &mut FrameBuf, xx: i64, yy: i64, v: i32| {
        let xu = usize::try_from(xx).unwrap_or(0);
        let yu = usize::try_from(yy).unwrap_or(0);
        frame.set_px(
            plane,
            xu,
            yu,
            u16::try_from(v.clamp(0, (1_i32 << bit_depth) - 1)).unwrap_or(u16::MAX),
        );
    };
    set(frame, x, y, clamp(qs0 - filter1) + offset);
    set(frame, x - dx, y - dy, clamp(ps0 + filter2) + offset);
    if !hev {
        let f = (filter1 + 1) >> 1; // Round2(filter1, 1)
        set(frame, x + dx, y + dy, clamp(qs1 - f) + offset);
        set(frame, x - 2 * dx, y - 2 * dy, clamp(ps1 + f) + offset);
    }
}

// Wide-filter indices follow spec §8.8.5.3 tap letters.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn wide_filter(
    frame: &mut FrameBuf,
    plane: usize,
    x: i64,
    y: i64,
    dx: i64,
    dy: i64,
    log2_size: u32,
) {
    let n = (1_i64 << (log2_size - 1)) - 1;
    let mut filtered = [0_i32; 16];
    for (slot_idx, slot) in filtered
        .iter_mut()
        .enumerate()
        .take(2 * (usize::try_from(n).unwrap_or(0)))
    {
        #[allow(clippy::cast_possible_wrap)]
        let ii = i64::try_from(slot_idx).unwrap_or(0) - n;
        let mut t: i32 = get_px(frame, plane, x + ii * dx, y + ii * dy);
        for j in -n..=n {
            let p = (ii + j).clamp(-(n + 1), n);
            t += get_px(frame, plane, x + p * dx, y + p * dy);
        }
        *slot = (t + (1 << (log2_size - 1))) >> log2_size;
    }
    for (slot, value) in filtered
        .iter()
        .enumerate()
        .take(2 * (usize::try_from(n).unwrap_or(0)))
    {
        #[allow(clippy::cast_possible_wrap)]
        let ii = i64::try_from(slot).unwrap_or(0) - n;
        let xu = usize::try_from(x + ii * dx).unwrap_or(0);
        let yu = usize::try_from(y + ii * dy).unwrap_or(0);
        let bit_depth = frame.bit_depth;
        frame.set_px(
            plane,
            xu,
            yu,
            u16::try_from((*value).clamp(0, (1_i32 << bit_depth) - 1)).unwrap_or(u16::MAX),
        );
    }
}

/// Full loop filter (§8.8): superblock raster, planes, vertical then
/// horizontal passes.
#[allow(clippy::too_many_arguments)]
// Loop filtering follows the spec §8.8 superblock/plane/pass order; sub_x/sub_y pairs mirror spec subsampling naming.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub(crate) fn loop_filter(
    frame: &mut FrameBuf,
    info: &LfModeInfo,
    levels: &LevelLookup,
    sharpness: i32,
    lf_delta_update_done: bool,
) {
    let _ = lf_delta_update_done;
    let bit_depth = frame.bit_depth;
    let (sub_x_all, sub_y_all) = (frame.subsampling_x, frame.subsampling_y);
    for row in (0..info.mi_rows).step_by(8) {
        for col in (0..info.mi_cols).step_by(8) {
            for plane in 0..3 {
                let (sub_x, sub_y) = if plane > 0 {
                    (sub_x_all, sub_y_all)
                } else {
                    (0, 0)
                };
                for pass in 0..2 {
                    let (dx, dy, sub, edge_len) = if pass == 0 {
                        (1_i64, 0_i64, sub_x, 64_usize >> sub_y)
                    } else {
                        (0_i64, 1_i64, sub_y, 64_usize >> sub_x)
                    };
                    let edge_count = 16_usize >> sub;
                    for edge in 0..edge_count {
                        for i in 0..edge_len {
                            let (x, y) = if pass == 0 {
                                (
                                    i64::try_from(col * 8 + edge * (4 << sub_x)).unwrap_or(0),
                                    i64::try_from(row * 8 + (i << sub_y)).unwrap_or(0),
                                )
                            } else {
                                (
                                    i64::try_from(col * 8 + (i << sub_x)).unwrap_or(0),
                                    i64::try_from(row * 8 + edge * (4 << sub_y)).unwrap_or(0),
                                )
                            };
                            let loop_col = ((x >> 3) >> sub_x) << sub_x;
                            let loop_row = ((y >> 3) >> sub_y) << sub_y;
                            let (lc, lr) = (
                                usize::try_from(loop_col).unwrap_or(0),
                                usize::try_from(loop_row).unwrap_or(0),
                            );
                            if lc >= info.mi_cols || lr >= info.mi_rows {
                                continue;
                            }
                            let mi_idx = info.idx(lr, lc);
                            let mi_size = info.mi_sizes.get(mi_idx).copied().unwrap_or(BLOCK_8X8);
                            let tx_size_b = info.tx_sizes.get(mi_idx).copied().unwrap_or(0);
                            let tx_sz = if plane > 0 {
                                uv_tx_size(mi_size, tx_size_b, sub_x_all, sub_y_all)
                            } else {
                                tx_size_b
                            };
                            let sb_size = if sub == 0 {
                                mi_size
                            } else {
                                mi_size.max(BLOCK_16X16)
                            };
                            let skip = info.skips.get(mi_idx).copied().unwrap_or(0) != 0;
                            let is_intra = info
                                .ref_frames
                                .get(mi_idx)
                                .is_none_or(|r| r[0] == INTRA_FRAME);
                            let is_block_edge = if pass == 0 {
                                let w8 = NUM_8X8_W[sb_size] * 8;
                                w8 > 0 && x % i64::try_from(w8).unwrap_or(0) == 0
                            } else {
                                let h8 = NUM_8X8_H[sb_size] * 8;
                                h8 > 0 && y % i64::try_from(h8).unwrap_or(0) == 0
                            };
                            let is_tx_edge = if pass == 1
                                && sub_x == 1
                                && info.mi_cols % 2 == 1
                                && edge % 2 == 1
                                && x + 8 >= i64::try_from(info.mi_cols * 8).unwrap_or(0)
                            {
                                false
                            } else {
                                edge % (1 << tx_sz) == 0
                            };
                            let is32_edge = edge % 8 == 0;
                            let on_screen = !(x >= i64::try_from(info.mi_cols * 8).unwrap_or(0)
                                || y >= i64::try_from(info.mi_rows * 8).unwrap_or(0)
                                || (pass == 0 && x == 0)
                                || (pass == 1 && y == 0));
                            let apply = on_screen
                                && (is_block_edge
                                    || (is_tx_edge && is_intra)
                                    || (is_tx_edge && !skip));
                            if !apply {
                                continue;
                            }
                            // Filter size (§8.8.3).
                            let base_size = if tx_sz == TX_4X4 && is32_edge {
                                TX_8X8
                            } else {
                                tx_sz.min(TX_16X16)
                            };
                            let filter_size = if base_size == TX_16X16
                                && ((pass == 0
                                    && sub_x == 1
                                    && usize::try_from(x >> 3).unwrap_or(0) == info.mi_cols - 1)
                                    || (pass == 1
                                        && sub_y == 1
                                        && usize::try_from(y >> 3).unwrap_or(0)
                                            == info.mi_rows - 1))
                            {
                                TX_8X8
                            } else {
                                base_size
                            };
                            // Adaptive strength (§8.8.4).
                            let segment =
                                usize::from(info.segment_ids.get(mi_idx).copied().unwrap_or(0));
                            let refr = usize::from(
                                info.ref_frames.get(mi_idx).map_or(INTRA_FRAME, |r| r[0]),
                            );
                            let y_mode = info.y_modes.get(mi_idx).copied().unwrap_or(DC_PRED);
                            let mode_type = usize::from(
                                y_mode == NEARESTMV || y_mode == NEARMV || y_mode == NEWMV,
                            );
                            let lvl = levels
                                .levels
                                .get(segment)
                                .and_then(|lv| lv.get(refr))
                                .map_or(0, |lv| lv[mode_type]);
                            if lvl <= 0 {
                                continue;
                            }
                            let shift = if sharpness > 4 {
                                2
                            } else {
                                i32::from(sharpness > 0)
                            };
                            let limit = if sharpness > 0 {
                                (lvl >> shift).clamp(1, 9 - sharpness)
                            } else {
                                (lvl >> shift).max(1)
                            };
                            let blimit = 2 * (lvl + 2) + limit;
                            let thresh = lvl >> 4;
                            let (fx, fy) = (x >> i64::from(sub_x), y >> i64::from(sub_y));
                            let (hev, do_filter, flat, flat2) = filter_masks(
                                frame,
                                plane,
                                fx,
                                fy,
                                dx,
                                dy,
                                limit,
                                blimit,
                                thresh,
                                filter_size,
                                bit_depth,
                            );
                            if !do_filter {
                                continue;
                            }
                            if filter_size == TX_4X4 || !flat {
                                narrow_filter(frame, plane, fx, fy, dx, dy, hev, bit_depth);
                            } else if filter_size == TX_8X8 || !flat2 {
                                wide_filter(frame, plane, fx, fy, dx, dy, 3);
                            } else {
                                wide_filter(frame, plane, fx, fy, dx, dy, 4);
                            }
                        }
                    }
                }
            }
        }
    }
}
