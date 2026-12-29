//! AV1 in-loop filters: Deblocking Loop Filter (Section 7.14), CDEF
//! (Section 7.15), Superres Upsampling (Section 7.16), and Loop Restoration
//! — Wiener & Self-Guided Restoration (Section 7.17).

use crate::bits::{clip1, clip3_i32, floor_log2_u32, round2_i32, round2_i64};
use crate::enums::{
    INTRA_FRAME, MAX_LOOP_FILTER, RESTORE_SGRPROJ, RESTORE_WIENER, SGRPROJ_PRJ_BITS,
    SGRPROJ_RECIP_BITS, SGRPROJ_RST_BITS, SGRPROJ_SGR_BITS, SUPERRES_NUM, WIENER_COEFF_BITS,
};
use crate::frame::{MiInfo, RestorationUnit};
use crate::managed::{Error, Result};
use crate::obu::{FrameHeader, SequenceHeader};
use crate::tables_gen::{
    CDEF_DIRECTIONS, CDEF_PRI_TAPS, CDEF_SEC_TAPS, CDEF_UV_DIR, DIV_TABLE, SGR_PARAMS, TX_HEIGHT,
    TX_WIDTH, UPSCALE_FILTER,
};

const SGRPROJ_MTABLE_BITS: u8 = 20;

fn try_clone_planes(planes: &[Vec<u16>; 3]) -> Result<[Vec<u16>; 3]> {
    let clone_one = |src: &[u16]| -> Result<Vec<u16>> {
        let mut out = Vec::new();
        out.try_reserve_exact(src.len())
            .map_err(|_| Error::OutOfMemory)?;
        out.extend_from_slice(src);
        Ok(out)
    };
    Ok([
        clone_one(&planes[0])?,
        clone_one(&planes[1])?,
        clone_one(&planes[2])?,
    ])
}

fn try_i32_zeroed(len: usize) -> Result<Vec<i32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    out.resize(len, 0);
    Ok(out)
}

/// Helper to compute per-MI loop filter level (Section 7.14.3).
pub(crate) fn compute_lf_level(
    hdr: &FrameHeader,
    delta_lf: &[i8; 4],
    seg_id: usize,
    ref_frame: i8,
    y_mode: u8,
    dir: usize,
    plane: usize,
) -> u8 {
    let base_idx = if plane == 0 { dir } else { plane + 1 };
    let dlf = if hdr.delta_lf_present {
        if hdr.delta_lf_multi {
            i32::from(delta_lf[base_idx])
        } else {
            i32::from(delta_lf[0])
        }
    } else {
        0
    };
    let mut level = clip3_i32(
        i32::from(hdr.loop_filter_level[base_idx]) + dlf,
        0,
        MAX_LOOP_FILTER,
    );
    let seg_lvl_idx = 1 + base_idx; // SEG_LVL_ALT_LF_Y_V = 1..=4
    if hdr.seg_feature_active(seg_id, seg_lvl_idx) {
        level = clip3_i32(
            level + i32::from(hdr.feature_data[seg_id][seg_lvl_idx]),
            0,
            MAX_LOOP_FILTER,
        );
    }
    if hdr.loop_filter_delta_enabled {
        let rf = usize::try_from(ref_frame.max(0)).unwrap_or(INTRA_FRAME);
        let n_shift = level >> 5;
        if rf == INTRA_FRAME {
            level += i32::from(hdr.loop_filter_ref_deltas[INTRA_FRAME]) << n_shift;
        } else {
            let mode_type = usize::from(matches!(
                y_mode,
                13 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 24
            ));
            level += (i32::from(hdr.loop_filter_ref_deltas[rf]) << n_shift)
                + (i32::from(hdr.loop_filter_mode_deltas[mode_type]) << n_shift);
        }
        level = clip3_i32(level, 0, MAX_LOOP_FILTER);
    }
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "clamped 0..=63"
    )]
    let out = level as u8;
    out
}

fn filter_mask(p: &[i32], q: &[i32], limit: i32, blimit: i32, len: usize) -> bool {
    let mut mask = true;
    for i in 0..len.saturating_sub(1) {
        if (p[i] - p[i + 1]).abs() > limit || (q[i] - q[i + 1]).abs() > limit {
            mask = false;
            break;
        }
    }
    mask && ((p[0] - q[0]).abs() * 2 + ((p[1] - q[1]).abs() >> 1)) <= blimit
}

fn hev_mask(p: &[i32], q: &[i32], thresh: i32) -> bool {
    (p[1] - p[0]).abs() > thresh || (q[1] - q[0]).abs() > thresh
}

fn flat_mask(p: &[i32], q: &[i32], flat_limit: i32, len: usize) -> bool {
    let p0 = p[0];
    let q0 = q[0];
    for i in 1..len {
        if (p[i] - p0).abs() > flat_limit || (q[i] - q0).abs() > flat_limit {
            return false;
        }
    }
    true
}

fn flat_mask2(p: &[i32], q: &[i32], flat_limit: i32) -> bool {
    let p0 = p[0];
    let q0 = q[0];
    for i in 4..7 {
        if (p[i] - p0).abs() > flat_limit || (q[i] - q0).abs() > flat_limit {
            return false;
        }
    }
    true
}

fn filter_narrow4(p: &mut [i32], q: &mut [i32], use_outer_taps: bool, bit_depth: u8) {
    let bd_max = (1_i32 << bit_depth) - 1;
    let lo = -(1_i32 << (bit_depth - 1));
    let hi = (1_i32 << (bit_depth - 1)) - 1;
    let ps1 = p[1] - (1 << (bit_depth - 1));
    let ps0 = p[0] - (1 << (bit_depth - 1));
    let qs0 = q[0] - (1 << (bit_depth - 1));
    let qs1 = q[1] - (1 << (bit_depth - 1));
    let mut f = if use_outer_taps {
        clip3_i32(ps1 - qs1, lo, hi)
    } else {
        0
    };
    f = clip3_i32(f + 3 * (qs0 - ps0), lo, hi);
    let f1 = clip3_i32(f + 4, lo, hi) >> 3;
    let f2 = clip3_i32(f + 3, lo, hi) >> 3;
    p[0] = clip3_i32(p[0] + f2, 0, bd_max);
    q[0] = clip3_i32(q[0] - f1, 0, bd_max);
    if !use_outer_taps {
        let f_outer = (f1 + 1) >> 1;
        p[1] = clip3_i32(p[1] + f_outer, 0, bd_max);
        q[1] = clip3_i32(q[1] - f_outer, 0, bd_max);
    }
}

fn filter_wide(p: &mut [i32], q: &mut [i32], filter_len: usize, plane: usize) {
    let log2_size: u8 = if filter_len == 14 { 4 } else { 3 };
    let n: isize = if log2_size == 4 {
        6
    } else if plane == 0 {
        3
    } else {
        2
    };
    let n2: isize = if log2_size == 3 && plane == 0 { 0 } else { 1 };
    let sample = |idx: isize| -> i32 {
        if idx < 0 {
            p[((-idx - 1) as usize).min(6)]
        } else {
            q[(idx as usize).min(6)]
        }
    };
    let mut pout = [0_i32; 7];
    let mut qout = [0_i32; 7];
    for i in -n..n {
        let mut t = 0_i32;
        for j in -n..=n {
            let pp = (i + j).clamp(-(n + 1), n);
            let tap = if j.abs() <= n2 { 2 } else { 1 };
            t += sample(pp) * tap;
        }
        let val = round2_i32(t, log2_size);
        if i < 0 {
            pout[(-i - 1) as usize] = val;
        } else {
            qout[i as usize] = val;
        }
    }
    let nu = n as usize;
    p[..nu].copy_from_slice(&pout[..nu]);
    q[..nu].copy_from_slice(&qout[..nu]);
}

fn filter_edge_1d(
    p: &mut [i32],
    q: &mut [i32],
    filter_len: usize,
    plane: usize,
    level: u8,
    sharpness: u8,
    bit_depth: u8,
) {
    if level == 0 {
        return;
    }
    let scale = 1_i32 << (bit_depth - 8);
    let lvl = i32::from(level);
    let sharp = i32::from(sharpness);
    let mut limit = lvl;
    if sharp > 0 {
        limit >>= if sharp > 4 { 2 } else { 1 };
        let cap = (9 - sharp).max(1);
        limit = limit.min(cap);
    }
    limit = limit.max(1);
    let blimit = 2 * (lvl + 2) + limit;
    let thresh = lvl >> 4;
    let mask_len = match filter_len {
        4 => 2,
        6 => 3,
        _ => 4,
    };
    if !filter_mask(p, q, limit * scale, blimit * scale, mask_len) {
        return;
    }
    let hev = hev_mask(p, q, thresh * scale);
    let is_flat = filter_len >= 6 && flat_mask(p, q, scale, if filter_len >= 8 { 4 } else { 3 });
    let is_flat2 = filter_len == 14 && is_flat && flat_mask2(p, q, scale);
    if filter_len == 4 || !is_flat {
        filter_narrow4(p, q, hev, bit_depth);
    } else if filter_len == 6 {
        filter_wide(p, q, 6, plane);
    } else if filter_len == 8 || !is_flat2 {
        filter_wide(p, q, 8, plane);
    } else {
        filter_wide(p, q, 14, plane);
    }
}

/// Applies the full deblocking loop filter to all planes (Section 7.14).
pub(crate) fn apply_loop_filter(
    planes: &mut [Vec<u16>; 3],
    strides: [usize; 3],
    hdr: &FrameHeader,
    seq: &SequenceHeader,
    mi_grid: &[MiInfo],
    delta_lf_grid: &[[i8; 4]],
) {
    if hdr.loop_filter_level[0] == 0 && hdr.loop_filter_level[1] == 0 {
        return;
    }
    let bd = seq.bit_depth;
    let mi_cols = hdr.mi_cols;
    let mi_rows = hdr.mi_rows;

    for plane in 0..seq.num_planes {
        let sx = if plane == 0 { 0 } else { seq.subsampling_x };
        let sy = if plane == 0 { 0 } else { seq.subsampling_y };
        let pw = (hdr.frame_width as usize).div_ceil(1 << sx);
        let ph = (hdr.frame_height as usize).div_ceil(1 << sy);
        let max_w = (mi_cols * 4) >> sx;
        let max_h = (mi_rows * 4) >> sy;
        let stride = strides[plane];
        let step_c = 1_usize << sx;
        let step_r = 1_usize << sy;
        // Pass 0: vertical edges (col = 4, 8, ...), Pass 1: horizontal edges (row = 4, 8, ...)
        for pass in 0..2_usize {
            if hdr.loop_filter_level[if plane == 0 { pass } else { plane + 1 }] == 0
                && !hdr.delta_lf_present
                && !hdr.segmentation_enabled
            {
                continue;
            }
            let buf = &mut planes[plane];
            if pass == 0 {
                // Vertical edges
                let mut r = 0_usize;
                while r < ph {
                    let row_mi = ((r << sy) >> 2) | usize::from(sy);
                    let mut c = 4_usize;
                    while c < pw {
                        let col_mi = ((c << sx) >> 2) | usize::from(sx);
                        if row_mi >= mi_rows || col_mi >= mi_cols || col_mi < step_c {
                            c += 4;
                            continue;
                        }
                        let cur = &mi_grid[row_mi * mi_cols + col_mi];
                        let prev = &mi_grid[row_mi * mi_cols + (col_mi - step_c)];
                        let cur_tx = if plane == 0 {
                            cur.tx_size
                        } else {
                            cur.lf_tx_size_uv
                        };
                        let prev_tx = if plane == 0 {
                            prev.tx_size
                        } else {
                            prev.lf_tx_size_uv
                        };
                        let is_edge = ((c) & (TX_WIDTH[cur_tx as usize].max(4) - 1)) == 0;
                        if !is_edge {
                            c += 4;
                            continue;
                        }
                        let plane_bsize = if plane == 0 {
                            cur.mi_size
                        } else {
                            crate::enums::get_plane_residual_size(
                                cur.mi_size,
                                plane,
                                seq.subsampling_x,
                                seq.subsampling_y,
                            )
                        };
                        let bw = if plane_bsize == crate::enums::BLOCK_INVALID {
                            4
                        } else {
                            crate::enums::get_block_width(plane_bsize)
                        };
                        let is_block_edge = (c % bw) == 0;
                        if !is_block_edge && cur.skip && cur.is_inter {
                            c += 4;
                            continue;
                        }
                        let level_cur = compute_lf_level(
                            hdr,
                            &delta_lf_grid[row_mi * mi_cols + col_mi],
                            usize::from(cur.segment_id),
                            cur.ref_frame[0],
                            cur.y_mode,
                            0,
                            plane,
                        );
                        let level_prev = compute_lf_level(
                            hdr,
                            &delta_lf_grid[row_mi * mi_cols + (col_mi - step_c)],
                            usize::from(prev.segment_id),
                            prev.ref_frame[0],
                            prev.y_mode,
                            0,
                            plane,
                        );
                        let level = if level_cur != 0 {
                            level_cur
                        } else {
                            level_prev
                        };
                        let min_tx = TX_WIDTH[cur_tx as usize].min(TX_WIDTH[prev_tx as usize]);
                        let flen = if plane > 0 {
                            if min_tx >= 8 { 6 } else { 4 }
                        } else if min_tx >= 16 {
                            14
                        } else if min_tx >= 8 {
                            8
                        } else {
                            4
                        };
                        let n_taps = match flen {
                            4 => 2,
                            6 => 3,
                            8 => 4,
                            _ => 7,
                        };
                        if level > 0 && c >= n_taps && c + n_taps <= max_w {
                            for dy in 0..4_usize.min(max_h - r) {
                                let row_off = (r + dy) * stride;
                                let mut p = [0_i32; 7];
                                let mut q = [0_i32; 7];
                                for k in 0..n_taps {
                                    p[k] = i32::from(buf[row_off + c - 1 - k]);
                                    q[k] = i32::from(buf[row_off + c + k]);
                                }
                                filter_edge_1d(
                                    &mut p,
                                    &mut q,
                                    flen,
                                    plane,
                                    level,
                                    hdr.loop_filter_sharpness,
                                    bd,
                                );
                                for k in 0..n_taps {
                                    buf[row_off + c - 1 - k] = p[k] as u16;
                                    buf[row_off + c + k] = q[k] as u16;
                                }
                            }
                        }
                        c += 4;
                    }
                    r += 4;
                }
            } else {
                // Horizontal edges
                let mut r = 4_usize;
                while r < ph {
                    let row_mi = ((r << sy) >> 2) | usize::from(sy);
                    let mut c = 0_usize;
                    while c < pw {
                        let col_mi = ((c << sx) >> 2) | usize::from(sx);
                        if row_mi >= mi_rows || col_mi >= mi_cols || row_mi < step_r {
                            c += 4;
                            continue;
                        }
                        let cur = &mi_grid[row_mi * mi_cols + col_mi];
                        let prev = &mi_grid[(row_mi - step_r) * mi_cols + col_mi];
                        let cur_tx = if plane == 0 {
                            cur.tx_size
                        } else {
                            cur.lf_tx_size_uv
                        };
                        let prev_tx = if plane == 0 {
                            prev.tx_size
                        } else {
                            prev.lf_tx_size_uv
                        };
                        let is_edge = (r & (TX_HEIGHT[cur_tx as usize].max(4) - 1)) == 0;
                        if !is_edge {
                            c += 4;
                            continue;
                        }
                        let plane_bsize = if plane == 0 {
                            cur.mi_size
                        } else {
                            crate::enums::get_plane_residual_size(
                                cur.mi_size,
                                plane,
                                seq.subsampling_x,
                                seq.subsampling_y,
                            )
                        };
                        let bh = if plane_bsize == crate::enums::BLOCK_INVALID {
                            4
                        } else {
                            crate::enums::get_block_height(plane_bsize)
                        };
                        let is_block_edge = (r % bh) == 0;
                        if !is_block_edge && cur.skip && cur.is_inter {
                            c += 4;
                            continue;
                        }
                        let level_cur = compute_lf_level(
                            hdr,
                            &delta_lf_grid[row_mi * mi_cols + col_mi],
                            usize::from(cur.segment_id),
                            cur.ref_frame[0],
                            cur.y_mode,
                            1,
                            plane,
                        );
                        let level_prev = compute_lf_level(
                            hdr,
                            &delta_lf_grid[(row_mi - step_r) * mi_cols + col_mi],
                            usize::from(prev.segment_id),
                            prev.ref_frame[0],
                            prev.y_mode,
                            1,
                            plane,
                        );
                        let level = if level_cur != 0 {
                            level_cur
                        } else {
                            level_prev
                        };
                        let min_tx = TX_HEIGHT[cur_tx as usize].min(TX_HEIGHT[prev_tx as usize]);
                        let flen = if plane > 0 {
                            if min_tx >= 8 { 6 } else { 4 }
                        } else if min_tx >= 16 {
                            14
                        } else if min_tx >= 8 {
                            8
                        } else {
                            4
                        };
                        let n_taps = match flen {
                            4 => 2,
                            6 => 3,
                            8 => 4,
                            _ => 7,
                        };
                        if level > 0 && r >= n_taps && r + n_taps <= max_h {
                            for dx in 0..4_usize.min(max_w - c) {
                                let mut p = [0_i32; 7];
                                let mut q = [0_i32; 7];
                                for k in 0..n_taps {
                                    p[k] = i32::from(buf[(r - 1 - k) * stride + c + dx]);
                                    q[k] = i32::from(buf[(r + k) * stride + c + dx]);
                                }
                                filter_edge_1d(
                                    &mut p,
                                    &mut q,
                                    flen,
                                    plane,
                                    level,
                                    hdr.loop_filter_sharpness,
                                    bd,
                                );
                                for k in 0..n_taps {
                                    buf[(r - 1 - k) * stride + c + dx] = p[k] as u16;
                                    buf[(r + k) * stride + c + dx] = q[k] as u16;
                                }
                            }
                        }
                        c += 4;
                    }
                    r += 4;
                }
            }
        }
    }
}

fn cdef_constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let damping_adj = (damping - i32::from(floor_log2_u32(threshold.unsigned_abs()))).max(0);
    let sign = if diff < 0 { -1 } else { 1 };
    sign * clip3_i32(threshold - (diff.abs() >> damping_adj), 0, diff.abs())
}

fn cdef_find_direction(
    plane: &[u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bit_depth: u8,
) -> (usize, i32) {
    let mut cost = [0_i64; 8];
    let mut partial = [[0_i32; 15]; 8];
    let mid = 128_i32;
    let shift = bit_depth - 8;
    for i in 0..8_usize {
        for j in 0..8_usize {
            let x = (i32::from(plane[(y0 + i) * stride + x0 + j]) >> shift) - mid;
            partial[0][i + j] += x;
            partial[1][i + (j >> 1)] += x;
            partial[2][i] += x;
            partial[3][3 + i - (j >> 1)] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - (i >> 1) + j] += x;
            partial[6][j] += x;
            partial[7][(i >> 1) + j] += x;
        }
    }
    for i in 0..8_usize {
        cost[2] += i64::from(partial[2][i] * partial[2][i]);
        cost[6] += i64::from(partial[6][i] * partial[6][i]);
    }
    cost[2] *= i64::from(DIV_TABLE[8]);
    cost[6] *= i64::from(DIV_TABLE[8]);
    for i in 0..7_usize {
        cost[0] +=
            i64::from(partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i])
                * i64::from(DIV_TABLE[i + 1]);
        cost[4] +=
            i64::from(partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i])
                * i64::from(DIV_TABLE[i + 1]);
    }
    cost[0] += i64::from(partial[0][7] * partial[0][7]) * i64::from(DIV_TABLE[8]);
    cost[4] += i64::from(partial[4][7] * partial[4][7]) * i64::from(DIV_TABLE[8]);
    for i in (1..8_usize).step_by(2) {
        for j in 0..5_usize {
            cost[i] += i64::from(partial[i][3 + j] * partial[i][3 + j]);
        }
        cost[i] *= i64::from(DIV_TABLE[8]);
        for j in 0..3_usize {
            cost[i] +=
                i64::from(partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j])
                    * i64::from(DIV_TABLE[2 * j + 2]);
        }
    }
    let mut best_dir = 0_usize;
    let mut best_cost = 0_i64;
    for (i, &c) in cost.iter().enumerate() {
        if c > best_cost {
            best_cost = c;
            best_dir = i;
        }
    }
    let diff = best_cost - cost[(best_dir + 4) & 7];
    #[allow(clippy::cast_possible_truncation, reason = "shifted variance fits i32")]
    let var = (diff >> 10) as i32;
    (best_dir, var)
}

/// Applies CDEF filtering to the frame (Section 7.15).
/// Returns `true` when `apply_cdef` will allocate a source copy of the planes.
pub(crate) fn cdef_needs_copy(hdr: &FrameHeader, seq: &SequenceHeader) -> bool {
    seq.enable_cdef
        && !hdr.coded_lossless
        && !hdr.allow_intrabc
        && (0..(1_usize << hdr.cdef_bits)).any(|i| {
            hdr.cdef_y_pri_strength[i] != 0
                || hdr.cdef_y_sec_strength[i] != 0
                || hdr.cdef_uv_pri_strength[i] != 0
                || hdr.cdef_uv_sec_strength[i] != 0
        })
}

pub(crate) fn apply_cdef(
    planes: &mut [Vec<u16>; 3],
    strides: [usize; 3],
    hdr: &FrameHeader,
    seq: &SequenceHeader,
    mi_grid: &[MiInfo],
) -> Result<()> {
    if !cdef_needs_copy(hdr, seq) {
        return Ok(());
    }
    let bd = seq.bit_depth;
    let shift = bd - 8;
    let src_copy = try_clone_planes(planes)?;
    let mi_cols = hdr.mi_cols;
    let mi_rows = hdr.mi_rows;

    let mut r_mi = 0_usize;
    while r_mi < mi_rows {
        let mut c_mi = 0_usize;
        while c_mi < mi_cols {
            let base_r = r_mi & !15;
            let base_c = c_mi & !15;
            let cdef_idx = mi_grid[base_r * mi_cols + base_c].cdef_idx;
            if cdef_idx < 0 {
                c_mi += 2;
                continue;
            }
            let skip = mi_grid[r_mi * mi_cols + c_mi].skip
                && mi_grid[r_mi * mi_cols + (c_mi + 1).min(mi_cols - 1)].skip
                && mi_grid[(r_mi + 1).min(mi_rows - 1) * mi_cols + c_mi].skip
                && mi_grid[(r_mi + 1).min(mi_rows - 1) * mi_cols + (c_mi + 1).min(mi_cols - 1)]
                    .skip;
            if skip {
                c_mi += 2;
                continue;
            }
            #[allow(clippy::cast_sign_loss, reason = "checked >= 0")]
            let idx = cdef_idx as usize;
            let y_x0 = c_mi * 4;
            let y_y0 = r_mi * 4;
            let (dir, var) = cdef_find_direction(&src_copy[0], strides[0], y_x0, y_y0, bd);
            for plane in 0..seq.num_planes {
                let sx = if plane == 0 { 0 } else { seq.subsampling_x };
                let sy = if plane == 0 { 0 } else { seq.subsampling_y };
                let (pri_raw, sec_raw) = if plane == 0 {
                    (hdr.cdef_y_pri_strength[idx], hdr.cdef_y_sec_strength[idx])
                } else {
                    (hdr.cdef_uv_pri_strength[idx], hdr.cdef_uv_sec_strength[idx])
                };
                if pri_raw == 0 && sec_raw == 0 {
                    continue;
                }
                let mut pri = i32::from(pri_raw) << shift;
                let sec = i32::from(sec_raw) << shift;
                let pdir = if plane == 0 {
                    let initial_dir = if pri == 0 { 0 } else { dir };
                    let var_str = if var >> 6 != 0 {
                        (floor_log2_u32((var >> 6).unsigned_abs()).min(12)) as i32
                    } else {
                        0
                    };
                    pri = if var != 0 {
                        (pri * (4 + var_str) + 8) >> 4
                    } else {
                        0
                    };
                    initial_dir
                } else if pri == 0 {
                    0
                } else {
                    usize::from(CDEF_UV_DIR[usize::from(sx)][usize::from(sy)][dir])
                };
                let damping = i32::from(hdr.cdef_damping) + i32::from(shift) - i32::from(plane > 0);
                let pw = (hdr.mi_cols * 4) >> sx;
                let ph = (hdr.mi_rows * 4) >> sy;
                let w = 8_usize >> sx;
                let h = 8_usize >> sy;
                let x0 = c_mi * (4 >> sx);
                let y0 = r_mi * (4 >> sy);
                let stride = strides[plane];
                let pri_idx = ((pri >> shift) & 1) as usize;
                for i in 0..h.min(ph.saturating_sub(y0)) {
                    for j in 0..w.min(pw.saturating_sub(x0)) {
                        let px = i32::from(src_copy[plane][(y0 + i) * stride + x0 + j]);
                        let mut sum = 0_i32;
                        let mut max_v = px;
                        let mut min_v = px;
                        for k in 0..2_usize {
                            for sign in [-1_isize, 1_isize] {
                                let dy = sign * isize::from(CDEF_DIRECTIONS[pdir][k][0]);
                                let dx = sign * isize::from(CDEF_DIRECTIONS[pdir][k][1]);
                                let yy = (y0 + i) as isize + dy;
                                let xx = (x0 + j) as isize + dx;
                                if yy >= 0 && xx >= 0 && (yy as usize) < ph && (xx as usize) < pw {
                                    let p = i32::from(
                                        src_copy[plane][yy as usize * stride + xx as usize],
                                    );
                                    sum += i32::from(CDEF_PRI_TAPS[pri_idx][k])
                                        * cdef_constrain(p - px, pri, damping);
                                    max_v = max_v.max(p);
                                    min_v = min_v.min(p);
                                }
                                let p2 = (pdir + 2) & 7;
                                let p3 = (pdir + 6) & 7;
                                for sd in [p2, p3] {
                                    let sy2 = (y0 + i) as isize
                                        + sign * isize::from(CDEF_DIRECTIONS[sd][k][0]);
                                    let sx2 = (x0 + j) as isize
                                        + sign * isize::from(CDEF_DIRECTIONS[sd][k][1]);
                                    if sy2 >= 0
                                        && sx2 >= 0
                                        && (sy2 as usize) < ph
                                        && (sx2 as usize) < pw
                                    {
                                        let p = i32::from(
                                            src_copy[plane][sy2 as usize * stride + sx2 as usize],
                                        );
                                        sum += i32::from(CDEF_SEC_TAPS[pri_idx][k])
                                            * cdef_constrain(p - px, sec, damping);
                                        max_v = max_v.max(p);
                                        min_v = min_v.min(p);
                                    }
                                }
                            }
                        }
                        let out =
                            clip3_i32(px + ((8 + sum - i32::from(sum < 0)) >> 4), min_v, max_v);
                        #[allow(
                            clippy::cast_sign_loss,
                            clippy::cast_possible_truncation,
                            reason = "clamped"
                        )]
                        {
                            planes[plane][(y0 + i) * stride + x0 + j] = out as u16;
                        }
                    }
                }
            }
            c_mi += 2;
        }
        r_mi += 2;
    }
    Ok(())
}

/// Applies horizontal superres upsampling (Section 7.16).
pub(crate) fn apply_superres(
    src: &[u16],
    src_stride: usize,
    src_w: usize,
    src_h: usize,
    max_x: usize,
    dst: &mut [u16],
    dst_stride: usize,
    dst_w: usize,
    denom: u32,
    bit_depth: u8,
) {
    if dst_w == src_w || denom == SUPERRES_NUM {
        for r in 0..src_h {
            dst[r * dst_stride..r * dst_stride + src_w]
                .copy_from_slice(&src[r * src_stride..r * src_stride + src_w]);
        }
        return;
    }
    let down = src_w as i64;
    let up = dst_w as i64;
    let step_x = ((down << 14) + (up / 2)) / up;
    let err = up * step_x - (down << 14);
    let initial_subpel_x = ((-(up - down) << 13) + (up / 2)) / up + (1 << 7) - (err / 2);
    let initial_subpel_x = initial_subpel_x & ((1 << 14) - 1);
    let max_x = max_x.min(src_stride.saturating_sub(1)) as i64;
    for r in 0..src_h {
        let row = &src[r * src_stride..];
        let mut x = -(1_i64 << 14) + initial_subpel_x;
        for c in 0..dst_w {
            let phase = ((x & ((1 << 14) - 1)) >> 8) as usize;
            let xi = x >> 14;
            let mut sum = 0_i32;
            for k in 0..8_usize {
                let sx = (xi + k as i64 - 3).clamp(0, max_x) as usize;
                sum += i32::from(UPSCALE_FILTER[phase][k]) * i32::from(row[sx]);
            }
            dst[r * dst_stride + c] = clip1(round2_i32(sum, 7), bit_depth);
            x += step_x;
        }
    }
}

/// Applies Loop Restoration (Wiener 7-tap & SGR) across all planes (Section 7.17).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "AV1 Section 7.17 Wiener and SGR loop restoration"
)]
pub(crate) fn apply_loop_restoration(
    planes: &mut [Vec<u16>; 3],
    pre_cdef: &[Vec<u16>; 3],
    strides: [usize; 3],
    hdr: &FrameHeader,
    seq: &SequenceHeader,
    lr_units: &[Vec<RestorationUnit>; 3],
    lr_cols: [usize; 3],
    lr_rows: [usize; 3],
) -> Result<()> {
    if !hdr.uses_lr || hdr.all_lossless || hdr.allow_intrabc {
        return Ok(());
    }
    let bd = seq.bit_depth;
    let cdef_copy = try_clone_planes(planes)?;
    for plane in 0..seq.num_planes {
        if hdr.frame_restoration_type[plane] == 0 {
            continue;
        }
        let sx = if plane == 0 { 0 } else { seq.subsampling_x };
        let sy = if plane == 0 { 0 } else { seq.subsampling_y };
        let pw = (hdr.upscaled_width as usize).div_ceil(1 << sx);
        let ph = (hdr.frame_height as usize).div_ceil(1 << sy);
        let stride = strides[plane];
        let unit_size = hdr.loop_restoration_size[plane];
        let src_cdef = &cdef_copy[plane];
        let src_pre = &pre_cdef[plane];
        let dst = &mut planes[plane];
        let frame_h = hdr.frame_height as usize;

        // Iterate in AV1 restoration stripes: [-8..56), [56..120), [120..184), ... in luma px.
        let mut stripe_num = 0_isize;
        loop {
            let luma_s_start = (-8 + stripe_num * 64).max(0) as usize;
            if luma_s_start >= frame_h {
                break;
            }
            let raw_start = -8 + stripe_num * 64;
            let stripe_y0 = (raw_start >> sy).max(0) as usize;
            let stripe_y1 = (((raw_start + 64) >> sy).max(0) as usize).min(ph);
            let stripe_start_i = raw_start >> sy;
            let stripe_end_i = stripe_start_i + (64_isize >> sy) - 1;
            stripe_num += 1;
            if stripe_y1 <= stripe_y0 {
                continue;
            }
            let get_src = |xx: isize, yy: isize| -> u16 {
                let cx = xx.clamp(0, (pw - 1) as isize) as usize;
                let cy = yy.clamp(0, (ph - 1) as isize);
                if cy < stripe_start_i {
                    let sy2 = cy.max(stripe_start_i - 2).clamp(0, (ph - 1) as isize) as usize;
                    src_pre[sy2 * stride + cx]
                } else if cy > stripe_end_i {
                    let sy2 = cy.min(stripe_end_i + 2).clamp(0, (ph - 1) as isize) as usize;
                    src_pre[sy2 * stride + cx]
                } else {
                    src_cdef[cy as usize * stride + cx]
                }
            };

            let mut y = stripe_y0;
            while y < stripe_y1 {
                let luma_y = y << sy;
                let ur = (((luma_y + 8) >> sy) / unit_size).min(lr_rows[plane] - 1);
                let next_switch = (ur + 1) * unit_size;
                let switch_y = next_switch.saturating_sub(8 >> sy);
                let seg_y1 = if ur + 1 == lr_rows[plane] {
                    stripe_y1
                } else {
                    switch_y.max(y + 1).min(stripe_y1)
                };
                let h = seg_y1 - y;
                for uc in 0..lr_cols[plane] {
                    let x0 = uc * unit_size;
                    let x1 = if uc + 1 == lr_cols[plane] {
                        pw
                    } else {
                        (x0 + unit_size).min(pw)
                    };
                    let w = x1.saturating_sub(x0);
                    if w == 0 {
                        continue;
                    }
                    let unit = lr_units[plane][ur * lr_cols[plane] + uc];
                    match unit.rtype {
                        RESTORE_WIENER => {
                            let fh = [
                                unit.wiener_h[0],
                                unit.wiener_h[1],
                                unit.wiener_h[2],
                                128 - 2 * (unit.wiener_h[0] + unit.wiener_h[1] + unit.wiener_h[2]),
                                unit.wiener_h[2],
                                unit.wiener_h[1],
                                unit.wiener_h[0],
                            ];
                            let fv = [
                                unit.wiener_v[0],
                                unit.wiener_v[1],
                                unit.wiener_v[2],
                                128 - 2 * (unit.wiener_v[0] + unit.wiener_v[1] + unit.wiener_v[2]),
                                unit.wiener_v[2],
                                unit.wiener_v[1],
                                unit.wiener_v[0],
                            ];
                            let inter_r0 = if bd == 12 { 5_u8 } else { 3_u8 };
                            let inter_r1 = if bd == 12 { 9_u8 } else { 11_u8 };
                            let offset = 1_i32 << (bd + WIENER_COEFF_BITS as u8 - inter_r0 - 1);
                            let limit =
                                (1_i32 << (bd + 1 + WIENER_COEFF_BITS as u8 - inter_r0)) - 1;
                            let inter_len = (h + 6)
                                .checked_mul(w)
                                .ok_or_else(|| Error::limit("wiener scratch overflow"))?;
                            let mut inter = try_i32_zeroed(inter_len)?;
                            for i in 0..(h + 6) {
                                let yy = y as isize + i as isize - 3;
                                for j in 0..w {
                                    let mut s = 0_i32;
                                    for t in 0..7_usize {
                                        let xx = x0 as isize + j as isize + t as isize - 3;
                                        s += fh[t] * i32::from(get_src(xx, yy));
                                    }
                                    inter[i * w + j] =
                                        clip3_i32(round2_i32(s, inter_r0), -offset, limit - offset);
                                }
                            }
                            for i in 0..h {
                                for j in 0..w {
                                    let mut s = 0_i32;
                                    for t in 0..7_usize {
                                        s += fv[t] * inter[(i + t) * w + j];
                                    }
                                    dst[(y + i) * stride + x0 + j] =
                                        clip1(round2_i32(s, inter_r1), bd);
                                }
                            }
                        }
                        RESTORE_SGRPROJ => {
                            let f0 = box_filter(
                                &get_src,
                                src_cdef,
                                stride,
                                x0,
                                y,
                                w,
                                h,
                                unit.sgr_set,
                                0,
                                bd,
                            )?;
                            let f1 = box_filter(
                                &get_src,
                                src_cdef,
                                stride,
                                x0,
                                y,
                                w,
                                h,
                                unit.sgr_set,
                                1,
                                bd,
                            )?;
                            let w0 = unit.sgr_xqd[0];
                            let w1 = unit.sgr_xqd[1];
                            let w2 = (1_i32 << SGRPROJ_PRJ_BITS) - w0 - w1;
                            let r0 = SGR_PARAMS[unit.sgr_set][0];
                            let r1 = SGR_PARAMS[unit.sgr_set][2];
                            for i in 0..h {
                                for j in 0..w {
                                    let u = i32::from(src_cdef[(y + i) * stride + x0 + j])
                                        << SGRPROJ_RST_BITS;
                                    let p0 = if r0 != 0 { f0[i * w + j] } else { u };
                                    let p1 = if r1 != 0 { f1[i * w + j] } else { u };
                                    let v = w1 * u + w0 * p0 + w2 * p1;
                                    let out = round2_i64(
                                        i64::from(v),
                                        (SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS) as u8,
                                    );
                                    #[allow(
                                        clippy::cast_possible_truncation,
                                        reason = "clip1 takes i32"
                                    )]
                                    {
                                        dst[(y + i) * stride + x0 + j] = clip1(out as i32, bd);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                y = seg_y1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "AV1 Section 7.17.5 box filter")]
fn box_filter<F: Fn(isize, isize) -> u16>(
    get_src: &F,
    src_cdef: &[u16],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    set: usize,
    pass: usize,
    bd: u8,
) -> Result<Vec<i32>> {
    let r = SGR_PARAMS[set][pass * 2] as usize;
    let eps = SGR_PARAMS[set][pass * 2 + 1];
    if r == 0 {
        return Ok(Vec::new());
    }
    let n = ((2 * r + 1) * (2 * r + 1)) as i64;
    let n2e = n * n * i64::from(eps);
    let s = ((1_i64 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
    let one_over_n = ((1_i64 << SGRPROJ_RECIP_BITS) + n / 2) / n;
    let bw = w + 2;
    let bh = h + 2;
    let ab_len = bh
        .checked_mul(bw)
        .ok_or_else(|| Error::limit("SGR box filter scratch overflow"))?;
    let mut a_arr = try_i32_zeroed(ab_len)?;
    let mut b_arr = try_i32_zeroed(ab_len)?;
    let bd_shift = bd - 8;
    for i in 0..bh {
        let iy = y0 as isize + i as isize - 1;
        if pass == 0 && (iy & 1) == 0 {
            continue;
        }
        for j in 0..bw {
            let ix = x0 as isize + j as isize - 1;
            let mut a = 0_i64;
            let mut b = 0_i64;
            for dy in -(r as isize)..=(r as isize) {
                for dx in -(r as isize)..=(r as isize) {
                    let c = i64::from(get_src(ix + dx, iy + dy));
                    a += c * c;
                    b += c;
                }
            }
            let a_s = round2_i64(a, 2 * bd_shift);
            let d_s = round2_i64(b, bd_shift);
            let p = (a_s * n - d_s * d_s).max(0);
            let z = round2_i64(p * s, SGRPROJ_MTABLE_BITS);
            let a2 = if z >= 255 {
                256_i64
            } else if z == 0 {
                1_i64
            } else {
                ((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1)
            };
            let b2 = ((1_i64 << SGRPROJ_SGR_BITS) - a2) * b * one_over_n;
            #[allow(clippy::cast_possible_truncation, reason = "SGR coefficients fit i32")]
            {
                a_arr[i * bw + j] = a2 as i32;
                b_arr[i * bw + j] = round2_i64(b2, SGRPROJ_RECIP_BITS as u8) as i32;
            }
        }
    }
    let out_len = h
        .checked_mul(w)
        .ok_or_else(|| Error::limit("SGR box filter output overflow"))?;
    let mut out = try_i32_zeroed(out_len)?;
    for i in 0..h {
        let abs_y = y0 + i;
        let shift = if pass == 0 && (abs_y & 1) != 0 {
            4_u8
        } else {
            5_u8
        };
        for j in 0..w {
            let mut a = 0_i64;
            let mut b = 0_i64;
            for dy in 0..3_usize {
                let yy = abs_y as isize + dy as isize - 1;
                for dx in 0..3_usize {
                    let weight = if pass == 0 {
                        if (yy & 1) != 0 {
                            if dx == 1 { 6_i64 } else { 5_i64 }
                        } else {
                            0
                        }
                    } else if dx == 1 || dy == 1 {
                        4_i64
                    } else {
                        3_i64
                    };
                    if weight != 0 {
                        a += weight * i64::from(a_arr[(i + dy) * bw + (j + dx)]);
                        b += weight * i64::from(b_arr[(i + dy) * bw + (j + dx)]);
                    }
                }
            }
            let v = a * i64::from(src_cdef[(y0 + i) * stride + x0 + j]) + b;
            #[allow(clippy::cast_possible_truncation, reason = "filtered sample fits i32")]
            {
                out[i * w + j] =
                    round2_i64(v, SGRPROJ_SGR_BITS as u8 + shift - SGRPROJ_RST_BITS as u8) as i32;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_narrow4_clamps_before_shift() {
        let mut p = [100_i32, 100];
        let mut q = [143_i32, 143];
        filter_narrow4(&mut p, &mut q, false, 8);
        assert_eq!((p[0], q[0]), (115, 128));
    }
}
