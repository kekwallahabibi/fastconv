//! Single-reference (`LAST_FRAME`) inter prediction, normative AV1 MV stack
//! construction (Spec §7.10.2), MV entropy coding (Spec §5.11.33), and fast
//! integer + half-pel diamond motion search.

use crate::cdf::CdfContext;
use crate::ec::EcWriter;
use crate::intra::block_sad;
use crate::tables::{SUBPEL_FILTER_REGULAR, SUBPEL_FILTER_REGULAR_SMALL};
use crate::tx::round2;

/// AV1 reference frame constants.
pub(crate) const INTRA_FRAME: u8 = 0;
pub(crate) const LAST_FRAME: u8 = 1;

/// AV1 inter mode constants (matches spec values).
pub(crate) const NEARESTMV: u8 = 14;
pub(crate) const NEARMV: u8 = 15;
pub(crate) const GLOBALMV: u8 = 16;
pub(crate) const NEWMV: u8 = 17;

/// Motion vector in 1/8-pel luma units (`[row, col]`).
pub(crate) type Mv = [i16; 2];

const REF_CAT_LEVEL: u32 = 640;
const MV_BORDER: i32 = 128; // 16 luma pixels (4 MI) in 1/8-pel units, per Spec clamp_mv

/// Per-block mode grid storing metadata across a tile/frame for MV & mode context.
#[derive(Clone)]
pub(crate) struct MiGrid {
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) y_mode: Vec<u8>,
    pub(crate) skip: Vec<u8>,
    pub(crate) ref_frame: Vec<u8>,
    pub(crate) mi_size_log2: Vec<u8>, // log2 of square block size in 4x4 MI units (0=4, 1=8, 2=16, 3=32, 4=64)
    pub(crate) mv: Vec<Mv>,
    pub(crate) decoded: Vec<bool>,
}

impl MiGrid {
    pub(crate) fn new_fallible(cols: usize, rows: usize) -> Option<Self> {
        let len = cols.checked_mul(rows)?;
        let mut y_mode = Vec::new();
        y_mode.try_reserve_exact(len).ok()?;
        y_mode.resize(len, 0);
        let mut skip = Vec::new();
        skip.try_reserve_exact(len).ok()?;
        skip.resize(len, 0);
        let mut ref_frame = Vec::new();
        ref_frame.try_reserve_exact(len).ok()?;
        ref_frame.resize(len, INTRA_FRAME);
        let mut mi_size_log2 = Vec::new();
        mi_size_log2.try_reserve_exact(len).ok()?;
        mi_size_log2.resize(len, 0);
        let mut mv = Vec::new();
        mv.try_reserve_exact(len).ok()?;
        mv.resize(len, [0, 0]);
        let mut decoded = Vec::new();
        decoded.try_reserve_exact(len).ok()?;
        decoded.resize(len, false);
        Some(Self {
            cols,
            rows,
            y_mode,
            skip,
            ref_frame,
            mi_size_log2,
            mv,
            decoded,
        })
    }

    #[inline]
    pub(crate) fn idx(&self, r: usize, c: usize) -> usize {
        r * self.cols + c
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_block(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        b4: usize,
        size_log2: u8,
        y_mode: u8,
        skip: u8,
        ref_frame: u8,
        mv: Mv,
    ) {
        for r in mi_row..(mi_row + b4).min(self.rows) {
            for c in mi_col..(mi_col + b4).min(self.cols) {
                let i = self.idx(r, c);
                self.y_mode[i] = y_mode;
                self.skip[i] = skip;
                self.ref_frame[i] = ref_frame;
                self.mi_size_log2[i] = size_log2;
                self.mv[i] = mv;
                self.decoded[i] = true;
            }
        }
    }
}

/// Output of AV1 Spec §7.10.2 `find_mv_stack(isCompound = 0)` for `LAST_FRAME`.
pub(crate) struct MvStack {
    pub(crate) stack: [Mv; 8],
    pub(crate) num_found: usize,
    pub(crate) new_mv_ctx: usize,
    pub(crate) zero_mv_ctx: usize,
    pub(crate) ref_mv_ctx: usize,
    pub(crate) drl_ctx: [usize; 8],
}

fn lower_mv_precision(mv: &mut Mv) {
    // allow_high_precision_mv = 0, force_integer_mv = 0 => clear LSB toward 0.
    for comp in mv.iter_mut() {
        if (*comp & 1) != 0 {
            if *comp > 0 {
                *comp -= 1;
            } else {
                *comp += 1;
            }
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "MI coordinates are bounded by MAX_FRAME_DIM / 4 (4096)"
)]
fn clamp_mv(mv: Mv, mi_row: usize, mi_col: usize, b4: usize, mi_rows: usize, mi_cols: usize) -> Mv {
    let bw = (b4 * 4) as i32;
    let bh = (b4 * 4) as i32;
    let border_y = MV_BORDER + bh * 8;
    let border_x = MV_BORDER + bw * 8;
    let top_edge = -(((mi_row * 4) as i32) * 8);
    let bottom_edge = (((mi_rows as i32 - b4 as i32 - mi_row as i32) * 4) * 8).max(0);
    let left_edge = -(((mi_col * 4) as i32) * 8);
    let right_edge = (((mi_cols as i32 - b4 as i32 - mi_col as i32) * 4) * 8).max(0);
    #[allow(clippy::cast_possible_truncation)]
    [
        i32::from(mv[0]).clamp(top_edge - border_y, bottom_edge + border_y) as i16,
        i32::from(mv[1]).clamp(left_edge - border_x, right_edge + border_x) as i16,
    ]
}

fn is_inside_tile(
    r: isize,
    c: isize,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
) -> bool {
    if let (Ok(ru), Ok(cu)) = (usize::try_from(r), usize::try_from(c)) {
        ru >= row_start && ru < row_end && cu >= col_start && cu < col_end
    } else {
        false
    }
}

fn search_stack(
    grid: &MiGrid,
    mv_row: usize,
    mv_col: usize,
    weight: u32,
    stack: &mut [Mv; 8],
    weights: &mut [u32; 8],
    num_found: &mut usize,
) {
    let i = grid.idx(mv_row, mv_col);
    let mut cand = grid.mv[i];
    lower_mv_precision(&mut cand);
    for k in 0..*num_found {
        if stack[k] == cand {
            weights[k] += weight;
            return;
        }
    }
    if *num_found < 8 {
        stack[*num_found] = cand;
        weights[*num_found] = weight;
        *num_found += 1;
    }
}

fn sort_stack(stack: &mut [Mv; 8], weights: &mut [u32; 8], start: usize, mut end: usize) {
    while end > start {
        let mut new_end = start;
        for idx in (start + 1)..end {
            if weights[idx - 1] < weights[idx] {
                stack.swap(idx - 1, idx);
                weights.swap(idx - 1, idx);
                new_end = idx;
            }
        }
        end = new_end;
    }
}

/// Normative AV1 Spec §7.10.2 `find_mv_stack(isCompound = 0)` for `LAST_FRAME`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "AV1 Spec §7.10.2 MV stack scan over MI coordinates bounded by MAX_FRAME_DIM / 4"
)]
pub(crate) fn find_mv_stack(
    grid: &MiGrid,
    mi_row: usize,
    mi_col: usize,
    b4: usize,
    tile_r0: usize,
    tile_r1: usize,
    tile_c0: usize,
    tile_c1: usize,
    global_mi_row0: usize,
    global_mi_col0: usize,
    frame_mi_rows: usize,
    frame_mi_cols: usize,
) -> MvStack {
    let mut stack = [[0_i16; 2]; 8];
    let mut weights = [0_u32; 8];
    let mut num_found = 0_usize;
    let mut new_mv_count = 0_usize;
    let mut found_match = false;

    let add_ref = |r: usize,
                   c: usize,
                   w: u32,
                   stack: &mut [Mv; 8],
                   weights: &mut [u32; 8],
                   num_found: &mut usize,
                   new_mv_count: &mut usize,
                   found_match: &mut bool| {
        let i = grid.idx(r, c);
        if !grid.decoded[i] || grid.ref_frame[i] != LAST_FRAME {
            return;
        }
        *found_match = true;
        if grid.y_mode[i] == NEWMV {
            *new_mv_count += 1;
        }
        search_stack(grid, r, c, w, stack, weights, num_found);
    };

    let scan_row = |delta_row: isize,
                    stack: &mut [Mv; 8],
                    weights: &mut [u32; 8],
                    num_found: &mut usize,
                    new_mv_count: &mut usize,
                    found_match: &mut bool| {
        let end4 = b4.min(tile_c1 - mi_col).min(16);
        let mut dr = delta_row;
        let mut dc = 0_isize;
        let use_step16 = b4 >= 16;
        if dr.abs() > 1 {
            dr += (mi_row & 1) as isize;
            dc = 1 - (mi_col & 1) as isize;
        }
        let mut i = 0_usize;
        while i < end4 {
            let rr = mi_row as isize + dr;
            let cc = mi_col as isize + dc + i as isize;
            if !is_inside_tile(rr, cc, tile_r0, tile_r1, tile_c0, tile_c1) {
                break;
            }
            let r = rr as usize;
            let c = cc as usize;
            let gi = grid.idx(r, c);
            if !grid.decoded[gi] {
                break;
            }
            let mut len = b4.min(1_usize << grid.mi_size_log2[gi]);
            if dr.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            let weight = (len * 2) as u32;
            add_ref(
                r,
                c,
                weight,
                stack,
                weights,
                num_found,
                new_mv_count,
                found_match,
            );
            i += len;
        }
    };

    let scan_col = |delta_col: isize,
                    stack: &mut [Mv; 8],
                    weights: &mut [u32; 8],
                    num_found: &mut usize,
                    new_mv_count: &mut usize,
                    found_match: &mut bool| {
        let end4 = b4.min(tile_r1 - mi_row).min(16);
        let mut dr = 0_isize;
        let mut dc = delta_col;
        let use_step16 = b4 >= 16;
        if dc.abs() > 1 {
            dr = 1 - (mi_row & 1) as isize;
            dc += (mi_col & 1) as isize;
        }
        let mut i = 0_usize;
        while i < end4 {
            let rr = mi_row as isize + dr + i as isize;
            let cc = mi_col as isize + dc;
            if !is_inside_tile(rr, cc, tile_r0, tile_r1, tile_c0, tile_c1) {
                break;
            }
            let r = rr as usize;
            let c = cc as usize;
            let gi = grid.idx(r, c);
            if !grid.decoded[gi] {
                break;
            }
            let mut len = b4.min(1_usize << grid.mi_size_log2[gi]);
            if dc.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            let weight = (len * 2) as u32;
            add_ref(
                r,
                c,
                weight,
                stack,
                weights,
                num_found,
                new_mv_count,
                found_match,
            );
            i += len;
        }
    };

    let scan_point = |dr: isize,
                      dc: isize,
                      stack: &mut [Mv; 8],
                      weights: &mut [u32; 8],
                      num_found: &mut usize,
                      new_mv_count: &mut usize,
                      found_match: &mut bool| {
        let rr = mi_row as isize + dr;
        let cc = mi_col as isize + dc;
        if !is_inside_tile(rr, cc, tile_r0, tile_r1, tile_c0, tile_c1) {
            return;
        }
        let r = rr as usize;
        let c = cc as usize;
        if grid.decoded[grid.idx(r, c)] {
            add_ref(
                r,
                c,
                4,
                stack,
                weights,
                num_found,
                new_mv_count,
                found_match,
            );
        }
    };

    scan_row(
        -1,
        &mut stack,
        &mut weights,
        &mut num_found,
        &mut new_mv_count,
        &mut found_match,
    );
    let mut found_above = usize::from(found_match);
    found_match = false;

    scan_col(
        -1,
        &mut stack,
        &mut weights,
        &mut num_found,
        &mut new_mv_count,
        &mut found_match,
    );
    let mut found_left = usize::from(found_match);
    found_match = false;

    if b4 <= 16 {
        scan_point(
            -1,
            b4 as isize,
            &mut stack,
            &mut weights,
            &mut num_found,
            &mut new_mv_count,
            &mut found_match,
        );
        if found_match {
            found_above = 1;
        }
    }

    let close_matches = found_above + found_left;
    let num_nearest = num_found;
    let num_new = new_mv_count;
    for w in &mut weights[..num_nearest] {
        *w += REF_CAT_LEVEL;
    }

    found_match = false;
    scan_point(
        -1,
        -1,
        &mut stack,
        &mut weights,
        &mut num_found,
        &mut new_mv_count,
        &mut found_match,
    );
    if found_match {
        found_above = 1;
    }
    found_match = false;

    scan_row(
        -3,
        &mut stack,
        &mut weights,
        &mut num_found,
        &mut new_mv_count,
        &mut found_match,
    );
    if found_match {
        found_above = 1;
    }
    found_match = false;

    scan_col(
        -3,
        &mut stack,
        &mut weights,
        &mut num_found,
        &mut new_mv_count,
        &mut found_match,
    );
    if found_match {
        found_left = 1;
    }
    found_match = false;

    if b4 > 1 {
        scan_row(
            -5,
            &mut stack,
            &mut weights,
            &mut num_found,
            &mut new_mv_count,
            &mut found_match,
        );
        if found_match {
            found_above = 1;
        }
        found_match = false;

        scan_col(
            -5,
            &mut stack,
            &mut weights,
            &mut num_found,
            &mut new_mv_count,
            &mut found_match,
        );
        if found_match {
            found_left = 1;
        }
    }

    let total_matches = found_above + found_left;
    sort_stack(&mut stack, &mut weights, 0, num_nearest);
    sort_stack(&mut stack, &mut weights, num_nearest, num_found);

    // Extra search: since we only have LAST_FRAME and INTRA_FRAME, all matching
    // MVs were already considered in scan_row/scan_col. No duplicate extra MVs needed.

    let mut drl_ctx = [0_usize; 8];
    for idx in 0..num_found {
        let mut z = 0_usize;
        if idx + 1 < num_found {
            let w0 = weights[idx];
            let w1 = weights[idx + 1];
            if w0 >= REF_CAT_LEVEL {
                if w1 < REF_CAT_LEVEL {
                    z = 1;
                }
            } else {
                z = 2;
            }
        }
        drl_ctx[idx] = z;
    }

    for mv in &mut stack[..num_found] {
        *mv = clamp_mv(
            *mv,
            global_mi_row0 + mi_row,
            global_mi_col0 + mi_col,
            b4,
            frame_mi_rows,
            frame_mi_cols,
        );
    }

    let (new_mv_ctx, ref_mv_ctx) = match close_matches {
        0 => (total_matches.min(1), total_matches),
        1 => (3 - num_new.min(1), 2 + total_matches),
        _ => (5 - num_new.min(1), 5),
    };

    MvStack {
        stack,
        num_found,
        new_mv_ctx,
        zero_mv_ctx: 0,
        ref_mv_ctx,
        drl_ctx,
    }
}

/// Encodes `read_mv_component(comp)` inverse (Spec §5.11.34) with
/// `force_integer_mv = 0`, `allow_high_precision_mv = 0` (`mag` is even, `>= 2`).
fn write_mv_component(
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    disable_update: bool,
    comp: usize,
    diff: i16,
) {
    debug_assert!(diff != 0 && (diff & 1) == 0);
    let sign = diff < 0;
    ec.encode_symbol(usize::from(sign), &mut cdf.mv_sign[comp], disable_update);
    let mag = diff.unsigned_abs();
    let mag_m1 = mag - 1;
    // MV_CLASS_0 covers mag_m1 < 8 (i.e. mag in 2, 4, 6, 8) — wait:
    // class0_bit in 0..=1, fr in 0..=3, hp = 1 => (bit<<3)|(fr<<1)|1 in {1,3,5,7,9,11,13,15}
    // so class 0 covers mag_m1 < 16 (mag in 2..=16)!
    let mv_class: usize = if mag_m1 < 16 {
        0
    } else {
        let shift = u32::from(mag_m1 >> 4);
        ((u32::BITS - 1 - shift.leading_zeros()) + 1).min(10) as usize
    };
    ec.encode_symbol(mv_class, &mut cdf.mv_class[comp], disable_update);
    if mv_class == 0 {
        let bit = ((mag_m1 >> 3) & 1) as usize;
        let fr = ((mag_m1 >> 1) & 3) as usize;
        ec.encode_symbol(bit, &mut cdf.mv_class0_bit[comp], disable_update);
        ec.encode_symbol(fr, &mut cdf.mv_class0_fr[comp][bit], disable_update);
    } else {
        let d_full = mag_m1 - (16_u16 << (mv_class - 1));
        let d = d_full >> 3;
        let fr = ((d_full >> 1) & 3) as usize;
        for (i, slot) in cdf.mv_bit[comp].iter_mut().take(mv_class).enumerate() {
            let b = ((d >> i) & 1) as usize;
            ec.encode_symbol(b, slot, disable_update);
        }
        ec.encode_symbol(fr, &mut cdf.mv_fr[comp], disable_update);
    }
}

/// Encodes `read_mv()` inverse (Spec §5.11.33).
pub(crate) fn write_mv_diff(
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    disable_update: bool,
    diff: Mv,
) {
    let joint = match (diff[0] != 0, diff[1] != 0) {
        (false, false) => 0,
        (false, true) => 1,
        (true, false) => 2,
        (true, true) => 3,
    };
    ec.encode_symbol(joint, &mut cdf.mv_joint, disable_update);
    if diff[0] != 0 {
        write_mv_component(ec, cdf, disable_update, 0, diff[0]);
    }
    if diff[1] != 0 {
        write_mv_component(ec, cdf, disable_update, 1, diff[1]);
    }
}

/// Normative AV1 Spec §7.11.3.4 8-tap separable regular inter predictor (8-bit).
/// `mv` is in 1/8-pel luma units (`[row, col]`).
/// `horiz` is reusable horizontal-pass scratch storage (length `>= (dim + 7) * dim`).
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "AV1 Spec §7.11.3.4 8-tap subpel coordinates bounded by MAX_FRAME_DIM"
)]
pub(crate) fn predict_inter(
    ref_plane: &[u8],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    x: usize,
    y: usize,
    dim: usize,
    mv: Mv,
    sub_shift: u32, // 0 for luma / 4:4:4 chroma, 1 for 4:2:0 chroma
    horiz: &mut [i32],
    pred: &mut [u8],
) {
    // Convert 1/8-pel luma MV to 1/16-pel index in `SUBPEL_FILTER_REGULAR`.
    let mv_y_16 = i32::from(mv[0]) << (1 - sub_shift);
    let mv_x_16 = i32::from(mv[1]) << (1 - sub_shift);
    let int_dy = mv_y_16.div_euclid(16);
    let int_dx = mv_x_16.div_euclid(16);
    let sub_y = mv_y_16.rem_euclid(16) as usize;
    let sub_x = mv_x_16.rem_euclid(16) as usize;
    let max_x = ref_w.saturating_sub(1) as isize;
    let max_y = ref_h.saturating_sub(1) as isize;

    if sub_x == 0 && sub_y == 0 {
        for r in 0..dim {
            let ry = (y as isize + int_dy as isize + r as isize).clamp(0, max_y) as usize;
            let row = &ref_plane[ry * ref_stride..];
            for c in 0..dim {
                let rx = (x as isize + int_dx as isize + c as isize).clamp(0, max_x) as usize;
                pred[r * dim + c] = row[rx];
            }
        }
        return;
    }

    // Spec §7.11.3.4: prediction dimensions <= 4 use filter set 4, not the
    // regular set (per-axis in the spec; fc blocks are square so dim covers both).
    let table = if dim <= 4 {
        &SUBPEL_FILTER_REGULAR_SMALL
    } else {
        &SUBPEL_FILTER_REGULAR
    };
    let fx = &table[sub_x];
    let fy = &table[sub_y];
    let ext_h = dim + 7;
    for r in 0..ext_h {
        let ry = (y as isize + int_dy as isize + r as isize - 3).clamp(0, max_y) as usize;
        let row = &ref_plane[ry * ref_stride..];
        for c in 0..dim {
            let sum: i32 = if sub_x == 0 {
                let rx = (x as isize + int_dx as isize + c as isize).clamp(0, max_x) as usize;
                i32::from(row[rx]) * 16
            } else {
                let mut acc = 0_i32;
                for (t, &tap) in fx.iter().enumerate() {
                    let rx = (x as isize + int_dx as isize + c as isize + t as isize - 3)
                        .clamp(0, max_x) as usize;
                    acc += i32::from(row[rx]) * tap;
                }
                #[allow(clippy::cast_possible_truncation)]
                let rounded = round2(i64::from(acc), 3) as i32;
                rounded
            };
            horiz[r * dim + c] = sum;
        }
    }
    for r in 0..dim {
        for c in 0..dim {
            let val = if sub_y == 0 {
                round2(i64::from(horiz[(r + 3) * dim + c]), 4)
            } else {
                let mut acc = 0_i64;
                for (t, &tap) in fy.iter().enumerate() {
                    acc += i64::from(horiz[(r + t) * dim + c]) * i64::from(tap);
                }
                round2(acc, 11)
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                pred[r * dim + c] = val.clamp(0, 255) as u8;
            }
        }
    }
}

/// Fast full-pel diamond search followed by half-pel refinement (`1/2`-pel = `4`
/// in 1/8-pel units; guaranteed even for `allow_high_precision_mv = 0`).
#[allow(
    clippy::too_many_arguments,
    reason = "motion search takes source/ref geometry, MV predictor, and reusable scratch buffers"
)]
pub(crate) fn search_mv(
    src_y: &[u8],
    src_stride: usize,
    ref_y: &[u8],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    x: usize,
    y: usize,
    dim: usize,
    pred_mv: Mv,
    search_range_pel: i16,
    horiz_buf: &mut [i32],
    pred_buf: &mut [u8],
) -> (Mv, u64) {
    let mut best_mv: Mv = [0, 0];
    predict_inter(
        ref_y, ref_stride, ref_w, ref_h, x, y, dim, best_mv, 0, horiz_buf, pred_buf,
    );
    let mut best_cost = block_sad(&src_y[y * src_stride + x..], src_stride, pred_buf, dim);

    let mv_cost = |mv: Mv| -> u64 {
        let dy = i32::from(mv[0] - pred_mv[0]).unsigned_abs();
        let dx = i32::from(mv[1] - pred_mv[1]).unsigned_abs();
        u64::from(dy + dx) * 2
    };

    // Seed with pred_mv rounded to integer pel if non-zero.
    let seed: Mv = [(pred_mv[0] / 8) * 8, (pred_mv[1] / 8) * 8];
    if seed != [0, 0] {
        predict_inter(
            ref_y, ref_stride, ref_w, ref_h, x, y, dim, seed, 0, horiz_buf, pred_buf,
        );
        let c = block_sad(&src_y[y * src_stride + x..], src_stride, pred_buf, dim) + mv_cost(seed);
        if c < best_cost {
            best_cost = c;
            best_mv = seed;
        }
    }

    let max_q = search_range_pel.saturating_mul(8);
    let mut cur = best_mv;
    for step in [32_i16, 16, 8] {
        if step > max_q {
            continue;
        }
        loop {
            let mut improved = false;
            for &[dy, dx] in &[[-step, 0], [step, 0], [0, -step], [0, step]] {
                let cand: Mv = [
                    cur[0].saturating_add(dy).clamp(-max_q, max_q),
                    cur[1].saturating_add(dx).clamp(-max_q, max_q),
                ];
                if cand == cur {
                    continue;
                }
                predict_inter(
                    ref_y, ref_stride, ref_w, ref_h, x, y, dim, cand, 0, horiz_buf, pred_buf,
                );
                let c = block_sad(&src_y[y * src_stride + x..], src_stride, pred_buf, dim)
                    + mv_cost(cand);
                if c < best_cost {
                    best_cost = c;
                    best_mv = cand;
                    improved = true;
                }
            }
            cur = best_mv;
            if !improved {
                break;
            }
        }
    }

    // Half-pel refinement (4 units = 0.5 pel, always legal with allow_high_precision_mv = 0).
    let base = best_mv;
    for &[dy, dx] in &[[-4_i16, 0], [4, 0], [0, -4], [0, 4]] {
        let cand: Mv = [
            base[0].saturating_add(dy).clamp(-max_q, max_q),
            base[1].saturating_add(dx).clamp(-max_q, max_q),
        ];
        predict_inter(
            ref_y, ref_stride, ref_w, ref_h, x, y, dim, cand, 0, horiz_buf, pred_buf,
        );
        let c = block_sad(&src_y[y * src_stride + x..], src_stride, pred_buf, dim) + mv_cost(cand);
        if c < best_cost {
            best_cost = c;
            best_mv = cand;
        }
    }

    (best_mv, best_cost)
}
