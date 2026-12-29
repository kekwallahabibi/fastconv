//! AV1 Section 7.11.3 inter prediction: MV scaling, subpixel 8-tap/4-tap/bilinear
//! convolution, affine warp prediction, compound weighting (average, distance,
//! wedge, diffwtd), inter-intra blending, and OBMC.

use crate::bits::{clip1, clip3_i32, round2_i32, round2_i64, round2_signed_i64};
use crate::enums::{
    BLOCK_8X8, COMPOUND_AVERAGE, COMPOUND_DISTANCE, EIGHTTAP, EIGHTTAP_SHARP, EIGHTTAP_SMOOTH,
    II_DC_PRED, II_H_PRED, II_SMOOTH_PRED, II_V_PRED, INTRA_FRAME, LAST_FRAME, MAX_FRAME_DISTANCE,
    REF_SCALE_SHIFT, SCALE_SUBPEL_BITS, SUBPEL_BITS, WEDGE_HORIZONTAL, WEDGE_OBLIQUE27,
    WEDGE_OBLIQUE63, WEDGE_OBLIQUE117, WEDGE_OBLIQUE153, WEDGE_VERTICAL, get_plane_residual_size,
};
use crate::frame::{
    DecodedFrame, MiInfo, MotionVector, clip_coord, get_relative_dist, validate_ref_slot,
};
use crate::managed::{Error, Result};
use crate::obu::{FrameHeader, SequenceHeader};
use crate::tables_gen::{
    II_WEIGHTS_1D, MI_HEIGHT_LOG2, MI_WIDTH_LOG2, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE,
    SUBPEL_FILTERS, WARPED_FILTERS, WEDGE_CODEBOOK, WEDGE_MASTER_OBLIQUE_EVEN,
    WEDGE_MASTER_OBLIQUE_ODD, WEDGE_MASTER_VERTICAL,
};

const QUANT_DIST_WEIGHT: [[i32; 2]; 4] = [[2, 3], [2, 5], [2, 7], [1, MAX_FRAME_DISTANCE]];
const QUANT_DIST_LOOKUP: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];

const OBMC_MASK_2: [u8; 2] = [45, 64];
const OBMC_MASK_4: [u8; 4] = [39, 50, 59, 64];
const OBMC_MASK_8: [u8; 8] = [36, 42, 48, 53, 57, 61, 64, 64];
const OBMC_MASK_16: [u8; 16] = [
    34, 37, 40, 43, 46, 49, 52, 54, 56, 58, 60, 61, 64, 64, 64, 64,
];
const OBMC_MASK_32: [u8; 32] = [
    33, 35, 36, 38, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58, 59, 60, 60, 61, 62,
    64, 64, 64, 64, 64, 64, 64, 64,
];

/// Section 7.11.3.2 rounding variables (`InterRound0`, `InterRound1`, `InterPostRound`).
#[must_use]
pub(crate) const fn inter_round(is_compound: bool, bit_depth: u8) -> (u8, u8, u8) {
    let r0 = if bit_depth == 12 { 5_u8 } else { 3_u8 };
    let r1 = if is_compound {
        7_u8
    } else if bit_depth == 12 {
        9_u8
    } else {
        11_u8
    };
    let post = 14 - (r0 + r1); // 2 * FILTER_BITS(7) - (r0 + r1)
    (r0, r1, post)
}

/// Checks `is_scaled(refFrame)` per Section 5.11.27.
#[must_use]
pub(crate) const fn is_scaled(ref_upscaled_w: u32, ref_h: u32, frame_w: u32, frame_h: u32) -> bool {
    if frame_w == 0 || frame_h == 0 {
        return false;
    }
    let x_scale = ((ref_upscaled_w as u64) << REF_SCALE_SHIFT).saturating_add(frame_w as u64 / 2)
        / frame_w as u64;
    let y_scale =
        ((ref_h as u64) << REF_SCALE_SHIFT).saturating_add(frame_h as u64 / 2) / frame_h as u64;
    let no_scale = 1_u64 << REF_SCALE_SHIFT;
    x_scale != no_scale || y_scale != no_scale
}

/// Section 7.11.3.3 `motion_vector_scaling`.
/// Returns `(start_x, start_y, step_x, step_y)` in 1/1024-sample units.
#[must_use]
pub(crate) fn mv_scaling(
    ref_upscaled_w: u32,
    ref_h: u32,
    frame_w: u32,
    frame_h: u32,
    sub_x: u8,
    sub_y: u8,
    x: usize,
    y: usize,
    mv: MotionVector,
) -> (i64, i64, i64, i64) {
    let x_scale = (((ref_upscaled_w as i64) << REF_SCALE_SHIFT) + i64::from(frame_w / 2))
        / i64::from(frame_w.max(1));
    let y_scale =
        (((ref_h as i64) << REF_SCALE_SHIFT) + i64::from(frame_h / 2)) / i64::from(frame_h.max(1));
    let half_sample = 1_i64 << (SUBPEL_BITS - 1);
    let orig_x = ((x as i64) << SUBPEL_BITS) + ((2 * i64::from(mv.col)) >> sub_x) + half_sample;
    let orig_y = ((y as i64) << SUBPEL_BITS) + ((2 * i64::from(mv.row)) >> sub_y) + half_sample;
    let base_x = orig_x * x_scale - (half_sample << REF_SCALE_SHIFT);
    let base_y = orig_y * y_scale - (half_sample << REF_SCALE_SHIFT);
    let off = (1_i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
    let start_x = round2_signed_i64(
        base_x,
        (REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS) as u8,
    ) + off;
    let start_y = round2_signed_i64(
        base_y,
        (REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS) as u8,
    ) + off;
    let step_x = round2_signed_i64(x_scale, (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS) as u8);
    let step_y = round2_signed_i64(y_scale, (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS) as u8);
    (start_x, start_y, step_x, step_y)
}

/// Section 7.11.3.4 block convolution (`convolve`) into `i32` output array of `w * h`.
/// Note spec order: `interp_filter[1]` is horizontal and `interp_filter[0]` is vertical.
#[allow(
    clippy::too_many_arguments,
    reason = "AV1 Section 7.11.3.4 block interpolation"
)]
pub(crate) fn convolve_block(
    ref_frame: &DecodedFrame,
    plane: usize,
    start_x: i64,
    start_y: i64,
    step_x: i64,
    step_y: i64,
    w: usize,
    h: usize,
    filter_v: u8,
    filter_h: u8,
    is_compound: bool,
    bit_depth: u8,
    inter_scratch: &mut Vec<i32>,
    out: &mut [i32],
) -> Result<()> {
    let (pw, ph, stride) = ref_frame.plane_dims(plane);
    let Some(src) = ref_frame.plane(plane) else {
        out[..w * h].fill(0);
        return Ok(());
    };
    let (r0, r1, _post) = inter_round(is_compound, bit_depth);
    let fh_idx = if w <= 4 {
        match filter_h {
            EIGHTTAP | EIGHTTAP_SHARP => 4_usize,
            EIGHTTAP_SMOOTH => 5_usize,
            _ => usize::from(filter_h).min(5),
        }
    } else {
        usize::from(filter_h).min(5)
    };
    let fv_idx = if h <= 4 {
        match filter_v {
            EIGHTTAP | EIGHTTAP_SHARP => 4_usize,
            EIGHTTAP_SMOOTH => 5_usize,
            _ => usize::from(filter_v).min(5),
        }
    } else {
        usize::from(filter_v).min(5)
    };

    let inter_h = (((h.saturating_sub(1) as i64) * step_y + (1_i64 << SCALE_SUBPEL_BITS) - 1)
        >> SCALE_SUBPEL_BITS)
        .max(0) as usize
        + 8;
    let need = inter_h
        .checked_mul(w)
        .ok_or_else(|| Error::limit("inter convolution scratch overflow"))?;
    if need > 1_048_576 {
        return Err(Error::limit("inter convolution scratch exceeds 4 MiB cap"));
    }
    if inter_scratch.len() < need {
        inter_scratch
            .try_reserve_exact(need - inter_scratch.len())
            .map_err(|_| Error::OutOfMemory)?;
        inter_scratch.resize(need, 0);
    }
    let y_base_i = (start_y >> SCALE_SUBPEL_BITS) as isize;
    for r in 0..inter_h {
        let sy = clip_coord(y_base_i + r as isize - 3, ph);
        let row_base = sy * stride;
        let mut p = start_x;
        for c in 0..w {
            let phase = ((p >> 6) & 15) as usize;
            let xi = (p >> SCALE_SUBPEL_BITS) as isize;
            let mut s = 0_i32;
            let taps = &SUBPEL_FILTERS[fh_idx][phase];
            for (t, &coeff) in taps.iter().enumerate() {
                if coeff != 0 {
                    let sx = clip_coord(xi + t as isize - 3, pw);
                    s += i32::from(coeff) * i32::from(src.get(row_base + sx));
                }
            }
            inter_scratch[r * w + c] = round2_i32(s, r0);
            p += step_x;
        }
    }
    let y_frac_base = start_y & ((1_i64 << SCALE_SUBPEL_BITS) - 1);
    for r in 0..h {
        let p = y_frac_base + step_y * r as i64;
        let phase = ((p >> 6) & 15) as usize;
        let yi = (p >> SCALE_SUBPEL_BITS) as usize;
        let taps = &SUBPEL_FILTERS[fv_idx][phase];
        for c in 0..w {
            let mut s = 0_i32;
            for (t, &coeff) in taps.iter().enumerate() {
                if coeff != 0 {
                    s += i32::from(coeff) * inter_scratch[(yi + t) * w + c];
                }
            }
            out[r * w + c] = round2_i32(s, r1);
        }
    }
    Ok(())
}

/// Section 7.11.3.5 affine warp block prediction (`block_warp`) for one 8x8 tile `(i8_idx, j8_idx)`.
#[allow(
    clippy::too_many_arguments,
    reason = "AV1 Section 7.11.3.5 warp interpolation"
)]
pub(crate) fn warp_block(
    ref_frame: &DecodedFrame,
    plane: usize,
    x: usize,
    y: usize,
    i8_idx: usize,
    j8_idx: usize,
    w: usize,
    h: usize,
    params: &[i32; 6],
    alpha: i16,
    beta: i16,
    gamma: i16,
    delta: i16,
    is_compound: bool,
    bit_depth: u8,
    sub_x: u8,
    sub_y: u8,
    out: &mut [i32],
) {
    let (pw, ph, stride) = ref_frame.plane_dims(plane);
    let Some(src) = ref_frame.plane(plane) else {
        let y_end = (i8_idx * 8 + 8).min(h);
        let x_end = (j8_idx * 8 + 8).min(w);
        for yy in (i8_idx * 8)..y_end {
            out[yy * w + j8_idx * 8..yy * w + x_end].fill(0);
        }
        return;
    };
    let (r0, r1, _post) = inter_round(is_compound, bit_depth);
    let src_x = ((x + j8_idx * 8 + 4) as i64) << sub_x;
    let src_y = ((y + i8_idx * 8 + 4) as i64) << sub_y;
    let dst_x = i64::from(params[2]) * src_x + i64::from(params[3]) * src_y + i64::from(params[0]);
    let dst_y = i64::from(params[4]) * src_x + i64::from(params[5]) * src_y + i64::from(params[1]);
    let x4 = dst_x >> sub_x;
    let y4 = dst_y >> sub_y;
    let ix4 = (x4 >> 16) as isize;
    let sx4 = x4 & 0xFFFF;
    let iy4 = (y4 >> 16) as isize;
    let sy4 = y4 & 0xFFFF;
    let mut tmp = [0_i32; 15 * 8];
    for i1 in -7_isize..8 {
        let sy = clip_coord(iy4 + i1, ph);
        let row_base = sy * stride;
        for i2 in -4_isize..4 {
            let sx = sx4 + i64::from(alpha) * i2 as i64 + i64::from(beta) * i1 as i64;
            let offs = (round2_i64(sx, 10) + 64).clamp(0, 192) as usize;
            let mut s = 0_i32;
            let taps = &WARPED_FILTERS[offs];
            for (i3, &coeff) in taps.iter().enumerate() {
                if coeff != 0 {
                    let rx = clip_coord(ix4 + i2 - 3 + i3 as isize, pw);
                    s += i32::from(coeff) * i32::from(src.get(row_base + rx));
                }
            }
            tmp[(i1 + 7) as usize * 8 + (i2 + 4) as usize] = round2_i32(s, r0);
        }
    }
    let i1_end = 4_isize.min((h - i8_idx * 8) as isize - 4);
    let i2_end = 4_isize.min((w - j8_idx * 8) as isize - 4);
    for i1 in -4_isize..i1_end {
        for i2 in -4_isize..i2_end {
            let sy = sy4 + i64::from(gamma) * i2 as i64 + i64::from(delta) * i1 as i64;
            let offs = (round2_i64(sy, 10) + 64).clamp(0, 192) as usize;
            let mut s = 0_i32;
            let taps = &WARPED_FILTERS[offs];
            for (i3, &coeff) in taps.iter().enumerate() {
                if coeff != 0 {
                    s += i32::from(coeff)
                        * tmp[(i1 + i3 as isize + 4) as usize * 8 + (i2 + 4) as usize];
                }
            }
            let oy = i8_idx * 8 + (i1 + 4) as usize;
            let ox = j8_idx * 8 + (i2 + 4) as usize;
            out[oy * w + ox] = round2_i32(s, r1);
        }
    }
}

/// Evaluates `MasterMask[dir][y][x]` (Section 7.11.3.11).
fn master_wedge_mask(dir: u8, y: usize, x: usize) -> u8 {
    let oblique63 = |r: usize, c: usize| -> u8 {
        let shift = 16_isize - ((r as isize + 1) >> 1);
        let idx = (c as isize - shift).clamp(0, 63) as usize;
        if (r & 1) == 0 {
            WEDGE_MASTER_OBLIQUE_EVEN[idx]
        } else {
            WEDGE_MASTER_OBLIQUE_ODD[idx]
        }
    };
    match dir {
        WEDGE_VERTICAL => WEDGE_MASTER_VERTICAL[x],
        WEDGE_HORIZONTAL => WEDGE_MASTER_VERTICAL[y],
        WEDGE_OBLIQUE63 => oblique63(y, x),
        WEDGE_OBLIQUE27 => oblique63(x, y),
        WEDGE_OBLIQUE117 => 64 - oblique63(y, 63 - x),
        WEDGE_OBLIQUE153 => 64 - oblique63(x, 63 - y),
        _ => 32,
    }
}

/// Fills luma wedge mask of size `lw x lh` (Section 7.11.3.11), including exact `flipSign`.
pub(crate) fn build_wedge_mask(
    bsize: u8,
    wedge_index: usize,
    wedge_sign: bool,
    lw: usize,
    lh: usize,
    out: &mut [u8],
) {
    let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
    let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
    let shape = if h4 > w4 {
        0
    } else if h4 < w4 {
        1
    } else {
        2
    };
    let entry = WEDGE_CODEBOOK[shape][wedge_index & 15];
    let dir = entry[0];
    let xoff = 32 - ((usize::from(entry[1]) * lw) >> 3);
    let yoff = 32 - ((usize::from(entry[2]) * lh) >> 3);
    let mut sum = 0_u32;
    for i in 0..lw {
        sum += u32::from(master_wedge_mask(dir, yoff.min(63), (xoff + i).min(63)));
    }
    for i in 1..lh {
        sum += u32::from(master_wedge_mask(dir, (yoff + i).min(63), xoff.min(63)));
    }
    let denom = (lw + lh - 1) as u32;
    let avg = (sum + denom / 2) / denom;
    let flip = avg < 32;
    let invert = flip != wedge_sign;
    for r in 0..lh {
        for c in 0..lw {
            let m = master_wedge_mask(dir, (yoff + r).min(63), (xoff + c).min(63));
            out[r * lw + c] = if invert { 64 - m } else { m };
        }
    }
}

/// Section 7.11.3.12 difference weight mask (luma resolution `lw x lh`).
pub(crate) fn build_diffwtd_mask(
    p0: &[i32],
    p1: &[i32],
    lw: usize,
    lh: usize,
    mask_type: bool,
    bit_depth: u8,
    inter_post_round: u8,
    out: &mut [u8],
) {
    let shift = (bit_depth - 8) + inter_post_round;
    for idx in 0..(lw * lh) {
        let diff = round2_i32((p0[idx] - p1[idx]).abs(), shift);
        let m = clip3_i32(38 + diff / 16, 0, 64) as u8;
        out[idx] = if mask_type { 64 - m } else { m };
    }
}

/// Section 7.11.3.13 intra mode variant mask (`COMPOUND_INTRA`).
pub(crate) fn build_interintra_mask(ii_mode: u8, w: usize, h: usize, out: &mut [u8]) {
    let size_scale = 128 / w.max(h).max(1);
    for r in 0..h {
        for c in 0..w {
            out[r * w + c] = match ii_mode {
                II_V_PRED => II_WEIGHTS_1D[(r * size_scale).min(127)],
                II_H_PRED => II_WEIGHTS_1D[(c * size_scale).min(127)],
                II_SMOOTH_PRED => II_WEIGHTS_1D[(r.min(c) * size_scale).min(127)],
                II_DC_PRED => 32,
                _ => 32,
            };
        }
    }
}

/// Section 7.11.3.15 distance weights (`FwdWeight`, `BckWeight`).
#[must_use]
pub(crate) fn distance_weights(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    ref0: usize,
    ref1: usize,
) -> (i32, i32) {
    let d_fn = |rf: usize| -> i32 {
        let h = hdr.order_hints[rf];
        clip3_i32(
            get_relative_dist(h, hdr.order_hint, seq).abs(),
            0,
            MAX_FRAME_DISTANCE,
        )
    };
    let d0 = d_fn(ref1);
    let d1 = d_fn(ref0);
    let order = usize::from(d0 <= d1);
    if d0 == 0 || d1 == 0 {
        return (QUANT_DIST_LOOKUP[3][order], QUANT_DIST_LOOKUP[3][1 - order]);
    }
    let mut picked = 3_usize;
    for i in 0..3_usize {
        let c0 = QUANT_DIST_WEIGHT[i][order];
        let c1 = QUANT_DIST_WEIGHT[i][1 - order];
        let hit = if order != 0 {
            d0 * c0 > d1 * c1
        } else {
            d0 * c0 < d1 * c1
        };
        if hit {
            picked = i;
            break;
        }
    }
    (
        QUANT_DIST_LOOKUP[picked][order],
        QUANT_DIST_LOOKUP[picked][1 - order],
    )
}

/// Blends single/compound/interintra predictions into `dst` (Sections 7.11.3.1 & 7.11.3.14).
#[allow(
    clippy::too_many_arguments,
    reason = "AV1 Section 7.11.3.14 final blend"
)]
pub(crate) fn write_inter_prediction(
    p0: &[i32],
    p1: &[i32],
    mask: &[u8],
    is_compound: bool,
    is_interintra: bool,
    wedge_interintra: bool,
    compound_type: u8,
    fwd_w: i32,
    bck_w: i32,
    inter_post_round: u8,
    sub_x: u8,
    sub_y: u8,
    w: usize,
    h: usize,
    bit_depth: u8,
    dst: &mut [u16],
    dst_stride: usize,
    x0: usize,
    y0: usize,
) {
    if !is_compound && !is_interintra {
        for r in 0..h {
            for c in 0..w {
                dst[(y0 + r) * dst_stride + x0 + c] = clip1(p0[r * w + c], bit_depth);
            }
        }
    } else if compound_type == COMPOUND_AVERAGE {
        let shift = 1 + inter_post_round;
        for r in 0..h {
            for c in 0..w {
                let idx = r * w + c;
                dst[(y0 + r) * dst_stride + x0 + c] =
                    clip1(round2_i32(p0[idx] + p1[idx], shift), bit_depth);
            }
        }
    } else if compound_type == COMPOUND_DISTANCE {
        let shift = 4 + inter_post_round;
        for r in 0..h {
            for c in 0..w {
                let idx = r * w + c;
                dst[(y0 + r) * dst_stride + x0 + c] = clip1(
                    round2_i32(fwd_w * p0[idx] + bck_w * p1[idx], shift),
                    bit_depth,
                );
            }
        }
    } else {
        let lw = w << sub_x;
        for r in 0..h {
            for c in 0..w {
                let m = if (sub_x == 0 && sub_y == 0) || (is_interintra && !wedge_interintra) {
                    i32::from(mask[r * w + c])
                } else if sub_x != 0 && sub_y == 0 {
                    round2_i32(
                        i32::from(mask[r * lw + 2 * c]) + i32::from(mask[r * lw + 2 * c + 1]),
                        1,
                    )
                } else {
                    round2_i32(
                        i32::from(mask[(2 * r) * lw + 2 * c])
                            + i32::from(mask[(2 * r) * lw + 2 * c + 1])
                            + i32::from(mask[(2 * r + 1) * lw + 2 * c])
                            + i32::from(mask[(2 * r + 1) * lw + 2 * c + 1]),
                        2,
                    )
                };
                let dst_idx = (y0 + r) * dst_stride + x0 + c;
                if is_interintra {
                    let pred0 = i32::from(clip1(
                        round2_i32(p0[r * w + c], inter_post_round),
                        bit_depth,
                    ));
                    let pred1 = i32::from(dst[dst_idx]);
                    dst[dst_idx] = round2_i32(m * pred1 + (64 - m) * pred0, 6) as u16;
                } else {
                    let idx = r * w + c;
                    dst[dst_idx] = clip1(
                        round2_i32(m * p0[idx] + (64 - m) * p1[idx], 6 + inter_post_round),
                        bit_depth,
                    );
                }
            }
        }
    }
}

const fn obmc_mask(length: usize) -> &'static [u8] {
    match length {
        2 => &OBMC_MASK_2,
        4 => &OBMC_MASK_4,
        8 => &OBMC_MASK_8,
        16 => &OBMC_MASK_16,
        _ => &OBMC_MASK_32,
    }
}

/// Section 7.11.3.9–7.11.3.10 Overlapped block motion compensation (`OBMC`).
#[allow(clippy::too_many_arguments, reason = "AV1 Section 7.11.3.9 OBMC state")]
pub(crate) fn apply_obmc(
    hdr: &FrameHeader,
    seq: &SequenceHeader,
    refs: &[crate::frame::RefSlot; crate::enums::NUM_REF_FRAMES],
    mi_grid: &[MiInfo],
    mi_row_start: usize,
    mi_col_start: usize,
    mi_row: usize,
    mi_col: usize,
    bsize: u8,
    plane: usize,
    w: usize,
    h: usize,
    sub_x: u8,
    sub_y: u8,
    dst: &mut [u16],
    dst_stride: usize,
    inter_scratch: &mut Vec<i32>,
    obmc_pred: &mut [i32],
) -> Result<()> {
    let cols = hdr.mi_cols;
    let bd = seq.bit_depth;
    let p_bsize = get_plane_residual_size(bsize, plane, seq.subsampling_x, seq.subsampling_y);
    if mi_row > mi_row_start && p_bsize >= BLOCK_8X8 {
        let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let mut x4 = mi_col;
        let end = cols.min(mi_col + w4);
        let mut n_count = 0_usize;
        let n_limit = usize::from(MI_WIDTH_LOG2[bsize as usize]).min(4);
        while n_count < n_limit && x4 < end {
            let cand_r = mi_row - 1;
            let cand_c = x4 | 1;
            let info = &mi_grid[cand_r * cols + cand_c];
            let step4 = usize::from(NUM_4X4_BLOCKS_WIDE[info.mi_size as usize]).clamp(2, 16);
            if info.ref_frame[0] > INTRA_FRAME as i8 {
                n_count += 1;
                let pred_w = w.min((step4 * 4) >> sub_x);
                let pred_h = (h >> 1).min(32 >> sub_y);
                let mask = obmc_mask(pred_h);
                let pred_x = (x4 * 4) >> sub_x;
                let pred_y = (mi_row * 4) >> sub_y;
                let ref_idx =
                    usize::from(hdr.ref_frame_idx[info.ref_frame[0] as usize - LAST_FRAME]);
                let slot = &refs[ref_idx];
                if let Ok(rf) = validate_ref_slot(slot, hdr.frame_width, hdr.frame_height, seq) {
                    let (sx, sy, stx, sty) = mv_scaling(
                        slot.upscaled_width,
                        slot.frame_height,
                        hdr.frame_width,
                        hdr.frame_height,
                        sub_x,
                        sub_y,
                        pred_x,
                        pred_y,
                        info.mv[0],
                    );
                    convolve_block(
                        rf,
                        plane,
                        sx,
                        sy,
                        stx,
                        sty,
                        pred_w,
                        pred_h,
                        info.interp_filter[0],
                        info.interp_filter[1],
                        false,
                        bd,
                        inter_scratch,
                        obmc_pred,
                    )?;
                    for i in 0..pred_h {
                        let m = i32::from(mask[i]);
                        for j in 0..pred_w {
                            let op = i32::from(clip1(obmc_pred[i * pred_w + j], bd));
                            let idx = (pred_y + i) * dst_stride + pred_x + j;
                            let cur = i32::from(dst[idx]);
                            dst[idx] = round2_i32(m * cur + (64 - m) * op, 6) as u16;
                        }
                    }
                } else {
                    return Err(Error::invalid(
                        "OBMC above neighbor references invalid slot",
                    ));
                }
            }
            x4 += step4;
        }
    }
    if mi_col > mi_col_start {
        let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
        let mut y4 = mi_row;
        let end = hdr.mi_rows.min(mi_row + h4);
        let mut n_count = 0_usize;
        let n_limit = usize::from(MI_HEIGHT_LOG2[bsize as usize]).min(4);
        while n_count < n_limit && y4 < end {
            let cand_c = mi_col - 1;
            let cand_r = y4 | 1;
            let info = &mi_grid[cand_r * cols + cand_c];
            let step4 = usize::from(NUM_4X4_BLOCKS_HIGH[info.mi_size as usize]).clamp(2, 16);
            if info.ref_frame[0] > INTRA_FRAME as i8 {
                n_count += 1;
                let pred_w = (w >> 1).min(32 >> sub_x);
                let pred_h = h.min((step4 * 4) >> sub_y);
                let mask = obmc_mask(pred_w);
                let pred_x = (mi_col * 4) >> sub_x;
                let pred_y = (y4 * 4) >> sub_y;
                let ref_idx =
                    usize::from(hdr.ref_frame_idx[info.ref_frame[0] as usize - LAST_FRAME]);
                let slot = &refs[ref_idx];
                if let Ok(rf) = validate_ref_slot(slot, hdr.frame_width, hdr.frame_height, seq) {
                    let (sx, sy, stx, sty) = mv_scaling(
                        slot.upscaled_width,
                        slot.frame_height,
                        hdr.frame_width,
                        hdr.frame_height,
                        sub_x,
                        sub_y,
                        pred_x,
                        pred_y,
                        info.mv[0],
                    );
                    convolve_block(
                        rf,
                        plane,
                        sx,
                        sy,
                        stx,
                        sty,
                        pred_w,
                        pred_h,
                        info.interp_filter[0],
                        info.interp_filter[1],
                        false,
                        bd,
                        inter_scratch,
                        obmc_pred,
                    )?;
                    for i in 0..pred_h {
                        for j in 0..pred_w {
                            let m = i32::from(mask[j]);
                            let op = i32::from(clip1(obmc_pred[i * pred_w + j], bd));
                            let idx = (pred_y + i) * dst_stride + pred_x + j;
                            let cur = i32::from(dst[idx]);
                            dst[idx] = round2_i32(m * cur + (64 - m) * op, 6) as u16;
                        }
                    }
                } else {
                    return Err(Error::invalid("OBMC left neighbor references invalid slot"));
                }
            }
            y4 += step4;
        }
    }
    Ok(())
}
