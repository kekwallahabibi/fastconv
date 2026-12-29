//! AV1 Section 7.11.2 intra prediction (DC, V, H, Smooth, SmoothV, SmoothH,
//! Paeth, Directional with edge filter & upsampling, Filter Intra, and CFL).

use crate::bits::{clip1, clip3_i32, round2_i32, round2_signed_i32};
use crate::enums::{
    D45_PRED, D67_PRED, D113_PRED, D135_PRED, D157_PRED, D203_PRED, DC_PRED, H_PRED, PAETH_PRED,
    SMOOTH_H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, V_PRED,
};
use crate::tables_gen::{
    DR_INTRA_DERIVATIVE, INTRA_EDGE_KERNEL, INTRA_FILTER_TAPS, SM_WEIGHTS_TX_4X4,
    SM_WEIGHTS_TX_8X8, SM_WEIGHTS_TX_16X16, SM_WEIGHTS_TX_32X32, SM_WEIGHTS_TX_64X64,
    TX_HEIGHT_LOG2, TX_WIDTH_LOG2,
};

/// Sm weights lookup for a given dimension (4, 8, 16, 32, or 64).
fn sm_weights(size: usize) -> &'static [u8] {
    match size {
        4 => &SM_WEIGHTS_TX_4X4,
        8 => &SM_WEIGHTS_TX_8X8,
        16 => &SM_WEIGHTS_TX_16X16,
        32 => &SM_WEIGHTS_TX_32X32,
        _ => &SM_WEIGHTS_TX_64X64,
    }
}

/// Computes `filter_type` (0 = normal, 1 = smooth) per Section 7.11.2.5.
fn is_smooth_mode(mode: u8) -> bool {
    matches!(mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
}

/// Section 7.11.2.9: Intra edge filter strength.
fn intra_edge_filter_strength(w: usize, h: usize, is_smooth: bool, delta: i32) -> usize {
    let d = delta.abs();
    let sum = w + h;
    if is_smooth {
        if sum <= 8 {
            if d >= 64 {
                2
            } else if d >= 40 {
                1
            } else {
                0
            }
        } else if sum <= 16 {
            if d >= 48 {
                2
            } else if d >= 20 {
                1
            } else {
                0
            }
        } else if sum <= 24 {
            if d >= 4 { 3 } else { 0 }
        } else {
            3
        }
    } else if sum <= 8 {
        if d >= 56 { 1 } else { 0 }
    } else if sum <= 16 {
        if d >= 40 { 1 } else { 0 }
    } else if sum <= 24 {
        if d >= 32 {
            3
        } else if d >= 16 {
            2
        } else if d >= 8 {
            1
        } else {
            0
        }
    } else if sum <= 32 {
        if d >= 32 {
            3
        } else if d >= 4 {
            2
        } else {
            1
        }
    } else {
        3
    }
}

/// Section 7.11.2.10: Intra edge upsample selection.
fn use_intra_edge_upsample(w: usize, h: usize, is_smooth: bool, delta: i32) -> bool {
    let d = delta.abs();
    let sum = w + h;
    if d <= 0 || d >= 40 {
        false
    } else if is_smooth {
        sum <= 8
    } else {
        sum <= 16
    }
}

fn filter_edge(edge: &mut [u16], size: usize, strength: usize, bit_depth: u8) {
    if strength == 0 || size == 0 {
        return;
    }
    let mut tmp = [0_u16; 258];
    tmp[..size].copy_from_slice(&edge[..size]);
    let k = INTRA_EDGE_KERNEL[strength - 1];
    for i in 1..size {
        let mut s = 0_i32;
        for j in 0..5_usize {
            let off = i as isize + j as isize - 2;
            let idx = off.clamp(0, (size - 1) as isize) as usize;
            s += i32::from(k[j]) * i32::from(tmp[idx]);
        }
        edge[i] = clip1((s + 8) >> 4, bit_depth);
    }
}

fn upsample_edge(src: &[u16], num_px: usize, out: &mut [u16], bit_depth: u8) {
    // src[0] corresponds to spec index -1; src[1..=num_px] = 0..num_px-1.
    // out[0] = spec -2, out[1] = spec -1, out[2] = spec 0, out[3] = spec 1, ...
    let mut dup = [0_u16; 262];
    dup[0] = src[0];
    dup[1..=1 + num_px].copy_from_slice(&src[..=num_px]);
    dup[2 + num_px] = src[num_px];
    out[0] = dup[0];
    for i in 0..num_px {
        let s = -i32::from(dup[i]) + 9 * i32::from(dup[i + 1]) + 9 * i32::from(dup[i + 2])
            - i32::from(dup[i + 3]);
        out[2 * i + 1] = clip1(round2_i32(s, 4), bit_depth);
        out[2 * i + 2] = dup[i + 2];
    }
}

/// Predicts one transform block of `tx_sz` into `dst` (at `x0, y0`) for any
/// non-CFL, non-palette intra mode (Section 7.11.2.1–7.11.2.4).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "AV1 Section 7.11.2 intra predictor"
)]
pub(crate) fn predict_intra(
    mode: u8,
    p_angle: i32,
    tx_sz: u8,
    have_top: bool,
    have_left: bool,
    have_top_right: bool,
    have_bottom_left: bool,
    enable_intra_edge_filter: bool,
    use_filter_intra: bool,
    filter_intra_mode: usize,
    bit_depth: u8,
    top_row_src: &[u16],
    left_col_src: &[u16],
    top_left_sample: u16,
    above_is_smooth: bool,
    left_is_smooth: bool,
    dst: &mut [u16],
    dst_stride: usize,
    x0: usize,
    y0: usize,
) {
    let log2_w = usize::from(TX_WIDTH_LOG2[tx_sz as usize]);
    let log2_h = usize::from(TX_HEIGHT_LOG2[tx_sz as usize]);
    let w = 1_usize << log2_w;
    let h = 1_usize << log2_h;
    let mid = 1_u16 << (bit_depth - 1);

    // Prepare above_row (length w + h) and left_col (length w + h), padded per 7.11.2.1
    let mut above_raw = [0_u16; 129]; // above_raw[0] = top-left, above_raw[1..] = above
    let mut left_raw = [0_u16; 129]; // left_raw[0] = top-left, left_raw[1..] = left
    if have_top {
        above_raw[1..1 + w].copy_from_slice(&top_row_src[..w]);
        if have_top_right {
            // Section 7.11.2.1: aboveLimit = Min(maxX, x + 2*w - 1).
            let tr_len = w.min(h).min(top_row_src.len().saturating_sub(w));
            above_raw[1 + w..1 + w + tr_len].copy_from_slice(&top_row_src[w..w + tr_len]);
            if tr_len < h {
                let last = above_raw[w + tr_len];
                above_raw[1 + w + tr_len..1 + w + h].fill(last);
            }
        } else {
            let last = above_raw[w];
            above_raw[1 + w..1 + w + h].fill(last);
        }
    } else if have_left {
        above_raw[1..1 + w + h].fill(left_col_src[0]);
    } else {
        above_raw[1..1 + w + h].fill(mid - 1);
    }

    if have_left {
        left_raw[1..1 + h].copy_from_slice(&left_col_src[..h]);
        if have_bottom_left {
            // Section 7.11.2.1: leftLimit = Min(maxY, y + 2*h - 1).
            let bl_len = h.min(w).min(left_col_src.len().saturating_sub(h));
            left_raw[1 + h..1 + h + bl_len].copy_from_slice(&left_col_src[h..h + bl_len]);
            if bl_len < w {
                let last = left_raw[h + bl_len];
                left_raw[1 + h + bl_len..1 + h + w].fill(last);
            }
        } else {
            let last = left_raw[h];
            left_raw[1 + h..1 + h + w].fill(last);
        }
    } else if have_top {
        left_raw[1..1 + w + h].fill(top_row_src[0]);
    } else {
        left_raw[1..1 + w + h].fill(mid + 1);
    }

    let tl = if have_top && have_left {
        top_left_sample
    } else if have_top {
        top_row_src[0]
    } else if have_left {
        left_col_src[0]
    } else {
        mid
    };
    above_raw[0] = tl;
    left_raw[0] = tl;

    if use_filter_intra {
        // Section 7.11.2.3 Recursive Intra Prediction
        let taps = &INTRA_FILTER_TAPS[filter_intra_mode];
        let mut pred_buf = [0_u16; 32 * 32];
        for r in (0..h).step_by(2) {
            for c in (0..w).step_by(4) {
                let p = [
                    if r == 0 {
                        if c == 0 { tl } else { above_raw[c] }
                    } else if c == 0 {
                        left_raw[r]
                    } else {
                        pred_buf[(r - 1) * w + (c - 1)]
                    },
                    if r == 0 {
                        above_raw[c + 1]
                    } else {
                        pred_buf[(r - 1) * w + c]
                    },
                    if r == 0 {
                        above_raw[c + 2]
                    } else {
                        pred_buf[(r - 1) * w + c + 1]
                    },
                    if r == 0 {
                        above_raw[c + 3]
                    } else {
                        pred_buf[(r - 1) * w + c + 2]
                    },
                    if r == 0 {
                        above_raw[c + 4]
                    } else {
                        pred_buf[(r - 1) * w + c + 3]
                    },
                    if c == 0 {
                        left_raw[r + 1]
                    } else {
                        pred_buf[r * w + (c - 1)]
                    },
                    if c == 0 {
                        left_raw[r + 2]
                    } else {
                        pred_buf[(r + 1) * w + (c - 1)]
                    },
                ];
                for i in 0..8_usize {
                    let mut sum = 0_i32;
                    for j in 0..7_usize {
                        sum += i32::from(taps[i][j]) * i32::from(p[j]);
                    }
                    let val = clip1(round2_signed_i32(sum, 4), bit_depth);
                    let rr = r + (i / 4);
                    let cc = c + (i % 4);
                    pred_buf[rr * w + cc] = val;
                    dst[(y0 + rr) * dst_stride + (x0 + cc)] = val;
                }
            }
        }
        return;
    }

    match mode {
        DC_PRED => {
            let val = if have_top && have_left {
                let mut sum = 0_u32;
                for &v in &above_raw[1..1 + w] {
                    sum += u32::from(v);
                }
                for &v in &left_raw[1..1 + h] {
                    sum += u32::from(v);
                }
                let denom = (w + h) as u32;
                let half = denom >> 1;
                #[allow(clippy::cast_possible_truncation, reason = "average fits u16")]
                {
                    ((sum + half) / denom) as u16
                }
            } else if have_top {
                let sum: u32 = above_raw[1..1 + w].iter().map(|&v| u32::from(v)).sum();
                #[allow(clippy::cast_possible_truncation, reason = "average fits u16")]
                {
                    ((sum + (w as u32 >> 1)) >> log2_w) as u16
                }
            } else if have_left {
                let sum: u32 = left_raw[1..1 + h].iter().map(|&v| u32::from(v)).sum();
                #[allow(clippy::cast_possible_truncation, reason = "average fits u16")]
                {
                    ((sum + (h as u32 >> 1)) >> log2_h) as u16
                }
            } else {
                mid
            };
            for r in 0..h {
                dst[(y0 + r) * dst_stride + x0..(y0 + r) * dst_stride + x0 + w].fill(val);
            }
        }
        SMOOTH_PRED => {
            let sm_w = sm_weights(w);
            let sm_h = sm_weights(h);
            let top_right = above_raw[w];
            let bottom_left = left_raw[h];
            for r in 0..h {
                let wh = u32::from(sm_h[r]);
                let iwh = 256 - wh;
                let left_r = u32::from(left_raw[1 + r]);
                for c in 0..w {
                    let ww = u32::from(sm_w[c]);
                    let iww = 256 - ww;
                    let top_c = u32::from(above_raw[1 + c]);
                    let pred = wh * top_c
                        + iwh * u32::from(bottom_left)
                        + ww * left_r
                        + iww * u32::from(top_right);
                    #[allow(clippy::cast_possible_truncation, reason = "weighted avg fits u16")]
                    {
                        dst[(y0 + r) * dst_stride + x0 + c] = ((pred + 256) >> 9) as u16;
                    }
                }
            }
        }
        SMOOTH_V_PRED => {
            let sm_h = sm_weights(h);
            let bottom_left = u32::from(left_raw[h]);
            for r in 0..h {
                let wh = u32::from(sm_h[r]);
                let iwh = 256 - wh;
                for c in 0..w {
                    let pred = wh * u32::from(above_raw[1 + c]) + iwh * bottom_left;
                    #[allow(clippy::cast_possible_truncation, reason = "weighted avg fits u16")]
                    {
                        dst[(y0 + r) * dst_stride + x0 + c] = ((pred + 128) >> 8) as u16;
                    }
                }
            }
        }
        SMOOTH_H_PRED => {
            let sm_w = sm_weights(w);
            let top_right = u32::from(above_raw[w]);
            for r in 0..h {
                let left_r = u32::from(left_raw[1 + r]);
                for c in 0..w {
                    let ww = u32::from(sm_w[c]);
                    let iww = 256 - ww;
                    let pred = ww * left_r + iww * top_right;
                    #[allow(clippy::cast_possible_truncation, reason = "weighted avg fits u16")]
                    {
                        dst[(y0 + r) * dst_stride + x0 + c] = ((pred + 128) >> 8) as u16;
                    }
                }
            }
        }
        PAETH_PRED => {
            let tl_i = i32::from(tl);
            for r in 0..h {
                let left_r = left_raw[1 + r];
                let li = i32::from(left_r);
                for c in 0..w {
                    let top_c = above_raw[1 + c];
                    let ti = i32::from(top_c);
                    let base = ti + li - tl_i;
                    let p_left = (base - li).abs();
                    let p_top = (base - ti).abs();
                    let p_tl = (base - tl_i).abs();
                    let out = if p_left <= p_top && p_left <= p_tl {
                        left_r
                    } else if p_top <= p_tl {
                        top_c
                    } else {
                        tl
                    };
                    dst[(y0 + r) * dst_stride + x0 + c] = out;
                }
            }
        }
        V_PRED | H_PRED | D45_PRED | D135_PRED | D113_PRED | D157_PRED | D203_PRED | D67_PRED => {
            predict_directional(
                p_angle,
                w,
                h,
                have_top,
                have_left,
                have_top_right,
                have_bottom_left,
                enable_intra_edge_filter,
                above_is_smooth,
                left_is_smooth,
                bit_depth,
                &mut above_raw,
                &mut left_raw,
                dst,
                dst_stride,
                x0,
                y0,
            );
        }
        _ => {
            for r in 0..h {
                dst[(y0 + r) * dst_stride + x0..(y0 + r) * dst_stride + x0 + w].fill(mid);
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "AV1 Section 7.11.2.4 directional intra"
)]
fn predict_directional(
    p_angle: i32,
    w: usize,
    h: usize,
    have_top: bool,
    have_left: bool,
    have_top_right: bool,
    have_bottom_left: bool,
    enable_intra_edge_filter: bool,
    above_is_smooth: bool,
    left_is_smooth: bool,
    bit_depth: u8,
    above_raw: &mut [u16; 129],
    left_raw: &mut [u16; 129],
    dst: &mut [u16],
    dst_stride: usize,
    x0: usize,
    y0: usize,
) {
    let mut upsample_above = false;
    let mut upsample_left = false;
    let num_px_above = w + if have_top_right { h } else { 0 };
    let num_px_left = h + if have_bottom_left { w } else { 0 };

    if enable_intra_edge_filter && p_angle != 90 && p_angle != 180 {
        if p_angle > 90 && p_angle < 180 && (w + h) >= 24 {
            // Section 7.11.2.7 filter corner process
            let s = i32::from(left_raw[1]) * 5
                + i32::from(above_raw[0]) * 6
                + i32::from(above_raw[1]) * 5;
            let corner = clip1(round2_i32(s, 4), bit_depth);
            above_raw[0] = corner;
            left_raw[0] = corner;
        }
        let smooth_filter = above_is_smooth || left_is_smooth;
        if have_top {
            let s = intra_edge_filter_strength(w, h, smooth_filter, p_angle - 90);
            if s > 0 {
                let npx = w + if p_angle < 90 { h } else { 0 } + 1;
                filter_edge(&mut above_raw[..npx], npx, s, bit_depth);
            }
        }
        if have_left {
            let s = intra_edge_filter_strength(w, h, smooth_filter, p_angle - 180);
            if s > 0 {
                let npx = h + if p_angle > 180 { w } else { 0 } + 1;
                filter_edge(&mut left_raw[..npx], npx, s, bit_depth);
            }
        }
        upsample_above = use_intra_edge_upsample(w, h, smooth_filter, p_angle - 90);
        upsample_left = use_intra_edge_upsample(w, h, smooth_filter, p_angle - 180);
    }

    let mut above_up = [0_u16; 260];
    let mut left_up = [0_u16; 260];
    let above_npx = w + if p_angle < 90 { h } else { 0 };
    let left_npx = h + if p_angle > 180 { w } else { 0 };
    if upsample_above {
        upsample_edge(above_raw, above_npx, &mut above_up, bit_depth);
    }
    if upsample_left {
        upsample_edge(left_raw, left_npx, &mut left_up, bit_depth);
    }

    // dx / dy from Dr_Intra_Derivative (Section 7.11.2.4)
    let dx = if p_angle < 90 {
        i32::from(DR_INTRA_DERIVATIVE[p_angle as usize])
    } else if p_angle > 90 && p_angle < 180 {
        i32::from(DR_INTRA_DERIVATIVE[(180 - p_angle) as usize])
    } else {
        0
    };
    let dy = if p_angle > 90 && p_angle < 180 {
        i32::from(DR_INTRA_DERIVATIVE[(p_angle - 90) as usize])
    } else if p_angle > 180 {
        i32::from(DR_INTRA_DERIVATIVE[(270 - p_angle) as usize])
    } else {
        0
    };

    // Spec indexing helper: for upsampled edges, spec index -2 maps to buf[0] (offset +2);
    // for non-upsampled edges, spec index -1 maps to raw[0] (offset +1).
    let up_a = i32::from(upsample_above);
    let up_l = i32::from(upsample_left);
    let get_above = |base: i32| -> i32 {
        if upsample_above {
            i32::from(above_up[(base + 2).clamp(0, (2 * above_npx) as i32) as usize])
        } else {
            i32::from(above_raw[(base + 1).clamp(0, (w + h) as i32) as usize])
        }
    };
    let get_left = |base: i32| -> i32 {
        if upsample_left {
            i32::from(left_up[(base + 2).clamp(0, (2 * left_npx) as i32) as usize])
        } else {
            i32::from(left_raw[(base + 1).clamp(0, (w + h) as i32) as usize])
        }
    };

    if p_angle < 90 {
        let max_base_x = ((w + h - 1) as i32) << up_a;
        for r in 0..h {
            let idx = (r + 1) as i32 * dx;
            let shift = ((idx << up_a) >> 1) & 0x1F;
            for c in 0..w {
                let base = (idx >> (6 - up_a)) + ((c as i32) << up_a);
                let out = if base < max_base_x {
                    round2_i32(
                        get_above(base) * (32 - shift) + get_above(base + 1) * shift,
                        5,
                    )
                } else {
                    get_above(max_base_x)
                };
                dst[(y0 + r) * dst_stride + x0 + c] = clip1(out, bit_depth);
            }
        }
    } else if p_angle == 90 {
        for r in 0..h {
            dst[(y0 + r) * dst_stride + x0..(y0 + r) * dst_stride + x0 + w]
                .copy_from_slice(&above_raw[1..1 + w]);
        }
    } else if p_angle > 90 && p_angle < 180 {
        for r in 0..h {
            for c in 0..w {
                let idx_a = ((c as i32) << 6) - (r + 1) as i32 * dx;
                let base_a = idx_a >> (6 - up_a);
                let out = if base_a >= -(1_i32 << up_a) {
                    let shift = ((idx_a << up_a) >> 1) & 0x1F;
                    round2_i32(
                        get_above(base_a) * (32 - shift) + get_above(base_a + 1) * shift,
                        5,
                    )
                } else {
                    let idx_l = ((r as i32) << 6) - (c + 1) as i32 * dy;
                    let base_l = idx_l >> (6 - up_l);
                    let shift = ((idx_l << up_l) >> 1) & 0x1F;
                    round2_i32(
                        get_left(base_l) * (32 - shift) + get_left(base_l + 1) * shift,
                        5,
                    )
                };
                dst[(y0 + r) * dst_stride + x0 + c] = clip1(out, bit_depth);
            }
        }
    } else if p_angle == 180 {
        for r in 0..h {
            let v = left_raw[1 + r];
            dst[(y0 + r) * dst_stride + x0..(y0 + r) * dst_stride + x0 + w].fill(v);
        }
    } else {
        for r in 0..h {
            for c in 0..w {
                let idx = (c + 1) as i32 * dy;
                let base = (idx >> (6 - up_l)) + ((r as i32) << up_l);
                let shift = ((idx << up_l) >> 1) & 0x1F;
                let out = round2_i32(
                    get_left(base) * (32 - shift) + get_left(base + 1) * shift,
                    5,
                );
                dst[(y0 + r) * dst_stride + x0 + c] = clip1(out, bit_depth);
            }
        }
    }
    let _ = (num_px_above, num_px_left);
}

/// Section 7.11.2.10: Chroma-from-Luma (CFL) prediction.
#[allow(
    clippy::too_many_arguments,
    reason = "AV1 Section 7.11.2.10 CFL inputs"
)]
pub(crate) fn predict_cfl(
    luma: &[u16],
    luma_stride: usize,
    luma_x0: usize,
    luma_y0: usize,
    luma_max_w: usize,
    luma_max_h: usize,
    sub_x: u8,
    sub_y: u8,
    tx_sz: u8,
    alpha: i32,
    dc_val: u16,
    bit_depth: u8,
    dst: &mut [u16],
    dst_stride: usize,
    x0: usize,
    y0: usize,
) {
    let w = 1_usize << TX_WIDTH_LOG2[tx_sz as usize];
    let h = 1_usize << TX_HEIGHT_LOG2[tx_sz as usize];
    let mut ac = [0_i32; 32 * 32];
    let mut sum = 0_i32;
    for r in 0..h {
        let ly = (luma_y0 + (r << sub_y)).min(luma_max_h - 1);
        for c in 0..w {
            let lx = (luma_x0 + (c << sub_x)).min(luma_max_w - 1);
            let mut s = 0_i32;
            let count = (1_i32 << sub_x) * (1_i32 << sub_y);
            for dy in 0..(1_usize << sub_y) {
                let yy = (ly + dy).min(luma_max_h - 1);
                for dx in 0..(1_usize << sub_x) {
                    let xx = (lx + dx).min(luma_max_w - 1);
                    s += i32::from(luma[yy * luma_stride + xx]);
                }
            }
            let avg = s * (8 / count); // scaled to << 3
            ac[r * w + c] = avg;
            sum += avg;
        }
    }
    let avg_l = (sum + ((w * h) as i32 >> 1))
        >> (TX_WIDTH_LOG2[tx_sz as usize] + TX_HEIGHT_LOG2[tx_sz as usize]);
    let _ = clip3_i32(alpha, -16, 16);
    for r in 0..h {
        for c in 0..w {
            let diff = ac[r * w + c] - avg_l;
            let scaled = round2_signed_i32(alpha * diff, 6);
            dst[(y0 + r) * dst_stride + x0 + c] = clip1(i32::from(dc_val) + scaled, bit_depth);
        }
    }
}

pub(crate) fn mode_is_smooth(mode: u8) -> bool {
    is_smooth_mode(mode)
}
