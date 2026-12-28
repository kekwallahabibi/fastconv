//! Intra and inter prediction (spec §8.5). Frames are stored padded to the
//! 8x8 mode-info grid so neighbourhood reads match the specification's
//! `CurrFrame` indexing exactly.

use crate::consts::{
    D45_PRED, D63_PRED, D117_PRED, D135_PRED, D153_PRED, D207_PRED, DC_PRED, H_PRED, INTERP_EXTEND,
    NUM_8X8_H, NUM_8X8_W, REF_SCALE_SHIFT, SUBPEL_BITS, SUBPEL_MASK, SUBPEL_SHIFTS, TM_PRED,
    V_PRED,
};
use crate::error::{Error, Result};
use crate::tables::SUBPEL_FILTERS;

/// A decoded frame buffer padded to `MiCols*8 x MiRows*8` luma samples
/// (chroma padded likewise). `width`/`height` are the visible dimensions.
#[derive(Debug, Clone)]
pub(crate) struct FrameBuf {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bit_depth: u32,
    pub(crate) subsampling_x: u32,
    pub(crate) subsampling_y: u32,
    /// Padded plane widths in samples.
    pub(crate) plane_w: [usize; 3],
    pub(crate) planes: [Vec<u16>; 3],
}

impl FrameBuf {
    pub(crate) fn new(
        width: u32,
        height: u32,
        bit_depth: u32,
        sub_x: u32,
        sub_y: u32,
    ) -> Result<Self> {
        let mi_cols = ((usize::try_from(width).unwrap_or(0)) + 7) >> 3;
        let mi_rows = ((usize::try_from(height).unwrap_or(0)) + 7) >> 3;
        let pw = mi_cols * 8;
        let ph = mi_rows * 8;
        let mut plane_w = [pw, pw, pw];
        let mut plane_h = [ph, ph, ph];
        for p in 1..3 {
            plane_w[p] = pw >> sub_x;
            plane_h[p] = ph >> sub_y;
        }
        let mut planes: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        // plane_w[0] = pw etc.
        for p in 0..3 {
            let n = plane_w[p]
                .checked_mul(plane_h[p])
                .ok_or_else(|| Error::invalid("VP9 frame plane size overflow"))?;
            let mut v: Vec<u16> = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|_| Error::invalid("VP9 frame allocation failed"))?;
            v.resize(n, 0);
            planes[p] = v;
        }
        Ok(Self {
            width,
            height,
            bit_depth,
            subsampling_x: sub_x,
            subsampling_y: sub_y,
            plane_w,
            planes,
        })
    }

    #[inline]
    pub(crate) fn px(&self, plane: usize, x: usize, y: usize) -> u16 {
        let w = self.plane_w[plane];
        self.planes[plane]
            .get(y.saturating_mul(w).saturating_add(x))
            .copied()
            .unwrap_or(0)
    }

    pub(crate) fn set_px(&mut self, plane: usize, x: usize, y: usize, v: u16) {
        let w = self.plane_w[plane];
        if let Some(slot) = self.planes[plane].get_mut(y.saturating_mul(w).saturating_add(x)) {
            *slot = v;
        }
    }

    pub(crate) fn clip1(&self, v: i64) -> u16 {
        let max = (1_i64 << self.bit_depth) - 1;
        u16::try_from(v.clamp(0, max)).unwrap_or(u16::MAX)
    }
}

fn r2(v: i32, shift: u32) -> i32 {
    // Spec Round2 for small shifts (1 or 2).
    (v + (1 << (shift - 1))) >> shift
}

/// Intra prediction for one transform block (spec §8.5.1). Writes predicted
/// samples into `frame` at (x, y) with `size` = 4<<`tx_sz`.
#[allow(clippy::too_many_arguments)]
// Intra prediction follows the spec §8.5.3 mode sequence; index loops mirror the spec neighbour walks.
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
pub(crate) fn predict_intra(
    frame: &mut FrameBuf,
    plane: usize,
    x: usize,
    y: usize,
    have_left: bool,
    have_above: bool,
    not_on_right: bool,
    tx_sz: usize,
    mode: usize,
    mi_cols: usize,
    mi_rows: usize,
) {
    let size = 4_usize << tx_sz;
    let bit_depth = frame.bit_depth;
    let mid_minus = ((1_i32 << (bit_depth - 1)) - 1).max(0);
    let mid_plus = (1_i32 << (bit_depth - 1)) + 1;
    let (max_x, max_y) = if plane > 0 {
        (
            ((mi_cols * 8) >> frame.subsampling_x).saturating_sub(1),
            ((mi_rows * 8) >> frame.subsampling_y).saturating_sub(1),
        )
    } else {
        (
            mi_cols.saturating_mul(8).saturating_sub(1),
            mi_rows.saturating_mul(8).saturating_sub(1),
        )
    };

    // aboveRow indexed -1..2*size (offset +1), leftCol 0..size.
    let mut above = vec![0_i32; 2 * size + 1];
    let mut left = vec![0_i32; size];
    let get = |frame: &FrameBuf, xx: usize, yy: usize| -> i32 {
        i32::from(frame.px(plane, xx.min(max_x), yy.min(max_y)))
    };
    for slot in above.iter_mut().skip(1).take(size) {
        *slot = if have_above {
            0 // filled below (needs index)
        } else {
            mid_minus
        };
    }
    if have_above {
        for i in 0..size {
            above[i + 1] = get(frame, x + i, y.saturating_sub(1));
        }
        for i in size..2 * size {
            above[i + 1] = if not_on_right && tx_sz == 0 {
                get(frame, x + i, y.saturating_sub(1))
            } else {
                above[size]
            };
        }
        above[0] = if have_left {
            get(frame, x.saturating_sub(1), y.saturating_sub(1))
        } else {
            mid_plus
        };
    } else {
        above.fill(mid_minus);
    }
    for i in 0..size {
        left[i] = if have_left {
            get(frame, x.saturating_sub(1), y + i)
        } else {
            mid_plus
        };
    }
    let a = |idx: i32| -> i32 {
        // aboveRow[idx] for idx in -1..2*size
        let i = usize::try_from(idx + 1).unwrap_or(0);
        above.get(i).copied().unwrap_or_else(|| above[size])
    };

    let mut pred = vec![0_i32; size * size];
    let idx = |i: usize, j: usize| i * size + j;
    match mode {
        V_PRED => {
            for i in 0..size {
                for j in 0..size {
                    pred[idx(i, j)] = a(i32::try_from(j).unwrap_or(0));
                }
            }
        }
        H_PRED => {
            for i in 0..size {
                for j in 0..size {
                    pred[idx(i, j)] = left[i];
                }
            }
        }
        TM_PRED => {
            let corner = a(-1);
            for i in 0..size {
                for j in 0..size {
                    let v = i64::from(a(i32::try_from(j).unwrap_or(0))) + i64::from(left[i])
                        - i64::from(corner);
                    pred[idx(i, j)] = i32::from(frame.clip1(v));
                }
            }
        }
        DC_PRED => {
            let fill = if have_left && have_above {
                let mut sum: i32 = 0;
                for k in 0..size {
                    sum += left[k];
                    sum += a(i32::try_from(k).unwrap_or(0));
                }
                (sum + i32::try_from(size).unwrap_or(0)) >> (u32::try_from(tx_sz).unwrap_or(0) + 3)
            } else if have_left {
                let mut sum: i32 = 0;
                for k in 0..size {
                    sum += left[k];
                }
                (sum + (1 << (u32::try_from(tx_sz).unwrap_or(0) + 1)))
                    >> (u32::try_from(tx_sz).unwrap_or(0) + 2)
            } else if have_above {
                let mut sum: i32 = 0;
                for k in 0..size {
                    sum += a(i32::try_from(k).unwrap_or(0));
                }
                (sum + (1 << (u32::try_from(tx_sz).unwrap_or(0) + 1)))
                    >> (u32::try_from(tx_sz).unwrap_or(0) + 2)
            } else {
                1_i32 << (bit_depth - 1)
            };
            pred.fill(fill);
        }
        D45_PRED => {
            for i in 0..size {
                for j in 0..size {
                    let s = i + j + 2;
                    pred[idx(i, j)] = if s < 2 * size {
                        let si = i32::try_from(s).unwrap_or(0);
                        r2(a(si - 2) + 2 * a(si - 1) + a(si), 2)
                    } else {
                        a(i32::try_from(2 * size - 1).unwrap_or(0))
                    };
                }
            }
        }
        D63_PRED => {
            for i in 0..size {
                for j in 0..size {
                    let base = i32::try_from(i / 2 + j).unwrap_or(0);
                    pred[idx(i, j)] = if i & 1 == 1 {
                        r2(a(base) + 2 * a(base + 1) + a(base + 2), 2)
                    } else {
                        r2(a(base) + a(base + 1), 1)
                    };
                }
            }
        }
        D207_PRED => {
            for j in 0..size {
                pred[idx(size - 1, j)] = left[size - 1];
            }
            for i in 0..size.saturating_sub(1) {
                pred[idx(i, 0)] = r2(left[i] + left[i + 1], 1);
            }
            if size >= 3 {
                for i in 0..(size - 2) {
                    pred[idx(i, 1)] = r2(left[i] + 2 * left[i + 1] + left[i + 2], 2);
                }
            }
            if size >= 2 {
                pred[idx(size - 2, 1)] = r2(left[size - 2] + 3 * left[size - 1], 2);
            }
            for j in 2..size {
                for i_rev in 0..size.saturating_sub(1) {
                    let i = size - 2 - i_rev;
                    pred[idx(i, j)] = pred[idx(i + 1, j - 2)];
                }
            }
        }
        D117_PRED => {
            for j in 0..size {
                pred[idx(0, j)] = r2(
                    a(i32::try_from(j).unwrap_or(0) - 1) + a(i32::try_from(j).unwrap_or(0)),
                    1,
                );
            }
            pred[idx(1, 0)] = r2(left[0] + 2 * a(-1) + a(0), 2);
            for j in 1..size {
                pred[idx(1, j)] = r2(
                    a(i32::try_from(j).unwrap_or(0) - 2)
                        + 2 * a(i32::try_from(j).unwrap_or(0) - 1)
                        + a(i32::try_from(j).unwrap_or(0)),
                    2,
                );
            }
            pred[idx(2, 0)] = r2(a(-1) + 2 * left[0] + left[1], 2);
            for i in 3..size {
                pred[idx(i, 0)] = r2(left[i - 3] + 2 * left[i - 2] + left[i - 1], 2);
            }
            for i in 2..size {
                for j in 1..size {
                    pred[idx(i, j)] = pred[idx(i - 2, j - 1)];
                }
            }
        }
        D135_PRED => {
            pred[idx(0, 0)] = r2(left[0] + 2 * a(-1) + a(0), 2);
            for j in 1..size {
                pred[idx(0, j)] = r2(
                    a(i32::try_from(j).unwrap_or(0) - 2)
                        + 2 * a(i32::try_from(j).unwrap_or(0) - 1)
                        + a(i32::try_from(j).unwrap_or(0)),
                    2,
                );
            }
            pred[idx(1, 0)] = r2(a(-1) + 2 * left[0] + left[1], 2);
            for i in 2..size {
                pred[idx(i, 0)] = r2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
            }
            for i in 1..size {
                for j in 1..size {
                    pred[idx(i, j)] = pred[idx(i - 1, j - 1)];
                }
            }
        }
        D153_PRED => {
            pred[idx(0, 0)] = r2(left[0] + a(-1), 1);
            for i in 1..size {
                pred[idx(i, 0)] = r2(left[i - 1] + left[i], 1);
            }
            if size >= 2 {
                pred[idx(0, 1)] = r2(left[0] + 2 * a(-1) + a(0), 2);
                pred[idx(1, 1)] = r2(a(-1) + 2 * left[0] + left[1], 2);
                for i in 2..size {
                    pred[idx(i, 1)] = r2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
                }
                for j in 2..size {
                    pred[idx(0, j)] = r2(
                        a(i32::try_from(j).unwrap_or(0) - 3)
                            + 2 * a(i32::try_from(j).unwrap_or(0) - 2)
                            + a(i32::try_from(j).unwrap_or(0) - 1),
                        2,
                    );
                }
                for i in 1..size {
                    for j in 2..size {
                        pred[idx(i, j)] = pred[idx(i - 1, j - 2)];
                    }
                }
            }
        }
        _ => {}
    }
    for i in 0..size {
        for j in 0..size {
            let v = pred[idx(i, j)];
            frame.set_px(
                plane,
                x + j,
                y + i,
                u16::try_from(v.clamp(0, (1_i32 << bit_depth) - 1)).unwrap_or(u16::MAX),
            );
        }
    }
}

fn clip3i(min: i64, max: i64, v: i64) -> i64 {
    v.clamp(min, max)
}

/// Block inter prediction for one reference (spec §8.5.2.4). `start_x`/
/// `start_y` and steps are in 1/16-sample units.
// Filter-tap indices follow spec §8.5.4 letters.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
fn predict_block_from_ref(
    ref_frame: &FrameBuf,
    plane: usize,
    interp_filter: usize,
    start_x: i64,
    start_y: i64,
    step_x: i64,
    step_y: i64,
    w: usize,
    h: usize,
    bit_depth: u32,
) -> Vec<u16> {
    let (sub_x, sub_y) = if plane > 0 {
        (ref_frame.subsampling_x, ref_frame.subsampling_y)
    } else {
        (0, 0)
    };
    let last_x = i64::try_from(
        ((usize::try_from(ref_frame.width).unwrap_or(0)) + (usize::try_from(sub_x).unwrap_or(0)))
            >> sub_x,
    )
    .unwrap_or(0)
    .saturating_sub(1);
    let last_y = i64::try_from(
        ((usize::try_from(ref_frame.height).unwrap_or(0)) + (usize::try_from(sub_y).unwrap_or(0)))
            >> sub_y,
    )
    .unwrap_or(0)
    .saturating_sub(1);
    let max_v = (1_i64 << bit_depth) - 1;
    let intermediate_h =
        usize::try_from(((i64::try_from(h).unwrap_or(0) - 1) * step_y + 15) >> 4).unwrap_or(0) + 8;
    let mut intermediate = vec![0_i64; intermediate_h.saturating_mul(w)];
    let filter = |phase: i64| -> usize { usize::try_from(phase & 15).unwrap_or(0) };
    for r in 0..intermediate_h {
        let src_y = clip3i(
            0,
            last_y,
            (start_y >> 4) + i64::try_from(r).unwrap_or(0) - 3,
        );
        let sy = usize::try_from(src_y).unwrap_or(0);
        for c in 0..w {
            let p = start_x + step_x * i64::try_from(c).unwrap_or(0);
            let mut s: i64 = 0;
            for t in 0_usize..8 {
                let sx = clip3i(0, last_x, (p >> 4) + i64::try_from(t).unwrap_or(0) - 3);
                let sample = i64::from(ref_frame.px(plane, usize::try_from(sx).unwrap_or(0), sy));
                let coef = i64::from(SUBPEL_FILTERS[interp_filter][filter(p)][t]);
                s += coef * sample;
            }
            intermediate[r * w + c] = ((s + 64) >> 7).clamp(0, max_v);
        }
    }
    let mut pred = vec![0_u16; w.saturating_mul(h)];
    for r in 0..h {
        for c in 0..w {
            let p = (start_y & 15) + step_y * i64::try_from(r).unwrap_or(0);
            let mut s: i64 = 0;
            for t in 0_usize..8 {
                let row =
                    usize::try_from(((p >> 4) + i64::try_from(t).unwrap_or(0)).max(0)).unwrap_or(0);
                let v = intermediate
                    .get(row.saturating_mul(w) + c)
                    .copied()
                    .unwrap_or(0);
                let coef = i64::from(SUBPEL_FILTERS[interp_filter][filter(p)][t]);
                s += coef * v;
            }
            pred[r * w + c] = u16::try_from(((s + 64) >> 7).clamp(0, max_v)).unwrap_or(u16::MAX);
        }
    }
    pred
}

/// Inter prediction for one plane region (spec §8.5.2). `mvs` are the two
/// reference MVs (1/8-pel units) already selected for this block; `refs` are
/// the resolved reference buffers (second is None for single prediction).
#[allow(clippy::too_many_arguments)]
// Single-letter phase indices follow spec §8.5.4.
#[allow(clippy::many_single_char_names)]
pub(crate) fn predict_inter_refs(
    cur: &mut FrameBuf,
    plane: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mvs: &[[i32; 2]; 2],
    refs: [&FrameBuf; 2],
    compound: bool,
    interp_filter: usize,
    frame_w: u32,
    frame_h: u32,
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    mi_rows: usize,
    mi_cols: usize,
) {
    let (sub_x, sub_y) = if plane > 0 {
        (cur.subsampling_x, cur.subsampling_y)
    } else {
        (0, 0)
    };
    let bw = NUM_8X8_W[mi_size];
    let bh = NUM_8X8_H[mi_size];
    let mut preds: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
    for ref_list in 0..2 {
        if ref_list == 1 && !compound {
            break;
        }
        let ref_frame = &refs[ref_list];
        let mv = mvs[ref_list];
        // Clamping (§8.5.2.2) in 1/16 units (signed: blocks at the frame
        // edge make the edge distances negative in spec arithmetic).
        let mb_top = -((i64::try_from(mi_row).unwrap_or(0) * 8 * 16) >> sub_y);
        let mb_bottom = ((i64::try_from(mi_rows).unwrap_or(0)
            - i64::try_from(bh).unwrap_or(0)
            - i64::try_from(mi_row).unwrap_or(0))
            * 8
            * 16)
            >> sub_y;
        let mb_left = -((i64::try_from(mi_col).unwrap_or(0) * 8 * 16) >> sub_x);
        let mb_right = ((i64::try_from(mi_cols).unwrap_or(0)
            - i64::try_from(bw).unwrap_or(0)
            - i64::try_from(mi_col).unwrap_or(0))
            * 8
            * 16)
            >> sub_x;
        let spel_left = i64::from(
            (INTERP_EXTEND + i32::try_from((bw * 8) >> sub_x).unwrap_or(0)) << SUBPEL_BITS,
        );
        let spel_right = spel_left - i64::from(SUBPEL_SHIFTS);
        let spel_top = i64::from(
            (INTERP_EXTEND + i32::try_from((bh * 8) >> sub_y).unwrap_or(0)) << SUBPEL_BITS,
        );
        let spel_bottom = spel_top - i64::from(SUBPEL_SHIFTS);
        let clamped_row = clip3i(
            mb_top - spel_top,
            mb_bottom + spel_bottom,
            (2_i64 * i64::from(mv[0])) >> sub_y,
        );
        let clamped_col = clip3i(
            mb_left - spel_left,
            mb_right + spel_right,
            (2_i64 * i64::from(mv[1])) >> sub_x,
        );
        // Scaling (§8.5.2.3). REF_SCALE_SHIFT = 14; subpel units 1/16.
        let x_scale = ((i64::from(ref_frame.width)) << REF_SCALE_SHIFT) / i64::from(frame_w.max(1));
        let y_scale =
            ((i64::from(ref_frame.height)) << REF_SCALE_SHIFT) / i64::from(frame_h.max(1));
        let base_x = ((i64::try_from(x).unwrap_or(0)) * x_scale) >> REF_SCALE_SHIFT;
        let base_y = ((i64::try_from(y).unwrap_or(0)) * y_scale) >> REF_SCALE_SHIFT;
        let luma_x = if plane > 0 {
            (i64::try_from(x).unwrap_or(0)) << sub_x
        } else {
            i64::try_from(x).unwrap_or(0)
        };
        let luma_y = if plane > 0 {
            (i64::try_from(y).unwrap_or(0)) << sub_y
        } else {
            i64::try_from(y).unwrap_or(0)
        };
        let frac_x = ((16 * luma_x * x_scale) >> REF_SCALE_SHIFT) & i64::from(SUBPEL_MASK);
        let frac_y = ((16 * luma_y * y_scale) >> REF_SCALE_SHIFT) & i64::from(SUBPEL_MASK);
        let d_x = ((clamped_col * x_scale) >> REF_SCALE_SHIFT) + frac_x;
        let d_y = ((clamped_row * y_scale) >> REF_SCALE_SHIFT) + frac_y;
        let step_x = (16 * x_scale) >> REF_SCALE_SHIFT;
        let step_y = (16 * y_scale) >> REF_SCALE_SHIFT;
        let start_x = (base_x << SUBPEL_BITS) + d_x;
        let start_y = (base_y << SUBPEL_BITS) + d_y;
        preds[ref_list] = predict_block_from_ref(
            ref_frame,
            plane,
            interp_filter,
            start_x,
            start_y,
            step_x,
            step_y,
            w,
            h,
            cur.bit_depth,
        );
    }
    for r in 0..h {
        for c in 0..w {
            let v = if compound {
                let a = i32::from(preds[0][r * w + c]);
                let b = i32::from(preds[1][r * w + c]);
                (a + b + 1) >> 1
            } else {
                i32::from(preds[0][r * w + c])
            };
            cur.set_px(plane, x + c, y + r, u16::try_from(v).unwrap_or(u16::MAX));
        }
    }
}
