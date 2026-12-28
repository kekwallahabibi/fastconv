//! AV1 intra prediction matching Spec §7.11.2 (`enable_intra_edge_filter = 0`,
//! `enable_filter_intra = 0`).

use crate::tables::{SM_WEIGHTS_4, SM_WEIGHTS_8, SM_WEIGHTS_16, SM_WEIGHTS_32, SM_WEIGHTS_64};
use crate::tx::round2;

/// AV1 intra prediction modes (exact spec enum values `0..=12`).
pub(crate) const DC_PRED: u8 = 0;
pub(crate) const V_PRED: u8 = 1;
pub(crate) const H_PRED: u8 = 2;
pub(crate) const D45_PRED: u8 = 3;
pub(crate) const D135_PRED: u8 = 4;
pub(crate) const D113_PRED: u8 = 5;
pub(crate) const D157_PRED: u8 = 6;
pub(crate) const D203_PRED: u8 = 7;
pub(crate) const D67_PRED: u8 = 8;
pub(crate) const SMOOTH_PRED: u8 = 9;
pub(crate) const SMOOTH_V_PRED: u8 = 10;
pub(crate) const SMOOTH_H_PRED: u8 = 11;
pub(crate) const PAETH_PRED: u8 = 12;

/// Intra modes evaluated in fast preset vs higher quality presets.
pub(crate) const FAST_INTRA_MODES: &[u8] = &[DC_PRED, V_PRED, H_PRED, SMOOTH_PRED, PAETH_PRED];
pub(crate) const ALL_BASIC_INTRA_MODES: &[u8] = &[
    DC_PRED,
    V_PRED,
    H_PRED,
    SMOOTH_PRED,
    SMOOTH_V_PRED,
    SMOOTH_H_PRED,
    PAETH_PRED,
];

/// AV1 `Intra_Mode_Context[13]` (Spec §8.3.2).
pub(crate) const INTRA_MODE_CONTEXT: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

/// Prepared intra reference edge samples for a square `dim x dim` block.
pub(crate) struct IntraEdges {
    pub(crate) above: [u8; 128],
    pub(crate) left: [u8; 128],
    pub(crate) top_left: u8,
    pub(crate) have_above: bool,
    pub(crate) have_left: bool,
}

impl IntraEdges {
    /// Builds `AboveRow[0..2*dim]`, `LeftCol[0..2*dim]`, and `AboveRow[-1]`
    /// following AV1 Spec §7.11.2.1 verbatim.
    #[allow(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "AV1 §7.11.2.1 neighbor availability flags and plane geometry"
    )]
    pub(crate) fn from_plane(
        plane: &[u8],
        stride: usize,
        max_x: usize,
        max_y: usize,
        x: usize,
        y: usize,
        dim: usize,
        have_above: bool,
        have_left: bool,
        have_above_right: bool,
        have_below_left: bool,
    ) -> Self {
        let mut above = [127_u8; 128];
        let mut left = [129_u8; 128];
        let need = (dim * 2).min(128);

        if have_above {
            let above_limit = max_x.min(x + if have_above_right { 2 * dim } else { dim } - 1);
            let row = &plane[(y - 1) * stride..];
            for (i, dst) in above[..need].iter_mut().enumerate() {
                *dst = row[(x + i).min(above_limit)];
            }
        } else if have_left {
            let val = plane[y * stride + x - 1];
            above[..need].fill(val);
        } else {
            above[..need].fill(127);
        }

        if have_left {
            let left_limit = max_y.min(y + if have_below_left { 2 * dim } else { dim } - 1);
            for (i, dst) in left[..need].iter_mut().enumerate() {
                *dst = plane[(y + i).min(left_limit) * stride + x - 1];
            }
        } else if have_above {
            let val = plane[(y - 1) * stride + x];
            left[..need].fill(val);
        } else {
            left[..need].fill(129);
        }

        let top_left = if have_above && have_left {
            plane[(y - 1) * stride + x - 1]
        } else if have_above {
            plane[(y - 1) * stride + x]
        } else if have_left {
            plane[y * stride + x - 1]
        } else {
            128
        };

        Self {
            above,
            left,
            top_left,
            have_above,
            have_left,
        }
    }
}

fn sm_weights(dim: usize) -> &'static [u16] {
    match dim {
        4 => &SM_WEIGHTS_4,
        8 => &SM_WEIGHTS_8,
        16 => &SM_WEIGHTS_16,
        32 => &SM_WEIGHTS_32,
        _ => &SM_WEIGHTS_64,
    }
}

/// Predicts a square `dim x dim` block into `pred` (row-major, length `dim * dim`).
/// Supports all non-directional modes (`DC`, `V`, `H`, `SMOOTH`, `SMOOTH_V`,
/// `SMOOTH_H`, `PAETH`) matching AV1 Spec §7.11.2 bit-for-bit.
#[allow(
    clippy::too_many_lines,
    reason = "AV1 §7.11.2 intra predictor mode dispatch"
)]
pub(crate) fn predict_intra(edges: &IntraEdges, mode: u8, dim: usize, pred: &mut [u8]) {
    match mode {
        DC_PRED => {
            let val = match (edges.have_above, edges.have_left) {
                (true, true) => {
                    let sum: u32 = edges.left[..dim].iter().map(|&v| u32::from(v)).sum::<u32>()
                        + edges.above[..dim]
                            .iter()
                            .map(|&v| u32::from(v))
                            .sum::<u32>();
                    #[allow(clippy::cast_possible_truncation)]
                    let avg = ((sum + dim as u32) / (2 * dim as u32)) as u8;
                    avg
                }
                (true, false) => {
                    let sum: u32 = edges.above[..dim].iter().map(|&v| u32::from(v)).sum();
                    #[allow(clippy::cast_possible_truncation)]
                    let avg = ((sum + (dim as u32 >> 1)) / dim as u32) as u8;
                    avg
                }
                (false, true) => {
                    let sum: u32 = edges.left[..dim].iter().map(|&v| u32::from(v)).sum();
                    #[allow(clippy::cast_possible_truncation)]
                    let avg = ((sum + (dim as u32 >> 1)) / dim as u32) as u8;
                    avg
                }
                (false, false) => 128,
            };
            pred[..dim * dim].fill(val);
        }
        V_PRED => {
            for r in 0..dim {
                pred[r * dim..(r + 1) * dim].copy_from_slice(&edges.above[..dim]);
            }
        }
        H_PRED => {
            for r in 0..dim {
                pred[r * dim..(r + 1) * dim].fill(edges.left[r]);
            }
        }
        SMOOTH_PRED => {
            let w = sm_weights(dim);
            let bottom_left = i64::from(edges.left[dim - 1]);
            let top_right = i64::from(edges.above[dim - 1]);
            for r in 0..dim {
                let wy = i64::from(w[r]);
                let ly = i64::from(edges.left[r]);
                for c in 0..dim {
                    let wx = i64::from(w[c]);
                    let ax = i64::from(edges.above[c]);
                    let s = wy * ax + (256 - wy) * bottom_left + wx * ly + (256 - wx) * top_right;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        pred[r * dim + c] = round2(s, 9).clamp(0, 255) as u8;
                    }
                }
            }
        }
        SMOOTH_V_PRED => {
            let w = sm_weights(dim);
            let bottom_left = i64::from(edges.left[dim - 1]);
            for r in 0..dim {
                let wy = i64::from(w[r]);
                for c in 0..dim {
                    let ax = i64::from(edges.above[c]);
                    let s = wy * ax + (256 - wy) * bottom_left;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        pred[r * dim + c] = round2(s, 8).clamp(0, 255) as u8;
                    }
                }
            }
        }
        SMOOTH_H_PRED => {
            let w = sm_weights(dim);
            let top_right = i64::from(edges.above[dim - 1]);
            for r in 0..dim {
                let ly = i64::from(edges.left[r]);
                for c in 0..dim {
                    let wx = i64::from(w[c]);
                    let s = wx * ly + (256 - wx) * top_right;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        pred[r * dim + c] = round2(s, 8).clamp(0, 255) as u8;
                    }
                }
            }
        }
        PAETH_PRED => {
            let tl = i32::from(edges.top_left);
            for r in 0..dim {
                let l = i32::from(edges.left[r]);
                for c in 0..dim {
                    let a = i32::from(edges.above[c]);
                    let base = a + l - tl;
                    let pl = (base - l).abs();
                    let pt = (base - a).abs();
                    let ptl = (base - tl).abs();
                    pred[r * dim + c] = if pl <= pt && pl <= ptl {
                        edges.left[r]
                    } else if pt <= ptl {
                        edges.above[c]
                    } else {
                        edges.top_left
                    };
                }
            }
        }
        _ => {
            pred[..dim * dim].fill(128);
        }
    }
}

/// Computes sum of squared errors between `src` (strided) and `pred` (packed `dim x dim`).
#[inline]
pub(crate) fn block_sse(src: &[u8], src_stride: usize, pred: &[u8], dim: usize) -> u64 {
    let mut sse = 0_u64;
    for r in 0..dim {
        let srow = &src[r * src_stride..r * src_stride + dim];
        let prow = &pred[r * dim..(r + 1) * dim];
        for (&s, &p) in srow.iter().zip(prow.iter()) {
            let d = i32::from(s) - i32::from(p);
            #[allow(clippy::cast_sign_loss)]
            {
                sse += (d * d) as u64;
            }
        }
    }
    sse
}

/// Computes sum of absolute differences between `src` (strided) and `pred` (packed `dim x dim`).
#[inline]
pub(crate) fn block_sad(src: &[u8], src_stride: usize, pred: &[u8], dim: usize) -> u64 {
    let mut sad = 0_u64;
    for r in 0..dim {
        let srow = &src[r * src_stride..r * src_stride + dim];
        let prow = &pred[r * dim..(r + 1) * dim];
        for (&s, &p) in srow.iter().zip(prow.iter()) {
            sad += u64::from(s.abs_diff(p));
        }
    }
    sad
}

/// Returns whether `mode` is a directional AV1 intra prediction mode.
pub(crate) const fn is_directional(mode: u8) -> bool {
    matches!(
        mode,
        V_PRED | H_PRED | D45_PRED | D135_PRED | D113_PRED | D157_PRED | D203_PRED | D67_PRED
    )
}
