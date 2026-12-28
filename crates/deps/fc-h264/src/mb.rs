//! Per-slice macroblock prediction, reconstruction and in-loop deblocking
//! (ITU-T H.264 §8.3 (intra), §8.4 (inter), §8.5 (transform), §8.7).

use crate::DecodeError;
pub(crate) use crate::pic::Picture;
use crate::pic::RefEntry;
use crate::tables::{ALPHA_TABLE, BETA_TABLE};

pub(crate) const fn clip3(min: i32, max: i32, v: i32) -> i32 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

pub(crate) fn clip1(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        u8::try_from(v).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "Sp/Si variants are constructed by the decoder slice parser, absent in encoder-only builds"
)]
pub(crate) enum SliceKind {
    P,
    B,
    I,
    Sp,
    Si,
}

impl SliceKind {
    pub(crate) fn from_raw(raw: u32) -> Self {
        match raw % 5 {
            0 => Self::P,
            1 => Self::B,
            2 => Self::I,
            3 => Self::Sp,
            _ => Self::Si,
        }
    }
}

/// Which reference list an MV belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "L1 variant is constructed by the decoder slice parser, absent in encoder-only builds"
)]
pub(crate) enum List {
    L0,
    L1,
}

/// Slice-level decoding context shared by the CAVLC/CABAC MB loops.
pub(crate) struct SliceCtx {
    pub kind: SliceKind,
    pub qp: i32,
    pub refs0: Vec<RefEntry>,
    pub refs1: Vec<RefEntry>,
    pub weighted_pred: bool,
    pub weighted_bipred: u32,
    /// (log2wd, weights per ref index) for luma and chroma.
    pub pred_weight0: Vec<WeightSet>,
    pub pred_weight1: Vec<WeightSet>,
    pub direct_spatial: bool,
    pub num_ref_l0: u32,
    pub num_ref_l1: u32,
    /// POC of the picture being decoded (implicit weighted bipred).
    pub poc_curr: i32,
    pub direct_8x8_inference: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WeightSet {
    pub luma_log2wd: u32,
    pub luma_weight: i32,
    pub luma_offset: i32,
    pub chroma_log2wd: u32,
    pub chroma_weight_u: i32,
    pub chroma_weight_v: i32,
    pub chroma_offset_u: i32,
    pub chroma_offset_v: i32,
}

/// Per-picture neighbour state needed by prediction and CAVLC/CABAC context
/// derivation. Indexed in raster order.
/// Sentinel for "no reference picture" in `ref0_pic`/`ref1_pic`.
pub(crate) const NO_REF_PIC: i32 = i32::MIN;

#[derive(Debug, Clone)]
pub(crate) struct MbState {
    pub mb_w: usize,
    pub mb_h: usize,
    /// Per-MB QP (luma).
    pub mb_qp: Vec<u8>,
    pub mb_is_intra: Vec<bool>,
    /// MB coded as intra 4x4 (incl. 8x8 transform): neighbour-mode derivation
    /// uses stored per-block modes; other intra MBs contribute DC.
    pub mb_intra4x4: Vec<bool>,
    /// Raw `mb_type` code (slice dependent).
    pub mb_type: Vec<u16>,
    /// Slice index that coded each MB (neighbours across slices are
    /// unavailable).
    pub mb_slice: Vec<u32>,
    /// Intra 4x4 prediction modes per 4x4 luma block (-1 = unavailable).
    pub intra4: Vec<i8>,
    /// Intra 16x16 mode per MB (-1 = none).
    pub intra16: Vec<i8>,
    /// Chroma intra mode per MB (-1 = none).
    pub chroma_mode: Vec<i8>,
    /// CABAC `transform_size_8x8` flag per MB.
    pub transform8: Vec<bool>,
    /// Non-zero counts: luma 4x4 blocks, I16 DC, I16 AC (16 per MB),
    /// chroma AC (8 per MB) and chroma DC counts (U/V per MB).
    pub nz_luma4: Vec<u8>,
    pub nz_luma_dc: Vec<u8>,
    pub nz_luma_ac: Vec<u8>,
    pub nz_chroma_ac: Vec<u8>,
    pub nz_chroma_dc_u: Vec<u8>,
    pub nz_chroma_dc_v: Vec<u8>,
    /// Motion vectors per 4x4 block, quarter-pel units; ref -1 = unavailable.
    pub mv_l0: Vec<(i32, i32)>,
    pub mv_l1: Vec<(i32, i32)>,
    pub ref_l0: Vec<i8>,
    pub ref_l1: Vec<i8>,
    /// POC of each block's L0/L1 reference picture (`NO_REF_PIC` = none).
    /// Deblocking compares reference *pictures*, which list indices cannot
    /// express across lists (spec §8.7.4.2).
    pub ref0_pic: Vec<i32>,
    pub ref1_pic: Vec<i32>,
    /// Coded block pattern bits.
    pub cbp_luma: Vec<u8>,
    pub cbp_chroma: Vec<u8>,
    /// CABAC skip flag per MB.
    pub mb_skipped: Vec<bool>,
    /// MB decoded with direct prediction (B slices).
    pub mb_direct: Vec<bool>,
    /// Absolute MVDs per 4x4 block (capped at 70) for CABAC contexts.
    pub mvd_abs_l0: Vec<(u16, u16)>,
    pub mvd_abs_l1: Vec<(u16, u16)>,
    /// Per-4x4-block "already decoded in this picture" flags. MVP neighbour
    /// availability needs decode-order knowledge: a same-slice block of a
    /// not-yet-decoded partition (e.g. the top-right quadrant while predicting
    /// the bottom-left) is unavailable even though its slice matches.
    pub coded4: Vec<bool>,
    /// L1 counterpart of `coded4`: the bitstream completes the L0 pass
    /// before L1, so L0-coded blocks must not read as L1-coded when their
    /// L1 motion vectors have not been decoded yet.
    pub coded4_l1: Vec<bool>,
    /// Per-4x4-block direct-mode flag (`B_Direct` sub-partitions inside
    /// `B_8x8` MBs keep `mb_direct` false): `CABAC` `ref_idx` contexts must
    /// exclude direct sub-blocks like whole direct macroblocks.
    pub direct4: Vec<bool>,
    /// `constrained_intra_pred_flag` of the picture being decoded:
    /// inter-coded neighbours are then unavailable for intra prediction.
    pub constrained_intra: bool,
    /// Per-MB `disable_deblocking_filter_idc` of the coding slice
    /// (deblocking boundary control is per-slice, spec §8.7.2).
    pub mb_deblock_idc: Vec<u8>,
    /// Per-MB deblocking offset pair of the coding slice.
    pub mb_alpha_off: Vec<i32>,
    pub mb_beta_off: Vec<i32>,
}

/// Fallible fixed-size allocation (R-MEM-02) for state arrays sized from
/// untrusted SPS geometry.
fn fallible_vec<T: Clone>(elem: T, n: usize) -> Result<Vec<T>, DecodeError> {
    let mut v: Vec<T> = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| DecodeError::Invalid("allocation"))?;
    v.resize(n, elem);
    Ok(v)
}

impl MbState {
    pub(crate) fn new(mb_w: usize, mb_h: usize) -> Result<Self, DecodeError> {
        let nmb = mb_w
            .checked_mul(mb_h)
            .ok_or(DecodeError::Invalid("mb count"))?;
        let n4 = nmb
            .checked_mul(16)
            .ok_or(DecodeError::Invalid("mb count"))?;
        let mut st = Self {
            mb_w,
            mb_h,
            mb_qp: fallible_vec(0, nmb)?,
            mb_is_intra: fallible_vec(false, nmb)?,
            mb_intra4x4: fallible_vec(false, nmb)?,
            mb_type: fallible_vec(0, nmb)?,
            mb_slice: fallible_vec(u32::MAX, nmb)?,
            intra4: fallible_vec(-1, n4)?,
            intra16: fallible_vec(-1, nmb)?,
            chroma_mode: fallible_vec(-1, nmb)?,
            transform8: fallible_vec(false, nmb)?,
            nz_luma4: fallible_vec(0, n4)?,
            nz_luma_dc: fallible_vec(0, nmb)?,
            nz_luma_ac: fallible_vec(0, nmb.saturating_mul(16))?,
            nz_chroma_ac: fallible_vec(0, nmb.saturating_mul(8))?,
            nz_chroma_dc_u: fallible_vec(0, nmb)?,
            nz_chroma_dc_v: fallible_vec(0, nmb)?,
            mv_l0: fallible_vec((0, 0), n4)?,
            mv_l1: fallible_vec((0, 0), n4)?,
            ref_l0: fallible_vec(-1, n4)?,
            ref_l1: fallible_vec(-1, n4)?,
            ref0_pic: fallible_vec(NO_REF_PIC, n4)?,
            ref1_pic: fallible_vec(NO_REF_PIC, n4)?,
            cbp_luma: fallible_vec(0, nmb)?,
            cbp_chroma: fallible_vec(0, nmb)?,
            mb_skipped: fallible_vec(false, nmb)?,
            mb_direct: fallible_vec(false, nmb)?,
            mvd_abs_l0: fallible_vec((0, 0), n4)?,
            mvd_abs_l1: fallible_vec((0, 0), n4)?,
            coded4: fallible_vec(false, n4)?,
            coded4_l1: fallible_vec(false, n4)?,
            direct4: fallible_vec(false, n4)?,
            constrained_intra: false,
            mb_deblock_idc: fallible_vec(0, nmb)?,
            mb_alpha_off: fallible_vec(0, nmb)?,
            mb_beta_off: fallible_vec(0, nmb)?,
        };
        st.mb_qp.iter_mut().for_each(|v| *v = 0);
        Ok(st)
    }

    /// Record each block's reference-picture POCs from the slice lists
    /// (called once per MB right after decode, when `ref_l0`/`ref_l1` hold
    /// list indices into `refs0`/`refs1`).
    pub(crate) fn fill_ref_pics(
        &mut self,
        mb_x: i32,
        mb_y: i32,
        refs0: &[crate::pic::RefEntry],
        refs1: &[crate::pic::RefEntry],
    ) {
        for by in 0..4_i32 {
            for bx in 0..4_i32 {
                let Some(blk) = self.block4_index(mb_x * 4 + bx, mb_y * 4 + by) else {
                    continue;
                };
                self.ref0_pic[blk] = if self.ref_l0[blk] >= 0 {
                    refs0
                        .get(self.ref_l0[blk].cast_unsigned() as usize)
                        .map_or(NO_REF_PIC, |e| e.poc)
                } else {
                    NO_REF_PIC
                };
                self.ref1_pic[blk] = if self.ref_l1[blk] >= 0 {
                    refs1
                        .get(self.ref_l1[blk].cast_unsigned() as usize)
                        .map_or(NO_REF_PIC, |e| e.poc)
                } else {
                    NO_REF_PIC
                };
            }
        }
    }

    pub(crate) fn mb_index(&self, mb_x: i32, mb_y: i32) -> Option<usize> {
        if mb_x < 0 || mb_y < 0 {
            return None;
        }
        let (x, y) = (
            (mb_x).cast_unsigned() as usize,
            (mb_y).cast_unsigned() as usize,
        );
        if x >= self.mb_w || y >= self.mb_h {
            return None;
        }
        Some(y * self.mb_w + x)
    }

    /// Neighbour MB available in the same slice (for prediction purposes)?
    pub(crate) fn mb_available(&self, mb_x: i32, mb_y: i32, slice_id: u32) -> Option<usize> {
        let idx = self.mb_index(mb_x, mb_y)?;
        if self.mb_slice[idx] == slice_id {
            Some(idx)
        } else {
            None
        }
    }

    /// 4x4-grid neighbor block index.
    pub(crate) fn block4_index(&self, bx: i32, by: i32) -> Option<usize> {
        if bx < 0 || by < 0 {
            return None;
        }
        let (x, y) = ((bx).cast_unsigned() as usize, (by).cast_unsigned() as usize);
        let w4 = self.mb_w * 4;
        let h4 = self.mb_h * 4;
        if x >= w4 || y >= h4 {
            return None;
        }
        Some(y * w4 + x)
    }

    pub(crate) fn w4(&self) -> usize {
        self.mb_w * 4
    }

    /// Mark all 16 blocks of an MB decoded (intra / PCM / skip paths that do
    /// not commit per-partition motion).
    pub(crate) fn mark_mb_coded(&mut self, mb_x: i32, mb_y: i32) {
        for by in 0..4_i32 {
            for bx in 0..4_i32 {
                if let Some(idx) = self.block4_index(mb_x * 4 + bx, mb_y * 4 + by) {
                    self.coded4[idx] = true;
                    self.coded4_l1[idx] = true;
                }
            }
        }
    }

    /// Whether the 4x4 block at `(bx, by)` is already decoded in this picture
    /// and belongs to `slice_id` (MVP neighbour availability).
    pub(crate) fn block_decoded_in_slice(
        &self,
        bx: i32,
        by: i32,
        slice_id: u32,
        list: List,
    ) -> bool {
        let Some(mb_idx) = self.mb_index(bx.div_euclid(4), by.div_euclid(4)) else {
            return false;
        };
        if self.mb_slice[mb_idx] != slice_id {
            return false;
        }
        match self.block4_index(bx, by) {
            Some(idx) => match list {
                List::L0 => self.coded4[idx],
                List::L1 => self.coded4_l1[idx],
            },
            None => false,
        }
    }

    /// Positionally mark a partition's blocks coded for both lists.
    /// Used where the partition's own turn is now (whole-MB direct);
    /// group-wise turns mark per list in the MV passes instead.
    pub(crate) fn mark_partition_coded(
        &mut self,
        mb_x: i32,
        mb_y: i32,
        part: &crate::cavlc_dec::Partition,
    ) {
        for yy in part.by..part.by + part.bh {
            for xx in part.bx..part.bx + part.bw {
                if let Some(idx) = self.block4_index(mb_x * 4 + xx, mb_y * 4 + yy) {
                    self.coded4[idx] = true;
                    self.coded4_l1[idx] = true;
                }
            }
        }
    }
}

/// Fetch a luma sample from a reference picture with edge clamping.
/// Signed coordinates must be clamped in `i32` before the cast: a negative
/// MC tap cast straight to `usize` wraps to the opposite picture edge.
pub(crate) fn ref_luma(pic: &Picture, x: i32, y: i32) -> i32 {
    let cx = (x.clamp(
        0,
        i32::try_from(pic.coded_w.saturating_sub(1)).unwrap_or(i32::MAX),
    ))
    .cast_unsigned() as usize;
    let cy = (y.clamp(
        0,
        i32::try_from(pic.coded_h.saturating_sub(1)).unwrap_or(i32::MAX),
    ))
    .cast_unsigned() as usize;
    i32::from(pic.luma(cx, cy))
}

pub(crate) fn ref_u(pic: &Picture, x: i32, y: i32) -> i32 {
    let cw = i32::try_from(pic.coded_w / 2).unwrap_or(i32::MAX);
    let ch = i32::try_from(pic.coded_h / 2).unwrap_or(i32::MAX);
    let cx = (x.clamp(0, (cw - 1).max(0))).cast_unsigned() as usize;
    let cy = (y.clamp(0, (ch - 1).max(0))).cast_unsigned() as usize;
    i32::from(pic.chroma_u(cx, cy))
}

pub(crate) fn ref_v(pic: &Picture, x: i32, y: i32) -> i32 {
    let cw = i32::try_from(pic.coded_w / 2).unwrap_or(i32::MAX);
    let ch = i32::try_from(pic.coded_h / 2).unwrap_or(i32::MAX);
    let cx = (x.clamp(0, (cw - 1).max(0))).cast_unsigned() as usize;
    let cy = (y.clamp(0, (ch - 1).max(0))).cast_unsigned() as usize;
    i32::from(pic.chroma_v(cx, cy))
}

/// Quarter-pel luma motion compensation for one block into `dst`
/// (row-major, no stride), size `w`x`h`, MV in quarter-pel units relative
/// to block origin `(ox, oy)` in the reference.
///
/// Plane formulation (spec §8.4.2.2.1): with the 6-tap centred between
/// samples 0/+1 (`[1,-5,20,20,-5,1]` over offsets −2..+3), the half-pel
/// planes b (horiz), h (vert), m (vert at x+1), s (horiz at y+1) and the 2-D
/// plane j combine per fraction. Quarter positions average planes; they do
/// not re-filter the other axis (separable two-pass filtering rounds
/// differently and was wrong here).
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter coordinates follow spec process notation (x/y/z block positions)"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
pub(crate) fn mc_luma_block(
    pic: &Picture,
    ox: i32,
    oy: i32,
    mvx: i32,
    mvy: i32,
    w: usize,
    h: usize,
    dst: &mut [u8],
) {
    let ix = ox + mvx.div_euclid(4);
    let iy = oy + mvy.div_euclid(4);
    let fx = mvx.rem_euclid(4);
    let fy = mvy.rem_euclid(4);
    if fx == 0 && fy == 0 {
        for yy in 0..h {
            for xx in 0..w {
                let idx = yy * w + xx;
                if idx < dst.len() {
                    dst[idx] = u8::try_from(
                        ref_luma(
                            pic,
                            ix + i32::try_from(xx).unwrap_or(0),
                            iy + i32::try_from(yy).unwrap_or(0),
                        )
                        .clamp(0, 255),
                    )
                    .unwrap_or(0);
                }
            }
        }
        return;
    }
    // Integer tile with 2-sample halo on the low side and 3 on the high
    // side: tile[r][c] = S(ix+c-2, iy+r-2), size (w+5) x (h+5) — plus one
    // extra row/col worth of taps for the m/s planes (covered: x+1 needs
    // bv at col w (tile col w+2, taps to w+7 = tile width w+5? see below).
    let tw = w + 5;
    let th = h + 5;
    let mut tile = vec![0_i32; tw.saturating_mul(th)];
    for r in 0..th {
        for c in 0..tw {
            tile[r * tw + c] = ref_luma(
                pic,
                ix + i32::try_from(c).unwrap_or(0) - 2,
                iy + i32::try_from(r).unwrap_or(0) - 2,
            );
        }
    }
    let t = |x: i32, y: i32| tile[(y).cast_unsigned() as usize * tw + (x).cast_unsigned() as usize];
    let hor6 = |x: usize, y: usize| -> i32 {
        // Row y (0-based tile row), centred between tile cols x+2 and x+3,
        // i.e. samples (ix+x-2..ix+x+3) with 20s at ix+x, ix+x+1.
        let r = y * tw;
        tile[r + x] - 5 * tile[r + x + 1] + 20 * tile[r + x + 2] + 20 * tile[r + x + 3]
            - 5 * tile[r + x + 4]
            + tile[r + x + 5]
    };
    let ver6 = |x: usize, y: usize| -> i32 {
        tile[y * tw + x] - 5 * tile[(y + 1) * tw + x]
            + 20 * tile[(y + 2) * tw + x]
            + 20 * tile[(y + 3) * tw + x]
            - 5 * tile[(y + 4) * tw + x]
            + tile[(y + 5) * tw + x]
    };
    let clip = |v: i32| v.clamp(0, 255);
    for yy in 0..h {
        for xx in 0..w {
            // Tile coords of integer sample (ix+xx, iy+yy): (xx+2, yy+2).
            let tcx = xx + 2;
            let tcy = yy + 2;
            let g00 = t(
                i32::try_from(tcx).unwrap_or(0),
                i32::try_from(tcy).unwrap_or(0),
            );
            let b = clip((hor6(xx, tcy) + 16) >> 5); // (0.5, 0)
            let hv = clip((ver6(tcx, yy) + 16) >> 5); // (0, 0.5)
            let m = clip((ver6(tcx + 1, yy) + 16) >> 5); // (1, 0.5)
            let s = clip((hor6(xx, tcy + 1) + 16) >> 5); // (0.5, 1)
            let v = match (fx, fy) {
                (1, 0) => (g00 + b + 1) >> 1,
                (2, 0) => b,
                (3, 0) => {
                    (t(
                        i32::try_from(tcx).unwrap_or(0) + 1,
                        i32::try_from(tcy).unwrap_or(0),
                    ) + b
                        + 1)
                        >> 1
                }
                (0, 1) => (g00 + hv + 1) >> 1,
                (1, 1) => (b + hv + 1) >> 1,
                (2, 1) => {
                    let j1 = hor6(xx, tcy - 2) - 5 * hor6(xx, tcy - 1)
                        + 20 * hor6(xx, tcy)
                        + 20 * hor6(xx, tcy + 1)
                        - 5 * hor6(xx, tcy + 2)
                        + hor6(xx, tcy + 3);
                    let j = clip((j1 + 512) >> 10);
                    (b + j + 1) >> 1
                }
                (3, 1) => (b + m + 1) >> 1,
                (0, 2) => hv,
                (1, 2) => {
                    let j1 = hor6(xx, tcy - 2) - 5 * hor6(xx, tcy - 1)
                        + 20 * hor6(xx, tcy)
                        + 20 * hor6(xx, tcy + 1)
                        - 5 * hor6(xx, tcy + 2)
                        + hor6(xx, tcy + 3);
                    let j = clip((j1 + 512) >> 10);
                    (hv + j + 1) >> 1
                }
                (2, 2) => {
                    let j1 = hor6(xx, tcy - 2) - 5 * hor6(xx, tcy - 1)
                        + 20 * hor6(xx, tcy)
                        + 20 * hor6(xx, tcy + 1)
                        - 5 * hor6(xx, tcy + 2)
                        + hor6(xx, tcy + 3);
                    clip((j1 + 512) >> 10)
                }
                (3, 2) => {
                    let j1 = hor6(xx, tcy - 2) - 5 * hor6(xx, tcy - 1)
                        + 20 * hor6(xx, tcy)
                        + 20 * hor6(xx, tcy + 1)
                        - 5 * hor6(xx, tcy + 2)
                        + hor6(xx, tcy + 3);
                    let j = clip((j1 + 512) >> 10);
                    (j + m + 1) >> 1
                }
                (0, 3) => {
                    (t(
                        i32::try_from(tcx).unwrap_or(0),
                        i32::try_from(tcy).unwrap_or(0) + 1,
                    ) + hv
                        + 1)
                        >> 1
                }
                (1, 3) => (hv + s + 1) >> 1,
                (2, 3) => {
                    let j1 = hor6(xx, tcy - 2) - 5 * hor6(xx, tcy - 1)
                        + 20 * hor6(xx, tcy)
                        + 20 * hor6(xx, tcy + 1)
                        - 5 * hor6(xx, tcy + 2)
                        + hor6(xx, tcy + 3);
                    let j = clip((j1 + 512) >> 10);
                    (j + s + 1) >> 1
                }
                _ => (m + s + 1) >> 1,
            };
            let idx = yy * w + xx;
            if idx < dst.len() {
                dst[idx] = u8::try_from(clip(v)).unwrap_or(0);
            }
        }
    }
}

/// Chroma motion compensation for one chroma block (spec §8.4.2.2.2).
/// `mvx`/`mvy` are the luma MV in quarter-pel units; chroma positions are
/// eighths of a chroma sample, interpolated with the bilinear
/// `(A·wa + B·wb + C·wc + D·wd + 32) >> 6` kernel.
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter coordinates follow spec process notation (x/y/z block positions)"
)]
pub(crate) fn mc_chroma_block(
    pic: &Picture,
    ox: i32,
    oy: i32,
    mvx: i32,
    mvy: i32,
    w: usize,
    h: usize,
    dst_u: &mut [u8],
    dst_v: &mut [u8],
) {
    let ix = ox + (mvx >> 3);
    let iy = oy + (mvy >> 3);
    let fx = mvx & 7;
    let fy = mvy & 7;
    let wa = (8 - fx) * (8 - fy);
    let wb = fx * (8 - fy);
    let wc = (8 - fx) * fy;
    let wd = fx * fy;
    for yy in 0..h {
        for xx in 0..w {
            let x = ix + i32::try_from(xx).unwrap_or(0);
            let y = iy + i32::try_from(yy).unwrap_or(0);
            let sample = |get: &dyn Fn(&Picture, i32, i32) -> i32| -> i32 {
                let a = get(pic, x, y);
                let b = get(pic, x + 1, y);
                let c = get(pic, x, y + 1);
                let d = get(pic, x + 1, y + 1);
                (wa * a + wb * b + wc * c + wd * d + 32) >> 6
            };
            let iu = yy * w + xx;
            if iu < dst_u.len() {
                dst_u[iu] = u8::try_from(sample(&ref_u).clamp(0, 255)).unwrap_or(0);
            }
            if iu < dst_v.len() {
                dst_v[iu] = u8::try_from(sample(&ref_v).clamp(0, 255)).unwrap_or(0);
            }
        }
    }
}

/// Apply explicit weighted prediction to a luma block in place (spec
/// §8.4.2.3.2: `((w*s + round) >> log2wd) + offset` — the offset is added
/// after the shift, not before).
pub(crate) fn apply_weight_luma(dst: &mut [u8], wset: &WeightSet) {
    let add = if wset.luma_log2wd == 0 {
        0
    } else {
        1_i32 << (wset.luma_log2wd - 1).min(7)
    };
    for s in dst.iter_mut() {
        let v = ((i32::from(*s) * wset.luma_weight + add) >> wset.luma_log2wd.min(7))
            + wset.luma_offset;
        *s = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
    }
}

/// Apply explicit weighted prediction to chroma blocks in place (spec
/// §8.4.2.3.2: offset added after the shift, as for luma).
pub(crate) fn apply_weight_chroma(dst_u: &mut [u8], dst_v: &mut [u8], wset: &WeightSet) {
    let add = if wset.chroma_log2wd == 0 {
        0
    } else {
        1_i32 << (wset.chroma_log2wd - 1).min(7)
    };
    for (i, s) in dst_u.iter_mut().enumerate() {
        let v = ((i32::from(*s) * wset.chroma_weight_u + add) >> wset.chroma_log2wd.min(7))
            + wset.chroma_offset_u;
        *s = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
        if i < dst_v.len() {
            dst_v[i] = u8::try_from(
                (((i32::from(dst_v[i]) * wset.chroma_weight_v + add) >> wset.chroma_log2wd.min(7))
                    + wset.chroma_offset_v)
                    .clamp(0, 255),
            )
            .unwrap_or(0);
        }
    }
}

/// B-slice averaging of two prediction blocks (spec rounding).
pub(crate) fn average_blocks(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for (i, s) in dst.iter_mut().enumerate() {
        let (x, y) = (
            a.get(i).copied().unwrap_or(0),
            b.get(i).copied().unwrap_or(0),
        );
        *s = u8::try_from((i32::from(x) + i32::from(y) + 1) >> 1).unwrap_or(0);
    }
}

// ---------------------------------------------------------------------------
// Deblocking (spec §8.7/8.8): alpha/beta from tables, boundary strength
// from neighbouring modes/MVs/CBP as supplied by the caller.
// ---------------------------------------------------------------------------

/// Deblocking (spec §8.7): alpha/beta/tc indexed by `QAvg` and offsets;
/// weak filter shapes below are the §8.7.2.2/§8.7.3.2 equations, the
/// strong (bS==4) filter is §8.7.2.3/§8.7.3.3.
pub(crate) fn ab_tc(
    q_avg: i32,
    alpha_offset: i32,
    beta_offset: i32,
    strength: i32,
    chroma: bool,
) -> (i32, i32, i32) {
    // Table layout: index = QAvg + 52 + offset (spec Tables 8-18/8-19
    // flattened with the offset axis shifted by 52).
    let idx = |off: i32| -> usize { (q_avg + 52 + off).clamp(0, 155).cast_unsigned() as usize };
    let ia = idx(alpha_offset);
    let ib = idx(beta_offset);
    let alpha = i32::from(ALPHA_TABLE[ia]);
    let beta = i32::from(BETA_TABLE[ib]);
    let mut tc = i32::from(
        crate::tables::TC0_TABLE[ia * 4 + (strength.clamp(0, 3)).cast_unsigned() as usize],
    );
    if chroma {
        tc += 1;
    }
    (alpha, beta, tc)
}

/// One filtered luma sample row across a vertical edge (weak filter).
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn weak_luma_sample(
    p2: i32,
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    q2: i32,
    alpha: i32,
    beta: i32,
    tc0: i32,
    out: &mut [i32; 6],
) {
    out.copy_from_slice(&[p2, p1, p0, q0, q1, q2]);
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        let mut tc = tc0;
        if (p2 - p0).abs() < beta {
            out[1] = p1 + clip3(-tc0, tc0, ((p2 + ((p0 + q0 + 1) >> 1)) >> 1) - p1);
            tc += 1;
        } else {
            out[1] = p1;
        }
        if (q2 - q0).abs() < beta {
            out[4] = q1 + clip3(-tc0, tc0, ((q2 + ((p0 + q0 + 1) >> 1)) >> 1) - q1);
            tc += 1;
        } else {
            out[4] = q1;
        }
        let delta = clip3(-tc, tc, (((q0 - p0) * 4) + (p1 - q1) + 4) >> 3);
        out[2] = p0 + delta;
        out[3] = q0 - delta;
    } else {
        out.copy_from_slice(&[p2, p1, p0, q0, q1, q2]);
    }
}

/// One filtered luma sample row across a vertical edge (strong filter).
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn strong_luma_sample(
    p3: i32,
    p2: i32,
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
    alpha: i32,
    beta: i32,
    out: &mut [i32; 8],
) {
    out.copy_from_slice(&[p3, p2, p1, p0, q0, q1, q2, q3]);
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        if (p0 - q0).abs() < ((alpha >> 2) + 2) {
            if (p2 - p0).abs() < beta {
                out[3] = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
                out[2] = (p2 + p1 + p0 + q0 + 2) >> 2;
                out[1] = (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3;
            } else {
                out[3] = (2 * p1 + p0 + q1 + 2) >> 2;
            }
            if (q2 - q0).abs() < beta {
                out[4] = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
                out[5] = (p0 + q0 + q1 + q2 + 2) >> 2;
                out[6] = (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3;
            } else {
                out[4] = (2 * q1 + q0 + p1 + 2) >> 2;
            }
        } else {
            out[3] = (2 * p1 + p0 + q1 + 2) >> 2;
            out[4] = (2 * q1 + q0 + p1 + 2) >> 2;
        }
    }
}

/// One filtered chroma sample row across a vertical edge (weak filter).
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn weak_chroma_sample(
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    alpha: i32,
    beta: i32,
    tc: i32,
    out: &mut [i32; 4],
) {
    out.copy_from_slice(&[p1, p0, q0, q1]);
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        let delta = clip3(-tc, tc, ((q0 - p0) * 4 + (p1 - q1) + 4) >> 3);
        out[1] = p0 + delta;
        out[2] = q0 - delta;
    }
}

/// One filtered chroma sample row across a vertical edge (strong filter:
/// same two-tap equations as weak-intra chroma, spec §8.7.3.3).
fn strong_chroma_sample(
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    alpha: i32,
    beta: i32,
    out: &mut [i32; 4],
) {
    out.copy_from_slice(&[p1, p0, q0, q1]);
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        out[1] = (2 * p1 + p0 + q1 + 2) >> 2;
        out[2] = (2 * q1 + q0 + p1 + 2) >> 2;
    }
}

/// Chroma QP derivation (spec §8.5.5): the offset is added to `QPy` first,
/// then the `ChromaQPTable` lookup (not the other way round).
pub(crate) fn chroma_qp(qp_y: i32, offset: i32) -> i32 {
    let idx = (qp_y + offset).clamp(0, 51).cast_unsigned() as usize;
    i32::from(crate::tables::CHROMA_QP8[idx])
}

/// Deblock the whole picture: vertical edges first, then horizontal
/// (§8.7 process order). Edges at slice boundaries are not filtered.
/// `alpha_offset`/`beta_offset` are the picture-level offsets (all slices
/// of a picture share them in practice; the first slice's values win if
/// they differ — decoders re-derive per slice, but filtering is a
/// picture-level process in the reference model).
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
pub(crate) fn deblock_picture(
    pic: &mut Picture,
    st: &MbState,
    chroma_offset: i32,
    second_chroma_offset: i32,
    is_b: bool,
) {
    deblock_range(pic, st, chroma_offset, second_chroma_offset, is_b, None);
}

/// Boundary strength (spec §8.7.4): intra-adjacent edges are strong (4)
/// at macroblock boundaries and weak (3) inside an intra macroblock;
/// inter edges are 2 when either adjacent block has coefficients or the
/// motion differs (>= 1 sample in either component, or ref differs), else 1.
fn boundary_strength2(
    st: &MbState,
    p_mb: usize,
    q_mb: usize,
    internal: bool,
    p_block: usize,
    q_block: usize,
    is_b: bool,
) -> i32 {
    if st.mb_is_intra[p_mb] || st.mb_is_intra[q_mb] {
        return if internal { 3 } else { 4 };
    }
    if st.nz_luma4[p_block] > 0 || st.nz_luma4[q_block] > 0 {
        return 2;
    }
    i32::from(mv_differs(st, p_block, q_block, is_b))
}

/// MV/ref difference test for boundary strength (spec §8.7.4.2): each
/// block contributes its used slots (list 0 slot when it has a reference
/// picture, list 1 slot likewise). Reference pictures are compared by POC
/// (list indices are meaningless across lists). Differing slot counts
/// differ; one slot compares ref and MV (far = at least one sample in
/// either component); two slots match directly or swapped, with the
/// equal-ref special case.
/// One used prediction slot for `mv_differs`: (reference-picture POC, MV).
type MvRefSlot = (i32, (i32, i32));

fn mv_differs(st: &MbState, p: usize, q: usize, _is_b: bool) -> bool {
    let far = |a: (i32, i32), b: (i32, i32)| {
        (a.0 - b.0).unsigned_abs() >= 4 || (a.1 - b.1).unsigned_abs() >= 4
    };
    let used = |b: usize| -> ([MvRefSlot; 2], usize) {
        let mut v = [(NO_REF_PIC, (0, 0)); 2];
        let mut n = 0_usize;
        if st.ref0_pic[b] != NO_REF_PIC {
            v[n] = (st.ref0_pic[b], st.mv_l0[b]);
            n += 1;
        }
        if st.ref1_pic[b] != NO_REF_PIC {
            v[n] = (st.ref1_pic[b], st.mv_l1[b]);
            n += 1;
        }
        (v, n)
    };
    let (pv, pn) = used(p);
    let (qv, qn) = used(q);
    if pn != qn {
        return true;
    }
    match pn {
        0 => false,
        1 => pv[0].0 != qv[0].0 || far(pv[0].1, qv[0].1),
        _ => {
            let direct = !far(pv[0].1, qv[0].1) && !far(pv[1].1, qv[1].1);
            let swap = !far(pv[0].1, qv[1].1) && !far(pv[1].1, qv[0].1);
            if pv[0].0 == pv[1].0 {
                qv[0].0 != pv[0].0 || qv[1].0 != pv[0].0 || !(direct || swap)
            } else if pv[0].0 == qv[0].0 && pv[1].0 == qv[1].0 {
                !direct
            } else if pv[0].0 == qv[1].0 && pv[1].0 == qv[0].0 {
                !swap
            } else {
                true
            }
        }
    }
}

/// Deblock one macroblock row segment (spec §8.7 process order:
/// per-macroblock vertical edges then horizontal edges, macroblocks in
/// raster order). `row_filter = Some((mb_y, x_from, x_to))` restricts to
/// that row segment; `None` covers the whole picture.
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
pub(crate) fn deblock_range(
    pic: &mut Picture,
    st: &MbState,
    chroma_offset: i32,
    second_chroma_offset: i32,
    is_b: bool,
    row_filter: Option<(usize, usize, usize)>,
) {
    let (mb_w, mb_h) = (st.mb_w, st.mb_h);
    let w4 = st.w4();
    let rows: Vec<(usize, usize, usize)> = match row_filter {
        None => (0..mb_h).map(|y| (y, 0, mb_w)).collect(),
        Some((ry, xf, xt)) => vec![(ry, xf.min(xt), xt.min(mb_w))],
    };
    for (mby, xf, xt) in rows {
        for mbx in xf..xt {
            let mb = mby * mb_w + mbx;
            let qp = i32::from(st.mb_qp[mb]);
            // Per-slice deblocking control (spec §8.7.2): the Q-side
            // slice's idc governs each edge — 1 disables filtering in
            // that slice, 2 suppresses only cross-slice boundaries,
            // 0 filters everywhere.
            let q_idc = st.mb_deblock_idc[mb];
            let alpha_offset = st.mb_alpha_off[mb];
            let beta_offset = st.mb_beta_off[mb];
            // Vertical edges: boundary (if mbx > 0) then internal.
            if mbx > 0 {
                let p_mb = mby * mb_w + (mbx - 1);
                if q_idc == 0 || (q_idc == 2 && st.mb_slice[p_mb] == st.mb_slice[mb]) {
                    filter_vertical_luma_mb(
                        pic,
                        st,
                        p_mb,
                        mb,
                        i32::try_from(mbx * 16).unwrap_or(0),
                        mby,
                        alpha_offset,
                        beta_offset,
                        is_b,
                    );
                    filter_vertical_chroma_mb(
                        pic,
                        st,
                        p_mb,
                        mb,
                        i32::try_from(mbx * 8).unwrap_or(0),
                        mby,
                        alpha_offset,
                        beta_offset,
                        chroma_offset,
                        second_chroma_offset,
                        is_b,
                    );
                }
            }
            for k in 1..4_i32 {
                // 8x8-transform MBs: edges inside an 8x8 block (k=1,3) are
                // not filtered (spec §8.7.2.1, bS=0 there).
                if q_idc != 1 && !(st.transform8[mb] && k != 2) {
                    let edge_x = i32::try_from(mbx * 16).unwrap_or(0) + 4 * k;
                    filter_vertical_luma_mb(
                        pic,
                        st,
                        mb,
                        mb,
                        edge_x,
                        mby,
                        alpha_offset,
                        beta_offset,
                        is_b,
                    );
                }
                // 4:2:0 chroma: internal edges filtered only at the centre
                // (chroma offset 4); offsets 2 and 6 are not filtered.
                if q_idc != 1 && k == 2 {
                    filter_vertical_chroma_mb(
                        pic,
                        st,
                        mb,
                        mb,
                        i32::try_from(mbx * 8).unwrap_or(0) + 2 * k,
                        mby,
                        alpha_offset,
                        beta_offset,
                        chroma_offset,
                        second_chroma_offset,
                        is_b,
                    );
                }
            }
            // Horizontal edges: boundary (if mby > 0) then internal.
            if mby > 0 {
                let p_mb = (mby - 1) * mb_w + mbx;
                if q_idc == 0 || (q_idc == 2 && st.mb_slice[p_mb] == st.mb_slice[mb]) {
                    filter_horizontal_luma_mb(
                        pic,
                        st,
                        p_mb,
                        mb,
                        i32::try_from(mby * 16).unwrap_or(0),
                        mbx,
                        alpha_offset,
                        beta_offset,
                        is_b,
                    );
                    filter_horizontal_chroma_mb(
                        pic,
                        st,
                        p_mb,
                        mb,
                        i32::try_from(mby * 8).unwrap_or(0),
                        mbx,
                        alpha_offset,
                        beta_offset,
                        chroma_offset,
                        second_chroma_offset,
                        is_b,
                    );
                }
            }
            for k in 1..4_i32 {
                if q_idc != 1 && !(st.transform8[mb] && k != 2) {
                    let edge_y = i32::try_from(mby * 16).unwrap_or(0) + 4 * k;
                    filter_horizontal_luma_mb(
                        pic,
                        st,
                        mb,
                        mb,
                        edge_y,
                        mbx,
                        alpha_offset,
                        beta_offset,
                        is_b,
                    );
                }
                if q_idc != 1 && k == 2 {
                    filter_horizontal_chroma_mb(
                        pic,
                        st,
                        mb,
                        mb,
                        i32::try_from(mby * 8).unwrap_or(0) + 2 * k,
                        mbx,
                        alpha_offset,
                        beta_offset,
                        chroma_offset,
                        second_chroma_offset,
                        is_b,
                    );
                }
            }
            let _ = (qp, w4);
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn filter_vertical_luma_mb(
    pic: &mut Picture,
    st: &MbState,
    p_mb: usize,
    q_mb: usize,
    edge_x: i32,
    mby: usize,
    alpha_offset: i32,
    beta_offset: i32,
    is_b: bool,
) {
    let internal = p_mb == q_mb;
    let qp_p = i32::from(st.mb_qp[p_mb]);
    let qp_q = i32::from(st.mb_qp[q_mb]);
    let qavg = (qp_p + qp_q + 1) >> 1;
    let bx4 = (edge_x / 4).cast_unsigned() as usize;
    let w4 = st.w4();
    for seg in 0..4_usize {
        let p_block = (mby * 4 + seg) * w4 + (bx4 - 1);
        let q_block = (mby * 4 + seg) * w4 + bx4;
        let bs = boundary_strength2(st, p_mb, q_mb, internal, p_block, q_block, is_b);
        let (alpha, beta, tc) = ab_tc(qavg, alpha_offset, beta_offset, bs.min(3), false);
        if bs == 0 || alpha == 0 || beta == 0 {
            continue;
        }
        for row in 0..4_i32 {
            let y = i32::try_from(mby * 16 + seg * 4).unwrap_or(0) + row;
            let base = (y).cast_unsigned() as usize * pic.stride;
            let ex = (edge_x).cast_unsigned() as usize;
            if bs == 4 {
                let s = [
                    i32::from(pic.y[base + ex - 4]),
                    i32::from(pic.y[base + ex - 3]),
                    i32::from(pic.y[base + ex - 2]),
                    i32::from(pic.y[base + ex - 1]),
                    i32::from(pic.y[base + ex]),
                    i32::from(pic.y[base + ex + 1]),
                    i32::from(pic.y[base + ex + 2]),
                    i32::from(pic.y[base + ex + 3]),
                ];
                let mut o = [0_i32; 8];
                strong_luma_sample(
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], alpha, beta, &mut o,
                );
                for (j, v) in o.iter().enumerate().skip(1).take(6) {
                    pic.y[base + ex + j - 4] = u8::try_from((*v).clamp(0, 255)).unwrap_or(0);
                }
            } else {
                let s = [
                    i32::from(pic.y[base + ex - 3]),
                    i32::from(pic.y[base + ex - 2]),
                    i32::from(pic.y[base + ex - 1]),
                    i32::from(pic.y[base + ex]),
                    i32::from(pic.y[base + ex + 1]),
                    i32::from(pic.y[base + ex + 2]),
                ];
                let mut o = [0_i32; 6];
                weak_luma_sample(s[0], s[1], s[2], s[3], s[4], s[5], alpha, beta, tc, &mut o);
                for (j, v) in o.iter().enumerate() {
                    pic.y[base + ex + j - 3] = u8::try_from((*v).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn filter_horizontal_luma_mb(
    pic: &mut Picture,
    st: &MbState,
    p_mb: usize,
    q_mb: usize,
    edge_y: i32,
    mbx: usize,
    alpha_offset: i32,
    beta_offset: i32,
    is_b: bool,
) {
    let internal = p_mb == q_mb;
    let qp_p = i32::from(st.mb_qp[p_mb]);
    let qp_q = i32::from(st.mb_qp[q_mb]);
    let qavg = (qp_p + qp_q + 1) >> 1;
    let by4 = (edge_y / 4).cast_unsigned() as usize;
    let w4 = st.w4();
    for seg in 0..4_usize {
        let p_block = (by4 - 1) * w4 + (mbx * 4 + seg);
        let q_block = by4 * w4 + (mbx * 4 + seg);
        let bs = boundary_strength2(st, p_mb, q_mb, internal, p_block, q_block, is_b);
        let (alpha, beta, tc) = ab_tc(qavg, alpha_offset, beta_offset, bs.min(3), false);
        if bs == 0 || alpha == 0 || beta == 0 {
            continue;
        }
        for col in 0..4_i32 {
            let x = i32::try_from(mbx * 16 + seg * 4).unwrap_or(0) + col;
            let at = |dy: i32| -> i32 {
                i32::from(
                    pic.y[(edge_y + dy).cast_unsigned() as usize * pic.stride
                        + (x).cast_unsigned() as usize],
                )
            };
            if bs == 4 {
                let mut o = [0_i32; 8];
                strong_luma_sample(
                    at(-4),
                    at(-3),
                    at(-2),
                    at(-1),
                    at(0),
                    at(1),
                    at(2),
                    at(3),
                    alpha,
                    beta,
                    &mut o,
                );
                for (j, v) in o.iter().enumerate().skip(1).take(6) {
                    pic.y[(edge_y - 4 + i32::try_from(j).unwrap_or(0)).cast_unsigned() as usize
                        * pic.stride
                        + (x).cast_unsigned() as usize] =
                        u8::try_from((*v).clamp(0, 255)).unwrap_or(0);
                }
            } else {
                let mut o = [0_i32; 6];
                weak_luma_sample(
                    at(-3),
                    at(-2),
                    at(-1),
                    at(0),
                    at(1),
                    at(2),
                    alpha,
                    beta,
                    tc,
                    &mut o,
                );
                for (j, v) in o.iter().enumerate() {
                    pic.y[(edge_y - 3 + i32::try_from(j).unwrap_or(0)).cast_unsigned() as usize
                        * pic.stride
                        + (x).cast_unsigned() as usize] =
                        u8::try_from((*v).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_vertical_chroma_mb(
    pic: &mut Picture,
    st: &MbState,
    p_mb: usize,
    q_mb: usize,
    edge_x: i32,
    mby: usize,
    alpha_offset: i32,
    beta_offset: i32,
    chroma_offset: i32,
    second_chroma_offset: i32,
    is_b: bool,
) {
    let internal = p_mb == q_mb;
    let qp_p = i32::from(st.mb_qp[p_mb]);
    let qp_q = i32::from(st.mb_qp[q_mb]);
    let bx4 = (edge_x / 2).cast_unsigned() as usize;
    let w4 = st.w4();
    for comp in 0..2_usize {
        let off = if comp == 0 {
            chroma_offset
        } else {
            second_chroma_offset
        };
        let qavg = (chroma_qp(qp_p, off) + chroma_qp(qp_q, off) + 1) >> 1;
        for seg in 0..4_usize {
            let p_block = (mby * 4 + seg) * w4 + (bx4 - 1);
            let q_block = (mby * 4 + seg) * w4 + bx4;
            let bs = boundary_strength2(st, p_mb, q_mb, internal, p_block, q_block, is_b);
            let (alpha, beta, tc) = ab_tc(qavg, alpha_offset, beta_offset, bs.min(3), true);
            if bs == 0 || alpha == 0 || beta == 0 {
                continue;
            }
            for row in 0..2_i32 {
                let y = i32::try_from(mby * 8 + seg * 2).unwrap_or(0) + row;
                let base = (y).cast_unsigned() as usize * pic.stride_c;
                let ex = (edge_x).cast_unsigned() as usize;
                let plane = if comp == 0 { &mut pic.u } else { &mut pic.v };
                let s = [
                    i32::from(plane[base + ex - 2]),
                    i32::from(plane[base + ex - 1]),
                    i32::from(plane[base + ex]),
                    i32::from(plane[base + ex + 1]),
                ];
                let mut o = [0_i32; 4];
                if bs == 4 {
                    strong_chroma_sample(s[0], s[1], s[2], s[3], alpha, beta, &mut o);
                } else {
                    weak_chroma_sample(s[0], s[1], s[2], s[3], alpha, beta, tc, &mut o);
                }
                plane[base + ex - 1] = u8::try_from(o[1].clamp(0, 255)).unwrap_or(0);
                plane[base + ex] = u8::try_from(o[2].clamp(0, 255)).unwrap_or(0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_horizontal_chroma_mb(
    pic: &mut Picture,
    st: &MbState,
    p_mb: usize,
    q_mb: usize,
    edge_y: i32,
    mbx: usize,
    alpha_offset: i32,
    beta_offset: i32,
    chroma_offset: i32,
    second_chroma_offset: i32,
    is_b: bool,
) {
    let internal = p_mb == q_mb;
    let qp_p = i32::from(st.mb_qp[p_mb]);
    let qp_q = i32::from(st.mb_qp[q_mb]);
    let by4 = (edge_y / 2).cast_unsigned() as usize;
    let w4 = st.w4();
    for comp in 0..2_usize {
        let off = if comp == 0 {
            chroma_offset
        } else {
            second_chroma_offset
        };
        let qavg = (chroma_qp(qp_p, off) + chroma_qp(qp_q, off) + 1) >> 1;
        for seg in 0..4_usize {
            let p_block = (by4 - 1) * w4 + (mbx * 4 + seg);
            let q_block = by4 * w4 + (mbx * 4 + seg);
            let bs = boundary_strength2(st, p_mb, q_mb, internal, p_block, q_block, is_b);
            let (alpha, beta, tc) = ab_tc(qavg, alpha_offset, beta_offset, bs.min(3), true);
            if bs == 0 || alpha == 0 || beta == 0 {
                continue;
            }
            for col in 0..2_i32 {
                let x = i32::try_from(mbx * 8 + seg * 2).unwrap_or(0) + col;
                let samples: [i32; 4] = [-2, -1, 0, 1].map(|dy| {
                    let plane_y = (edge_y + dy).cast_unsigned() as usize;
                    let src = if comp == 0 { &pic.u } else { &pic.v };
                    i32::from(src[plane_y * pic.stride_c + (x).cast_unsigned() as usize])
                });
                let mut o = [0_i32; 4];
                if bs == 4 {
                    strong_chroma_sample(
                        samples[0], samples[1], samples[2], samples[3], alpha, beta, &mut o,
                    );
                } else {
                    weak_chroma_sample(
                        samples[0], samples[1], samples[2], samples[3], alpha, beta, tc, &mut o,
                    );
                }
                for (j, v) in [o[1], o[2]].iter().enumerate() {
                    let plane_y =
                        (edge_y - 1 + i32::try_from(j).unwrap_or(0)).cast_unsigned() as usize;
                    let plane = if comp == 0 { &mut pic.u } else { &mut pic.v };
                    plane[plane_y * pic.stride_c + (x).cast_unsigned() as usize] =
                        u8::try_from((*v).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Intra prediction (spec §8.3.4). Neighbour lines are gathered from the
// partially reconstructed picture with per-sample availability, then the
// §8.3.4.2.2 substitution fills unavailable runs.
// ---------------------------------------------------------------------------

/// Gathered neighbour lines for an `n`x`n` block. `top[0]` is the corner,
/// `top[1..=n]` the row above the block, `top[n+1..2n]` above-right;
/// `left` mirrors this for the column to the left and below-left samples.
pub(crate) struct Neighbours {
    pub top: Vec<i32>,
    pub left: Vec<i32>,
}

impl Neighbours {
    /// Corner sample (above-left).
    pub(crate) fn corner(&self) -> i32 {
        self.top.first().copied().unwrap_or(128)
    }

    /// Top sample at column x (0-based from the block's left edge).
    pub(crate) fn top_at(&self, x: usize) -> i32 {
        self.top.get(x + 1).copied().unwrap_or(128)
    }

    /// Left sample at row y (0-based from the block's top edge).
    pub(crate) fn left_at(&self, y: usize) -> i32 {
        self.left.get(y + 1).copied().unwrap_or(128)
    }
}

/// 4x4 block processing order within a macroblock (spec raster-within-
/// 8x8-quadrant order): index 0..16 → (bx, by) in 4x4 units.
pub(crate) const BLOCK4_ORDER: [(i32, i32); 16] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 2),
    (2, 3),
    (3, 3),
];

/// Quadrant-major order index of a 4x4 block within its macroblock.
pub(crate) const fn block4_order_index(bx: i32, by: i32) -> usize {
    let qx = if bx >= 2 { 1 } else { 0 };
    let qy = if by >= 2 { 1 } else { 0 };
    let q: i32 = qy * 2 + qx;
    let q = q.cast_unsigned() as usize;
    let wx = (bx & 1).cast_unsigned() as usize;
    let wy = (by & 1).cast_unsigned() as usize;
    q * 4 + wy * 2 + wx
}

/// Sample availability for intra prediction. Coordinates are in samples of
/// the plane being gathered (luma or chroma). `(blk_x, blk_y)` is the
/// current block origin in the same sample coordinates and `gran` the
/// processing granularity in samples (4 or 8 for luma, 8 for chroma);
/// samples inside the not-yet-decoded part of the current block are
/// unavailable.
#[allow(clippy::too_many_arguments)]
fn sample_available(
    st: &MbState,
    slice_id: u32,
    cur_mb_x: i32,
    cur_mb_y: i32,
    blk_x: i32,
    blk_y: i32,
    gran: i32,
    chroma: bool,
    x: i32,
    y: i32,
) -> bool {
    let (mbx, mby) = if chroma {
        (x.div_euclid(8), y.div_euclid(8))
    } else {
        (x.div_euclid(16), y.div_euclid(16))
    };
    let Some(mb_idx) = st.mb_index(mbx, mby) else {
        return false;
    };
    let smb = st.mb_slice[mb_idx];
    if smb != slice_id {
        return false;
    }
    if mbx == cur_mb_x && mby == cur_mb_y {
        // Within the current macroblock: compare processing units in
        // quadrant-major block order, in MB-local granule coordinates.
        let scale = if chroma { 8 } else { 16 };
        let lx = (x - mbx * scale).div_euclid(gran);
        let ly = (y - mby * scale).div_euclid(gran);
        let clx = (blk_x - cur_mb_x * scale).div_euclid(gran);
        let cly = (blk_y - cur_mb_y * scale).div_euclid(gran);
        if gran == 8 {
            return ly * 2 + lx < cly * 2 + clx;
        }
        let sample_block = block4_order_index(lx, ly);
        let cur_block = block4_order_index(clx, cly);
        return sample_block < cur_block;
    }
    // Constrained intra prediction: inter-coded neighbours (other MBs)
    // are unavailable even in the same slice.
    !st.constrained_intra || st.mb_is_intra[mb_idx]
}

/// Gather neighbours for an `n`x`n` block whose origin (in plane samples)
/// is `(bx, by)`. `plane`: 0 = luma, 1 = Cb, 2 = Cr.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_neighbours(
    pic: &Picture,
    st: &MbState,
    slice_id: u32,
    cur_mb_x: i32,
    cur_mb_y: i32,
    bx: i32,
    by: i32,
    n: usize,
    gran: i32,
    plane: u8,
) -> Neighbours {
    let chroma = plane != 0;
    let fetch = |x: i32, y: i32| -> i32 {
        match plane {
            1 => {
                i32::from(pic.chroma_u((x).cast_unsigned() as usize, (y).cast_unsigned() as usize))
            }
            2 => {
                i32::from(pic.chroma_v((x).cast_unsigned() as usize, (y).cast_unsigned() as usize))
            }
            _ => i32::from(pic.luma((x).cast_unsigned() as usize, (y).cast_unsigned() as usize)),
        }
    };
    gather_neighbours_inner(
        pic, st, slice_id, cur_mb_x, cur_mb_y, bx, by, n, gran, chroma, &fetch,
    )
}

#[allow(clippy::too_many_arguments)]
fn gather_neighbours_inner(
    _pic: &Picture,
    st: &MbState,
    slice_id: u32,
    cur_mb_x: i32,
    cur_mb_y: i32,
    bx: i32,
    by: i32,
    n: usize,
    gran: i32,
    chroma: bool,
    fetch: &dyn Fn(i32, i32) -> i32,
) -> Neighbours {
    let ni = i32::try_from(n).unwrap_or(0);
    let top_len = 2 * ni + 1;
    let mut top_raw: Vec<Option<i32>> = Vec::with_capacity((top_len).cast_unsigned() as usize);
    let mut left_raw: Vec<Option<i32>> = Vec::with_capacity((top_len).cast_unsigned() as usize);
    for k in -1_i32..(2 * ni) {
        let x = bx + k;
        let y = by - 1;
        let av = sample_available(st, slice_id, cur_mb_x, cur_mb_y, bx, by, gran, chroma, x, y);
        top_raw.push(av.then(|| fetch(x, y)));
    }
    for k in -1_i32..(2 * ni) {
        let x = bx - 1;
        let y = by + k;
        left_raw.push(
            sample_available(st, slice_id, cur_mb_x, cur_mb_y, bx, by, gran, chroma, x, y)
                .then(|| fetch(x, y)),
        );
    }
    // Substitution (§8.3.4.2.2): unavailable top row takes the first left
    // sample (or 128); unavailable left column takes the corner (or 128);
    // unavailable above-right takes the last top sample; below-left takes
    // the last left sample.
    let top_any = top_raw.iter().skip(1).take(n).any(Option::is_some);
    let left_any = left_raw.iter().skip(1).take(n).any(Option::is_some);
    let corner = top_raw[0].or(left_raw[0]).or_else(|| {
        if top_any {
            top_raw.iter().skip(1).find_map(|o| *o)
        } else if left_any {
            left_raw.iter().skip(1).find_map(|o| *o)
        } else {
            None
        }
    });
    let left_fill = if left_any { left_raw[1] } else { corner };
    let top_fill = if top_any {
        top_raw[1].or(corner)
    } else {
        left_fill
    };
    let mut top: Vec<i32> = Vec::with_capacity(top_raw.len());
    for (i, v) in top_raw.iter().enumerate() {
        let value = match v {
            Some(x) => *x,
            None => {
                if i <= n {
                    top_fill.unwrap_or(128)
                } else {
                    // Above-right unavailable := last top-row sample (§8.3.4.2.2).
                    top[n]
                }
            }
        };
        top.push(value);
    }
    let mut left: Vec<i32> = Vec::with_capacity(left_raw.len());
    for (i, v) in left_raw.iter().enumerate() {
        let value = match v {
            Some(x) => *x,
            None => {
                if i <= n {
                    corner.or(left_fill).unwrap_or(128)
                } else {
                    // Below-left unavailable := last left-column sample.
                    left[n]
                }
            }
        };
        left.push(value);
    }
    Neighbours { top, left }
}

/// Directional intra prediction for an `n`x`n` block (modes 0,1,3..8;
/// mode 2 DC is handled by callers). Arrays `t`/`l` are already-filtered
/// neighbour lines for 8x8 blocks or raw lines for 4x4 blocks, indexed
/// from the block edge (t[0] = first above sample).
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter coordinates follow spec process notation (x/y/z block positions)"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
fn predict_directional(n: usize, mode: i32, t: &[i32], l: &[i32], corner: i32, out: &mut [u8]) {
    let ni = i32::try_from(n).unwrap_or(0);
    let t_at = |idx: i32| -> i32 {
        if idx < 0 {
            corner
        } else {
            t.get((idx).cast_unsigned() as usize)
                .copied()
                .unwrap_or(128)
        }
    };
    let l_at = |idx: i32| -> i32 {
        if idx < 0 {
            corner
        } else {
            l.get((idx).cast_unsigned() as usize)
                .copied()
                .unwrap_or(128)
        }
    };
    for y in 0..ni {
        for x in 0..ni {
            let v = match mode {
                0 => t_at(x),
                1 => l_at(y),
                3 => {
                    let s = x + y;
                    if s < 2 * ni - 2 {
                        (t_at(s) + 2 * t_at(s + 1) + t_at(s + 2) + 2) >> 2
                    } else {
                        (t_at(s) + 3 * t_at(s + 1) + 2) >> 2
                    }
                }
                4 => {
                    let d = x - y;
                    match d.cmp(&0) {
                        std::cmp::Ordering::Equal => (l_at(0) + 2 * corner + t_at(0) + 2) >> 2,
                        std::cmp::Ordering::Greater => {
                            (t_at(d - 2) + 2 * t_at(d - 1) + t_at(d) + 2) >> 2
                        }
                        std::cmp::Ordering::Less => {
                            let z = -d;
                            (l_at(z) + 2 * l_at(z - 1) + l_at(z - 2) + 2) >> 2
                        }
                    }
                }
                5 => {
                    let z = 2 * x - y;
                    if z >= 0 && z % 2 == 0 {
                        (t_at(z / 2 - 1) + t_at(z / 2) + 1) >> 1
                    } else if z >= 1 {
                        (t_at((z - 3) / 2) + 2 * t_at((z - 1) / 2) + t_at((z + 1) / 2) + 2) >> 2
                    } else if z == -1 {
                        (l_at(0) + 2 * corner + t_at(0) + 2) >> 2
                    } else {
                        let m = -z;
                        (l_at(m - 3) + 2 * l_at(m - 2) + l_at(m - 1) + 2) >> 2
                    }
                }
                6 => {
                    // Horizontal-Down (spec mode 6)
                    let z = x - 2 * y;
                    if z == 0 {
                        (corner + l_at(0) + 1) >> 1
                    } else if z == 1 {
                        (l_at(0) + 2 * corner + t_at(0) + 2) >> 2
                    } else if z >= 2 {
                        (t_at(z - 3) + 2 * t_at(z - 2) + t_at(z - 1) + 2) >> 2
                    } else {
                        let m = -z;
                        if m % 2 == 1 {
                            (l_at((m - 3) / 2) + 2 * l_at((m - 1) / 2) + l_at((m + 1) / 2) + 2) >> 2
                        } else {
                            (l_at(m / 2 - 1) + l_at(m / 2) + 1) >> 1
                        }
                    }
                }
                7 => {
                    // Vertical-Left (spec mode 7)
                    let z = 2 * x + y;
                    if z % 2 == 0 {
                        (t_at(z / 2) + t_at(z / 2 + 1) + 1) >> 1
                    } else {
                        (t_at((z - 1) / 2) + 2 * t_at((z + 1) / 2) + t_at(i32::midpoint(z, 3)) + 2)
                            >> 2
                    }
                }
                8 => {
                    // Horizontal-Up (spec mode 8): left indices clamp to the
                    // last left sample (below-left samples are never used).
                    let pos = x + 2 * y;
                    let lc = |i: i32| l_at(i.min(ni - 1));
                    if pos % 2 == 0 {
                        (lc(pos / 2) + lc(pos / 2 + 1) + 1) >> 1
                    } else {
                        (lc((pos - 1) / 2) + 2 * lc((pos + 1) / 2) + lc(i32::midpoint(pos, 3)) + 2)
                            >> 2
                    }
                }
                _ => 128,
            };
            let idx = (y).cast_unsigned() as usize * n + (x).cast_unsigned() as usize;
            if idx < out.len() {
                out[idx] = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
            }
        }
    }
}

/// Raw (unfiltered) neighbour lines from `nb`: top[0..2n], left[0..n].
fn raw_lines(nb: &Neighbours, n: usize) -> (Vec<i32>, Vec<i32>) {
    let top: Vec<i32> = (0..2 * n)
        .map(|i| nb.top.get(i + 1).copied().unwrap_or(128))
        .collect();
    // Include below-left entries (already substituted with the last left
    // sample by the gather step) for modes that read past the left column.
    let left: Vec<i32> = (0..2 * n)
        .map(|i| nb.left.get(i + 1).copied().unwrap_or(128))
        .collect();
    (top, left)
}

/// Filtered neighbour lines for Intra8x8 (spec §8.3.4.5): each neighbour is
/// replaced by the 3-tap average of itself and its two line neighbours.
fn filtered_lines_8x8(nb: &Neighbours) -> (Vec<i32>, Vec<i32>, i32) {
    let corner = nb.corner();
    let top_raw: Vec<i32> = (0..16)
        .map(|i| {
            nb.top
                .get(i + 1)
                .copied()
                .unwrap_or(*nb.top.last().unwrap_or(&128))
        })
        .collect();
    let left_raw: Vec<i32> = (0..8)
        .map(|i| nb.left.get(i + 1).copied().unwrap_or(128))
        .collect();
    let mut top = vec![0_i32; 16];
    for i in 0..16 {
        let prev = if i == 0 { corner } else { top_raw[i - 1] };
        let cur = top_raw[i];
        let next = if i == 15 { cur } else { top_raw[i + 1] };
        top[i] = if i == 15 {
            (prev + 3 * cur + 2) >> 2
        } else {
            (prev + 2 * cur + next + 2) >> 2
        };
    }
    // Last top sample uses the (substituted) sample above-right neighbour:
    // handled by available top_raw[15] already (gather substituted TR).
    top[7] = (top_raw[6] + 2 * top_raw[7] + top_raw.get(8).copied().unwrap_or(top_raw[7]) + 2) >> 2;
    let mut left = vec![0_i32; 8];
    for i in 0..8 {
        let prev = if i == 0 { corner } else { left_raw[i - 1] };
        let cur = left_raw[i];
        let next = if i == 7 { cur } else { left_raw[i + 1] };
        left[i] = if i == 7 {
            (prev + 3 * cur + 2) >> 2
        } else {
            (prev + 2 * cur + next + 2) >> 2
        };
    }
    let lt = (left_raw[0] + 2 * corner + top_raw[0] + 2) >> 2;
    (top, left, lt)
}

/// 4x4 intra prediction into `out` (16 samples).
pub(crate) fn predict_intra4x4(
    nb: &Neighbours,
    mode: i32,
    top_avail: bool,
    left_avail: bool,
    out: &mut [u8],
) {
    if mode == 2 {
        let (top, left) = raw_lines(nb, 4);
        let v = match (top_avail, left_avail) {
            (true, true) => (top[..4].iter().sum::<i32>() + left[..4].iter().sum::<i32>() + 4) >> 3,
            (true, false) => (top[..4].iter().sum::<i32>() + 2) >> 2,
            (false, true) => (left[..4].iter().sum::<i32>() + 2) >> 2,
            (false, false) => 128,
        };
        for s in out.iter_mut() {
            *s = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
        }
        return;
    }
    let (top, left) = raw_lines(nb, 4);
    predict_directional(4, mode, &top, &left, nb.corner(), out);
}

/// 8x8 intra prediction into `out` (64 samples).
/// Chroma DC (spec §8.3.4.4): quadrant DCs from raw neighbour lines.
fn chroma_dc_8x8(nb: &Neighbours, top_avail: bool, left_avail: bool, out: &mut [u8]) {
    let (top, left) = raw_lines(nb, 8);
    let (dc0, dc1, dc2, dc3);
    if top_avail && left_avail {
        let sum_top_first: i32 = top[..4].iter().sum();
        let sum_top_second: i32 = top[4..8].iter().sum();
        let sum_left_first: i32 = left[..4].iter().sum();
        let sum_left_second: i32 = left[4..8].iter().sum();
        dc0 = (sum_top_first + sum_left_first + 4) >> 3;
        dc1 = (sum_top_second + 2) >> 2;
        dc2 = (sum_left_second + 2) >> 2;
        dc3 = (sum_top_second + sum_left_second + 4) >> 3;
    } else if top_avail {
        dc0 = (top[..4].iter().sum::<i32>() + 2) >> 2;
        dc1 = (top[4..8].iter().sum::<i32>() + 2) >> 2;
        dc2 = dc0;
        dc3 = dc1;
    } else if left_avail {
        dc0 = (left[..4].iter().sum::<i32>() + 2) >> 2;
        dc2 = (left[4..8].iter().sum::<i32>() + 2) >> 2;
        dc1 = dc0;
        dc3 = dc2;
    } else {
        dc0 = 128;
        dc1 = 128;
        dc2 = 128;
        dc3 = 128;
    }
    for y in 0..8_usize {
        for x in 0..8_usize {
            let v = match (x / 4, y / 4) {
                (0, 0) => dc0,
                (1, 0) => dc1,
                (0, _) => dc2,
                _ => dc3,
            };
            out[y * 8 + x] = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
        }
    }
}

pub(crate) fn predict_intra8x8(
    nb: &Neighbours,
    mode: i32,
    top_avail: bool,
    left_avail: bool,
    out: &mut [u8],
) {
    if mode == 2 {
        // Luma Intra_8x8 DC (spec §8.3.4.4): a SINGLE DC value from the
        // filtered neighbour lines (quadrant DCs are chroma-only).
        let (top, left, _lt) = filtered_lines_8x8(nb);
        let st: i32 = top[..8].iter().sum();
        let sl: i32 = left[..8].iter().sum();
        let v = if top_avail && left_avail {
            (st + sl + 8) >> 4
        } else if top_avail {
            (st + 4) >> 3
        } else if left_avail {
            (sl + 4) >> 3
        } else {
            128
        };
        for s in out.iter_mut() {
            *s = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
        }
        return;
    }
    // No plane mode exists for Intra_8x8 (spec §8.3.4: modes 0..8, 8 =
    // HorizontalUp via the directional path below); plane prediction is
    // only for Intra_16x16 and chroma.
    let (top, left, lt) = filtered_lines_8x8(nb);
    predict_directional(8, mode, &top, &left, lt, out);
}

/// Plane prediction for a square block. `is_chroma_or_8x8` selects the
/// 8-sample-centred variant (k=1..4, (17H+16)>>5, a − 3(H+V)); the 16x16
/// variant uses k=1..8 centred at 7 ((5H+32)>>6, a − 7(H+V)).
pub(crate) fn predict_plane(nb: &Neighbours, n: usize, sixteen: bool, out: &mut [u8]) {
    let (top, left) = raw_lines(nb, n);
    let _ = (top, left);
    let above = |i: i32| -> i32 {
        // above[-1] = corner, above[0..] = samples to the right.
        if i < 0 {
            nb.corner()
        } else {
            nb.top
                .get((i + 1).cast_unsigned() as usize)
                .copied()
                .unwrap_or(128)
        }
    };
    let left_s = |i: i32| -> i32 {
        if i < 0 {
            nb.corner()
        } else {
            nb.left
                .get((i + 1).cast_unsigned() as usize)
                .copied()
                .unwrap_or(128)
        }
    };
    let (h_raw, v_raw, h, v, a) = if sixteen {
        let mut hh = 0_i32;
        let mut vv = 0_i32;
        for k in 1..=8_i32 {
            hh += k * (above(7 + k) - above(7 - k));
            vv += k * (left_s(7 + k) - left_s(7 - k));
        }
        let hh = (5 * hh + 32) >> 6;
        let vv = (5 * vv + 32) >> 6;
        let a = 16 * (left_s(15) + above(15) + 1) - 7 * (hh + vv);
        (hh, vv, hh, vv, a)
    } else {
        let mut hh = 0_i32;
        let mut vv = 0_i32;
        for k in 1..=4_i32 {
            hh += k * (above(3 + k) - above(3 - k));
            vv += k * (left_s(3 + k) - left_s(3 - k));
        }
        let hh = (17 * hh + 16) >> 5;
        let vv = (17 * vv + 16) >> 5;
        let a = 16 * (left_s(7) + above(7) + 1) - 3 * (hh + vv);
        (hh, vv, hh, vv, a)
    };
    let _ = (h_raw, v_raw);
    for y in 0..n {
        for x in 0..n {
            // `a` already carries the −7(H+V) / −3(H+V) centring and +16
            // neighbour sum, so the sample form is (a + x·H + y·V) >> 5
            // (identical to the centred (x−7)/(x−3) formulation; a flat
            // neighbourhood reproduces its constant exactly).
            let xi = i32::try_from(x).unwrap_or(0);
            let yi = i32::try_from(y).unwrap_or(0);
            let val = (a + xi * h + yi * v) >> 5;
            out[y * n + x] = u8::try_from(val.clamp(0, 255)).unwrap_or(0);
        }
    }
}

/// 16x16 intra prediction into `out` (256 samples).
pub(crate) fn predict_intra16x16(
    nb: &Neighbours,
    mode: i32,
    top_avail: bool,
    left_avail: bool,
    out: &mut [u8],
) {
    match mode {
        0 => {
            for y in 0..16_usize {
                for x in 0..16_usize {
                    out[y * 16 + x] = u8::try_from(nb.top_at(x).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
        1 => {
            for y in 0..16_usize {
                for x in 0..16_usize {
                    out[y * 16 + x] = u8::try_from(nb.left_at(y).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
        2 => {
            let sum_t: i32 = (0..16).map(|i| nb.top_at(i)).sum();
            let sum_l: i32 = (0..16).map(|i| nb.left_at(i)).sum();
            let v = match (top_avail, left_avail) {
                (true, true) => (sum_t + sum_l + 16) >> 5,
                (true, false) => (sum_t + 8) >> 4,
                (false, true) => (sum_l + 8) >> 4,
                (false, false) => 128,
            };
            for s in out.iter_mut() {
                *s = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
            }
        }
        _ => predict_plane(nb, 16, true, out),
    }
}

/// Chroma intra prediction (8x8 block) into `out_u`/`out_v` are handled by
/// the caller with one component at a time.
pub(crate) fn predict_chroma(
    nb: &Neighbours,
    mode: i32,
    top_avail: bool,
    left_avail: bool,
    out: &mut [u8],
) {
    match mode {
        0 => {
            chroma_dc_8x8(nb, top_avail, left_avail, out);
        }
        1 => {
            for y in 0..8_usize {
                for x in 0..8_usize {
                    out[y * 8 + x] = u8::try_from(nb.left_at(y).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
        2 => {
            for y in 0..8_usize {
                for x in 0..8_usize {
                    out[y * 8 + x] = u8::try_from(nb.top_at(x).clamp(0, 255)).unwrap_or(0);
                }
            }
        }
        _ => predict_plane(nb, 8, false, out),
    }
}

// ---------------------------------------------------------------------------
// Inverse quantization + transform (spec §8.5.5/§8.5.9/§8.5.12).
// ---------------------------------------------------------------------------

/// `LevelScale4x4`[qP%6][raster pos].
pub(crate) fn level_scale4(qp: i32, pos: usize) -> i32 {
    let x = i32::try_from(pos & 3).unwrap_or(0);
    let y = i32::try_from(pos >> 2).unwrap_or(0);
    let idx = ((y & 1) + (x & 1)).cast_unsigned() as usize;
    i32::from(crate::tables::DEQUANT4[(qp.rem_euclid(6) as usize) * 3 + idx])
}

/// `LevelScale8x8`[qP%6][raster pos] via the scan-group table.
pub(crate) fn level_scale8(qp: i32, pos: usize) -> i32 {
    let x = pos & 7;
    let y = pos >> 3;
    // FFmpeg storage index relationship (verified against the spec table
    // by construction in init_dequant8_coeff_table).
    let t = (x << 3) | y;
    let scan_idx = ((t >> 1) & 0xC) | (t & 3);
    let group = crate::tables::DEQUANT8_SCAN[scan_idx] as usize;
    i32::from(crate::tables::DEQUANT8[(qp.rem_euclid(6) as usize) * 6 + group])
}

/// 4x4 inverse core transform on dequantized coefficients (already scaled
/// by caller). Spec §8.5.12.2 order: horizontal (row) pass first, then
/// vertical (column) pass, with a single `(v + 32) >> 6` rounding at the
/// end. The order matters: the `>> 1` flooring inside the butterfly makes
/// the integer transform non-separable (±1 divergence at low QP otherwise).
pub(crate) fn idct4(coeff: &mut [i32; 16], out: &mut [i32; 16]) {
    let mut tmp = [0_i32; 16];
    // Row pass.
    for y in 0..4 {
        let b = y * 4;
        let z0 = coeff[b] + coeff[b + 2];
        let z1 = coeff[b] - coeff[b + 2];
        let z2 = (coeff[b + 1] >> 1) - coeff[b + 3];
        let z3 = coeff[b + 1] + (coeff[b + 3] >> 1);
        tmp[b] = z0 + z3;
        tmp[b + 1] = z1 + z2;
        tmp[b + 2] = z1 - z2;
        tmp[b + 3] = z0 - z3;
    }
    // Column pass with final rounding.
    for x in 0..4 {
        let z0 = tmp[x] + tmp[x + 8];
        let z1 = tmp[x] - tmp[x + 8];
        let z2 = (tmp[x + 4] >> 1) - tmp[x + 12];
        let z3 = tmp[x + 4] + (tmp[x + 12] >> 1);
        out[x] = ((z0 + z3) + 32) >> 6;
        out[x + 4] = ((z1 + z2) + 32) >> 6;
        out[x + 8] = ((z1 - z2) + 32) >> 6;
        out[x + 12] = ((z0 - z3) + 32) >> 6;
    }
}

/// 8x8 inverse core transform (spec §8.5.12 procedural form).
pub(crate) fn idct8(coeff: &mut [i32; 64], out: &mut [i32; 64]) {
    // Rounding is the final (v + 32) >> 6 (spec §8.5.13.4), unlike the 4x4
    // transform's coeff[0] += 32 pre-add. Intermediates are i64: with
    // dequant-clamped inputs (±2^27) the 8-tap butterfly gains overflow
    // i32 in the second pass on malformed levels; outputs clamp back to
    // ±2^27 (valid coefficients are far below this).
    let mut tmp = [0_i64; 64];
    let clamp =
        |v: i64| -> i32 { i32::try_from(v.clamp(-(1_i64 << 27), 1_i64 << 27)).unwrap_or(0) };
    // First pass over rows (each row of 8).
    for row in 0..8 {
        let b = row * 8;
        let c: [i64; 8] = core::array::from_fn(|k| i64::from(coeff[b + k]));
        let (d0, d1, d2, d3, d4, d5, d6, d7) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        let a0 = d0 + d4;
        let a2 = d0 - d4;
        let a4 = (d2 >> 1) - d6;
        let a6 = (d6 >> 1) + d2;
        let b0 = a0 + a6;
        let b2 = a2 + a4;
        let b4 = a2 - a4;
        let b6 = a0 - a6;
        let a1 = -d3 + d5 - d7 - (d7 >> 1);
        let a3 = d1 + d7 - d3 - (d3 >> 1);
        let a5 = -d1 + d7 + d5 + (d5 >> 1);
        let a7 = d3 + d5 + d1 + (d1 >> 1);
        let b1 = (a7 >> 2) + a1;
        let b3 = a3 + (a5 >> 2);
        let b5 = (a3 >> 2) - a5;
        let b7 = a7 - (a1 >> 2);
        tmp[b] = b0 + b7;
        tmp[b + 1] = b2 + b5;
        tmp[b + 2] = b4 + b3;
        tmp[b + 3] = b6 + b1;
        tmp[b + 4] = b6 - b1;
        tmp[b + 5] = b4 - b3;
        tmp[b + 6] = b2 - b5;
        tmp[b + 7] = b0 - b7;
    }
    // Second pass over columns with output shift.
    for col in 0..8 {
        let d0 = tmp[col];
        let d1 = tmp[8 + col];
        let d2 = tmp[16 + col];
        let d3 = tmp[24 + col];
        let d4 = tmp[32 + col];
        let d5 = tmp[40 + col];
        let d6 = tmp[48 + col];
        let d7 = tmp[56 + col];
        let a0 = d0 + d4;
        let a2 = d0 - d4;
        let a4 = (d2 >> 1) - d6;
        let a6 = (d6 >> 1) + d2;
        let b0 = a0 + a6;
        let b2 = a2 + a4;
        let b4 = a2 - a4;
        let b6 = a0 - a6;
        let a1 = -d3 + d5 - d7 - (d7 >> 1);
        let a3 = d1 + d7 - d3 - (d3 >> 1);
        let a5 = -d1 + d7 + d5 + (d5 >> 1);
        let a7 = d3 + d5 + d1 + (d1 >> 1);
        let b1 = (a7 >> 2) + a1;
        let b3 = a3 + (a5 >> 2);
        let b5 = (a3 >> 2) - a5;
        let b7 = a7 - (a1 >> 2);
        out[col] = clamp((b0 + b7 + 32) >> 6);
        out[8 + col] = clamp((b2 + b5 + 32) >> 6);
        out[16 + col] = clamp((b4 + b3 + 32) >> 6);
        out[24 + col] = clamp((b6 + b1 + 32) >> 6);
        out[32 + col] = clamp((b6 - b1 + 32) >> 6);
        out[40 + col] = clamp((b4 - b3 + 32) >> 6);
        out[48 + col] = clamp((b2 - b5 + 32) >> 6);
        out[56 + col] = clamp((b0 - b7 + 32) >> 6);
    }
}

/// 4x4 Hadamard inverse over raw DC levels (I16 luma DC), returning the
/// per-block DC values before dequant scaling.
pub(crate) fn hadamard4_dc(dc: &[i32; 16]) -> [i32; 16] {
    // i64 intermediates + output clamp: malformed DC levels near i32
    // extremes must not overflow the butterfly (valid levels are far
    // below the clamp).
    let clamp =
        |v: i64| -> i32 { i32::try_from(v.clamp(-(1_i64 << 27), 1_i64 << 27)).unwrap_or(0) };
    let mut tmp = [0_i64; 16];
    for i in 0..4 {
        let (a, b, c, d) = (
            i64::from(dc[4 * i]),
            i64::from(dc[4 * i + 1]),
            i64::from(dc[4 * i + 2]),
            i64::from(dc[4 * i + 3]),
        );
        tmp[4 * i] = a + b + c + d;
        tmp[4 * i + 1] = a + b - c - d;
        tmp[4 * i + 2] = a - b - c + d;
        tmp[4 * i + 3] = a - b + c - d;
    }
    let mut out = [0_i32; 16];
    for i in 0..4 {
        let (a, b, c, d) = (tmp[i], tmp[4 + i], tmp[8 + i], tmp[12 + i]);
        out[i] = clamp(a + b + c + d);
        out[4 + i] = clamp(a + b - c - d);
        out[8 + i] = clamp(a - b - c + d);
        out[12 + i] = clamp(a - b + c - d);
    }
    out
}

// ---------------------------------------------------------------------------
// Motion-vector prediction (spec §8.4.1.3.3) and direct modes (§8.4.1.3.1/2).
// ---------------------------------------------------------------------------

/// Median of three values.
pub(crate) fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    // Component-wise median (spec §8.4.1.3) as a clamp: identical result
    // to a+b+c−min−max without the overflow that form risks on extremes.
    c.clamp(a.min(b), a.max(b))
}

/// Neighbour block MV/ref with availability (same slice, ref >= 0 usable).
/// Returns (mv, ref) where ref == -1 when unavailable.
pub(crate) fn neighbour_mv(
    st: &MbState,
    slice_id: u32,
    cur_mb_x: i32,
    cur_mb_y: i32,
    bx: i32,
    by: i32,
    list: List,
) -> ((i32, i32), i32) {
    let Some(mb_idx) = st.mb_index(bx.div_euclid(4), by.div_euclid(4)) else {
        return ((0, 0), -1);
    };
    if st.mb_slice[mb_idx] != slice_id {
        return ((0, 0), -1);
    }
    let _ = (cur_mb_x, cur_mb_y);
    let Some(idx) = st.block4_index(bx, by) else {
        return ((0, 0), -1);
    };
    let coded = match list {
        List::L0 => st.coded4[idx],
        List::L1 => st.coded4_l1[idx],
    };
    if !coded {
        return ((0, 0), -1);
    }
    let (mv, r) = match list {
        List::L0 => (st.mv_l0[idx], st.ref_l0[idx]),
        List::L1 => (st.mv_l1[idx], st.ref_l1[idx]),
    };
    if r < 0 {
        return ((0, 0), -1);
    }
    (mv, i32::from(r))
}

/// Predicted MV for a partition whose top-left 4x4 block is `(px, py)` and
/// size is `pw`x`ph` in 4x4 units (spec §8.4.1.3.3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pred_motion(
    st: &MbState,
    slice_id: u32,
    cur_mb_x: i32,
    cur_mb_y: i32,
    px: i32,
    py: i32,
    pw: i32,
    _ph: i32,
    list: List,
    cur_ref: i32,
    dir: u8,
) -> (i32, i32) {
    // Neighbour A is the block left of the partition's top-left block
    // (spec §8.4.1.3.1), i.e. (px−1, py) — not the bottom-left row.
    let (a, a_ref) = neighbour_mv(st, slice_id, cur_mb_x, cur_mb_y, px - 1, py, list);
    let (mut b, mut b_ref) = neighbour_mv(st, slice_id, cur_mb_x, cur_mb_y, px, py - 1, list);
    let (mut c, mut c_ref) = neighbour_mv(st, slice_id, cur_mb_x, cur_mb_y, px + pw, py - 1, list);
    // Spec §8.4.1.3.1: neighbour C is replaced by D (top-left) only when C is
    // unavailable — outside the picture, in another slice, or not yet decoded
    // (e.g. a later partition of the current MB). An intra C in the same
    // slice stays a (0,0)/ref−1 neighbour; substituting D there corrupts the
    // median predictor.
    let c_positionally_unavailable = !st.block_decoded_in_slice(px + pw, py - 1, slice_id, list);
    if c_positionally_unavailable {
        let (d, d_ref) = neighbour_mv(st, slice_id, cur_mb_x, cur_mb_y, px - 1, py - 1, list);
        c = d;
        c_ref = d_ref;
    }
    // Spec §8.4.1.3.1: when B and C are both (positionally) unavailable but A
    // is available, B and C take A's MV/ref. "Unavailable" here means outside
    // the picture / another slice / not yet decoded — an intra neighbour is
    // available (contributing (0,0), ref −1) and does not trigger the copy.
    let a_avail = st.block_decoded_in_slice(px - 1, py, slice_id, list);
    let b_avail = st.block_decoded_in_slice(px, py - 1, slice_id, list);
    let c_avail = if c_positionally_unavailable {
        st.block_decoded_in_slice(px - 1, py - 1, slice_id, list)
    } else {
        true
    };
    if !b_avail && !c_avail && a_avail {
        b = a;
        b_ref = a_ref;
        c = a;
        c_ref = a_ref;
    }
    // Directional prediction (spec §8.4.1.3.2, MB-level 16x8/8x16 partitions):
    // a designated neighbour sharing the current reference wins directly.
    // dir: 0 = median rule, 1 = above (B), 2 = left (A), 3 = above-right (C).
    if cur_ref >= 0 {
        let dir_mv = match dir {
            1 if b_ref == cur_ref => Some(b),
            2 if a_ref == cur_ref => Some(a),
            3 if c_ref == cur_ref => Some(c),
            _ => None,
        };
        if let Some(mv) = dir_mv {
            return mv;
        }
    }
    // match_count: available neighbours (ref >= 0) sharing the current ref.
    let match_count =
        i32::from(a_ref == cur_ref) + i32::from(b_ref == cur_ref) + i32::from(c_ref == cur_ref);
    if match_count > 1 {
        return (mid_pred(a.0, b.0, c.0), mid_pred(a.1, b.1, c.1));
    }
    if match_count == 1 {
        if a_ref == cur_ref {
            return a;
        }
        if b_ref == cur_ref {
            return b;
        }
        return c;
    }
    // Zero or multiple matches: component-wise median (unavailable/intra
    // neighbours contribute (0,0) with ref −1).
    (mid_pred(a.0, b.0, c.0), mid_pred(a.1, b.1, c.1))
}

/// Distortion scale factor for temporal direct (spec §8.4.1.3.1).
pub(crate) fn direct_scale_factor(
    poc_curr: i32,
    poc_col: i32,
    poc_ref: i32,
    col_ref_is_long: bool,
) -> i32 {
    let td = poc_col.saturating_sub(poc_ref).clamp(-128, 127);
    if td == 0 || col_ref_is_long {
        return 256;
    }
    let tb = poc_curr.saturating_sub(poc_ref).clamp(-128, 127);
    let tx = (16384 + (td.abs() >> 1)) / td;
    ((tb * tx + 32) >> 6).clamp(-1024, 1024)
}

/// Scale a colocated MV component by a direct scale factor.
pub(crate) fn scale_mv_col(scale: i32, mv: i32) -> i32 {
    let v = (i64::from(scale) * i64::from(mv) + 128) >> 8;
    i32::try_from(v).unwrap_or(if v < 0 { i32::MIN } else { i32::MAX })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idct4_matches_reference_block21() {
        // FFmpeg stored (transposed) -> raster via transpose, then idct4.
        let stored: [i32; 16] = [
            960, -624, -480, 832, 416, -256, -832, 1024, -960, 1248, -640, 416, -416, 512, 208,
            -512,
        ];
        let mut raster = [0_i32; 16];
        for i in 0..16 {
            raster[i] = stored[(i % 4) * 4 + (i / 4)];
        }
        let mut out = [0_i32; 16];
        idct4(&mut raster.clone(), &mut out);
        // Expected from Python transliteration of FFmpeg idct_add:
        let expected: [i32; 16] = [0, 5, 9, 4, 6, 5, 8, 0, 59, 89, 8, 6, -51, 61, 57, -23];
        assert_eq!(out, expected, "idct4 mismatch");
    }

    #[test]
    fn dequant_idct_blk21() {
        let levels: [i32; 16] = [6, 2, -6, -2, -3, -1, 6, 2, -3, -4, -4, 1, 4, 4, 2, -2];
        let scaling = [16_u8; 16];
        let deq = crate::reconstruct::dequant4(&levels, 24, &scaling);
        let expected_raster: [i32; 16] = [
            960, 416, -960, -416, -624, -256, 1248, 512, -480, -832, -640, 208, 832, 1024, 416,
            -512,
        ];
        assert_eq!(deq, expected_raster, "dequant mismatch");
    }

    #[test]
    fn mc_blk30_f7() {
        // 8x8 ref patch, MV (0,13) at (12,16) equivalent: use ox=2,oy=2 patch
        // rows: pattern like f6 around (12,16): cols: [47,47,48,48,48,48]
        let Ok(mut pic) = crate::pic::Picture::new(16, 16) else {
            return;
        };
        for y in 0..16 {
            for x in 0..16 {
                pic.y[y * pic.stride + x] = u8::try_from(x + y).unwrap_or(0);
            }
        }
        let mut dst = [0_u8; 16];
        mc_luma_block(&pic, 4, 4, 0, 13, 4, 4, &mut dst);
        // expected via spec: iy=4+3=7, fy=1: out[y][x] = avg(P(x,7+y), half_v(x,7+y))
        let mut exp = [0_i32; 16];
        let g = |x: i32, y: i32| -> i32 {
            i32::from(
                pic.y[(y).cast_unsigned() as usize * pic.stride + (x).cast_unsigned() as usize],
            )
        };
        for yy in 0..4 {
            for xx in 0..4 {
                let x = 4 + i32::try_from(xx).unwrap_or(0);
                let yv = 7 + i32::try_from(yy).unwrap_or(0);
                let half = (g(x, yv - 1) - 5 * g(x, yv) + 20 * g(x, yv + 1) + 20 * g(x, yv + 2)
                    - 5 * g(x, yv + 3)
                    + g(x, yv + 4)
                    + 16)
                    >> 5;
                exp[yy * 4 + xx] = (g(x, yv) + half + 1) >> 1;
            }
        }
        for i in 0..16 {
            assert_eq!(i32::from(dst[i]), exp[i], "mc mismatch at {i}");
        }
    }

    #[test]
    fn dequant_blk02_01() {
        let levels: [i32; 16] = [5, 4, 0, -1, -4, 4, 0, -1, 0, 0, 0, 0, 1, -1, 0, 0];
        let scaling = [16_u8; 16];
        let deq = crate::reconstruct::dequant4(&levels, 24, &scaling);
        let expected: [i32; 16] = [
            800, 832, 0, -208, -832, 1024, 0, -256, 0, 0, 0, 0, 208, -256, 0, 0,
        ];
        assert_eq!(deq, expected, "dequant mismatch");
    }

    #[test]
    fn mode7_matches_reference() {
        // Vertical-left (mode 7) reads the top line: with top=[10..80] the
        // reference formulation gives the gradient below (left is unused).
        let nb = Neighbours {
            top: vec![38, 10, 20, 30, 40, 50, 60, 70, 80],
            left: vec![38, 38, 38, 38, 38, 38, 38, 38, 38],
        };
        let mut out = [0_u8; 16];
        predict_intra4x4(&nb, 7, true, true, &mut out);
        assert_eq!(
            out,
            [
                15, 25, 35, 45, 20, 30, 40, 50, 25, 35, 45, 55, 30, 40, 50, 60
            ],
            "mode7: {out:?}"
        );
    }

    #[test]
    fn mode6_gradient() {
        // top = [10,20,30,40], topright = [50,60,70,80], corner=5, left arbitrary
        let nb = Neighbours {
            top: vec![5, 10, 20, 30, 40, 50, 60, 70, 80],
            left: vec![5, 1, 2, 3, 4, 4, 4, 4, 4],
        };
        let mut out = [0_u8; 16];
        predict_intra4x4(&nb, 6, true, true, &mut out);
        // Horizontal-down (spec mode 6) with top=[10..80], corner=5, left=[1,2,3,4]:
        // verified against the reference e/f2/f3 formulation.
        assert_eq!(&out[0..4], &[3, 5, 11, 20], "row0: {out:?}");
        assert_eq!(&out[4..8], &[2, 2, 3, 5], "row1: {out:?}");
        assert_eq!(&out[8..12], &[3, 2, 2, 2], "row2: {out:?}");
        assert_eq!(&out[12..16], &[4, 3, 3, 2], "row3: {out:?}");
    }

    #[test]
    fn mode5_gradient() {
        let nb = Neighbours {
            top: vec![5, 10, 20, 30, 40, 50, 60, 70, 80],
            left: vec![5, 10, 20, 30, 40, 40, 40, 40, 40],
        };
        let mut out = [0_u8; 16];
        predict_intra4x4(&nb, 5, true, true, &mut out);
        // FFmpeg pred4x4_vertical_right:
        // (0,0)=(5+10+1)>>1=8; (1,0)=(10+20+1)>>1=15; (2,0)=(20+30+1)>>1=25; (3,0)=(30+40+1)>>1=35
        assert_eq!(&out[0..4], &[8, 15, 25, 35], "row0: {out:?}");
        // (0,1)=(10+10+10+2)>>2=8; (1,1)=(5+20+20+2)>>2=11; (2,1)=(10+40+30+2)>>2=20; (3,1)=(20+60+40+2)>>2=30
        assert_eq!(&out[4..8], &[8, 11, 20, 30], "row1: {out:?}");
        // (0,2)=(5+20+20+2)>>2=11; (1,2)=(5+10+1)>>1=8; (2,2)=(10+20+1)>>1=15; (3,2)=(20+30+1)>>1=25
        assert_eq!(&out[8..12], &[11, 8, 15, 25], "row2: {out:?}");
        // (0,3)=(10+40+30+2)>>2=20; (1,3)=(10+20+1)>>1=15; (2,3)=(5+10+1)>>1=8; (3,3)=(10+20+1)>>1=15
        assert_eq!(&out[12..16], &[20, 8, 11, 20], "row3: {out:?}");
    }

    #[test]
    fn mode8_gradient() {
        let nb = Neighbours {
            top: vec![5, 10, 20, 30, 40, 50, 60, 70, 80],
            left: vec![5, 10, 20, 30, 40, 40, 40, 40, 40],
        };
        let mut out = [0_u8; 16];
        predict_intra4x4(&nb, 8, true, true, &mut out);
        // Horizontal-up (spec mode 8), verified against the reference formulation.
        assert_eq!(&out[0..4], &[15, 20, 25, 30], "row0: {out:?}");
        assert_eq!(&out[4..8], &[25, 30, 35, 38], "row1: {out:?}");
        assert_eq!(&out[8..12], &[35, 38, 40, 40], "row2: {out:?}");
        assert_eq!(&out[12..16], &[40, 40, 40, 40], "row3: {out:?}");
    }

    #[test]
    fn mode7_gradient() {
        // l = [10,20,30,40]
        let nb = Neighbours {
            top: vec![99, 1, 2, 3, 4, 5, 6, 7, 8],
            left: vec![99, 10, 20, 30, 40, 40, 40, 40, 40],
        };
        let mut out = [0_u8; 16];
        predict_intra4x4(&nb, 7, true, true, &mut out);
        // Vertical-left (spec mode 7) over top=[1..8]: rows use f2/f3 of the
        // top run; verified against the reference e/f2/f3 formulation.
        assert_eq!(&out[0..4], &[2, 3, 4, 5], "row0: {out:?}");
        assert_eq!(&out[4..8], &[2, 3, 4, 5], "row1: {out:?}");
        assert_eq!(&out[8..12], &[3, 4, 5, 6], "row2: {out:?}");
        assert_eq!(&out[12..16], &[3, 4, 5, 6], "row3: {out:?}");
    }
}
