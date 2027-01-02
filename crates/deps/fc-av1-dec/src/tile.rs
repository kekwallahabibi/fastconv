//! AV1 Section 5.11 tile decoding: partition recursion, intra/inter block
//! headers, coefficient decoding, CFL, filter intra, palette, CDEF, delta-Q/LF,
//! and loop-restoration unit parameters.

use crate::bits::{clip1, clip3_i32, tile_log2};
use crate::cdf::{SymbolDecoder, TileCdfs};
use crate::enums::{
    ALTREF_FRAME, ALTREF2_FRAME, BILINEAR, BLOCK_4X4, BLOCK_8X8, BLOCK_16X16, BLOCK_32X32,
    BLOCK_64X64, BLOCK_128X128, BLOCK_INVALID, BWDREF_FRAME, CFL_MAX_BLOCK_SIZE, COMPOUND_AVERAGE,
    COMPOUND_DIFFWTD, COMPOUND_DISTANCE, COMPOUND_INTRA, COMPOUND_WEDGE, DC_PRED, DCT_DCT,
    EIGHTTAP, FRAME_LF_COUNT, GLOBAL_GLOBALMV, GLOBALMV, GOLDEN_FRAME, H_PRED, II_DC_PRED,
    II_H_PRED, II_V_PRED, INTRA_FRAME, LAST_FRAME, LAST2_FRAME, LAST3_FRAME, LOCALWARP,
    MAX_ANGLE_DELTA, MAX_LOOP_FILTER, MAX_SEGMENTS, MAX_TX_DEPTH, MAX_VARTX_DEPTH, NEAR_NEARMV,
    NEAR_NEWMV, NEAREST_NEARESTMV, NEARESTMV, NEARMV, NEW_NEARMV, NEW_NEWMV, NEWMV, NONE_FRAME,
    NUM_REF_FRAMES, OBMC, ONLY_4X4, PALETTE_MAX_BLOCK_SIZE, PARTITION_HORZ, PARTITION_HORZ_4,
    PARTITION_HORZ_A, PARTITION_HORZ_B, PARTITION_NONE, PARTITION_SPLIT, PARTITION_VERT,
    PARTITION_VERT_4, PARTITION_VERT_A, PARTITION_VERT_B, RESTORE_NONE, RESTORE_SGRPROJ,
    RESTORE_WIENER, SEG_LVL_GLOBALMV, SEG_LVL_REF_FRAME, SEG_LVL_SKIP, SIMPLE, SMOOTH_PRED,
    SPLIT_TX_SIZE, SWITCHABLE, TRANSLATION, TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64,
    TX_CLASS_2D, TX_CLASS_HORIZ, TX_CLASS_VERT, TX_MODE_SELECT, TX_SET_INTER_1, TX_SET_INTER_2,
    TX_SET_INTRA_1, TX_SIZES_ALL, UV_CFL_PRED, V_PRED, compound_mode_y_mode_0,
    compound_mode_y_mode_1, get_block_height, get_block_width, get_plane_residual_size,
    get_tx_class, get_tx_set, is_directional_mode, is_tx_type_in_set, tx_scan_order,
};
use crate::frame::{
    MiInfo, MotionVector, RefSlot, RestorationUnit, get_relative_dist, validate_ref_slot,
};
use crate::inter::{
    apply_obmc, build_diffwtd_mask, build_interintra_mask, build_wedge_mask, convolve_block,
    distance_weights, inter_round, is_scaled, mv_scaling, warp_block, write_inter_prediction,
};
use crate::ipred::{mode_is_smooth, predict_cfl, predict_intra};
use crate::managed::{Error, Result};
use crate::mvs::{
    MotionField, find_mv_stack, find_projection, find_warp_samples, has_overlappable_candidates,
    setup_shear,
};
use crate::obu::{FrameHeader, SequenceHeader};
use crate::tables_gen::{
    ADJUSTED_TX_SIZE, COEFF_BASE_CTX_OFFSET, COEFF_BASE_POS_CTX_OFFSET, COMPOUND_MODE_CTX_MAP,
    FILTER_INTRA_MODE_TO_INTRA_DIR, INTRA_MODE_CONTEXT, MAG_REF_OFFSET_WITH_TX_CLASS,
    MAX_TX_DEPTH as MAX_TX_DEPTH_TBL, MAX_TX_SIZE_RECT, MI_HEIGHT_LOG2, MI_WIDTH_LOG2,
    MODE_TO_ANGLE, MODE_TO_TXFM, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, PARTITION_SUBSIZE,
    SGR_PARAMS, SGRPROJ_XQD_MAX, SGRPROJ_XQD_MID, SGRPROJ_XQD_MIN, SIG_REF_DIFF_OFFSET, SIZE_GROUP,
    TX_HEIGHT, TX_HEIGHT_LOG2, TX_SIZE_SQR, TX_SIZE_SQR_UP, TX_TYPE_INTER_INV_SET1,
    TX_TYPE_INTER_INV_SET2, TX_TYPE_INTER_INV_SET3, TX_TYPE_INTRA_INV_SET1, TX_TYPE_INTRA_INV_SET2,
    TX_WIDTH, TX_WIDTH_LOG2, WEDGE_BITS, WIENER_TAPS_K, WIENER_TAPS_MAX, WIENER_TAPS_MID,
    WIENER_TAPS_MIN,
};
use crate::tx::{ac_q, dc_q, reconstruct_tx_block};

const NUM_BASE_LEVELS: i32 = 2;
const COEFF_BASE_RANGE: i32 = 12;
const BR_CDF_SIZE: usize = 4;
const SIG_COEF_CONTEXTS: usize = 42;
const SIG_COEF_CONTEXTS_EOB: usize = 4;
const CFL_ALPHABET_SIZE: usize = 16;

/// Mutable per-tile decoding state (Section 5.11.2).
pub(crate) struct TileCtx<'a> {
    pub(crate) seq: &'a SequenceHeader,
    pub(crate) hdr: &'a FrameHeader,
    pub(crate) refs: &'a [RefSlot; NUM_REF_FRAMES],
    pub(crate) mfmvs: &'a MotionField,
    pub(crate) cdfs: &'a mut TileCdfs,
    pub(crate) planes: &'a mut [Vec<u16>; 3],
    pub(crate) strides: [usize; 3],
    pub(crate) mi_grid: &'a mut [MiInfo],
    pub(crate) delta_lf_grid: &'a mut [[i8; 4]],
    pub(crate) prev_seg_ids: &'a [u8],
    pub(crate) lr_units: &'a mut [Vec<RestorationUnit>; 3],
    pub(crate) lr_cols: [usize; 3],
    pub(crate) lr_rows: [usize; 3],
    // Tile bounds in 4x4 MI units
    pub(crate) mi_row_start: usize,
    pub(crate) mi_row_end: usize,
    pub(crate) mi_col_start: usize,
    pub(crate) mi_col_end: usize,
    // Running delta-q / delta-lf / restoration predictors
    pub(crate) current_q_index: i32,
    pub(crate) delta_lf: [i8; FRAME_LF_COUNT],
    pub(crate) read_deltas: bool,
    pub(crate) ref_lr_wiener: [[[i32; 3]; 2]; 3],
    pub(crate) ref_sgr_xqd: [[i32; 2]; 3],
    // Context buffers
    pub(crate) above_level_ctx: [Vec<u8>; 3],
    pub(crate) left_level_ctx: [Vec<u8>; 3],
    pub(crate) above_dc_ctx: [Vec<u8>; 3],
    pub(crate) left_dc_ctx: [Vec<u8>; 3],
    pub(crate) above_seg_pred_ctx: Vec<u8>,
    pub(crate) left_seg_pred_ctx: Vec<u8>,
    // Per-block transient state
    pub(crate) residual_scratch: Vec<i32>,
    pub(crate) quant_scratch: Vec<i32>,
    pub(crate) pred0_scratch: Vec<i32>,
    pub(crate) pred1_scratch: Vec<i32>,
    pub(crate) inter_scratch: Vec<i32>,
    pub(crate) obmc_scratch: Vec<i32>,
    pub(crate) mask_scratch: Vec<u8>,
    pub(crate) cdef_coded: bool,
    pub(crate) cfl_alpha_u: i32,
    pub(crate) cfl_alpha_v: i32,
    pub(crate) palette_size_y: u8,
    pub(crate) palette_size_uv: u8,
    pub(crate) palette_colors_y: [u16; 8],
    pub(crate) palette_colors_u: [u16; 8],
    pub(crate) palette_colors_v: [u16; 8],
    pub(crate) above_pal_colors: [Vec<[u16; 8]>; 2],
    pub(crate) left_pal_colors: [Vec<[u16; 8]>; 2],
    pub(crate) color_map_y: Vec<u8>,
    pub(crate) color_map_uv: Vec<u8>,
    pub(crate) color_map_uv_stride: usize,
    pub(crate) use_filter_intra: bool,
    pub(crate) filter_intra_mode: usize,
    pub(crate) angle_delta_y: i32,
    pub(crate) angle_delta_uv: i32,
    pub(crate) block_decoded: Box<[[[bool; 34]; 34]; 3]>,
    // Per-block inter state
    pub(crate) cur_use_intrabc: bool,
    pub(crate) cur_ref_frame: [i8; 2],
    pub(crate) cur_mv: [MotionVector; 2],
    pub(crate) cur_interp_filter: [u8; 2],
    pub(crate) cur_skip_mode: bool,
    pub(crate) cur_motion_mode: u8,
    pub(crate) cur_compound_type: u8,
    pub(crate) cur_comp_group_idx: u8,
    pub(crate) cur_compound_idx: u8,
    pub(crate) cur_interintra: bool,
    pub(crate) cur_interintra_mode: u8,
    pub(crate) cur_wedge_interintra: bool,
    pub(crate) cur_wedge_index: usize,
    pub(crate) cur_wedge_sign: bool,
    pub(crate) cur_mask_type: bool,
    pub(crate) warp_num_samples: usize,
    pub(crate) warp_cands: [(i32, i32, i32, i32); 8],
    pub(crate) local_warp_valid: bool,
    pub(crate) local_warp_params: [i32; 6],
    pub(crate) local_shear: (i16, i16, i16, i16),
}

impl<'a> TileCtx<'a> {
    #[allow(clippy::too_many_arguments, reason = "explicit tile state references")]
    pub(crate) fn new(
        seq: &'a SequenceHeader,
        hdr: &'a FrameHeader,
        refs: &'a [RefSlot; NUM_REF_FRAMES],
        mfmvs: &'a MotionField,
        cdfs: &'a mut TileCdfs,
        planes: &'a mut [Vec<u16>; 3],
        strides: [usize; 3],
        mi_grid: &'a mut [MiInfo],
        delta_lf_grid: &'a mut [[i8; 4]],
        prev_seg_ids: &'a [u8],
        lr_units: &'a mut [Vec<RestorationUnit>; 3],
        lr_cols: [usize; 3],
        lr_rows: [usize; 3],
        tile_row: usize,
        tile_col: usize,
    ) -> Result<Self> {
        let mi_row_start = hdr.mi_row_starts[tile_row];
        let mi_row_end = hdr.mi_row_starts[tile_row + 1];
        let mi_col_start = hdr.mi_col_starts[tile_col];
        let mi_col_end = hdr.mi_col_starts[tile_col + 1];
        let mi_cols = hdr.mi_cols;
        let mi_rows = hdr.mi_rows;
        let try_u8 = |len: usize| -> Result<Vec<u8>> {
            let mut v = Vec::new();
            v.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
            v.resize(len, 0);
            Ok(v)
        };
        let try_i32 = |len: usize| -> Result<Vec<i32>> {
            let mut v = Vec::new();
            v.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
            v.resize(len, 0);
            Ok(v)
        };
        let try_pal = |len: usize| -> Result<Vec<[u16; 8]>> {
            let mut v = Vec::new();
            v.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
            v.resize(len, [0; 8]);
            Ok(v)
        };
        Ok(Self {
            seq,
            hdr,
            refs,
            mfmvs,
            cdfs,
            planes,
            strides,
            mi_grid,
            delta_lf_grid,
            prev_seg_ids,
            lr_units,
            lr_cols,
            lr_rows,
            mi_row_start,
            mi_row_end,
            mi_col_start,
            mi_col_end,
            current_q_index: i32::from(hdr.base_q_idx),
            delta_lf: [0; FRAME_LF_COUNT],
            read_deltas: false,
            ref_lr_wiener: [[WIENER_TAPS_MID.map(i32::from); 2]; 3],
            ref_sgr_xqd: [SGRPROJ_XQD_MID.map(i32::from); 3],
            above_level_ctx: [try_u8(mi_cols)?, try_u8(mi_cols)?, try_u8(mi_cols)?],
            left_level_ctx: [try_u8(mi_rows)?, try_u8(mi_rows)?, try_u8(mi_rows)?],
            above_dc_ctx: [try_u8(mi_cols)?, try_u8(mi_cols)?, try_u8(mi_cols)?],
            left_dc_ctx: [try_u8(mi_rows)?, try_u8(mi_rows)?, try_u8(mi_rows)?],
            above_seg_pred_ctx: try_u8(mi_cols)?,
            left_seg_pred_ctx: try_u8(mi_rows)?,
            residual_scratch: try_i32(64 * 64)?,
            quant_scratch: try_i32(32 * 32)?,
            pred0_scratch: try_i32(128 * 128)?,
            pred1_scratch: try_i32(128 * 128)?,
            inter_scratch: try_i32(160 * 128)?,
            obmc_scratch: try_i32(128 * 64)?,
            mask_scratch: try_u8(128 * 128)?,
            cdef_coded: false,
            cfl_alpha_u: 0,
            cfl_alpha_v: 0,
            palette_size_y: 0,
            palette_size_uv: 0,
            palette_colors_y: [0; 8],
            palette_colors_u: [0; 8],
            palette_colors_v: [0; 8],
            above_pal_colors: [try_pal(mi_cols)?, try_pal(mi_cols)?],
            left_pal_colors: [try_pal(mi_rows)?, try_pal(mi_rows)?],
            color_map_y: try_u8(64 * 64)?,
            color_map_uv: try_u8(64 * 64)?,
            color_map_uv_stride: 64,
            use_filter_intra: false,
            filter_intra_mode: 0,
            angle_delta_y: 0,
            angle_delta_uv: 0,
            block_decoded: Box::new([[[false; 34]; 34]; 3]),
            // Per-block inter state
            cur_use_intrabc: false,
            cur_ref_frame: [INTRA_FRAME as i8, NONE_FRAME],
            cur_mv: [MotionVector::ZERO; 2],
            cur_interp_filter: [EIGHTTAP; 2],
            cur_skip_mode: false,
            cur_motion_mode: SIMPLE,
            cur_compound_type: COMPOUND_AVERAGE,
            cur_comp_group_idx: 0,
            cur_compound_idx: 1,
            cur_interintra: false,
            cur_interintra_mode: 0,
            cur_wedge_interintra: false,
            cur_wedge_index: 0,
            cur_wedge_sign: false,
            cur_mask_type: false,
            warp_num_samples: 0,
            warp_cands: [(0, 0, 0, 0); 8],
            local_warp_valid: false,
            local_warp_params: [0; 6],
            local_shear: (0, 0, 0, 0),
        })
    }

    fn clear_block_decoded_flags(&mut self, r: usize, c: usize, sb_size4: usize) {
        let sb_w4 = self.mi_col_end.saturating_sub(c);
        let sb_h4 = self.mi_row_end.saturating_sub(r);
        for plane in 0..self.seq.num_planes {
            let sx = if plane == 0 {
                0
            } else {
                self.seq.subsampling_x
            };
            let sy = if plane == 0 {
                0
            } else {
                self.seq.subsampling_y
            };
            let pw = sb_w4 >> sx;
            let ph = sb_h4 >> sy;
            let sz_x = sb_size4 >> sx;
            let sz_y = sb_size4 >> sy;
            for y in -1_isize..=(sz_y as isize) {
                for x in -1_isize..=(sz_x as isize) {
                    let val = if y < 0 && x < pw as isize {
                        true
                    } else {
                        x < 0 && y < ph as isize
                    };
                    self.block_decoded[plane][(y + 1) as usize][(x + 1) as usize] = val;
                }
            }
            self.block_decoded[plane][sz_y + 1][0] = false;
        }
    }

    fn reset_row_left_ctx(&mut self, mi_row: usize, sb_size: usize) {
        let end = (mi_row + sb_size).min(self.hdr.mi_rows);
        for p in 0..3 {
            self.left_level_ctx[p][mi_row..end].fill(0);
            self.left_dc_ctx[p][mi_row..end].fill(0);
        }
        self.left_seg_pred_ctx[mi_row..end].fill(0);
    }

    /// Section 5.11.2 `decode_tile()`.
    pub(crate) fn decode_tile(&mut self, data: &[u8]) -> Result<()> {
        let mut sym = SymbolDecoder::new(data, self.hdr.disable_cdf_update)?;
        let sb_size = self.seq.sb_size_mi();
        let sb_bsize = if self.seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        let mut r = self.mi_row_start;
        while r < self.mi_row_end {
            self.reset_row_left_ctx(r, sb_size);
            let mut c = self.mi_col_start;
            while c < self.mi_col_end {
                self.read_deltas = self.hdr.delta_q_present;
                self.cdef_coded = false;
                self.clear_block_decoded_flags(r, c, sb_size);
                // Section 5.11.53 read_lr() runs before decode_partition for each SB
                self.clear_cdef(r, c, sb_size);
                if self.hdr.uses_lr {
                    self.read_lr(r, c, sb_size, &mut sym)?;
                }
                self.decode_partition(r, c, sb_bsize, &mut sym)?;
                c += sb_size;
            }
            r += sb_size;
        }
        sym.exit_symbol()?;
        Ok(())
    }

    fn clear_cdef(&mut self, r: usize, c: usize, sb_size: usize) {
        let cols = self.hdr.mi_cols;
        let r_end = (r + sb_size).min(self.hdr.mi_rows);
        let c_end = (c + sb_size).min(cols);
        for rr in (r..r_end).step_by(16) {
            for cc in (c..c_end).step_by(16) {
                self.mi_grid[rr * cols + cc].cdef_idx = -1;
            }
        }
    }

    fn read_lr(
        &mut self,
        r: usize,
        c: usize,
        sb_size: usize,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        if self.hdr.all_lossless || self.hdr.allow_intrabc {
            return Ok(());
        }
        for plane in 0..self.seq.num_planes {
            if self.hdr.frame_restoration_type[plane] == RESTORE_NONE {
                continue;
            }
            let sx = if plane == 0 {
                0
            } else {
                self.seq.subsampling_x
            };
            let sy = if plane == 0 {
                0
            } else {
                self.seq.subsampling_y
            };
            let unit_size = self.hdr.loop_restoration_size[plane];
            let unit_cols = self.lr_cols[plane];
            let unit_rows = self.lr_rows[plane];
            let mi_y = 4_usize >> sy;
            let row_start = (r * mi_y + unit_size - 1) / unit_size;
            let row_end = (((r + sb_size) * mi_y + unit_size - 1) / unit_size).min(unit_rows);
            let mi_x = 4_usize >> sx;
            let (num, den) = if self.hdr.upscaled_width != self.hdr.frame_width {
                (
                    mi_x * self.hdr.superres_denom as usize,
                    unit_size * crate::enums::SUPERRES_NUM as usize,
                )
            } else {
                (mi_x, unit_size)
            };
            let col_start = (c * num + den - 1) / den;
            let col_end = (((c + sb_size) * num + den - 1) / den).min(unit_cols);
            for ur in row_start..row_end {
                for uc in col_start..col_end {
                    let unit = self.read_lr_unit(plane, sym)?;
                    self.lr_units[plane][ur * unit_cols + uc] = unit;
                }
            }
        }
        Ok(())
    }

    fn read_lr_unit(
        &mut self,
        plane: usize,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<RestorationUnit> {
        let rtype = match self.hdr.frame_restoration_type[plane] {
            RESTORE_WIENER => {
                if sym.read_symbol(&mut self.cdfs.use_wiener)? != 0 {
                    RESTORE_WIENER
                } else {
                    RESTORE_NONE
                }
            }
            RESTORE_SGRPROJ => {
                if sym.read_symbol(&mut self.cdfs.use_sgrproj)? != 0 {
                    RESTORE_SGRPROJ
                } else {
                    RESTORE_NONE
                }
            }
            _ => {
                let v = sym.read_symbol(&mut self.cdfs.restoration_type)?;
                #[allow(clippy::cast_possible_truncation, reason = "v in 0..=2")]
                {
                    v as u8
                }
            }
        };
        let mut unit = RestorationUnit {
            rtype,
            ..RestorationUnit::default()
        };
        if rtype == RESTORE_WIENER {
            let first = usize::from(plane > 0);
            for pass in 0..2_usize {
                let mut taps = [0_i32; 3];
                for j in first..3 {
                    let lo = i32::from(WIENER_TAPS_MIN[j]);
                    let hi = i32::from(WIENER_TAPS_MAX[j]) + 1;
                    let k = i32::from(WIENER_TAPS_K[j]);
                    let v = decode_signed_subexp_with_ref_bool(
                        sym,
                        lo,
                        hi,
                        k,
                        self.ref_lr_wiener[plane][pass][j],
                    )?;
                    taps[j] = v;
                    self.ref_lr_wiener[plane][pass][j] = v;
                }
                if pass == 0 {
                    unit.wiener_v = taps;
                } else {
                    unit.wiener_h = taps;
                }
            }
        } else if rtype == RESTORE_SGRPROJ {
            let set = sym.read_literal(4)? as usize;
            unit.sgr_set = set;
            for i in 0..2_usize {
                let radius = SGR_PARAMS[set][i * 2];
                let lo = i32::from(SGRPROJ_XQD_MIN[i]);
                let hi = i32::from(SGRPROJ_XQD_MAX[i]);
                let v = if radius != 0 {
                    decode_signed_subexp_with_ref_bool(
                        sym,
                        lo,
                        hi + 1,
                        4,
                        self.ref_sgr_xqd[plane][i],
                    )?
                } else if i == 1 {
                    clip3_i32(128 - self.ref_sgr_xqd[plane][0], lo, hi)
                } else {
                    0
                };
                unit.sgr_xqd[i] = v;
                self.ref_sgr_xqd[plane][i] = v;
            }
        }
        Ok(unit)
    }

    /// Section 5.11.4 `decode_partition(r, c, bsize)`.
    fn decode_partition(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        if r >= self.hdr.mi_rows || c >= self.hdr.mi_cols {
            return Ok(());
        }
        let num_4x4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let half = num_4x4 >> 1;
        let qtr = half >> 1;
        let has_rows = r + half < self.hdr.mi_rows;
        let has_cols = c + half < self.hdr.mi_cols;

        let part = if bsize == BLOCK_4X4 {
            PARTITION_NONE
        } else if has_rows && has_cols {
            self.read_partition(r, c, bsize, sym)?
        } else if has_cols {
            let p_cdf = self.partition_cdf(r, c, bsize);
            let psum = partition_horz_or_split_prob(p_cdf, bsize);
            let mut cdf = [32768_u16.saturating_sub(psum), 32768, 0];
            if sym.read_symbol(&mut cdf)? != 0 {
                PARTITION_SPLIT
            } else {
                PARTITION_HORZ
            }
        } else if has_rows {
            let p_cdf = self.partition_cdf(r, c, bsize);
            let psum = partition_vert_or_split_prob(p_cdf, bsize);
            let mut cdf = [32768_u16.saturating_sub(psum), 32768, 0];
            if sym.read_symbol(&mut cdf)? != 0 {
                PARTITION_SPLIT
            } else {
                PARTITION_VERT
            }
        } else {
            PARTITION_SPLIT
        };

        let sub = PARTITION_SUBSIZE[usize::from(part)][usize::from(bsize)];
        let split_sz = PARTITION_SUBSIZE[usize::from(PARTITION_SPLIT)][usize::from(bsize)];

        match part {
            PARTITION_NONE => self.decode_block(r, c, bsize, sym)?,
            PARTITION_HORZ => {
                self.decode_block(r, c, sub, sym)?;
                if has_rows {
                    self.decode_block(r + half, c, sub, sym)?;
                }
            }
            PARTITION_VERT => {
                self.decode_block(r, c, sub, sym)?;
                if has_cols {
                    self.decode_block(r, c + half, sub, sym)?;
                }
            }
            PARTITION_SPLIT => {
                self.decode_partition(r, c, sub, sym)?;
                self.decode_partition(r, c + half, sub, sym)?;
                self.decode_partition(r + half, c, sub, sym)?;
                self.decode_partition(r + half, c + half, sub, sym)?;
            }
            PARTITION_HORZ_A => {
                self.decode_block(r, c, split_sz, sym)?;
                self.decode_block(r, c + half, split_sz, sym)?;
                self.decode_block(r + half, c, sub, sym)?;
            }
            PARTITION_HORZ_B => {
                self.decode_block(r, c, sub, sym)?;
                self.decode_block(r + half, c, split_sz, sym)?;
                self.decode_block(r + half, c + half, split_sz, sym)?;
            }
            PARTITION_VERT_A => {
                self.decode_block(r, c, split_sz, sym)?;
                self.decode_block(r + half, c, split_sz, sym)?;
                self.decode_block(r, c + half, sub, sym)?;
            }
            PARTITION_VERT_B => {
                self.decode_block(r, c, sub, sym)?;
                self.decode_block(r, c + half, split_sz, sym)?;
                self.decode_block(r + half, c + half, split_sz, sym)?;
            }
            PARTITION_HORZ_4 => {
                self.decode_block(r, c, sub, sym)?;
                self.decode_block(r + qtr, c, sub, sym)?;
                self.decode_block(r + 2 * qtr, c, sub, sym)?;
                if r + 3 * qtr < self.hdr.mi_rows {
                    self.decode_block(r + 3 * qtr, c, sub, sym)?;
                }
            }
            PARTITION_VERT_4 => {
                self.decode_block(r, c, sub, sym)?;
                self.decode_block(r, c + qtr, sub, sym)?;
                self.decode_block(r, c + 2 * qtr, sub, sym)?;
                if c + 3 * qtr < self.hdr.mi_cols {
                    self.decode_block(r, c + 3 * qtr, sub, sym)?;
                }
            }
            _ => return Err(Error::invalid("invalid partition type")),
        }
        Ok(())
    }

    fn partition_ctx(&self, r: usize, c: usize, bsize: u8) -> usize {
        let bsl = MI_WIDTH_LOG2[bsize as usize];
        let cols = self.hdr.mi_cols;
        let above = r > self.mi_row_start
            && MI_WIDTH_LOG2[self.mi_grid[(r - 1) * cols + c].mi_size as usize] < bsl;
        let left = c > self.mi_col_start
            && MI_HEIGHT_LOG2[self.mi_grid[r * cols + (c - 1)].mi_size as usize] < bsl;
        (usize::from(left) << 1) | usize::from(above)
    }

    fn partition_cdf(&self, r: usize, c: usize, bsize: u8) -> [u16; 11] {
        let ctx = self.partition_ctx(r, c, bsize);
        let mut out = [0_u16; 11];
        match bsize {
            BLOCK_8X8 => out[..5].copy_from_slice(&self.cdfs.partition_w8[ctx]),
            BLOCK_16X16 => out.copy_from_slice(&self.cdfs.partition_w16[ctx]),
            BLOCK_32X32 => out.copy_from_slice(&self.cdfs.partition_w32[ctx]),
            BLOCK_64X64 => out.copy_from_slice(&self.cdfs.partition_w64[ctx]),
            _ => out[..9].copy_from_slice(&self.cdfs.partition_w128[ctx]),
        }
        out
    }

    fn read_partition(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        let ctx = self.partition_ctx(r, c, bsize);
        let p = match bsize {
            BLOCK_8X8 => sym.read_symbol(&mut self.cdfs.partition_w8[ctx])?,
            BLOCK_16X16 => sym.read_symbol(&mut self.cdfs.partition_w16[ctx])?,
            BLOCK_32X32 => sym.read_symbol(&mut self.cdfs.partition_w32[ctx])?,
            BLOCK_64X64 => sym.read_symbol(&mut self.cdfs.partition_w64[ctx])?,
            BLOCK_128X128 => sym.read_symbol(&mut self.cdfs.partition_w128[ctx])?,
            _ => return Err(Error::invalid("read_partition called on non-square bsize")),
        };
        #[allow(clippy::cast_possible_truncation, reason = "p in 0..=9")]
        Ok(p as u8)
    }

    /// Section 5.11.5 `decode_block(r, c, bsize)`.
    #[allow(
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.5 block decoding grammar"
    )]
    fn decode_block(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
        let bw4 = w4.min(self.hdr.mi_cols.saturating_sub(c));
        let bh4 = h4.min(self.hdr.mi_rows.saturating_sub(r));
        let sub_x = self.seq.subsampling_x;
        let sub_y = self.seq.subsampling_y;
        let has_chroma = self.seq.num_planes > 1
            && (c & usize::from(sub_x)) + w4 > usize::from(sub_x)
            && (r & usize::from(sub_y)) + h4 > usize::from(sub_y);

        // Mode info
        self.cur_use_intrabc = false;
        let (segment_id, skip, y_mode, uv_mode, is_inter) = if self.hdr.is_intra() {
            self.cur_ref_frame = [INTRA_FRAME as i8, NONE_FRAME];
            self.cur_mv = [MotionVector::ZERO; 2];
            self.cur_interp_filter = [EIGHTTAP; 2];
            self.cur_skip_mode = false;
            self.cur_motion_mode = SIMPLE;
            self.cur_compound_type = COMPOUND_AVERAGE;
            self.cur_comp_group_idx = 0;
            self.cur_compound_idx = 1;
            self.cur_interintra = false;
            self.cur_wedge_interintra = false;
            self.intra_frame_mode_info(r, c, bsize, has_chroma, sym)?
        } else {
            self.inter_frame_mode_info(r, c, bsize, has_chroma, sym)?
        };

        if self.palette_size_y > 0 || self.palette_size_uv > 0 {
            self.read_palette_tokens(r, c, bsize, sym)?;
        }

        let lossless = self.hdr.lossless_array[usize::from(segment_id)];
        // Record initial MI info before read_block_tx_size / compute_prediction
        let cols = self.hdr.mi_cols;
        let base_info = MiInfo {
            y_mode,
            uv_mode,
            mi_size: bsize,
            is_inter,
            skip,
            skip_mode: self.cur_skip_mode,
            segment_id,
            ref_frame: self.cur_ref_frame,
            mv: self.cur_mv,
            interp_filter: self.cur_interp_filter,
            tx_size: TX_4X4,
            lf_tx_size_uv: TX_4X4,
            inter_tx_size: TX_4X4,
            palette_size: [self.palette_size_y, self.palette_size_uv],
            compound_type: self.cur_compound_type,
            comp_group_idx: self.cur_comp_group_idx,
            compound_idx: self.cur_compound_idx,
            motion_mode: self.cur_motion_mode,
            use_intrabc: self.cur_use_intrabc,
            decoded: true,
            ..MiInfo::default()
        };
        for rr in r..(r + bh4) {
            for cc in c..(c + bw4) {
                let prev_cdef = self.mi_grid[rr * cols + cc].cdef_idx;
                self.mi_grid[rr * cols + cc] = base_info;
                self.mi_grid[rr * cols + cc].cdef_idx = prev_cdef;
                self.delta_lf_grid[rr * cols + cc] = self.delta_lf;
            }
            if self.palette_size_y > 0 {
                self.left_pal_colors[0][rr] = self.palette_colors_y;
            }
            if self.palette_size_uv > 0 {
                self.left_pal_colors[1][rr] = self.palette_colors_u;
            }
        }
        if self.palette_size_y > 0 {
            self.above_pal_colors[0][c..c + bw4].fill(self.palette_colors_y);
        }
        if self.palette_size_uv > 0 {
            self.above_pal_colors[1][c..c + bw4].fill(self.palette_colors_u);
        }

        let tx_size = self.read_block_tx_size(r, c, bsize, skip, is_inter, lossless, sym)?;
        for rr in r..(r + bh4) {
            for cc in c..(c + bw4) {
                self.mi_grid[rr * cols + cc].tx_size = tx_size;
                self.mi_grid[rr * cols + cc].lf_tx_size_uv = tx_size;
            }
        }

        // Compute inter / interintra / intrabc prediction for the entire block before residuals (Section 5.11.33)
        if self.cur_use_intrabc {
            self.compute_intrabc_prediction(r, c, bsize, has_chroma)?;
        } else if is_inter {
            self.compute_inter_prediction(r, c, bsize, y_mode, has_chroma)?;
        }

        // Residual decoding per plane (Section 5.11.34) with 64x64 chunking for 128x* blocks
        let num_planes = if has_chroma { self.seq.num_planes } else { 1 };
        let width_chunks = (get_block_width(bsize) >> 6).max(1);
        let height_chunks = (get_block_height(bsize) >> 6).max(1);
        let mi_size_chunk = if width_chunks > 1 || height_chunks > 1 {
            BLOCK_64X64
        } else {
            bsize
        };
        for chunk_y in 0..height_chunks {
            for chunk_x in 0..width_chunks {
                let cr = r + (chunk_y << 4);
                let cc = c + (chunk_x << 4);
                if cr >= self.hdr.mi_rows || cc >= self.hdr.mi_cols {
                    continue;
                }
                let base_c = if has_chroma && sub_x != 0 {
                    cc & !1
                } else {
                    cc
                };
                let base_r = if has_chroma && sub_y != 0 {
                    cr & !1
                } else {
                    cr
                };
                for plane in 0..num_planes {
                    let p_bsize = if plane == 0 {
                        mi_size_chunk
                    } else {
                        get_plane_residual_size(mi_size_chunk, plane, sub_x, sub_y)
                    };
                    if p_bsize == BLOCK_INVALID {
                        continue;
                    }
                    let (px4, py4, sx, sy) = if plane == 0 {
                        (cc, cr, 0_u8, 0_u8)
                    } else {
                        (base_c >> sub_x, base_r >> sub_y, sub_x, sub_y)
                    };
                    let pw4 = usize::from(NUM_4X4_BLOCKS_WIDE[p_bsize as usize]);
                    let ph4 = usize::from(NUM_4X4_BLOCKS_HIGH[p_bsize as usize]);
                    if is_inter && !lossless && plane == 0 {
                        self.decode_transform_tree(
                            px4 * 4,
                            py4 * 4,
                            pw4 * 4,
                            ph4 * 4,
                            c,
                            r,
                            bsize,
                            y_mode,
                            uv_mode,
                            segment_id,
                            skip,
                            sym,
                        )?;
                        continue;
                    }
                    let max_tx_sz = if lossless {
                        TX_4X4
                    } else {
                        MAX_TX_SIZE_RECT[p_bsize as usize]
                    };
                    let plane_tx_sz = if plane == 0 {
                        tx_size
                    } else {
                        let mut t = max_tx_sz;
                        // AV1 §5.11.34 get_tx_size(): chroma transforms cap at 32 in both axes
                        // (64x64/32x64/64x32 -> 32x32, 16x64 -> 16x32, 64x16 -> 32x16).
                        while TX_WIDTH[t as usize] > pw4 * 4
                            || TX_HEIGHT[t as usize] > ph4 * 4
                            || TX_WIDTH[t as usize] > 32
                            || TX_HEIGHT[t as usize] > 32
                        {
                            t = SPLIT_TX_SIZE[t as usize];
                        }
                        if plane == 1 {
                            let r_end = (base_r + (ph4 << sub_y)).min(self.hdr.mi_rows);
                            let c_end = (base_c + (pw4 << sub_x)).min(cols);
                            for rr in base_r..r_end {
                                for cc2 in base_c..c_end {
                                    self.mi_grid[rr * cols + cc2].lf_tx_size_uv = t;
                                }
                            }
                        }
                        t
                    };
                    let step_w4 = (TX_WIDTH[plane_tx_sz as usize] >> 2).max(1);
                    let step_h4 = (TX_HEIGHT[plane_tx_sz as usize] >> 2).max(1);
                    let max_x = (self.hdr.mi_cols >> sx).saturating_sub(px4);
                    let max_y = (self.hdr.mi_rows >> sy).saturating_sub(py4);
                    let mut ty = 0_usize;
                    while ty < ph4 && ty < max_y {
                        let mut tx = 0_usize;
                        while tx < pw4 && tx < max_x {
                            self.decode_tx_block(
                                plane,
                                px4 + tx,
                                py4 + ty,
                                c,
                                r,
                                plane_tx_sz,
                                bsize,
                                y_mode,
                                uv_mode,
                                segment_id,
                                skip,
                                lossless,
                                is_inter,
                                sx,
                                sy,
                                sym,
                            )?;
                            tx += step_w4;
                        }
                        ty += step_h4;
                    }
                }
            }
        }
        Ok(())
    }

    fn intra_frame_mode_info(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        has_chroma: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<(u8, bool, u8, u8, bool)> {
        self.use_filter_intra = false;
        self.filter_intra_mode = 0;
        self.angle_delta_y = 0;
        self.angle_delta_uv = 0;
        self.palette_size_y = 0;
        self.palette_size_uv = 0;

        let mut segment_id = 0_u8;
        if self.hdr.seg_id_pre_skip
            && self.hdr.segmentation_enabled
            && self.hdr.segmentation_update_map
        {
            segment_id = self.read_segment_id(r, c, bsize, false, sym)?;
        }
        let skip = if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_SKIP)
        {
            true
        } else {
            let ctx = self.skip_ctx(r, c);
            sym.read_symbol(&mut self.cdfs.skip[ctx])? != 0
        };
        if !self.hdr.seg_id_pre_skip
            && self.hdr.segmentation_enabled
            && self.hdr.segmentation_update_map
        {
            segment_id = self.read_segment_id(r, c, bsize, skip, sym)?;
        }
        if !skip {
            self.read_cdef(r, c, bsize, sym)?;
        }
        self.read_delta_qindex_lf(r, c, bsize, skip, sym)?;
        self.read_deltas = false;
        if self.hdr.allow_intrabc && sym.read_symbol(&mut self.cdfs.intrabc)? != 0 {
            let stack = find_mv_stack(
                self.hdr,
                self.mi_grid,
                self.mfmvs,
                self.mi_row_start,
                self.mi_row_end,
                self.mi_col_start,
                self.mi_col_end,
                r,
                c,
                bsize,
                [INTRA_FRAME as i8, NONE_FRAME],
                false,
            );
            let sb128 = u8::from(self.seq.use_128x128_superblock);
            let sb_mi = 16_usize << usize::from(sb128);
            let pred_mv = if !stack.ref_stack_mv[0][0].is_zero() {
                stack.ref_stack_mv[0][0]
            } else if !stack.ref_stack_mv[1][0].is_zero() {
                stack.ref_stack_mv[1][0]
            } else if r < self.mi_row_start + sb_mi {
                MotionVector {
                    row: 0,
                    col: -((512_i16 << sb128) + 2048),
                }
            } else {
                MotionVector {
                    row: -(512_i16 << sb128),
                    col: 0,
                }
            };
            let diff = self.read_mv(sym, 1)?; // MV_INTRABC_CONTEXT
            let raw_row = (i32::from(pred_mv.row) + i32::from(diff.row)).clamp(-16384, 16384);
            let raw_col = (i32::from(pred_mv.col) + i32::from(diff.col)).clamp(-16384, 16384);
            let bw4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
            let bh4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
            let mut border_left = (self.mi_col_start * 4) as isize;
            let mut border_top = (self.mi_row_start * 4) as isize;
            if has_chroma {
                if bw4 < 2 && self.seq.subsampling_x != 0 {
                    border_left += 4;
                }
                if bh4 < 2 && self.seq.subsampling_y != 0 {
                    border_top += 4;
                }
            }
            let border_right = (((self.mi_col_end + (bw4 - 1)) & !(bw4 - 1)) * 4) as isize;
            let mut src_left = (c * 4) as isize + (raw_col as isize >> 3);
            let mut src_top = (r * 4) as isize + (raw_row as isize >> 3);
            let mut src_right = src_left + (bw4 * 4) as isize;
            let mut src_bottom = src_top + (bh4 * 4) as isize;
            if src_left < border_left {
                let d = border_left - src_left;
                src_left += d;
                src_right += d;
            } else if src_right > border_right {
                let d = src_right - border_right;
                src_left -= d;
                src_right -= d;
            }
            if src_top < border_top {
                let d = border_top - src_top;
                src_top += d;
                src_bottom += d;
            }
            let sb_shift = 4 + usize::from(sb128);
            let sb_px_shift = 6 + usize::from(sb128);
            let sbx = ((c >> sb_shift) << sb_px_shift) as isize;
            let sby = ((r >> sb_shift) << sb_px_shift) as isize;
            let sb_size = 1_isize << sb_px_shift;
            if src_bottom > sby && src_right > sbx {
                if src_top - border_top >= src_bottom - sby {
                    let d = src_bottom - sby;
                    src_top -= d;
                    src_bottom -= d;
                } else if src_left - border_left >= src_right - sbx {
                    let d = src_right - sbx;
                    src_left -= d;
                    src_right -= d;
                }
            }
            if src_bottom > sby + sb_size {
                let d = src_bottom - (sby + sb_size);
                src_top -= d;
                src_bottom -= d;
            }
            if src_bottom > sby && src_right > sbx || src_left < 0 || src_top < 0 {
                return Err(Error::invalid("intrabc displacement vector out of range"));
            }
            let dv = MotionVector {
                row: ((src_top - (r * 4) as isize) * 8) as i16,
                col: ((src_left - (c * 4) as isize) * 8) as i16,
            };
            self.cur_use_intrabc = true;
            self.cur_ref_frame = [INTRA_FRAME as i8, NONE_FRAME];
            self.cur_mv = [dv, MotionVector::ZERO];
            self.cur_interp_filter = [BILINEAR, BILINEAR];
            self.cur_motion_mode = SIMPLE;
            self.cur_compound_type = COMPOUND_AVERAGE;
            return Ok((segment_id, skip, DC_PRED, DC_PRED, true));
        }

        let cols = self.hdr.mi_cols;
        let above_mode = if r > self.mi_row_start {
            self.mi_grid[(r - 1) * cols + c].y_mode
        } else {
            DC_PRED
        };
        let left_mode = if c > self.mi_col_start {
            self.mi_grid[r * cols + (c - 1)].y_mode
        } else {
            DC_PRED
        };
        let ctx_a = usize::from(INTRA_MODE_CONTEXT[above_mode as usize]);
        let ctx_l = usize::from(INTRA_MODE_CONTEXT[left_mode as usize]);
        let y_mode = sym.read_symbol(&mut self.cdfs.intra_frame_y_mode[ctx_a][ctx_l])? as u8;

        let use_angle_delta = bsize >= BLOCK_8X8;
        if use_angle_delta && is_directional_mode(y_mode) {
            let d = sym.read_symbol(&mut self.cdfs.angle_delta[(y_mode - V_PRED) as usize])? as i32;
            self.angle_delta_y = d - MAX_ANGLE_DELTA;
        }
        let mut uv_mode = DC_PRED;
        let cfl_allowed = if self.hdr.lossless_array[usize::from(segment_id)] {
            get_plane_residual_size(bsize, 1, self.seq.subsampling_x, self.seq.subsampling_y)
                == BLOCK_4X4
        } else {
            get_block_width(bsize) <= CFL_MAX_BLOCK_SIZE
                && get_block_height(bsize) <= CFL_MAX_BLOCK_SIZE
        };
        if has_chroma {
            uv_mode = if cfl_allowed {
                sym.read_symbol(&mut self.cdfs.uv_mode_cfl_allowed[y_mode as usize])? as u8
            } else {
                sym.read_symbol(&mut self.cdfs.uv_mode_cfl_not_allowed[y_mode as usize])? as u8
            };
            if uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas(sym)?;
            }
            if use_angle_delta && is_directional_mode(uv_mode) {
                let d = sym.read_symbol(&mut self.cdfs.angle_delta[(uv_mode - V_PRED) as usize])?
                    as i32;
                self.angle_delta_uv = d - MAX_ANGLE_DELTA;
            }
        }
        // Palette mode syntax (Section 5.11.46) when allow_screen_content_tools
        if self.hdr.allow_screen_content_tools
            && get_block_width(bsize) <= PALETTE_MAX_BLOCK_SIZE
            && get_block_height(bsize) <= PALETTE_MAX_BLOCK_SIZE
            && bsize >= BLOCK_8X8
        {
            self.read_palette_mode_info(r, c, bsize, y_mode, uv_mode, has_chroma, sym)?;
        }
        // Filter intra syntax (Section 5.11.24)
        if self.seq.enable_filter_intra
            && y_mode == DC_PRED
            && get_block_width(bsize) <= 32
            && get_block_height(bsize) <= 32
            && self.palette_size_y == 0
        {
            let use_fi = sym.read_symbol(&mut self.cdfs.filter_intra[bsize as usize])? != 0;
            if use_fi {
                self.use_filter_intra = true;
                self.filter_intra_mode = sym.read_symbol(&mut self.cdfs.filter_intra_mode)?;
            }
        }
        Ok((segment_id, skip, y_mode, uv_mode, false))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.18 inter_frame_mode_info grammar"
    )]
    fn inter_frame_mode_info(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        has_chroma: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<(u8, bool, u8, u8, bool)> {
        self.use_filter_intra = false;
        self.filter_intra_mode = 0;
        self.angle_delta_y = 0;
        self.angle_delta_uv = 0;
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        self.cur_ref_frame = [INTRA_FRAME as i8, NONE_FRAME];
        self.cur_mv = [MotionVector::ZERO; 2];
        self.cur_interp_filter = [EIGHTTAP; 2];
        self.cur_skip_mode = false;
        self.cur_motion_mode = SIMPLE;
        self.cur_compound_type = COMPOUND_AVERAGE;
        self.cur_comp_group_idx = 0;
        self.cur_compound_idx = 1;
        self.cur_interintra = false;
        self.cur_interintra_mode = 0;
        self.cur_wedge_interintra = false;
        self.cur_wedge_index = 0;
        self.cur_wedge_sign = false;
        self.cur_mask_type = false;
        self.warp_num_samples = 0;
        self.local_warp_valid = false;

        let cols = self.hdr.mi_cols;
        let avail_u = r > self.mi_row_start;
        let avail_l = c > self.mi_col_start;
        let left_ref = if avail_l {
            self.mi_grid[r * cols + (c - 1)].ref_frame
        } else {
            [INTRA_FRAME as i8, NONE_FRAME]
        };
        let above_ref = if avail_u {
            self.mi_grid[(r - 1) * cols + c].ref_frame
        } else {
            [INTRA_FRAME as i8, NONE_FRAME]
        };
        let left_intra = left_ref[0] <= INTRA_FRAME as i8;
        let above_intra = above_ref[0] <= INTRA_FRAME as i8;
        let left_single = left_ref[1] <= INTRA_FRAME as i8;
        let above_single = above_ref[1] <= INTRA_FRAME as i8;

        let mut segment_id = self.inter_segment_id(r, c, bsize, true, false, sym)?;

        // read_skip_mode() (Section 5.11.12)
        let skip_mode = if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_SKIP)
            || self
                .hdr
                .seg_feature_active(usize::from(segment_id), SEG_LVL_REF_FRAME)
            || self
                .hdr
                .seg_feature_active(usize::from(segment_id), SEG_LVL_GLOBALMV)
            || !self.hdr.skip_mode_present
            || get_block_width(bsize) < 8
            || get_block_height(bsize) < 8
        {
            false
        } else {
            let mut ctx = 0_usize;
            if avail_u && self.mi_grid[(r - 1) * cols + c].skip_mode {
                ctx += 1;
            }
            if avail_l && self.mi_grid[r * cols + (c - 1)].skip_mode {
                ctx += 1;
            }
            sym.read_symbol(&mut self.cdfs.skip_mode[ctx])? != 0
        };
        self.cur_skip_mode = skip_mode;

        let skip = if skip_mode {
            true
        } else if self.hdr.seg_id_pre_skip
            && self
                .hdr
                .seg_feature_active(usize::from(segment_id), SEG_LVL_SKIP)
        {
            true
        } else {
            let ctx = self.skip_ctx(r, c);
            sym.read_symbol(&mut self.cdfs.skip[ctx])? != 0
        };

        if !self.hdr.seg_id_pre_skip {
            segment_id = self.inter_segment_id(r, c, bsize, false, skip, sym)?;
        }

        if !skip {
            self.read_cdef(r, c, bsize, sym)?;
        }
        self.read_delta_qindex_lf(r, c, bsize, skip, sym)?;
        self.read_deltas = false;

        // read_is_inter() (Section 5.11.19)
        let is_inter = if skip_mode {
            true
        } else if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_REF_FRAME)
        {
            self.hdr.feature_data[usize::from(segment_id)][SEG_LVL_REF_FRAME] != INTRA_FRAME as i16
        } else if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_GLOBALMV)
        {
            true
        } else {
            let ctx = if avail_u && avail_l {
                if left_intra && above_intra {
                    3
                } else {
                    usize::from(left_intra || above_intra)
                }
            } else if avail_u {
                2 * usize::from(above_intra)
            } else if avail_l {
                2 * usize::from(left_intra)
            } else {
                0
            };
            sym.read_symbol(&mut self.cdfs.is_inter[ctx])? != 0
        };

        if is_inter {
            let y_mode = self.inter_block_mode_info(
                r,
                c,
                bsize,
                segment_id,
                skip_mode,
                avail_u,
                avail_l,
                above_ref,
                left_ref,
                above_intra,
                left_intra,
                above_single,
                left_single,
                sym,
            )?;
            Ok((segment_id, skip, y_mode, DC_PRED, true))
        } else {
            let (y_mode, uv_mode) =
                self.intra_block_mode_info(r, c, bsize, segment_id, has_chroma, sym)?;
            Ok((segment_id, skip, y_mode, uv_mode, false))
        }
    }

    fn inter_segment_id(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        pre_skip: bool,
        skip: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        if !self.hdr.segmentation_enabled {
            return Ok(0);
        }
        let bw4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let bh4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
        let x_mis = self.hdr.mi_cols.saturating_sub(c).min(bw4);
        let y_mis = self.hdr.mi_rows.saturating_sub(r).min(bh4);
        let pred_seg = if self.prev_seg_ids.is_empty() {
            0_u8
        } else {
            let mut seg = 7_u8;
            let cols = self.hdr.mi_cols;
            for yy in 0..y_mis {
                for xx in 0..x_mis {
                    seg = seg.min(self.prev_seg_ids[(r + yy) * cols + (c + xx)]);
                }
            }
            seg
        };
        if !self.hdr.segmentation_update_map {
            return Ok(pred_seg);
        }
        if pre_skip && !self.hdr.seg_id_pre_skip {
            return Ok(0);
        }
        if !pre_skip && skip {
            self.above_seg_pred_ctx[c..(c + bw4).min(self.hdr.mi_cols)].fill(0);
            self.left_seg_pred_ctx[r..(r + bh4).min(self.hdr.mi_rows)].fill(0);
            return self.read_segment_id(r, c, bsize, true, sym);
        }
        if self.hdr.segmentation_temporal_update {
            let ctx =
                usize::from(self.left_seg_pred_ctx[r]) + usize::from(self.above_seg_pred_ctx[c]);
            let predicted = sym.read_symbol(&mut self.cdfs.segment_id_predicted[ctx])? != 0;
            let seg = if predicted {
                pred_seg
            } else {
                self.read_segment_id(r, c, bsize, false, sym)?
            };
            let flag = u8::from(predicted);
            self.above_seg_pred_ctx[c..(c + bw4).min(self.hdr.mi_cols)].fill(flag);
            self.left_seg_pred_ctx[r..(r + bh4).min(self.hdr.mi_rows)].fill(flag);
            Ok(seg)
        } else {
            self.read_segment_id(r, c, bsize, false, sym)
        }
    }

    fn intra_block_mode_info(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        segment_id: u8,
        has_chroma: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<(u8, u8)> {
        self.cur_ref_frame = [INTRA_FRAME as i8, NONE_FRAME];
        let y_ctx = usize::from(SIZE_GROUP[bsize as usize]);
        let y_mode = sym.read_symbol(&mut self.cdfs.y_mode[y_ctx])? as u8;
        let use_angle_delta = bsize >= BLOCK_8X8;
        if use_angle_delta && is_directional_mode(y_mode) {
            let d = sym.read_symbol(&mut self.cdfs.angle_delta[(y_mode - V_PRED) as usize])? as i32;
            self.angle_delta_y = d - MAX_ANGLE_DELTA;
        }
        let mut uv_mode = DC_PRED;
        let cfl_allowed = if self.hdr.lossless_array[usize::from(segment_id)] {
            get_plane_residual_size(bsize, 1, self.seq.subsampling_x, self.seq.subsampling_y)
                == BLOCK_4X4
        } else {
            get_block_width(bsize) <= CFL_MAX_BLOCK_SIZE
                && get_block_height(bsize) <= CFL_MAX_BLOCK_SIZE
        };
        if has_chroma {
            uv_mode = if cfl_allowed {
                sym.read_symbol(&mut self.cdfs.uv_mode_cfl_allowed[y_mode as usize])? as u8
            } else {
                sym.read_symbol(&mut self.cdfs.uv_mode_cfl_not_allowed[y_mode as usize])? as u8
            };
            if uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas(sym)?;
            }
            if use_angle_delta && is_directional_mode(uv_mode) {
                let d = sym.read_symbol(&mut self.cdfs.angle_delta[(uv_mode - V_PRED) as usize])?
                    as i32;
                self.angle_delta_uv = d - MAX_ANGLE_DELTA;
            }
        }
        if self.hdr.allow_screen_content_tools
            && get_block_width(bsize) <= PALETTE_MAX_BLOCK_SIZE
            && get_block_height(bsize) <= PALETTE_MAX_BLOCK_SIZE
            && bsize >= BLOCK_8X8
        {
            self.read_palette_mode_info(r, c, bsize, y_mode, uv_mode, has_chroma, sym)?;
        }
        if self.seq.enable_filter_intra
            && y_mode == DC_PRED
            && get_block_width(bsize) <= 32
            && get_block_height(bsize) <= 32
            && self.palette_size_y == 0
        {
            let use_fi = sym.read_symbol(&mut self.cdfs.filter_intra[bsize as usize])? != 0;
            if use_fi {
                self.use_filter_intra = true;
                self.filter_intra_mode = sym.read_symbol(&mut self.cdfs.filter_intra_mode)?;
            }
        }
        Ok((y_mode, uv_mode))
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.23 inter_block_mode_info grammar"
    )]
    fn inter_block_mode_info(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        segment_id: u8,
        skip_mode: bool,
        avail_u: bool,
        avail_l: bool,
        above_ref: [i8; 2],
        left_ref: [i8; 2],
        above_intra: bool,
        left_intra: bool,
        above_single: bool,
        left_single: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        let cols = self.hdr.mi_cols;
        self.read_ref_frames(
            bsize,
            segment_id,
            skip_mode,
            avail_u,
            avail_l,
            above_ref,
            left_ref,
            above_intra,
            left_intra,
            above_single,
            left_single,
            sym,
        )?;
        let is_compound = self.cur_ref_frame[1] > INTRA_FRAME as i8;
        let stack = find_mv_stack(
            self.hdr,
            self.mi_grid,
            self.mfmvs,
            self.mi_row_start,
            self.mi_row_end,
            self.mi_col_start,
            self.mi_col_end,
            r,
            c,
            bsize,
            self.cur_ref_frame,
            is_compound,
        );

        let y_mode = if skip_mode {
            NEAREST_NEARESTMV
        } else if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_SKIP)
            || self
                .hdr
                .seg_feature_active(usize::from(segment_id), SEG_LVL_GLOBALMV)
        {
            GLOBALMV
        } else if is_compound {
            let ctx =
                usize::from(COMPOUND_MODE_CTX_MAP[stack.ref_mv_ctx >> 1][stack.new_mv_ctx.min(4)]);
            let cm = sym.read_symbol(&mut self.cdfs.compound_mode[ctx])? as u8;
            NEAREST_NEARESTMV + cm
        } else if sym.read_symbol(&mut self.cdfs.new_mv[stack.new_mv_ctx])? == 0 {
            NEWMV
        } else if sym.read_symbol(&mut self.cdfs.zero_mv[stack.zero_mv_ctx])? == 0 {
            GLOBALMV
        } else if sym.read_symbol(&mut self.cdfs.ref_mv[stack.ref_mv_ctx])? == 0 {
            NEARESTMV
        } else {
            NEARMV
        };

        let mut ref_mv_idx = 0_usize;
        if y_mode == NEWMV || y_mode == NEW_NEWMV {
            for idx in 0..2_usize {
                if stack.num_mv_found > idx + 1 {
                    let drl = sym.read_symbol(&mut self.cdfs.drl_mode[stack.drl_ctx_stack[idx]])?;
                    if drl == 0 {
                        ref_mv_idx = idx;
                        break;
                    }
                    ref_mv_idx = idx + 1;
                }
            }
        } else if matches!(y_mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV) {
            ref_mv_idx = 1;
            for idx in 1..3_usize {
                if stack.num_mv_found > idx + 1 {
                    let drl = sym.read_symbol(&mut self.cdfs.drl_mode[stack.drl_ctx_stack[idx]])?;
                    if drl == 0 {
                        ref_mv_idx = idx;
                        break;
                    }
                    ref_mv_idx = idx + 1;
                }
            }
        }

        // assign_mv(isCompound) (Section 5.11.26)
        let n_lists = usize::from(is_compound) + 1;
        for i in 0..n_lists {
            let comp_mode = if y_mode < NEAREST_NEARESTMV {
                y_mode
            } else if i == 0 {
                compound_mode_y_mode_0(y_mode)
            } else {
                compound_mode_y_mode_1(y_mode)
            };
            let pred_mv = if comp_mode == GLOBALMV {
                stack.global_mvs[i]
            } else {
                let pos =
                    if comp_mode == NEARESTMV || (comp_mode == NEWMV && stack.num_mv_found <= 1) {
                        0
                    } else {
                        ref_mv_idx
                    };
                stack.ref_stack_mv[pos][i]
            };
            if comp_mode == NEWMV {
                let diff = self.read_mv(sym, 0)?;
                self.cur_mv[i] = MotionVector {
                    row: (i32::from(pred_mv.row) + i32::from(diff.row)).clamp(-16384, 16384) as i16,
                    col: (i32::from(pred_mv.col) + i32::from(diff.col)).clamp(-16384, 16384) as i16,
                };
            } else {
                self.cur_mv[i] = pred_mv;
            }
        }

        // read_interintra_mode(isCompound) (Section 5.11.28)
        if !skip_mode
            && self.seq.enable_interintra_compound
            && !is_compound
            && bsize >= BLOCK_8X8
            && bsize <= BLOCK_32X32
        {
            let sg = usize::from(SIZE_GROUP[bsize as usize]).saturating_sub(1);
            if sym.read_symbol(&mut self.cdfs.inter_intra[sg])? != 0 {
                self.cur_interintra = true;
                self.cur_interintra_mode =
                    sym.read_symbol(&mut self.cdfs.inter_intra_mode[sg])? as u8;
                self.cur_ref_frame[1] = INTRA_FRAME as i8;
                self.angle_delta_y = 0;
                self.angle_delta_uv = 0;
                self.use_filter_intra = false;
                if sym.read_symbol(&mut self.cdfs.wedge_inter_intra[bsize as usize])? != 0 {
                    self.cur_wedge_interintra = true;
                    self.cur_wedge_index =
                        sym.read_symbol(&mut self.cdfs.wedge_index[bsize as usize])?;
                    self.cur_wedge_sign = false;
                }
            }
        }

        // read_motion_mode(isCompound) (Section 5.11.27)
        let ref0_scaled = if self.cur_ref_frame[0] > INTRA_FRAME as i8 {
            let slot = &self.refs
                [usize::from(self.hdr.ref_frame_idx[self.cur_ref_frame[0] as usize - LAST_FRAME])];
            is_scaled(
                slot.upscaled_width,
                slot.frame_height,
                self.hdr.frame_width,
                self.hdr.frame_height,
            )
        } else {
            false
        };
        let skip_motion_mode = skip_mode
            || !self.hdr.is_motion_mode_switchable
            || get_block_width(bsize).min(get_block_height(bsize)) < 8
            || (!self.hdr.force_integer_mv
                && (y_mode == GLOBALMV || y_mode == GLOBAL_GLOBALMV)
                && self.hdr.gm_params[self.cur_ref_frame[0] as usize].gm_type > TRANSLATION)
            || is_compound
            || self.cur_ref_frame[1] == INTRA_FRAME as i8
            || !has_overlappable_candidates(
                self.mi_grid,
                cols,
                self.mi_row_start,
                self.mi_row_end,
                self.mi_col_start,
                self.mi_col_end,
                r,
                c,
                bsize,
            );
        if skip_motion_mode {
            self.cur_motion_mode = SIMPLE;
        } else {
            let (ns, cands) = find_warp_samples(
                self.mi_grid,
                cols,
                self.mi_row_start,
                self.mi_row_end,
                self.mi_col_start,
                self.mi_col_end,
                r,
                c,
                bsize,
                self.cur_ref_frame[0],
                self.cur_mv[0],
            );
            self.warp_num_samples = ns;
            self.warp_cands = cands;
            if self.hdr.force_integer_mv || ns == 0 || !self.hdr.allow_warped_motion || ref0_scaled
            {
                let use_obmc = sym.read_symbol(&mut self.cdfs.use_obmc[bsize as usize])? != 0;
                self.cur_motion_mode = if use_obmc { OBMC } else { SIMPLE };
            } else {
                self.cur_motion_mode =
                    sym.read_symbol(&mut self.cdfs.motion_mode[bsize as usize])? as u8;
            }
        }

        // read_compound_type(isCompound) (Section 5.11.29)
        self.cur_comp_group_idx = 0;
        self.cur_compound_idx = 1;
        if skip_mode {
            self.cur_compound_type = COMPOUND_AVERAGE;
        } else if is_compound {
            let n_w = WEDGE_BITS[bsize as usize];
            if self.seq.enable_masked_compound {
                let mut ctx = 0_usize;
                if avail_u {
                    let ai = &self.mi_grid[(r - 1) * cols + c];
                    if !above_single {
                        ctx += usize::from(ai.comp_group_idx);
                    } else if above_ref[0] == ALTREF_FRAME as i8 {
                        ctx += 3;
                    }
                }
                if avail_l {
                    let li = &self.mi_grid[r * cols + (c - 1)];
                    if !left_single {
                        ctx += usize::from(li.comp_group_idx);
                    } else if left_ref[0] == ALTREF_FRAME as i8 {
                        ctx += 3;
                    }
                }
                self.cur_comp_group_idx =
                    sym.read_symbol(&mut self.cdfs.comp_group_idx[ctx.min(5)])? as u8;
            }
            if self.cur_comp_group_idx == 0 {
                if self.seq.enable_jnt_comp {
                    let fwd = get_relative_dist(
                        self.hdr.order_hints[self.cur_ref_frame[0] as usize],
                        self.hdr.order_hint,
                        self.seq,
                    )
                    .abs();
                    let bck = get_relative_dist(
                        self.hdr.order_hints[self.cur_ref_frame[1] as usize],
                        self.hdr.order_hint,
                        self.seq,
                    )
                    .abs();
                    let mut ctx = if fwd == bck { 3_usize } else { 0_usize };
                    if avail_u {
                        let ai = &self.mi_grid[(r - 1) * cols + c];
                        if !above_single {
                            ctx += usize::from(ai.compound_idx);
                        } else if above_ref[0] == ALTREF_FRAME as i8 {
                            ctx += 1;
                        }
                    }
                    if avail_l {
                        let li = &self.mi_grid[r * cols + (c - 1)];
                        if !left_single {
                            ctx += usize::from(li.compound_idx);
                        } else if left_ref[0] == ALTREF_FRAME as i8 {
                            ctx += 1;
                        }
                    }
                    let cidx = sym.read_symbol(&mut self.cdfs.compound_idx[ctx.min(5)])? as u8;
                    self.cur_compound_idx = cidx;
                    self.cur_compound_type = if cidx != 0 {
                        COMPOUND_AVERAGE
                    } else {
                        COMPOUND_DISTANCE
                    };
                } else {
                    self.cur_compound_type = COMPOUND_AVERAGE;
                }
            } else if n_w == 0 {
                self.cur_compound_type = COMPOUND_DIFFWTD;
            } else {
                self.cur_compound_type =
                    sym.read_symbol(&mut self.cdfs.compound_type[bsize as usize])? as u8;
            }
            if self.cur_compound_type == COMPOUND_WEDGE {
                self.cur_wedge_index =
                    sym.read_symbol(&mut self.cdfs.wedge_index[bsize as usize])?;
                self.cur_wedge_sign = sym.read_bool()?;
            } else if self.cur_compound_type == COMPOUND_DIFFWTD {
                self.cur_mask_type = sym.read_bool()?;
            }
        } else if self.cur_interintra {
            self.cur_compound_type = if self.cur_wedge_interintra {
                COMPOUND_WEDGE
            } else {
                COMPOUND_INTRA
            };
        } else {
            self.cur_compound_type = COMPOUND_AVERAGE;
        }

        // read_interp_filter() (Section 5.11.23)
        if self.hdr.interpolation_filter == SWITCHABLE {
            let large = get_block_width(bsize).min(get_block_height(bsize)) >= 8;
            let needs_filter = if skip_mode || self.cur_motion_mode == LOCALWARP {
                false
            } else if large && y_mode == GLOBALMV {
                self.hdr.gm_params[self.cur_ref_frame[0] as usize].gm_type == TRANSLATION
            } else if large && y_mode == GLOBAL_GLOBALMV {
                self.hdr.gm_params[self.cur_ref_frame[0] as usize].gm_type == TRANSLATION
                    || self.hdr.gm_params[self.cur_ref_frame[1] as usize].gm_type == TRANSLATION
            } else {
                true
            };
            let dirs = if self.seq.enable_dual_filter { 2 } else { 1 };
            for dir in 0..dirs {
                if needs_filter {
                    let mut ctx = ((dir & 1) * 2
                        + usize::from(self.cur_ref_frame[1] > INTRA_FRAME as i8))
                        * 4;
                    let mut left_t = 3_u8;
                    let mut above_t = 3_u8;
                    if avail_l {
                        let li = &self.mi_grid[r * cols + (c - 1)];
                        if li.ref_frame[0] == self.cur_ref_frame[0]
                            || li.ref_frame[1] == self.cur_ref_frame[0]
                        {
                            left_t = li.interp_filter[dir];
                        }
                    }
                    if avail_u {
                        let ai = &self.mi_grid[(r - 1) * cols + c];
                        if ai.ref_frame[0] == self.cur_ref_frame[0]
                            || ai.ref_frame[1] == self.cur_ref_frame[0]
                        {
                            above_t = ai.interp_filter[dir];
                        }
                    }
                    ctx += usize::from(if left_t == above_t {
                        left_t
                    } else if left_t == 3 {
                        above_t
                    } else if above_t == 3 {
                        left_t
                    } else {
                        3
                    });
                    self.cur_interp_filter[dir] =
                        sym.read_symbol(&mut self.cdfs.interp_filter[ctx])? as u8;
                } else {
                    self.cur_interp_filter[dir] = EIGHTTAP;
                }
            }
            if !self.seq.enable_dual_filter {
                self.cur_interp_filter[1] = self.cur_interp_filter[0];
            }
        } else {
            self.cur_interp_filter = [self.hdr.interpolation_filter; 2];
        }
        Ok(y_mode)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.25 read_ref_frames grammar"
    )]
    fn read_ref_frames(
        &mut self,
        bsize: u8,
        segment_id: u8,
        skip_mode: bool,
        avail_u: bool,
        avail_l: bool,
        above_ref: [i8; 2],
        left_ref: [i8; 2],
        above_intra: bool,
        left_intra: bool,
        above_single: bool,
        left_single: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        if skip_mode {
            self.cur_ref_frame = [
                self.hdr.skip_mode_frame[0] as i8,
                self.hdr.skip_mode_frame[1] as i8,
            ];
            return Ok(());
        }
        if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_REF_FRAME)
        {
            self.cur_ref_frame = [
                self.hdr.feature_data[usize::from(segment_id)][SEG_LVL_REF_FRAME] as i8,
                NONE_FRAME,
            ];
            return Ok(());
        }
        if self
            .hdr
            .seg_feature_active(usize::from(segment_id), SEG_LVL_SKIP)
            || self
                .hdr
                .seg_feature_active(usize::from(segment_id), SEG_LVL_GLOBALMV)
        {
            self.cur_ref_frame = [LAST_FRAME as i8, NONE_FRAME];
            return Ok(());
        }

        let check_bwd = |rf: i8| -> bool { rf >= BWDREF_FRAME as i8 && rf <= ALTREF_FRAME as i8 };
        let count_refs = |ft: usize| -> i32 {
            let f = ft as i8;
            let mut cnt = 0;
            if avail_u {
                if above_ref[0] == f {
                    cnt += 1;
                }
                if above_ref[1] == f {
                    cnt += 1;
                }
            }
            if avail_l {
                if left_ref[0] == f {
                    cnt += 1;
                }
                if left_ref[1] == f {
                    cnt += 1;
                }
            }
            cnt
        };
        let ref_count_ctx = |c0: i32, c1: i32| -> usize {
            if c0 < c1 {
                0
            } else if c0 == c1 {
                1
            } else {
                2
            }
        };

        let bw4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let bh4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
        let comp_mode = if self.hdr.reference_select && bw4.min(bh4) >= 2 {
            let ctx = if avail_u && avail_l {
                if above_single && left_single {
                    usize::from(check_bwd(above_ref[0]) ^ check_bwd(left_ref[0]))
                } else if above_single {
                    2 + usize::from(check_bwd(above_ref[0]) || above_intra)
                } else if left_single {
                    2 + usize::from(check_bwd(left_ref[0]) || left_intra)
                } else {
                    4
                }
            } else if avail_u {
                if above_single {
                    usize::from(check_bwd(above_ref[0]))
                } else {
                    3
                }
            } else if avail_l {
                if left_single {
                    usize::from(check_bwd(left_ref[0]))
                } else {
                    3
                }
            } else {
                1
            };
            sym.read_symbol(&mut self.cdfs.comp_mode[ctx])? != 0
        } else {
            false
        };

        if comp_mode {
            let same_dir = |r0: i8, r1: i8| -> bool {
                (r0 >= BWDREF_FRAME as i8) == (r1 >= BWDREF_FRAME as i8)
            };
            let above_comp = avail_u && !above_intra && !above_single;
            let left_comp = avail_l && !left_intra && !left_single;
            let above_uni = above_comp && same_dir(above_ref[0], above_ref[1]);
            let left_uni = left_comp && same_dir(left_ref[0], left_ref[1]);
            let crt_ctx = if avail_u && !above_intra && avail_l && !left_intra {
                let samedir = usize::from(same_dir(above_ref[0], left_ref[0]));
                if !above_comp && !left_comp {
                    1 + 2 * samedir
                } else if !above_comp {
                    if !left_uni { 1 } else { 3 + samedir }
                } else if !left_comp {
                    if !above_uni { 1 } else { 3 + samedir }
                } else if !above_uni && !left_uni {
                    0
                } else if !above_uni || !left_uni {
                    2
                } else {
                    3 + usize::from(
                        (above_ref[0] == BWDREF_FRAME as i8) == (left_ref[0] == BWDREF_FRAME as i8),
                    )
                }
            } else if avail_u && avail_l {
                if above_comp {
                    1 + 2 * usize::from(above_uni)
                } else if left_comp {
                    1 + 2 * usize::from(left_uni)
                } else {
                    2
                }
            } else if above_comp {
                4 * usize::from(above_uni)
            } else if left_comp {
                4 * usize::from(left_uni)
            } else {
                2
            };
            let is_bidir = sym.read_symbol(&mut self.cdfs.comp_ref_type[crt_ctx])? != 0;
            if !is_bidir {
                let fwd_cnt = count_refs(LAST_FRAME)
                    + count_refs(LAST2_FRAME)
                    + count_refs(LAST3_FRAME)
                    + count_refs(GOLDEN_FRAME);
                let bwd_cnt =
                    count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME) + count_refs(ALTREF_FRAME);
                let u_ctx = ref_count_ctx(fwd_cnt, bwd_cnt);
                if sym.read_symbol(&mut self.cdfs.uni_comp_ref[u_ctx][0])? != 0 {
                    self.cur_ref_frame = [BWDREF_FRAME as i8, ALTREF_FRAME as i8];
                } else {
                    let p1_ctx = ref_count_ctx(
                        count_refs(LAST2_FRAME),
                        count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME),
                    );
                    if sym.read_symbol(&mut self.cdfs.uni_comp_ref[p1_ctx][1])? != 0 {
                        let p2_ctx =
                            ref_count_ctx(count_refs(LAST3_FRAME), count_refs(GOLDEN_FRAME));
                        let r1 = if sym.read_symbol(&mut self.cdfs.uni_comp_ref[p2_ctx][2])? != 0 {
                            GOLDEN_FRAME
                        } else {
                            LAST3_FRAME
                        };
                        self.cur_ref_frame = [LAST_FRAME as i8, r1 as i8];
                    } else {
                        self.cur_ref_frame = [LAST_FRAME as i8, LAST2_FRAME as i8];
                    }
                }
            } else {
                let c0 = ref_count_ctx(
                    count_refs(LAST_FRAME) + count_refs(LAST2_FRAME),
                    count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME),
                );
                let r0 = if sym.read_symbol(&mut self.cdfs.comp_ref[c0][0])? == 0 {
                    let c1 = ref_count_ctx(count_refs(LAST_FRAME), count_refs(LAST2_FRAME));
                    if sym.read_symbol(&mut self.cdfs.comp_ref[c1][1])? != 0 {
                        LAST2_FRAME
                    } else {
                        LAST_FRAME
                    }
                } else {
                    let c2 = ref_count_ctx(count_refs(LAST3_FRAME), count_refs(GOLDEN_FRAME));
                    if sym.read_symbol(&mut self.cdfs.comp_ref[c2][2])? != 0 {
                        GOLDEN_FRAME
                    } else {
                        LAST3_FRAME
                    }
                };
                let b0 = ref_count_ctx(
                    count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME),
                    count_refs(ALTREF_FRAME),
                );
                let r1 = if sym.read_symbol(&mut self.cdfs.comp_bwd_ref[b0][0])? == 0 {
                    let b1 = ref_count_ctx(count_refs(BWDREF_FRAME), count_refs(ALTREF2_FRAME));
                    if sym.read_symbol(&mut self.cdfs.comp_bwd_ref[b1][1])? != 0 {
                        ALTREF2_FRAME
                    } else {
                        BWDREF_FRAME
                    }
                } else {
                    ALTREF_FRAME
                };
                self.cur_ref_frame = [r0 as i8, r1 as i8];
            }
        } else {
            let fwd_cnt = count_refs(LAST_FRAME)
                + count_refs(LAST2_FRAME)
                + count_refs(LAST3_FRAME)
                + count_refs(GOLDEN_FRAME);
            let bwd_cnt =
                count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME) + count_refs(ALTREF_FRAME);
            let s1 = ref_count_ctx(fwd_cnt, bwd_cnt);
            let r0 = if sym.read_symbol(&mut self.cdfs.single_ref[s1][0])? != 0 {
                let s2 = ref_count_ctx(
                    count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME),
                    count_refs(ALTREF_FRAME),
                );
                if sym.read_symbol(&mut self.cdfs.single_ref[s2][1])? == 0 {
                    let s6 = ref_count_ctx(count_refs(BWDREF_FRAME), count_refs(ALTREF2_FRAME));
                    if sym.read_symbol(&mut self.cdfs.single_ref[s6][5])? != 0 {
                        ALTREF2_FRAME
                    } else {
                        BWDREF_FRAME
                    }
                } else {
                    ALTREF_FRAME
                }
            } else {
                let s3 = ref_count_ctx(
                    count_refs(LAST_FRAME) + count_refs(LAST2_FRAME),
                    count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME),
                );
                if sym.read_symbol(&mut self.cdfs.single_ref[s3][2])? != 0 {
                    let s5 = ref_count_ctx(count_refs(LAST3_FRAME), count_refs(GOLDEN_FRAME));
                    if sym.read_symbol(&mut self.cdfs.single_ref[s5][4])? != 0 {
                        GOLDEN_FRAME
                    } else {
                        LAST3_FRAME
                    }
                } else {
                    let s4 = ref_count_ctx(count_refs(LAST_FRAME), count_refs(LAST2_FRAME));
                    if sym.read_symbol(&mut self.cdfs.single_ref[s4][3])? != 0 {
                        LAST2_FRAME
                    } else {
                        LAST_FRAME
                    }
                }
            };
            self.cur_ref_frame = [r0 as i8, NONE_FRAME];
        }
        Ok(())
    }

    fn read_mv(&mut self, sym: &mut SymbolDecoder<'_>, mv_ctx: usize) -> Result<MotionVector> {
        let joint = sym.read_symbol(&mut self.cdfs.mv[mv_ctx].joint)?;
        let row = if joint == 2 || joint == 3 {
            self.read_mv_component(0, sym, mv_ctx)?
        } else {
            0
        };
        let col = if joint == 1 || joint == 3 {
            self.read_mv_component(1, sym, mv_ctx)?
        } else {
            0
        };
        Ok(MotionVector { row, col })
    }

    fn read_mv_component(
        &mut self,
        comp: usize,
        sym: &mut SymbolDecoder<'_>,
        mv_ctx: usize,
    ) -> Result<i16> {
        let mv_cdf = &mut self.cdfs.mv[mv_ctx];
        let sign = sym.read_symbol(&mut mv_cdf.sign[comp])? != 0;
        let mv_class = sym.read_symbol(&mut mv_cdf.class[comp])?;
        let mag = if mv_class == 0 {
            let class0_bit = sym.read_symbol(&mut mv_cdf.class0_bit[comp])?;
            let fr = if self.hdr.force_integer_mv {
                3
            } else {
                sym.read_symbol(&mut mv_cdf.class0_fr[comp][class0_bit])?
            };
            let hp = if self.hdr.allow_high_precision_mv {
                sym.read_symbol(&mut mv_cdf.class0_hp[comp])?
            } else {
                1
            };
            ((class0_bit << 3) | (fr << 1) | hp) + 1
        } else {
            let mut d = 0_usize;
            for i in 0..mv_class.min(10) {
                let bit = sym.read_symbol(&mut mv_cdf.bit[comp][i])?;
                d |= bit << i;
            }
            let fr = if self.hdr.force_integer_mv {
                3
            } else {
                sym.read_symbol(&mut mv_cdf.fr[comp])?
            };
            let hp = if self.hdr.allow_high_precision_mv {
                sym.read_symbol(&mut mv_cdf.hp[comp])?
            } else {
                1
            };
            (2_usize << (mv_class + 2)) + ((d << 3) | (fr << 1) | hp) + 1
        };
        let signed = if sign { -(mag as i32) } else { mag as i32 };
        #[allow(clippy::cast_possible_truncation, reason = "MV diff fits i16")]
        Ok(signed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16)
    }

    fn compute_intrabc_prediction(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        bsize: u8,
        has_chroma: bool,
    ) -> Result<()> {
        let num_planes = if has_chroma { self.seq.num_planes } else { 1 };
        let dv = self.cur_mv[0];
        let dx_luma = i32::from(dv.col) >> 3;
        let dy_luma = i32::from(dv.row) >> 3;
        for plane in 0..num_planes {
            let p_bsize = if plane == 0 {
                bsize
            } else {
                get_plane_residual_size(
                    bsize,
                    plane,
                    self.seq.subsampling_x,
                    self.seq.subsampling_y,
                )
            };
            if p_bsize == BLOCK_INVALID {
                continue;
            }
            let (sx, sy) = if plane == 0 {
                (0_u8, 0_u8)
            } else {
                (self.seq.subsampling_x, self.seq.subsampling_y)
            };
            let base_x = ((mi_col & !usize::from(sx)) * 4) >> sx;
            let base_y = ((mi_row & !usize::from(sy)) * 4) >> sy;
            let pw = usize::from(NUM_4X4_BLOCKS_WIDE[p_bsize as usize]) * 4;
            let ph = usize::from(NUM_4X4_BLOCKS_HIGH[p_bsize as usize]) * 4;
            let stride = self.strides[plane];
            let plane_buf = &self.planes[plane];
            let max_h = plane_buf.len().checked_div(stride).unwrap_or(0);
            if max_h == 0 {
                return Err(Error::invalid("intrabc plane buffer is empty"));
            }
            let src_x_int = base_x as isize + (dx_luma as isize >> sx);
            let src_y_int = base_y as isize + (dy_luma as isize >> sy);
            let frac_x = sx != 0 && (dx_luma & 1) != 0;
            let frac_y = sy != 0 && (dy_luma & 1) != 0;
            let read_px = |x: isize, y: isize| -> u16 {
                let cx = x.clamp(0, stride as isize - 1) as usize;
                let cy = y.clamp(0, max_h as isize - 1) as usize;
                plane_buf[cy * stride + cx]
            };
            let needed = pw.saturating_mul(ph);
            let scratch = &mut self.pred0_scratch[..needed];
            for yy in 0..ph {
                let sy0 = src_y_int + yy as isize;
                for xx in 0..pw {
                    let sx0 = src_x_int + xx as isize;
                    let val = match (frac_x, frac_y) {
                        (false, false) => read_px(sx0, sy0),
                        (true, false) => (read_px(sx0, sy0) + read_px(sx0 + 1, sy0) + 1) >> 1,
                        (false, true) => (read_px(sx0, sy0) + read_px(sx0, sy0 + 1) + 1) >> 1,
                        (true, true) => {
                            let s = u32::from(read_px(sx0, sy0))
                                + u32::from(read_px(sx0 + 1, sy0))
                                + u32::from(read_px(sx0, sy0 + 1))
                                + u32::from(read_px(sx0 + 1, sy0 + 1));
                            ((s + 2) >> 2) as u16
                        }
                    };
                    scratch[yy * pw + xx] = i32::from(val);
                }
            }
            let dst_plane = &mut self.planes[plane];
            for yy in 0..ph {
                let dst_row = (base_y + yy) * stride + base_x;
                for (d, &s) in dst_plane[dst_row..dst_row + pw]
                    .iter_mut()
                    .zip(scratch[yy * pw..(yy + 1) * pw].iter())
                {
                    *d = s as u16;
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.33 + 7.11.3 inter prediction"
    )]
    fn compute_inter_prediction(
        &mut self,
        mi_row: usize,
        mi_col: usize,
        bsize: u8,
        y_mode: u8,
        has_chroma: bool,
    ) -> Result<()> {
        let num_planes = if has_chroma { self.seq.num_planes } else { 1 };
        let sb_mask = self.seq.sb_size_mi() - 1;
        let sub_r_base = mi_row & sb_mask;
        let sub_c_base = mi_col & sb_mask;
        let cols = self.hdr.mi_cols;
        let bd = self.seq.bit_depth;

        for plane in 0..num_planes {
            let p_bsize = get_plane_residual_size(
                bsize,
                plane,
                self.seq.subsampling_x,
                self.seq.subsampling_y,
            );
            if p_bsize == BLOCK_INVALID {
                continue;
            }
            let pw4 = usize::from(NUM_4X4_BLOCKS_WIDE[p_bsize as usize]);
            let ph4 = usize::from(NUM_4X4_BLOCKS_HIGH[p_bsize as usize]);
            let sx = if plane > 0 { self.seq.subsampling_x } else { 0 };
            let sy = if plane > 0 { self.seq.subsampling_y } else { 0 };
            let base_x = (mi_col >> sx) * 4;
            let base_y = (mi_row >> sy) * 4;
            let mut cand_r = (mi_row >> sy) << sy;
            let mut cand_c = (mi_col >> sx) << sx;

            // Inter-intra: predict intra branch first into self.planes[plane]
            if self.cur_interintra {
                let mode = match self.cur_interintra_mode {
                    II_DC_PRED => DC_PRED,
                    II_V_PRED => V_PRED,
                    II_H_PRED => H_PRED,
                    _ => SMOOTH_PRED,
                };
                let w = pw4 * 4;
                let h = ph4 * 4;
                let tx_sz = find_tx_size(w, h);
                let (top_row, left_col, tl, ht, hl, _htr, _hbl) = self.gather_intra_edges(
                    plane,
                    base_x,
                    base_y,
                    w,
                    h,
                    base_x >> 2,
                    base_y >> 2,
                    sx,
                    sy,
                );
                let br_y = (sub_r_base >> sy) + ph4;
                let br_x = (sub_c_base >> sx) + pw4;
                let bd_tr = (sub_r_base >> sy) < 34
                    && br_x + 1 < 34
                    && self.block_decoded[plane][sub_r_base >> sy][br_x + 1];
                let bd_bl = br_y + 1 < 34
                    && (sub_c_base >> sx) < 34
                    && self.block_decoded[plane][br_y + 1][sub_c_base >> sx];
                let a_smooth = mi_row > self.mi_row_start
                    && mode_is_smooth(self.mi_grid[(mi_row - 1) * cols + mi_col].y_mode);
                let l_smooth = mi_col > self.mi_col_start
                    && mode_is_smooth(self.mi_grid[mi_row * cols + (mi_col - 1)].y_mode);
                predict_intra(
                    mode,
                    i32::from(MODE_TO_ANGLE[mode as usize]),
                    tx_sz,
                    ht,
                    hl,
                    bd_tr,
                    bd_bl,
                    self.seq.enable_intra_edge_filter,
                    false,
                    0,
                    bd,
                    &top_row,
                    &left_col,
                    tl,
                    a_smooth,
                    l_smooth,
                    &mut self.planes[plane],
                    self.strides[plane],
                    base_x,
                    base_y,
                );
            }

            let mut pred_w = get_block_width(bsize) >> sx;
            let mut pred_h = get_block_height(bsize) >> sy;
            let mut some_use_intra = false;
            for rr in 0..(ph4 << sy) {
                for cc in 0..(pw4 << sx) {
                    if cand_r + rr < self.hdr.mi_rows
                        && cand_c + cc < cols
                        && self.mi_grid[(cand_r + rr) * cols + (cand_c + cc)].ref_frame[0]
                            <= INTRA_FRAME as i8
                    {
                        some_use_intra = true;
                    }
                }
            }
            if some_use_intra {
                pred_w = pw4 * 4;
                pred_h = ph4 * 4;
                cand_r = mi_row;
                cand_c = mi_col;
            }

            let mut r_off = 0_usize;
            let mut yy = 0_usize;
            while yy < ph4 * 4 {
                let mut c_off = 0_usize;
                let mut xx = 0_usize;
                while xx < pw4 * 4 {
                    self.predict_inter_region(
                        plane,
                        base_x + xx,
                        base_y + yy,
                        pred_w,
                        pred_h,
                        cand_r + r_off,
                        cand_c + c_off,
                        bsize,
                        y_mode,
                        sx,
                        sy,
                    )?;
                    xx += pred_w;
                    c_off += 1;
                }
                yy += pred_h;
                r_off += 1;
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "AV1 Section 7.11.3.1 predict_inter"
    )]
    fn predict_inter_region(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        cand_row: usize,
        cand_col: usize,
        bsize: u8,
        y_mode: u8,
        sx: u8,
        sy: u8,
    ) -> Result<()> {
        let cols = self.hdr.mi_cols;
        let bd = self.seq.bit_depth;
        let info = self.mi_grid[cand_row * cols + cand_col];
        let is_compound = info.ref_frame[1] > INTRA_FRAME as i8;
        let (_r0, _r1, inter_post_round) = inter_round(is_compound, bd);

        if plane == 0 && info.motion_mode == LOCALWARP {
            if let Some(params) = find_projection(
                &self.warp_cands[..self.warp_num_samples],
                cand_row,
                cand_col,
                bsize,
                info.mv[0],
            ) {
                let (invalid, a, b, g, d) = setup_shear(&params);
                self.local_warp_valid = !invalid;
                self.local_warp_params = params;
                self.local_shear = (a, b, g, d);
            } else {
                self.local_warp_valid = false;
            }
        }

        let n_lists = if is_compound { 2 } else { 1 };
        for rl in 0..n_lists {
            let rf = info.ref_frame[rl];
            if rf <= INTRA_FRAME as i8 {
                continue;
            }
            let rf_u = rf as usize;
            let ref_idx = usize::from(self.hdr.ref_frame_idx[rf_u - LAST_FRAME]);
            let slot = &self.refs[ref_idx];
            let ref_frame =
                validate_ref_slot(slot, self.hdr.frame_width, self.hdr.frame_height, self.seq)?;
            let gm = &self.hdr.gm_params[rf_u];
            let scaled = is_scaled(
                slot.upscaled_width,
                slot.frame_height,
                self.hdr.frame_width,
                self.hdr.frame_height,
            );
            let use_warp = if w < 8 || h < 8 || self.hdr.force_integer_mv {
                0_u8
            } else if info.motion_mode == LOCALWARP && self.local_warp_valid {
                1_u8
            } else if (y_mode == GLOBALMV || y_mode == GLOBAL_GLOBALMV)
                && gm.gm_type > TRANSLATION
                && !scaled
                && !gm.invalid
            {
                2_u8
            } else {
                0_u8
            };
            let out = if rl == 0 {
                &mut self.pred0_scratch[..w * h]
            } else {
                &mut self.pred1_scratch[..w * h]
            };
            if use_warp != 0 {
                let (params, (alpha, beta, gamma, delta)) = if use_warp == 1 {
                    (&self.local_warp_params, self.local_shear)
                } else {
                    (&gm.params, (gm.alpha, gm.beta, gm.gamma, gm.delta))
                };
                let mut i8_idx = 0_usize;
                while i8_idx * 8 < h {
                    let mut j8_idx = 0_usize;
                    while j8_idx * 8 < w {
                        warp_block(
                            ref_frame,
                            plane,
                            x,
                            y,
                            i8_idx,
                            j8_idx,
                            w,
                            h,
                            params,
                            alpha,
                            beta,
                            gamma,
                            delta,
                            is_compound,
                            bd,
                            sx,
                            sy,
                            out,
                        );
                        j8_idx += 1;
                    }
                    i8_idx += 1;
                }
            } else {
                let (start_x, start_y, step_x, step_y) = mv_scaling(
                    slot.upscaled_width,
                    slot.frame_height,
                    self.hdr.frame_width,
                    self.hdr.frame_height,
                    sx,
                    sy,
                    x,
                    y,
                    info.mv[rl],
                );
                convolve_block(
                    ref_frame,
                    plane,
                    start_x,
                    start_y,
                    step_x,
                    step_y,
                    w,
                    h,
                    info.interp_filter[0],
                    info.interp_filter[1],
                    is_compound,
                    bd,
                    &mut self.inter_scratch,
                    out,
                )?;
            }
        }

        // Prepare blend mask (wedge / interintra / diffwtd)
        if info.compound_type == COMPOUND_WEDGE && plane == 0 {
            build_wedge_mask(
                bsize,
                self.cur_wedge_index,
                self.cur_wedge_sign,
                w,
                h,
                &mut self.mask_scratch[..w * h],
            );
        } else if info.compound_type == COMPOUND_INTRA {
            build_interintra_mask(
                self.cur_interintra_mode,
                w,
                h,
                &mut self.mask_scratch[..w * h],
            );
        } else if info.compound_type == COMPOUND_DIFFWTD && plane == 0 {
            build_diffwtd_mask(
                &self.pred0_scratch[..w * h],
                &self.pred1_scratch[..w * h],
                w,
                h,
                self.cur_mask_type,
                bd,
                inter_post_round,
                &mut self.mask_scratch[..w * h],
            );
        }
        let (fwd_w, bck_w) = if info.compound_type == COMPOUND_DISTANCE && is_compound {
            distance_weights(
                self.seq,
                self.hdr,
                info.ref_frame[0] as usize,
                info.ref_frame[1] as usize,
            )
        } else {
            (8, 8)
        };

        write_inter_prediction(
            &self.pred0_scratch[..w * h],
            &self.pred1_scratch[..w * h],
            &self.mask_scratch,
            is_compound,
            self.cur_interintra,
            self.cur_wedge_interintra,
            info.compound_type,
            fwd_w,
            bck_w,
            inter_post_round,
            sx,
            sy,
            w,
            h,
            bd,
            &mut self.planes[plane],
            self.strides[plane],
            x,
            y,
        );

        if info.motion_mode == OBMC {
            apply_obmc(
                self.hdr,
                self.seq,
                self.refs,
                self.mi_grid,
                self.mi_row_start,
                self.mi_col_start,
                cand_row,
                cand_col,
                bsize,
                plane,
                w,
                h,
                sx,
                sy,
                &mut self.planes[plane],
                self.strides[plane],
                &mut self.inter_scratch,
                &mut self.obmc_scratch,
            )?;
        }
        Ok(())
    }

    fn get_palette_cache(&self, r: usize, c: usize, plane: usize) -> ([u16; 16], usize) {
        let cols = self.hdr.mi_cols;
        let above_n = if (r * 4) % 64 != 0 && r > self.mi_row_start {
            usize::from(self.mi_grid[(r - 1) * cols + c].palette_size[plane])
        } else {
            0
        };
        let left_n = if c > self.mi_col_start {
            usize::from(self.mi_grid[r * cols + (c - 1)].palette_size[plane])
        } else {
            0
        };
        let mut cache = [0_u16; 16];
        let mut n = 0_usize;
        let mut ai = 0_usize;
        let mut li = 0_usize;
        while ai < above_n && li < left_n {
            let ac = self.above_pal_colors[plane][c][ai];
            let lc = self.left_pal_colors[plane][r][li];
            if lc < ac {
                if n == 0 || lc != cache[n - 1] {
                    cache[n] = lc;
                    n += 1;
                }
                li += 1;
            } else {
                if n == 0 || ac != cache[n - 1] {
                    cache[n] = ac;
                    n += 1;
                }
                ai += 1;
                if lc == ac {
                    li += 1;
                }
            }
        }
        while ai < above_n {
            let val = self.above_pal_colors[plane][c][ai];
            ai += 1;
            if n == 0 || val != cache[n - 1] {
                cache[n] = val;
                n += 1;
            }
        }
        while li < left_n {
            let val = self.left_pal_colors[plane][r][li];
            li += 1;
            if n == 0 || val != cache[n - 1] {
                cache[n] = val;
                n += 1;
            }
        }
        (cache, n)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.46 palette_mode_info"
    )]
    fn read_palette_mode_info(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        y_mode: u8,
        uv_mode: u8,
        has_chroma: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        let cols = self.hdr.mi_cols;
        let bd = self.seq.bit_depth;
        let max_val = 1_i32 << bd;
        let bctx = palette_bsize_ctx(bsize);
        if y_mode == DC_PRED {
            let pctx = usize::from(
                r > self.mi_row_start && self.mi_grid[(r - 1) * cols + c].palette_size[0] > 0,
            ) + usize::from(
                c > self.mi_col_start && self.mi_grid[r * cols + (c - 1)].palette_size[0] > 0,
            );
            if sym.read_symbol(&mut self.cdfs.palette_y_mode[bctx][pctx])? != 0 {
                let sz = sym.read_symbol(&mut self.cdfs.palette_y_size[bctx])? + 2;
                #[allow(clippy::cast_possible_truncation, reason = "sz in 2..=8")]
                {
                    self.palette_size_y = sz as u8;
                }
                let (cache, cache_n) = self.get_palette_cache(r, c, 0);
                let mut idx = 0_usize;
                for &cc in &cache[..cache_n] {
                    if idx >= sz {
                        break;
                    }
                    if sym.read_bool()? {
                        self.palette_colors_y[idx] = cc;
                        idx += 1;
                    }
                }
                if idx < sz {
                    self.palette_colors_y[idx] = sym.read_literal(bd)? as u16;
                    idx += 1;
                }
                if idx < sz {
                    let min_bits = u32::from(bd - 3);
                    let extra = sym.read_literal(2)?;
                    let mut pal_bits = min_bits + extra;
                    while idx < sz {
                        #[allow(clippy::cast_possible_truncation, reason = "pal_bits <= 12")]
                        let delta = sym.read_literal(pal_bits as u8)? as i32 + 1;
                        let val = clip1(i32::from(self.palette_colors_y[idx - 1]) + delta, bd);
                        self.palette_colors_y[idx] = val;
                        let range = (max_val - i32::from(val) - 1).max(0) as u32;
                        pal_bits = pal_bits.min(tile_log2(1, range));
                        idx += 1;
                    }
                }
                self.palette_colors_y[..sz].sort_unstable();
            }
        }
        if has_chroma && uv_mode == DC_PRED {
            let pctx = usize::from(self.palette_size_y > 0);
            if sym.read_symbol(&mut self.cdfs.palette_uv_mode[pctx])? != 0 {
                let sz = sym.read_symbol(&mut self.cdfs.palette_uv_size[bctx])? + 2;
                #[allow(clippy::cast_possible_truncation, reason = "sz in 2..=8")]
                {
                    self.palette_size_uv = sz as u8;
                }
                let (cache, cache_n) = self.get_palette_cache(r, c, 1);
                let mut idx = 0_usize;
                for &cc in &cache[..cache_n] {
                    if idx >= sz {
                        break;
                    }
                    if sym.read_bool()? {
                        self.palette_colors_u[idx] = cc;
                        idx += 1;
                    }
                }
                if idx < sz {
                    self.palette_colors_u[idx] = sym.read_literal(bd)? as u16;
                    idx += 1;
                }
                if idx < sz {
                    let min_bits = u32::from(bd - 3);
                    let extra = sym.read_literal(2)?;
                    let mut pal_bits = min_bits + extra;
                    while idx < sz {
                        #[allow(clippy::cast_possible_truncation, reason = "pal_bits <= 12")]
                        let delta = sym.read_literal(pal_bits as u8)? as i32;
                        let val = clip1(i32::from(self.palette_colors_u[idx - 1]) + delta, bd);
                        self.palette_colors_u[idx] = val;
                        let range = (max_val - i32::from(val)).max(0) as u32;
                        pal_bits = pal_bits.min(tile_log2(1, range));
                        idx += 1;
                    }
                }
                self.palette_colors_u[..sz].sort_unstable();
                let delta_encode_v = sym.read_bool()?;
                if delta_encode_v {
                    let min_bits = u32::from(bd - 4);
                    let extra = sym.read_literal(2)?;
                    let pal_bits = min_bits + extra;
                    self.palette_colors_v[0] = sym.read_literal(bd)? as u16;
                    for idx in 1..sz {
                        #[allow(clippy::cast_possible_truncation, reason = "pal_bits <= 12")]
                        let mut delta = sym.read_literal(pal_bits as u8)? as i32;
                        if delta != 0 && sym.read_bool()? {
                            delta = -delta;
                        }
                        let mut val = i32::from(self.palette_colors_v[idx - 1]) + delta;
                        if val < 0 {
                            val += max_val;
                        }
                        if val >= max_val {
                            val -= max_val;
                        }
                        self.palette_colors_v[idx] = clip1(val, bd);
                    }
                } else {
                    for idx in 0..sz {
                        self.palette_colors_v[idx] = sym.read_literal(bd)? as u16;
                    }
                }
            }
        }
        Ok(())
    }

    fn read_palette_tokens(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        let mut bw = get_block_width(bsize);
        let mut bh = get_block_height(bsize);
        let mut ow = bw.min(self.hdr.mi_cols.saturating_sub(c) * 4);
        let mut oh = bh.min(self.hdr.mi_rows.saturating_sub(r) * 4);
        if self.palette_size_y > 0 {
            let n = usize::from(self.palette_size_y);
            let first = sym.read_ns(n as i32)? as u8;
            self.color_map_y[0] = first;
            for i in 1..(oh + ow - 1) {
                let j_hi = i.min(ow - 1);
                let j_lo = i.saturating_sub(oh - 1);
                for j in (j_lo..=j_hi).rev() {
                    let row = i - j;
                    let (ctx, order) = palette_color_context(&self.color_map_y, 64, row, j, n);
                    let s = match n {
                        2 => sym.read_symbol(&mut self.cdfs.palette_size_2_y_color[ctx])?,
                        3 => sym.read_symbol(&mut self.cdfs.palette_size_3_y_color[ctx])?,
                        4 => sym.read_symbol(&mut self.cdfs.palette_size_4_y_color[ctx])?,
                        5 => sym.read_symbol(&mut self.cdfs.palette_size_5_y_color[ctx])?,
                        6 => sym.read_symbol(&mut self.cdfs.palette_size_6_y_color[ctx])?,
                        7 => sym.read_symbol(&mut self.cdfs.palette_size_7_y_color[ctx])?,
                        _ => sym.read_symbol(&mut self.cdfs.palette_size_8_y_color[ctx])?,
                    };
                    self.color_map_y[row * 64 + j] = order[s];
                }
            }
            for i in 0..oh {
                let last = self.color_map_y[i * 64 + (ow - 1)];
                self.color_map_y[i * 64 + ow..i * 64 + bw].fill(last);
            }
            for i in oh..bh {
                let (src, dst) = self.color_map_y.split_at_mut(i * 64);
                let src_row = &src[(oh - 1) * 64..(oh - 1) * 64 + bw];
                dst[..bw].copy_from_slice(src_row);
            }
        }
        if self.palette_size_uv > 0 {
            let n = usize::from(self.palette_size_uv);
            let first = sym.read_ns(n as i32)? as u8;
            self.color_map_uv[0] = first;
            bw >>= self.seq.subsampling_x;
            bh >>= self.seq.subsampling_y;
            ow >>= self.seq.subsampling_x;
            oh >>= self.seq.subsampling_y;
            if bw < 4 {
                bw += 2;
                ow += 2;
            }
            if bh < 4 {
                bh += 2;
                oh += 2;
            }
            self.color_map_uv_stride = bw.max(4);
            let stride = self.color_map_uv_stride;
            for i in 1..(oh + ow - 1) {
                let j_hi = i.min(ow - 1);
                let j_lo = i.saturating_sub(oh - 1);
                for j in (j_lo..=j_hi).rev() {
                    let row = i - j;
                    let (ctx, order) = palette_color_context(&self.color_map_uv, stride, row, j, n);
                    let s = match n {
                        2 => sym.read_symbol(&mut self.cdfs.palette_size_2_uv_color[ctx])?,
                        3 => sym.read_symbol(&mut self.cdfs.palette_size_3_uv_color[ctx])?,
                        4 => sym.read_symbol(&mut self.cdfs.palette_size_4_uv_color[ctx])?,
                        5 => sym.read_symbol(&mut self.cdfs.palette_size_5_uv_color[ctx])?,
                        6 => sym.read_symbol(&mut self.cdfs.palette_size_6_uv_color[ctx])?,
                        7 => sym.read_symbol(&mut self.cdfs.palette_size_7_uv_color[ctx])?,
                        _ => sym.read_symbol(&mut self.cdfs.palette_size_8_uv_color[ctx])?,
                    };
                    self.color_map_uv[row * stride + j] = order[s];
                }
            }
            for i in 0..oh {
                let last = self.color_map_uv[i * stride + (ow - 1)];
                self.color_map_uv[i * stride + ow..i * stride + bw].fill(last);
            }
            for i in oh..bh {
                let (src, dst) = self.color_map_uv.split_at_mut(i * stride);
                let src_row = &src[(oh - 1) * stride..(oh - 1) * stride + bw];
                dst[..bw].copy_from_slice(src_row);
            }
        }
        Ok(())
    }

    fn read_segment_id(
        &mut self,
        r: usize,
        c: usize,
        _bsize: u8,
        skip: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        let cols = self.hdr.mi_cols;
        let prev_u = if r > self.mi_row_start {
            i16::from(self.mi_grid[(r - 1) * cols + c].segment_id)
        } else {
            -1
        };
        let prev_l = if c > self.mi_col_start {
            i16::from(self.mi_grid[r * cols + (c - 1)].segment_id)
        } else {
            -1
        };
        let prev_ul = if r > self.mi_row_start && c > self.mi_col_start {
            i16::from(self.mi_grid[(r - 1) * cols + (c - 1)].segment_id)
        } else {
            -1
        };
        let pred = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l }
        } else if prev_l == -1 {
            prev_u
        } else if prev_ul == prev_u {
            prev_u
        } else {
            prev_l
        };
        if skip {
            return Ok(pred.clamp(0, MAX_SEGMENTS as i16 - 1) as u8);
        }
        let ctx = if prev_ul < 0 {
            0
        } else if prev_ul == prev_u && prev_ul == prev_l {
            2
        } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
            1
        } else {
            0
        };
        let diff = sym.read_symbol(&mut self.cdfs.segment_id[ctx])? as i32;
        let max_seg = i32::from(self.hdr.last_active_seg_id) + 1;
        let seg = neg_deinterleave(diff, i32::from(pred), max_seg);
        Ok(seg.clamp(0, MAX_SEGMENTS as i32 - 1) as u8)
    }

    fn skip_ctx(&self, r: usize, c: usize) -> usize {
        let cols = self.hdr.mi_cols;
        let a = r > self.mi_row_start && self.mi_grid[(r - 1) * cols + c].skip;
        let l = c > self.mi_col_start && self.mi_grid[r * cols + (c - 1)].skip;
        usize::from(a) + usize::from(l)
    }

    fn read_delta_qindex_lf(
        &mut self,
        _r: usize,
        _c: usize,
        bsize: u8,
        skip: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        let sb_size = if self.seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        if bsize == sb_size && skip {
            return Ok(());
        }
        if self.read_deltas {
            self.read_deltas = false;
            if self.hdr.delta_q_present {
                let mut abs = sym.read_symbol(&mut self.cdfs.delta_q)? as i32;
                if abs == 3 {
                    let bits = sym.read_literal(3)? + 1;
                    abs = sym.read_literal(bits as u8)? as i32 + (1_i32 << bits) + 1;
                }
                if abs != 0 {
                    let sign = sym.read_bool()?;
                    let delta = if sign { -abs } else { abs };
                    self.current_q_index = clip3_i32(
                        self.current_q_index + delta * (1_i32 << self.hdr.delta_q_res),
                        1,
                        255,
                    );
                }
            }
            if self.hdr.delta_lf_present {
                let count = if self.hdr.delta_lf_multi {
                    if self.seq.num_planes > 1 { 4 } else { 2 }
                } else {
                    1
                };
                for i in 0..count {
                    let cdf = if self.hdr.delta_lf_multi {
                        &mut self.cdfs.delta_lf_multi[i]
                    } else {
                        &mut self.cdfs.delta_lf
                    };
                    let mut abs = sym.read_symbol(cdf)? as i32;
                    if abs == 3 {
                        let bits = sym.read_literal(3)? + 1;
                        abs = sym.read_literal(bits as u8)? as i32 + (1_i32 << bits) + 1;
                    }
                    if abs != 0 {
                        let sign = sym.read_bool()?;
                        let delta = if sign { -abs } else { abs };
                        let next = clip3_i32(
                            i32::from(self.delta_lf[i]) + delta * (1_i32 << self.hdr.delta_lf_res),
                            -MAX_LOOP_FILTER,
                            MAX_LOOP_FILTER,
                        );
                        #[allow(clippy::cast_possible_truncation, reason = "clamped to -63..=63")]
                        {
                            self.delta_lf[i] = next as i8;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn read_cdef(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        if self.hdr.coded_lossless || self.hdr.allow_intrabc || !self.seq.enable_cdef {
            return Ok(());
        }
        let base_r = r & !15;
        let base_c = c & !15;
        let cols = self.hdr.mi_cols;
        if self.mi_grid[base_r * cols + base_c].cdef_idx == -1 {
            let idx = if self.hdr.cdef_bits > 0 {
                sym.read_literal(self.hdr.cdef_bits)? as i8
            } else {
                0
            };
            let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
            let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
            let r_end = (base_r + h4).min(self.hdr.mi_rows);
            let c_end = (base_c + w4).min(cols);
            for rr in (base_r..r_end).step_by(16) {
                for cc in (base_c..c_end).step_by(16) {
                    self.mi_grid[rr * cols + cc].cdef_idx = idx;
                }
            }
        }
        Ok(())
    }

    fn read_cfl_alphas(&mut self, sym: &mut SymbolDecoder<'_>) -> Result<()> {
        let joint = sym.read_symbol(&mut self.cdfs.cfl_sign)?;
        let sign_u = (joint + 1) / 3;
        let sign_v = (joint + 1) % 3;
        self.cfl_alpha_u = if sign_u != 0 {
            let ctx = (sign_u - 1) * 3 + sign_v;
            let mag = sym.read_symbol(&mut self.cdfs.cfl_alpha[ctx])? as i32 + 1;
            let _ = CFL_ALPHABET_SIZE;
            if sign_u == 1 { -mag } else { mag }
        } else {
            0
        };
        self.cfl_alpha_v = if sign_v != 0 {
            let ctx = (sign_v - 1) * 3 + sign_u;
            let mag = sym.read_symbol(&mut self.cdfs.cfl_alpha[ctx])? as i32 + 1;
            if sign_v == 1 { -mag } else { mag }
        } else {
            0
        };
        Ok(())
    }

    fn get_above_tx_width(&self, row: usize, col: usize, block_mi_row: usize) -> usize {
        let cols = self.hdr.mi_cols;
        if row == block_mi_row {
            if row <= self.mi_row_start {
                return 64;
            }
            let ai = &self.mi_grid[(row - 1) * cols + col];
            if ai.skip && ai.is_inter {
                return get_block_width(ai.mi_size);
            }
        }
        TX_WIDTH[self.mi_grid[(row - 1) * cols + col].inter_tx_size as usize]
    }

    fn get_left_tx_height(&self, row: usize, col: usize, block_mi_col: usize) -> usize {
        let cols = self.hdr.mi_cols;
        if col == block_mi_col {
            if col <= self.mi_col_start {
                return 64;
            }
            let li = &self.mi_grid[row * cols + (col - 1)];
            if li.skip && li.is_inter {
                return get_block_height(li.mi_size);
            }
        }
        TX_HEIGHT[self.mi_grid[row * cols + (col - 1)].inter_tx_size as usize]
    }

    fn read_var_tx_size(
        &mut self,
        row: usize,
        col: usize,
        block_mi_row: usize,
        block_mi_col: usize,
        bsize: u8,
        tx_sz: u8,
        depth: usize,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        if row >= self.hdr.mi_rows || col >= self.hdr.mi_cols {
            return Ok(tx_sz);
        }
        let split = if tx_sz == TX_4X4 || depth == MAX_VARTX_DEPTH {
            false
        } else {
            let above = self.get_above_tx_width(row, col, block_mi_row) < TX_WIDTH[tx_sz as usize];
            let left = self.get_left_tx_height(row, col, block_mi_col) < TX_HEIGHT[tx_sz as usize];
            let size = get_block_width(bsize).max(get_block_height(bsize)).min(64);
            let max_tx_sz = find_tx_size(size, size);
            let tx_sz_sqr_up = TX_SIZE_SQR_UP[tx_sz as usize];
            let ctx = usize::from(tx_sz_sqr_up != max_tx_sz) * 3
                + (4_usize.saturating_sub(usize::from(max_tx_sz))) * 6
                + usize::from(above)
                + usize::from(left);
            sym.read_symbol(&mut self.cdfs.txfm_split[ctx.min(20)])? != 0
        };
        let w4 = TX_WIDTH[tx_sz as usize] >> 2;
        let h4 = TX_HEIGHT[tx_sz as usize] >> 2;
        if split {
            let sub = SPLIT_TX_SIZE[tx_sz as usize];
            let step_w = (TX_WIDTH[sub as usize] >> 2).max(1);
            let step_h = (TX_HEIGHT[sub as usize] >> 2).max(1);
            let mut last = sub;
            let mut i = 0_usize;
            while i < h4 {
                let mut j = 0_usize;
                while j < w4 {
                    last = self.read_var_tx_size(
                        row + i,
                        col + j,
                        block_mi_row,
                        block_mi_col,
                        bsize,
                        sub,
                        depth + 1,
                        sym,
                    )?;
                    j += step_w;
                }
                i += step_h;
            }
            Ok(last)
        } else {
            let cols = self.hdr.mi_cols;
            let r_end = (row + h4).min(self.hdr.mi_rows);
            let c_end = (col + w4).min(cols);
            for rr in row..r_end {
                for cc in col..c_end {
                    self.mi_grid[rr * cols + cc].inter_tx_size = tx_sz;
                }
            }
            Ok(tx_sz)
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "AV1 Section 5.11.15 read_block_tx_size"
    )]
    fn read_block_tx_size(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        skip: bool,
        is_inter: bool,
        lossless: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        let bw4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let bh4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
        if self.hdr.tx_mode == TX_MODE_SELECT && bsize > BLOCK_4X4 && is_inter && !skip && !lossless
        {
            let max_tx_sz = MAX_TX_SIZE_RECT[bsize as usize];
            let tx_w4 = (TX_WIDTH[max_tx_sz as usize] >> 2).max(1);
            let tx_h4 = (TX_HEIGHT[max_tx_sz as usize] >> 2).max(1);
            let mut last = max_tx_sz;
            let mut row = r;
            while row < r + bh4 {
                let mut col = c;
                while col < c + bw4 {
                    last = self.read_var_tx_size(row, col, r, c, bsize, max_tx_sz, 0, sym)?;
                    col += tx_w4;
                }
                row += tx_h4;
            }
            Ok(last)
        } else {
            let tx_sz = self.read_tx_size(r, c, bsize, !skip || !is_inter, lossless, sym)?;
            let cols = self.hdr.mi_cols;
            let r_end = (r + bh4).min(self.hdr.mi_rows);
            let c_end = (c + bw4).min(cols);
            for rr in r..r_end {
                for cc in c..c_end {
                    self.mi_grid[rr * cols + cc].inter_tx_size = tx_sz;
                }
            }
            Ok(tx_sz)
        }
    }

    fn read_tx_size(
        &mut self,
        r: usize,
        c: usize,
        bsize: u8,
        allow_select: bool,
        lossless: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<u8> {
        if lossless {
            return Ok(TX_4X4);
        }
        let max_tx_sz = MAX_TX_SIZE_RECT[bsize as usize];
        let max_tx_depth = usize::from(MAX_TX_DEPTH_TBL[bsize as usize]).min(4);
        if self.hdr.tx_mode != TX_MODE_SELECT || bsize == BLOCK_4X4 || !allow_select {
            return Ok(if self.hdr.tx_mode == ONLY_4X4 {
                TX_4X4
            } else {
                max_tx_sz
            });
        }
        let max_w = TX_WIDTH[max_tx_sz as usize];
        let max_h = TX_HEIGHT[max_tx_sz as usize];
        let cols = self.hdr.mi_cols;
        let above_w = if r > self.mi_row_start {
            let ai = &self.mi_grid[(r - 1) * cols + c];
            if ai.is_inter {
                get_block_width(ai.mi_size)
            } else {
                self.get_above_tx_width(r, c, r)
            }
        } else {
            0
        };
        let left_h = if c > self.mi_col_start {
            let li = &self.mi_grid[r * cols + (c - 1)];
            if li.is_inter {
                get_block_height(li.mi_size)
            } else {
                self.get_left_tx_height(r, c, c)
            }
        } else {
            0
        };
        let ctx = usize::from(above_w >= max_w) + usize::from(left_h >= max_h);
        let depth = match max_tx_depth {
            4 => sym.read_symbol(&mut self.cdfs.tx_64x64[ctx])?,
            3 => sym.read_symbol(&mut self.cdfs.tx_32x32[ctx])?,
            2 => sym.read_symbol(&mut self.cdfs.tx_16x16[ctx])?,
            _ => sym.read_symbol(&mut self.cdfs.tx_8x8[ctx])?,
        };
        let mut tx_sz = max_tx_sz;
        for _ in 0..depth.min(max_tx_depth).min(MAX_TX_DEPTH) {
            tx_sz = SPLIT_TX_SIZE[tx_sz as usize];
        }
        let _ = (TX_8X8, TX_16X16, TX_64X64);
        Ok(tx_sz)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "AV1 Section 5.11.36 transform_tree"
    )]
    fn decode_transform_tree(
        &mut self,
        start_x: usize,
        start_y: usize,
        w: usize,
        h: usize,
        luma_mi_c: usize,
        luma_mi_r: usize,
        bsize: u8,
        y_mode: u8,
        uv_mode: u8,
        segment_id: u8,
        skip: bool,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        let max_x = self.hdr.mi_cols * 4;
        let max_y = self.hdr.mi_rows * 4;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        let row = start_y >> 2;
        let col = start_x >> 2;
        let luma_tx_sz = self.mi_grid[row * self.hdr.mi_cols + col].inter_tx_size;
        let luma_w = TX_WIDTH[luma_tx_sz as usize];
        let luma_h = TX_HEIGHT[luma_tx_sz as usize];
        if w <= luma_w && h <= luma_h {
            let tx_sz = find_tx_size(w, h);
            self.decode_tx_block(
                0, col, row, luma_mi_c, luma_mi_r, tx_sz, bsize, y_mode, uv_mode, segment_id, skip,
                false, true, 0, 0, sym,
            )?;
        } else if w > h {
            self.decode_transform_tree(
                start_x,
                start_y,
                w / 2,
                h,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
            self.decode_transform_tree(
                start_x + w / 2,
                start_y,
                w / 2,
                h,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
        } else if w < h {
            self.decode_transform_tree(
                start_x,
                start_y,
                w,
                h / 2,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
            self.decode_transform_tree(
                start_x,
                start_y + h / 2,
                w,
                h / 2,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
        } else {
            self.decode_transform_tree(
                start_x,
                start_y,
                w / 2,
                h / 2,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
            self.decode_transform_tree(
                start_x + w / 2,
                start_y,
                w / 2,
                h / 2,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
            self.decode_transform_tree(
                start_x,
                start_y + h / 2,
                w / 2,
                h / 2,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
            self.decode_transform_tree(
                start_x + w / 2,
                start_y + h / 2,
                w / 2,
                h / 2,
                luma_mi_c,
                luma_mi_r,
                bsize,
                y_mode,
                uv_mode,
                segment_id,
                skip,
                sym,
            )?;
        }
        Ok(())
    }

    /// Section 5.11.35 + 7.11.2 + 7.12: predict, read coefficients, reconstruct.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "AV1 transform block pipeline"
    )]
    fn decode_tx_block(
        &mut self,
        plane: usize,
        x4: usize,
        y4: usize,
        luma_mi_c: usize,
        luma_mi_r: usize,
        tx_sz: u8,
        p_bsize: u8,
        y_mode: u8,
        uv_mode: u8,
        segment_id: u8,
        skip: bool,
        lossless: bool,
        is_inter: bool,
        sub_x: u8,
        sub_y: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<()> {
        let w = TX_WIDTH[tx_sz as usize];
        let h = TX_HEIGHT[tx_sz as usize];
        let x0 = x4 * 4;
        let y0 = y4 * 4;
        let stride = self.strides[plane];
        let bd = self.seq.bit_depth;
        let mode = if plane == 0 { y_mode } else { uv_mode };

        let sb_mask = self.seq.sb_size_mi() - 1;
        let sub_r = y4 & (sb_mask >> sub_y);
        let sub_c = x4 & (sb_mask >> sub_x);
        let step_w4 = (w >> 2).max(1);
        let step_h4 = (h >> 2).max(1);
        let bd_have_tr =
            (sub_c + step_w4 + 1 < 34) && self.block_decoded[plane][sub_r][sub_c + step_w4 + 1];
        let bd_have_bl =
            (sub_r + step_h4 + 1 < 34) && self.block_decoded[plane][sub_r + step_h4 + 1][sub_c];
        // Step 1: Intra / palette prediction (inter prediction already computed for whole block)
        if is_inter {
            // Leave pre-computed inter/interintra prediction untouched.
        } else if (plane == 0 && self.palette_size_y > 0) || (plane > 0 && self.palette_size_uv > 0)
        {
            let block_x0 = if plane == 0 {
                luma_mi_c * 4
            } else {
                ((if sub_x != 0 {
                    luma_mi_c & !1
                } else {
                    luma_mi_c
                }) >> sub_x)
                    * 4
            };
            let block_y0 = if plane == 0 {
                luma_mi_r * 4
            } else {
                ((if sub_y != 0 {
                    luma_mi_r & !1
                } else {
                    luma_mi_r
                }) >> sub_y)
                    * 4
            };
            let (palette, map, map_stride) = match plane {
                0 => (
                    &self.palette_colors_y,
                    self.color_map_y.as_slice(),
                    64_usize,
                ),
                1 => (
                    &self.palette_colors_u,
                    self.color_map_uv.as_slice(),
                    self.color_map_uv_stride,
                ),
                _ => (
                    &self.palette_colors_v,
                    self.color_map_uv.as_slice(),
                    self.color_map_uv_stride,
                ),
            };
            let rel_x = x0.saturating_sub(block_x0);
            let rel_y = y0.saturating_sub(block_y0);
            let dst = &mut self.planes[plane];
            for rr in 0..h {
                for cc in 0..w {
                    let c_idx = usize::from(map[(rel_y + rr) * map_stride + (rel_x + cc)] & 7);
                    dst[(y0 + rr) * stride + (x0 + cc)] = palette[c_idx];
                }
            }
        } else if plane > 0 && uv_mode == UV_CFL_PRED {
            // CFL needs DC prediction first
            let (top_row, left_col, tl, ht, hl, _htr, _hbl) =
                self.gather_intra_edges(plane, x0, y0, w, h, x4, y4, sub_x, sub_y);
            let mut dc_tmp = [0_u16; 32 * 32];
            predict_intra(
                DC_PRED,
                90,
                tx_sz,
                ht,
                hl,
                bd_have_tr,
                bd_have_bl,
                self.seq.enable_intra_edge_filter,
                false,
                0,
                bd,
                &top_row,
                &left_col,
                tl,
                false,
                false,
                &mut dc_tmp,
                w,
                0,
                0,
            );
            let dc_val = dc_tmp[0];
            let alpha = if plane == 1 {
                self.cfl_alpha_u
            } else {
                self.cfl_alpha_v
            };
            let max_lw = self.hdr.frame_width as usize;
            let max_lh = self.hdr.frame_height as usize;
            let (luma_slice, chroma_slice) = {
                let (first, rest) = self.planes.split_at_mut(plane);
                (&first[0], &mut rest[0])
            };
            predict_cfl(
                luma_slice,
                self.strides[0],
                x0 << sub_x,
                y0 << sub_y,
                max_lw,
                max_lh,
                sub_x,
                sub_y,
                tx_sz,
                alpha,
                dc_val,
                bd,
                chroma_slice,
                stride,
                x0,
                y0,
            );
        } else {
            let (top_row, left_col, tl, ht, hl, _htr, _hbl) =
                self.gather_intra_edges(plane, x0, y0, w, h, x4, y4, sub_x, sub_y);
            let base_angle = i32::from(MODE_TO_ANGLE[mode as usize]);
            let delta = if plane == 0 {
                self.angle_delta_y
            } else {
                self.angle_delta_uv
            };
            let p_angle = if is_directional_mode(mode) {
                base_angle + delta * 3
            } else {
                base_angle
            };
            let cols = self.hdr.mi_cols;
            let (above_smooth, left_smooth) = if plane == 0 {
                let a = luma_mi_r > self.mi_row_start
                    && mode_is_smooth(self.mi_grid[(luma_mi_r - 1) * cols + luma_mi_c].y_mode);
                let l = luma_mi_c > self.mi_col_start
                    && mode_is_smooth(self.mi_grid[luma_mi_r * cols + (luma_mi_c - 1)].y_mode);
                (a, l)
            } else {
                let avail_u = luma_mi_r > self.mi_row_start
                    || (sub_y != 0
                        && (luma_mi_r & 1) != 0
                        && luma_mi_r > 0
                        && luma_mi_r - 1 > self.mi_row_start);
                let avail_l = luma_mi_c > self.mi_col_start
                    || (sub_x != 0
                        && (luma_mi_c & 1) != 0
                        && luma_mi_c > 0
                        && luma_mi_c - 1 > self.mi_col_start);
                let a = if avail_u && luma_mi_r > 0 {
                    let mut rr = luma_mi_r - 1;
                    let mut cc = luma_mi_c;
                    if sub_x != 0 && (luma_mi_c & 1) == 0 && cc + 1 < cols {
                        cc += 1;
                    }
                    if sub_y != 0 && (luma_mi_r & 1) != 0 && rr > 0 {
                        rr -= 1;
                    }
                    let info = &self.mi_grid[rr * cols + cc];
                    !info.is_inter && mode_is_smooth(info.uv_mode)
                } else {
                    false
                };
                let l = if avail_l && luma_mi_c > 0 {
                    let mut rr = luma_mi_r;
                    let mut cc = luma_mi_c - 1;
                    if sub_x != 0 && (luma_mi_c & 1) != 0 && cc > 0 {
                        cc -= 1;
                    }
                    if sub_y != 0 && (luma_mi_r & 1) == 0 && rr + 1 < self.hdr.mi_rows {
                        rr += 1;
                    }
                    let info = &self.mi_grid[rr * cols + cc];
                    !info.is_inter && mode_is_smooth(info.uv_mode)
                } else {
                    false
                };
                (a, l)
            };
            predict_intra(
                mode,
                p_angle,
                tx_sz,
                ht,
                hl,
                bd_have_tr,
                bd_have_bl,
                self.seq.enable_intra_edge_filter,
                plane == 0 && self.use_filter_intra,
                self.filter_intra_mode,
                bd,
                &top_row,
                &left_col,
                tl,
                above_smooth,
                left_smooth,
                &mut self.planes[plane],
                stride,
                x0,
                y0,
            );
        }

        // Mark this transform block decoded in the SB-local BlockDecoded flags (Section 5.11.35)
        for rr in 0..step_h4 {
            for cc in 0..step_w4 {
                if sub_r + 1 + rr < 34 && sub_c + 1 + cc < 34 {
                    self.block_decoded[plane][sub_r + 1 + rr][sub_c + 1 + cc] = true;
                }
            }
        }

        if skip {
            self.update_coeff_ctx(plane, x4, y4, w >> 2, h >> 2, 0, 0);
            return Ok(());
        }

        // Step 2: Coefficient decoding (Section 5.11.39)
        let (all_zero, tx_type, cul_level, dc_cat) = self.read_coeffs(
            plane, x4, y4, luma_mi_c, luma_mi_r, tx_sz, p_bsize, y_mode, uv_mode, segment_id,
            is_inter, sub_x, sub_y, sym,
        )?;
        if plane == 0 {
            let cols = self.hdr.mi_cols;
            let r_end = (y4 + step_h4).min(self.hdr.mi_rows);
            let c_end = (x4 + step_w4).min(cols);
            for rr in y4..r_end {
                for cc in x4..c_end {
                    self.mi_grid[rr * cols + cc].tx_size = tx_sz;
                    self.mi_grid[rr * cols + cc].tx_type = tx_type;
                }
            }
        }
        self.update_coeff_ctx(plane, x4, y4, w >> 2, h >> 2, cul_level, dc_cat);
        if all_zero {
            return Ok(());
        }

        // Step 3: Dequant + 2D inverse transform + add residual
        let qidx = i32::from(self.hdr.get_qindex(
            false,
            self.current_q_index,
            usize::from(segment_id),
        ));
        let (dc_delta, ac_delta) = match plane {
            0 => (self.hdr.delta_q_y_dc, 0),
            1 => (self.hdr.delta_q_u_dc, self.hdr.delta_q_u_ac),
            _ => (self.hdr.delta_q_v_dc, self.hdr.delta_q_v_ac),
        };
        let dq = dc_q(qidx + dc_delta, bd);
        let aq = ac_q(qidx + ac_delta, bd);
        let qm_lvl = self.hdr.seg_qm_level[plane][usize::from(segment_id)];
        reconstruct_tx_block(
            &self.quant_scratch,
            tx_sz,
            tx_type,
            lossless,
            dq,
            aq,
            self.hdr.using_qmatrix,
            qm_lvl,
            plane > 0,
            bd,
            &mut self.planes[plane],
            stride,
            x0,
            y0,
            &mut self.residual_scratch,
        );
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "explicit intra edge fetch parameters"
    )]
    fn gather_intra_edges(
        &self,
        plane: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        x4: usize,
        y4: usize,
        sub_x: u8,
        sub_y: u8,
    ) -> (Vec<u16>, Vec<u16>, u16, bool, bool, bool, bool) {
        let stride = self.strides[plane];
        let buf = &self.planes[plane];
        let min_x = (self.mi_col_start * 4) >> sub_x;
        let min_y = (self.mi_row_start * 4) >> sub_y;
        let max_x = (self.hdr.mi_cols * 4) >> sub_x;
        let max_y = (self.hdr.mi_rows * 4) >> sub_y;
        let have_top = y0 > min_y;
        let have_left = x0 > min_x;
        let have_tr = have_top && (x0 + w < max_x) && (x4 < self.mi_col_end >> sub_x);
        let have_bl = have_left && (y0 + h < max_y) && (y4 < self.mi_row_end >> sub_y);
        let mut top_row = vec![0_u16; w + h];
        let mut left_col = vec![0_u16; w + h];
        if have_top {
            let row = (y0 - 1) * stride;
            let avail = (w + h).min(max_x.saturating_sub(x0));
            for i in 0..avail {
                top_row[i] = buf[row + x0 + i];
            }
            if avail > 0 && avail < w + h {
                let last = top_row[avail - 1];
                top_row[avail..].fill(last);
            }
        }
        if have_left {
            let avail = (w + h).min(max_y.saturating_sub(y0));
            for i in 0..avail {
                left_col[i] = buf[(y0 + i) * stride + (x0 - 1)];
            }
            if avail > 0 && avail < w + h {
                let last = left_col[avail - 1];
                left_col[avail..].fill(last);
            }
        }
        let tl = if have_top && have_left {
            buf[(y0 - 1) * stride + (x0 - 1)]
        } else {
            0
        };
        (top_row, left_col, tl, have_top, have_left, have_tr, have_bl)
    }

    fn update_coeff_ctx(
        &mut self,
        plane: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        cul_level: u8,
        dc_cat: u8,
    ) {
        let end_x = (x4 + w4).min(self.above_level_ctx[plane].len());
        let end_y = (y4 + h4).min(self.left_level_ctx[plane].len());
        self.above_level_ctx[plane][x4..end_x].fill(cul_level);
        self.left_level_ctx[plane][y4..end_y].fill(cul_level);
        self.above_dc_ctx[plane][x4..end_x].fill(dc_cat);
        self.left_dc_ctx[plane][y4..end_y].fill(dc_cat);
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "AV1 Section 5.11.39 coeffs() grammar"
    )]
    fn read_coeffs(
        &mut self,
        plane: usize,
        x4: usize,
        y4: usize,
        luma_mi_c: usize,
        luma_mi_r: usize,
        tx_sz: u8,
        p_bsize: u8,
        y_mode: u8,
        uv_mode: u8,
        segment_id: u8,
        is_inter: bool,
        sub_x: u8,
        sub_y: u8,
        sym: &mut SymbolDecoder<'_>,
    ) -> Result<(bool, u8, u8, u8)> {
        let w = TX_WIDTH[tx_sz as usize];
        let h = TX_HEIGHT[tx_sz as usize];
        let w4 = w >> 2;
        let h4 = h >> 2;
        let tx_sz_sqr = usize::from(TX_SIZE_SQR[tx_sz as usize]);
        let tx_sz_ctx =
            usize::from(TX_SIZE_SQR[tx_sz as usize] + TX_SIZE_SQR_UP[tx_sz as usize] + 1) >> 1;
        let ptype = usize::from(plane > 0);
        let max_x4 = self.hdr.mi_cols >> sub_x;
        let max_y4 = self.hdr.mi_rows >> sub_y;

        // all_zero context (Section 8.3.2)
        let res_bsize = if plane == 0 {
            p_bsize
        } else {
            get_plane_residual_size(p_bsize, plane, sub_x, sub_y)
        };
        let bw = get_block_width(res_bsize);
        let bh = get_block_height(res_bsize);
        let skip_ctx = if plane == 0 {
            let mut top = 0_u8;
            let mut left = 0_u8;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(self.above_level_ctx[0][x4 + k]);
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(self.left_level_ctx[0][y4 + k]);
                }
            }
            if bw == w && bh == h {
                0
            } else if top == 0 && left == 0 {
                1
            } else if top == 0 || left == 0 {
                2 + usize::from(top.max(left) > 3)
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        } else {
            let mut a = 0_u8;
            let mut l = 0_u8;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    a |= self.above_level_ctx[plane][x4 + k] | self.above_dc_ctx[plane][x4 + k];
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    l |= self.left_level_ctx[plane][y4 + k] | self.left_dc_ctx[plane][y4 + k];
                }
            }
            7 + usize::from(a != 0) + usize::from(l != 0) + if bw * bh > w * h { 3 } else { 0 }
        };

        let all_zero = sym.read_symbol(&mut self.cdfs.txb_skip[tx_sz_ctx][skip_ctx])? != 0;
        if all_zero {
            return Ok((true, DCT_DCT, 0, 0));
        }

        // Transform type (Section 5.11.48)
        let tx_type = if plane == 0 {
            let set = get_tx_set(tx_sz, is_inter, self.hdr.reduced_tx_set);
            let seg_q = self.hdr.get_qindex(
                true,
                i32::from(self.hdr.base_q_idx),
                usize::from(segment_id),
            );
            if set > 0 && seg_q > 0 {
                if is_inter {
                    let s = sym.read_symbol(match set {
                        TX_SET_INTER_1 => &mut self.cdfs.inter_tx_type_set1[tx_sz_sqr],
                        TX_SET_INTER_2 => &mut self.cdfs.inter_tx_type_set2,
                        _ => &mut self.cdfs.inter_tx_type_set3[tx_sz_sqr],
                    })?;
                    match set {
                        TX_SET_INTER_1 => TX_TYPE_INTER_INV_SET1[s],
                        TX_SET_INTER_2 => TX_TYPE_INTER_INV_SET2[s],
                        _ => TX_TYPE_INTER_INV_SET3[s],
                    }
                } else {
                    let intra_dir = if self.use_filter_intra {
                        FILTER_INTRA_MODE_TO_INTRA_DIR[self.filter_intra_mode]
                    } else {
                        y_mode
                    };
                    if set == TX_SET_INTRA_1 {
                        let s = sym.read_symbol(
                            &mut self.cdfs.intra_tx_type_set1[tx_sz_sqr][intra_dir as usize],
                        )?;
                        TX_TYPE_INTRA_INV_SET1[s]
                    } else {
                        let s = sym.read_symbol(
                            &mut self.cdfs.intra_tx_type_set2[tx_sz_sqr][intra_dir as usize],
                        )?;
                        TX_TYPE_INTRA_INV_SET2[s]
                    }
                }
            } else {
                DCT_DCT
            }
        } else {
            let set = get_tx_set(tx_sz, is_inter, self.hdr.reduced_tx_set);
            if set == 0 {
                DCT_DCT
            } else if is_inter {
                let lx4 = luma_mi_c
                    .max(x4 << sub_x)
                    .min(self.hdr.mi_cols.saturating_sub(1));
                let ly4 = luma_mi_r
                    .max(y4 << sub_y)
                    .min(self.hdr.mi_rows.saturating_sub(1));
                let candidate = self.mi_grid[ly4 * self.hdr.mi_cols + lx4].tx_type;
                if is_tx_type_in_set(set, true, candidate) {
                    candidate
                } else {
                    DCT_DCT
                }
            } else {
                let candidate = MODE_TO_TXFM[uv_mode as usize];
                if is_tx_type_in_set(set, false, candidate) {
                    candidate
                } else {
                    DCT_DCT
                }
            }
        };

        let tx_class = get_tx_class(tx_type);
        let eob_ctx = usize::from(tx_class != TX_CLASS_2D);
        let scan = tx_scan_order(tx_sz, tx_type);
        let eob_multisize =
            TX_WIDTH_LOG2[tx_sz as usize].min(5) + TX_HEIGHT_LOG2[tx_sz as usize].min(5) - 4;
        let eob_pt = match eob_multisize {
            0 => sym.read_symbol(&mut self.cdfs.eob_pt_16[ptype][eob_ctx])? + 1,
            1 => sym.read_symbol(&mut self.cdfs.eob_pt_32[ptype][eob_ctx])? + 1,
            2 => sym.read_symbol(&mut self.cdfs.eob_pt_64[ptype][eob_ctx])? + 1,
            3 => sym.read_symbol(&mut self.cdfs.eob_pt_128[ptype][eob_ctx])? + 1,
            4 => sym.read_symbol(&mut self.cdfs.eob_pt_256[ptype][eob_ctx])? + 1,
            5 => sym.read_symbol(&mut self.cdfs.eob_pt_512[ptype])? + 1,
            _ => sym.read_symbol(&mut self.cdfs.eob_pt_1024[ptype])? + 1,
        };
        let mut eob = if eob_pt < 2 {
            eob_pt
        } else {
            (1_usize << (eob_pt - 2)) + 1
        };
        if eob_pt >= 3 {
            let mut shift = eob_pt - 3;
            if sym.read_symbol(&mut self.cdfs.eob_extra[tx_sz_ctx][ptype][eob_pt - 3])? != 0 {
                eob += 1_usize << shift;
            }
            for _ in 1..(eob_pt - 2) {
                shift -= 1;
                if sym.read_bool()? {
                    eob += 1_usize << shift;
                }
            }
        }
        let tw = w.min(32);
        let th = h.min(32);
        let adj = ADJUSTED_TX_SIZE[tx_sz as usize];
        let bwl = TX_WIDTH_LOG2[adj as usize];
        let adj_w = 1_usize << bwl;
        let adj_h = TX_HEIGHT[adj as usize];
        if eob > tw * th || eob > scan.len() {
            return Err(Error::invalid("EOB exceeds transform block size"));
        }
        self.quant_scratch[..tw * th].fill(0);

        for c_idx in (0..eob).rev() {
            let pos = usize::from(scan[c_idx]);
            let mut level = if c_idx == eob - 1 {
                let ctx = if c_idx == 0 {
                    0
                } else if c_idx <= (adj_h << bwl) / 8 {
                    1
                } else if c_idx <= (adj_h << bwl) / 4 {
                    2
                } else {
                    3
                };
                sym.read_symbol(&mut self.cdfs.coeff_base_eob[tx_sz_ctx][ptype][ctx])? as i32 + 1
            } else {
                let ctx =
                    coeff_base_ctx(&self.quant_scratch, tx_sz, tx_class, pos, adj_w, adj_h, bwl);
                sym.read_symbol(&mut self.cdfs.coeff_base[tx_sz_ctx][ptype][ctx])? as i32
            };
            if level > NUM_BASE_LEVELS {
                let br_ctx = coeff_br_ctx(&self.quant_scratch, tx_class, pos, adj_w, adj_h, bwl);
                let br_tx = tx_sz_ctx.min(usize::from(TX_32X32));
                for _ in 0..(COEFF_BASE_RANGE as usize / (BR_CDF_SIZE - 1)) {
                    let br = sym.read_symbol(&mut self.cdfs.coeff_br[br_tx][ptype][br_ctx])? as i32;
                    level += br;
                    if br < (BR_CDF_SIZE - 1) as i32 {
                        break;
                    }
                }
            }
            self.quant_scratch[pos] = level;
        }
        let _ = (SIG_COEF_CONTEXTS, SIG_COEF_CONTEXTS_EOB);

        // Signs & Golomb tail
        let mut cul_level = 0_u32;
        let mut dc_cat = 0_u8;
        for c_idx in 0..eob {
            let pos = usize::from(scan[c_idx]);
            let mag = self.quant_scratch[pos];
            if mag == 0 {
                continue;
            }
            let sign = if c_idx == 0 {
                let mut dc_sign = 0_i32;
                for k in 0..w4 {
                    if x4 + k < max_x4 {
                        match self.above_dc_ctx[plane][x4 + k] {
                            1 => dc_sign -= 1,
                            2 => dc_sign += 1,
                            _ => {}
                        }
                    }
                }
                for k in 0..h4 {
                    if y4 + k < max_y4 {
                        match self.left_dc_ctx[plane][y4 + k] {
                            1 => dc_sign -= 1,
                            2 => dc_sign += 1,
                            _ => {}
                        }
                    }
                }
                let sctx = if dc_sign < 0 {
                    1
                } else if dc_sign > 0 {
                    2
                } else {
                    0
                };
                sym.read_symbol(&mut self.cdfs.dc_sign[ptype][sctx])? != 0
            } else {
                sym.read_bool()?
            };
            let mut val = mag;
            if val > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
                let mut length = 0_u32;
                loop {
                    length += 1;
                    if length > 20 {
                        return Err(Error::invalid("Golomb coefficient length > 20"));
                    }
                    if sym.read_bool()? {
                        break;
                    }
                }
                let mut x = 1_i32;
                for _ in 0..length.saturating_sub(1) {
                    x = (x << 1) | i32::from(sym.read_bool()?);
                }
                val = x + COEFF_BASE_RANGE + NUM_BASE_LEVELS;
            }
            if pos == 0 && val > 0 {
                dc_cat = if sign { 1 } else { 2 };
            }
            val &= 0x000F_FFFF;
            cul_level = cul_level.saturating_add(val as u32);
            self.quant_scratch[pos] = if sign { -val } else { val };
        }
        #[allow(clippy::cast_possible_truncation, reason = "clamped to <= 63")]
        let cul = cul_level.min(63) as u8;
        Ok((false, tx_type, cul, dc_cat))
    }
}

fn coeff_base_ctx(
    quant: &[i32],
    tx_sz: u8,
    tx_class: u8,
    pos: usize,
    adj_w: usize,
    adj_h: usize,
    bwl: u8,
) -> usize {
    let row = pos >> bwl;
    let col = pos & (adj_w - 1);
    let mut mag = 0_i32;
    for idx in 0..5_usize {
        let rr = row as isize + isize::from(SIG_REF_DIFF_OFFSET[tx_class as usize][idx][0]);
        let cc = col as isize + isize::from(SIG_REF_DIFF_OFFSET[tx_class as usize][idx][1]);
        if rr >= 0 && cc >= 0 && (rr as usize) < adj_h && (cc as usize) < adj_w {
            mag += quant[((rr as usize) << bwl) + cc as usize].abs().min(3);
        }
    }
    let ctx = ((mag + 1) >> 1).min(4) as usize;
    if tx_class == TX_CLASS_2D {
        if row == 0 && col == 0 {
            0
        } else {
            ctx + usize::from(COEFF_BASE_CTX_OFFSET[tx_sz as usize][row.min(4)][col.min(4)])
        }
    } else {
        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
        ctx + usize::from(COEFF_BASE_POS_CTX_OFFSET[idx.min(2)])
    }
}

fn coeff_br_ctx(
    quant: &[i32],
    tx_class: u8,
    pos: usize,
    adj_w: usize,
    adj_h: usize,
    bwl: u8,
) -> usize {
    let row = pos >> bwl;
    let col = pos & (adj_w - 1);
    let mut mag = 0_i32;
    for idx in 0..3_usize {
        let rr =
            row as isize + isize::from(MAG_REF_OFFSET_WITH_TX_CLASS[tx_class as usize][idx][0]);
        let cc =
            col as isize + isize::from(MAG_REF_OFFSET_WITH_TX_CLASS[tx_class as usize][idx][1]);
        if rr >= 0 && cc >= 0 && (rr as usize) < adj_h && (cc as usize) < adj_w {
            mag += quant[(rr as usize) * adj_w + cc as usize].abs().min(15);
        }
    }
    let m = ((mag + 1) >> 1).min(6) as usize;
    if pos == 0 {
        m
    } else if tx_class == TX_CLASS_2D {
        if row < 2 && col < 2 { m + 7 } else { m + 14 }
    } else if tx_class == TX_CLASS_HORIZ {
        if col == 0 { m + 7 } else { m + 14 }
    } else if row == 0 {
        m + 7
    } else {
        m + 14
    }
}

fn neg_deinterleave(diff: i32, ref_val: i32, max_val: i32) -> i32 {
    if ref_val == 0 {
        diff
    } else if ref_val >= max_val - 1 {
        max_val - diff - 1
    } else if 2 * ref_val < max_val {
        if diff <= 2 * ref_val {
            if (diff & 1) != 0 {
                ref_val + ((diff + 1) >> 1)
            } else {
                ref_val - (diff >> 1)
            }
        } else {
            diff
        }
    } else if diff <= 2 * (max_val - ref_val - 1) {
        if (diff & 1) != 0 {
            ref_val + ((diff + 1) >> 1)
        } else {
            ref_val - (diff >> 1)
        }
    } else {
        max_val - diff - 1
    }
}

fn palette_color_context(
    map: &[u8],
    stride: usize,
    r: usize,
    c: usize,
    n: usize,
) -> (usize, [u8; 8]) {
    const HASH_MULT: [usize; 3] = [1, 2, 2];
    const HASH_CTX: [i8; 9] = [-1, -1, 0, -1, -1, 4, 3, 2, 1];
    let mut scores = [0_usize; 8];
    let mut order = [0_u8, 1, 2, 3, 4, 5, 6, 7];
    if c > 0 {
        scores[usize::from(map[r * stride + (c - 1)] & 7)] += 2;
    }
    if r > 0 && c > 0 {
        scores[usize::from(map[(r - 1) * stride + (c - 1)] & 7)] += 1;
    }
    if r > 0 {
        scores[usize::from(map[(r - 1) * stride + c] & 7)] += 2;
    }
    for i in 0..3_usize {
        let mut max_score = scores[i];
        let mut max_idx = i;
        for (j, &sc) in scores.iter().enumerate().take(n).skip(i + 1) {
            if sc > max_score {
                max_score = sc;
                max_idx = j;
            }
        }
        if max_idx != i {
            let ms = scores[max_idx];
            let mo = order[max_idx];
            for k in (i + 1..=max_idx).rev() {
                scores[k] = scores[k - 1];
                order[k] = order[k - 1];
            }
            scores[i] = ms;
            order[i] = mo;
        }
    }
    let hash = (scores[0] * HASH_MULT[0] + scores[1] * HASH_MULT[1] + scores[2] * HASH_MULT[2])
        .min(HASH_CTX.len() - 1);
    let ctx = HASH_CTX[hash].max(0) as usize;
    (ctx, order)
}

fn palette_bsize_ctx(bsize: u8) -> usize {
    (usize::from(MI_WIDTH_LOG2[bsize as usize]) + usize::from(MI_HEIGHT_LOG2[bsize as usize]))
        .saturating_sub(2)
        .min(6)
}

fn cdf_prob(cdf: &[u16; 11], idx: u8) -> u16 {
    let i = usize::from(idx);
    if i == 0 {
        cdf[0]
    } else {
        cdf[i].saturating_sub(cdf[i - 1])
    }
}

fn partition_horz_or_split_prob(cdf: [u16; 11], bsize: u8) -> u16 {
    let mut psum = cdf_prob(&cdf, PARTITION_VERT)
        + cdf_prob(&cdf, PARTITION_SPLIT)
        + cdf_prob(&cdf, PARTITION_HORZ_A)
        + cdf_prob(&cdf, PARTITION_VERT_A)
        + cdf_prob(&cdf, PARTITION_VERT_B);
    if bsize != BLOCK_128X128 {
        psum += cdf_prob(&cdf, PARTITION_VERT_4);
    }
    psum
}

fn partition_vert_or_split_prob(cdf: [u16; 11], bsize: u8) -> u16 {
    let mut psum = cdf_prob(&cdf, PARTITION_HORZ)
        + cdf_prob(&cdf, PARTITION_SPLIT)
        + cdf_prob(&cdf, PARTITION_HORZ_A)
        + cdf_prob(&cdf, PARTITION_HORZ_B)
        + cdf_prob(&cdf, PARTITION_VERT_A);
    if bsize != BLOCK_128X128 {
        psum += cdf_prob(&cdf, PARTITION_HORZ_4);
    }
    psum
}

fn decode_signed_subexp_with_ref_bool(
    sym: &mut SymbolDecoder<'_>,
    low: i32,
    high: i32,
    k: i32,
    r: i32,
) -> Result<i32> {
    let mx = high - low;
    let ref_u = r - low;
    let mut i = 0_i32;
    let mut mk = 0_i32;
    let v = loop {
        let b2 = if i != 0 { k + i - 1 } else { k };
        let a = 1_i32 << b2;
        if mx <= mk + 3 * a {
            break sym.read_ns(mx - mk)? + mk;
        }
        if sym.read_bool()? {
            i += 1;
            mk += a;
        } else {
            #[allow(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "b2 <= 20"
            )]
            break sym.read_literal(b2 as u8)? as i32 + mk;
        }
    };
    let recenter = |rr: i32, vv: i32| -> i32 {
        if vv > 2 * rr {
            vv
        } else if (vv & 1) != 0 {
            rr - ((vv + 1) >> 1)
        } else {
            rr + (vv >> 1)
        }
    };
    let x = if (ref_u << 1) <= mx {
        recenter(ref_u, v)
    } else {
        mx - 1 - recenter(mx - 1 - ref_u, v)
    };
    Ok(x + low)
}

fn find_tx_size(w: usize, h: usize) -> u8 {
    for tx_sz in 0..TX_SIZES_ALL {
        if TX_WIDTH[tx_sz] == w && TX_HEIGHT[tx_sz] == h {
            return tx_sz as u8;
        }
    }
    TX_4X4
}
