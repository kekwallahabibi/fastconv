//! HEVC coding-quadtree / coding-unit / transform-tree / PCM decoding and the
//! top-level [`Decoder`] state machine (ITU-T H.265 §7.3.8.2–§7.3.8.10).
//!
//! Supports I, P, and B slices (`PART_2Nx2N`/`2NxN`/`Nx2N`/`NxN`/AMP), `I_PCM`,
//! `transquant_bypass`, `transform_skip`, `cu_qp_delta`, `signhide`, merge/AMVP/
//! TMVP, weighted prediction, in-loop deblocking, SAO, multi-slice segments
//! (including dependent slices), tiles, WPP row substreams, 8-bit Main and
//! 10-bit Main 10.

use crate::dec::cabac::{CabacContexts, CabacDecoder};
use crate::dec::deblock::apply_deblock_picture;
use crate::dec::dpb::{
    BlockPredMode, DBF_DECODED, DBF_HORIZ_PU_EDGE, DBF_HORIZ_TU_EDGE, DBF_MODE_VALID,
    DBF_NO_LOOP_FILTER, DBF_NON_ZERO_LUMA, DBF_VERT_PU_EDGE, DBF_VERT_TU_EDGE, Dpb, Frame, Mv,
    MvField, Picture, PictureKind,
};
use crate::dec::inter::{
    PartMode, PuCtx, decode_inter_part_mode, decode_mvd, derive_amvp_mv, derive_merge_candidate,
    max_inter_scratch_bytes, mc_predict_pu,
};
use crate::dec::intra::{
    IntraRefCtx, MODE_DC, derive_chroma_intra_mode, derive_luma_mpm_list, predict_intra_block,
    resolve_luma_intra_mode,
};
use crate::dec::residual::{ResidualCtx, decode_residual_coding};
use crate::dec::sao::{SliceFilterMeta, apply_sao_picture, parse_sao_ctb};
use crate::dec::slice::{
    NalHeader, NalUnitType, RefPicLists, RefPicSet, SliceHeader, SliceType, TileGrid, apply_rps,
    build_ref_pic_lists, derive_poc, parse_slice_header, peek_slice_pps_id,
};
use crate::dec::tables::ctx;
use crate::dec::transform::{TransformCtx, derive_qp_chroma_prime, derive_qpy, reconstruct_tb};
use crate::dec::{DecodeError, DecodeResult};
use crate::nal::{annex_b_nalus, rbsp_from_nal};
use crate::ps::{Pps, ScalingLists, Sps, Vps, parse_pps, parse_sps, parse_vps};

/// Maximum Exp-Golomb order suffix bits allowed for `cu_qp_delta_abs`.
const MAX_QP_DELTA_K: u32 = 16;

/// Snapshot of active picture state held across multi-slice access units so
/// mid-picture VPS/SPS/PPS updates cannot mutate geometry in progress
/// (R-MEM-03).
#[derive(Debug)]
struct PendingPic {
    pic: Picture,
    sps: Sps,
    pps: Pps,
    tile_grid: TileGrid,
    prev_header: SliceHeader,
    /// Per-4×4 CTQ split depth used by `split_cu_flag` context derivation.
    cu_depth: Vec<u8>,
    /// Per-4×4 `cu_skip_flag` used by inter `cu_skip_flag` context derivation.
    skip_grid: Vec<bool>,
    /// Resolved RPS for the current picture (reused when subsequent
    /// independent slices rebuild L0/L1 lists).
    rps: RefPicSet,
    /// Active L0/L1 reference picture lists for the current slice segment.
    ref_lists: RefPicLists,
    /// Per-independent-slice loop-filter parameters for picture-end deblock/SAO.
    slice_filters: Vec<SliceFilterMeta>,
    /// Reserved worst-case scratch bytes for SAO rows and inter interpolation.
    sao_scratch_bytes: usize,
    inter_scratch_bytes: usize,
    /// Current independent slice address (for intra/inter neighbor checks).
    curr_slice_id: u32,
    /// Next expected tile-scan CTB address for slice-segment contiguity.
    next_ctb_ts: usize,
    /// Candidate `(prev_tid0_low, prev_tid0_high)` committed only once the
    /// full picture finishes decoding (R-CORE-04).
    pending_tid0: (u32, i32),
    /// Whether the picture has encountered an `end_of_slice_segment_flag` on its
    /// final CTB.
    complete: bool,
    /// Saved CABAC context state for dependent slice segments.
    saved_ctxs: Option<CabacContexts>,
    /// Saved WPP row-sync CABAC snapshot captured after CTB column 1.
    wpp_ctx: Option<CabacContexts>,
    /// QP prediction state carried across dependent slice segments.
    last_qp_y: i32,
    last_qp_y_prev: i32,
    last_is_cu_qp_delta_coded: bool,
    last_cu_qp_delta_val: i32,
    qg_qp_y_pred: i32,
}

/// Top-level HEVC pixel decoder.
#[derive(Debug)]
pub struct Decoder {
    vps: [Option<Vps>; 16],
    sps: [Option<Sps>; 16],
    pps: [Option<Pps>; 64],
    default_scaling: ScalingLists,
    dpb: Dpb,
    prev_tid0_low: u32,
    prev_tid0_high: i32,
    pending: Option<PendingPic>,
    first_pic_decoded: bool,
    flushed: bool,
    unfinished_error: bool,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Creates a new decoder with the default DPB peak memory budget.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            default_scaling: ScalingLists::default(),
            dpb: Dpb::new(),
            prev_tid0_low: 0,
            prev_tid0_high: 0,
            pending: None,
            first_pic_decoded: false,
            flushed: false,
            unfinished_error: false,
        }
    }

    /// Sets the peak byte budget enforced across all live DPB pictures and
    /// tile-grid working allocations (R-MEM-01, R-MEM-03).
    pub const fn set_memory_budget_bytes(&mut self, bytes: usize) {
        self.dpb.set_memory_budget_bytes(bytes);
    }

    /// Returns whether a multi-slice picture is still open without its final CTB.
    #[must_use]
    pub const fn has_unfinished_picture(&self) -> bool {
        self.pending.is_some()
    }

    /// Pushes one Annex-B access unit (or parameter-set/slice sequence) into
    /// the decoder with an optional presentation timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] on malformed NALs, missing parameter sets,
    /// unsupported slice types, memory-limit violations, or truncated payloads.
    pub fn push_annexb(&mut self, data: &[u8], pts: Option<i64>) -> DecodeResult<()> {
        self.flushed = false;
        self.unfinished_error = false;
        let nalus = annex_b_nalus(data);
        for nalu in nalus {
            let nh = NalHeader::parse(nalu)?;
            if !matches!(
                nh.nal_unit_type,
                NalUnitType::VpsNut | NalUnitType::SpsNut | NalUnitType::PpsNut
            ) && !nh.nal_unit_type.is_vcl()
            {
                // Skip AUD / SEI / EOS / EOB / filler NALs before copying RBSP.
                continue;
            }
            let rbsp = rbsp_from_nal(nalu)?;
            match nh.nal_unit_type {
                NalUnitType::VpsNut => {
                    let vps = parse_vps(&rbsp)?;
                    let id = usize::from(vps.id);
                    if id >= self.vps.len() {
                        return Err(DecodeError::Invalid("vps id out of range"));
                    }
                    self.vps[id] = Some(vps);
                }
                NalUnitType::SpsNut => {
                    let sps = parse_sps(&rbsp)?;
                    let id = usize::from(sps.id);
                    if id >= self.sps.len() {
                        return Err(DecodeError::Invalid("sps id out of range"));
                    }
                    self.sps[id] = Some(sps);
                }
                NalUnitType::PpsNut => {
                    let pps = parse_pps(&rbsp)?;
                    let id = usize::from(pps.id);
                    if id >= self.pps.len() {
                        return Err(DecodeError::Invalid("pps id out of range"));
                    }
                    self.pps[id] = Some(pps);
                }
                t if t.is_vcl() => {
                    let raw_payload = nalu
                        .get(2..)
                        .ok_or(DecodeError::Truncated("NAL shorter than 2 bytes"))?;
                    self.decode_slice_nal(raw_payload, &rbsp, nh, pts)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Returns the next ready decoded frame in display (POC) order, or
    /// [`DecodeError::Again`] / [`DecodeError::Eof`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Again`] while more input is needed,
    /// [`DecodeError::Truncated`] if [`Self::flush`] dropped an unfinished
    /// picture, or [`DecodeError::Eof`] after every picture has drained.
    pub fn next_frame(&mut self) -> DecodeResult<Frame> {
        if let Some(frame) = self.dpb.pop_frame() {
            return Ok(frame);
        }
        if self.unfinished_error {
            return Err(DecodeError::Truncated("unfinished picture at flush"));
        }
        if self.flushed {
            Err(DecodeError::Eof)
        } else {
            Err(DecodeError::Again)
        }
    }

    /// Marks end-of-stream and flushes all pending reordered pictures into the
    /// output queue in ascending POC order. Any open picture missing its final
    /// CTB is discarded and latched as a truncation error for
    /// [`Self::next_frame`].
    pub fn flush(&mut self) {
        self.flushed = true;
        if self.pending.take().is_some_and(|p| !p.complete) {
            self.unfinished_error = true;
        }
        self.dpb.flush_all_pending();
    }

    #[allow(
        clippy::too_many_lines,
        reason = "coordinates parameter-set validation, DPB budgeting, and slice dispatch"
    )]
    fn decode_slice_nal(
        &mut self,
        raw_payload: &[u8],
        rbsp: &[u8],
        nh: NalHeader,
        pts: Option<i64>,
    ) -> DecodeResult<()> {
        let is_first = rbsp.first().is_some_and(|&b| b & 0x80 != 0);
        if is_first {
            // If a previous picture never completed its final CTB, reject
            // rather than silently dropping it.
            if self.pending.is_some() {
                return Err(DecodeError::Invalid("incomplete previous picture"));
            }
            let target_pps_id = peek_slice_pps_id(rbsp, nh.nal_unit_type)?;
            let pic_pps = self.pps[usize::from(target_pps_id)]
                .as_ref()
                .ok_or(DecodeError::MissingParameterSet)?
                .clone();
            let active_sps = self.sps[usize::from(pic_pps.sps_id)]
                .as_ref()
                .ok_or(DecodeError::MissingParameterSet)?
                .clone();

            if active_sps.chroma_format_idc != 1 || active_sps.separate_colour_plane_flag {
                return Err(DecodeError::Unsupported("only 4:2:0 HEVC is supported"));
            }
            if !matches!(active_sps.bit_depth_luma, 8 | 10)
                || !matches!(active_sps.bit_depth_chroma, 8 | 10)
                || active_sps.bit_depth_luma != active_sps.bit_depth_chroma
            {
                return Err(DecodeError::Unsupported(
                    "only matching 8-bit or 10-bit HEVC is supported",
                ));
            }
            if active_sps.rext.implicit_rdpcm
                || active_sps.rext.explicit_rdpcm
                || active_sps.rext.transform_skip_rotation
                || active_sps.rext.transform_skip_context
                || active_sps.rext.extended_precision_processing
                || active_sps.rext.cabac_bypass_alignment
            {
                return Err(DecodeError::Unsupported(
                    "unsupported SPS range-extension coding tool",
                ));
            }

            let mut sh = parse_slice_header(rbsp, nh, &active_sps, &pic_pps, None)?;
            validate_slice_supported(&sh)?;

            let no_rasl =
                nh.nal_unit_type.is_idr() || nh.nal_unit_type.is_bla() || !self.first_pic_decoded;
            if nh.nal_unit_type.is_irap() && no_rasl {
                self.dpb.handle_irap_reset(sh.no_output_of_prior_pics);
            }
            let (poc, next_low, next_high) = derive_poc(
                nh.nal_unit_type,
                nh.temporal_id,
                sh.slice_pic_order_cnt_lsb,
                active_sps.log2_max_poc_lsb,
                self.prev_tid0_low,
                self.prev_tid0_high,
                no_rasl,
            );
            sh.poc = poc;
            // Apply signaled RPS before accounting budget so unreferenced
            // drained pictures are released before admitting the new picture.
            let rps = apply_rps(&sh, &active_sps, &mut self.dpb);
            let ref_lists = build_ref_pic_lists(&sh, &rps, &self.dpb)?;

            // Charge tile grid + cu_depth + skip_grid + estimated picture
            // footprint against the shared DPB budget BEFORE allocating the
            // picture (R-MEM-01).
            let depth_len = active_sps
                .width
                .div_ceil(4)
                .checked_mul(active_sps.height.div_ceil(4))
                .ok_or(DecodeError::Overflow("cu_depth grid overflow"))?;
            let depth_bytes = usize::try_from(depth_len)
                .map_err(|_| DecodeError::Overflow("cu_depth grid overflow"))?;
            let width = usize::try_from(active_sps.width)
                .map_err(|_| DecodeError::Overflow("sps width"))?;
            let height = usize::try_from(active_sps.height)
                .map_err(|_| DecodeError::Overflow("sps height"))?;
            let ctb_size = usize::try_from(active_sps.ctb_size)
                .map_err(|_| DecodeError::Overflow("ctb_size"))?;
            let sao_scratch_bytes = if active_sps.sao_enabled {
                width
                    .checked_mul(3)
                    .and_then(|v| v.checked_mul(size_of::<u16>()))
                    .ok_or(DecodeError::Overflow("SAO row buffer overflow"))?
            } else {
                0
            };
            let inter_scratch_bytes = max_inter_scratch_bytes(ctb_size)
                .ok_or(DecodeError::Overflow("inter scratch overflow"))?;
            let init_slice_filter_bytes = size_of::<SliceFilterMeta>();
            let ref_list_bytes = ref_lists
                .byte_footprint()
                .ok_or(DecodeError::Overflow("ref_lists bytes overflow"))?;
            let rps_bytes = rps
                .byte_footprint()
                .ok_or(DecodeError::Overflow("rps bytes overflow"))?;
            let side_bytes = depth_bytes
                .checked_mul(2)
                .and_then(|v| v.checked_add(sao_scratch_bytes))
                .and_then(|v| v.checked_add(inter_scratch_bytes))
                .and_then(|v| v.checked_add(init_slice_filter_bytes))
                .and_then(|v| v.checked_add(ref_list_bytes))
                .and_then(|v| v.checked_add(rps_bytes))
                .ok_or(DecodeError::Overflow("CU side grid overflow"))?;
            let est_pic =
                Picture::estimate_bytes(width, height, active_sps.chroma_format_idc, ctb_size)?;
            let budget = self.dpb.memory_budget_bytes();
            let retained = self.dpb.retained_bytes();
            let remaining = budget
                .checked_sub(retained)
                .ok_or(DecodeError::MemoryLimitExceeded)?;
            let tile_grid = TileGrid::from_params_budgeted(&active_sps, &pic_pps, remaining)?;
            let after_tile = remaining
                .checked_sub(tile_grid.byte_footprint())
                .and_then(|v| v.checked_sub(side_bytes))
                .ok_or(DecodeError::MemoryLimitExceeded)?;
            if est_pic > after_tile {
                return Err(DecodeError::MemoryLimitExceeded);
            }
            let mut pic = self.dpb.allocate_picture_from_sps(&active_sps, poc, pts)?;
            if pic.byte_footprint() > after_tile {
                return Err(DecodeError::MemoryLimitExceeded);
            }
            pic.output_flag = sh.pic_output_flag;
            pic.slice_qp_y = sh.slice_qp_y;
            pic.temporal_id = nh.temporal_id;
            pic.kind = if nh.nal_unit_type.is_idr() {
                PictureKind::Idr
            } else if nh.nal_unit_type.is_rasl() {
                PictureKind::Rasl
            } else {
                PictureKind::Normal
            };
            let mut cu_depth = Vec::new();
            cu_depth
                .try_reserve_exact(depth_bytes)
                .map_err(|_| DecodeError::Allocation("cu_depth grid"))?;
            cu_depth.resize(depth_bytes, 0);
            let mut skip_grid = Vec::new();
            skip_grid
                .try_reserve_exact(depth_bytes)
                .map_err(|_| DecodeError::Allocation("skip_grid"))?;
            skip_grid.resize(depth_bytes, false);
            let mut slice_filters = Vec::new();
            slice_filters
                .try_reserve_exact(1)
                .map_err(|_| DecodeError::Allocation("slice_filters"))?;
            slice_filters.push(SliceFilterMeta::from_header(&sh));

            self.pending = Some(PendingPic {
                pic,
                sps: active_sps,
                pps: pic_pps,
                tile_grid,
                prev_header: sh.clone(),
                cu_depth,
                skip_grid,
                rps,
                ref_lists,
                slice_filters,
                sao_scratch_bytes,
                inter_scratch_bytes,
                curr_slice_id: sh.slice_segment_address,
                next_ctb_ts: 0,
                pending_tid0: (next_low, next_high),
                complete: false,
                saved_ctxs: None,
                wpp_ctx: None,
                last_qp_y: sh.slice_qp_y,
                last_qp_y_prev: sh.slice_qp_y,
                last_is_cu_qp_delta_coded: false,
                last_cu_qp_delta_val: 0,
                qg_qp_y_pred: sh.slice_qp_y,
            });
            if let Err(err) = self.decode_slice_body(raw_payload, rbsp, &sh) {
                self.pending = None;
                return Err(err);
            }
        } else {
            let result = (|| -> DecodeResult<()> {
                let pending = self.pending.as_mut().ok_or(DecodeError::Invalid(
                    "continuation slice without first slice",
                ))?;
                let target_pps_id = peek_slice_pps_id(rbsp, nh.nal_unit_type)?;
                if target_pps_id != pending.pps.id {
                    return Err(DecodeError::Invalid("continuation slice pps_id mismatch"));
                }
                let mut sh = parse_slice_header(
                    rbsp,
                    nh,
                    &pending.sps,
                    &pending.pps,
                    Some(&pending.prev_header),
                )?;
                validate_slice_supported(&sh)?;
                sh.poc = pending.prev_header.poc;
                if !sh.dependent_slice_segment {
                    let new_ref_lists = build_ref_pic_lists(&sh, &pending.rps, &self.dpb)?;
                    let new_ref_bytes = new_ref_lists
                        .byte_footprint()
                        .ok_or(DecodeError::Overflow("ref_lists bytes overflow"))?;
                    let cap = pending.slice_filters.capacity();
                    let grow_plan = if pending.slice_filters.len() == cap {
                        let grow = if cap == 0 {
                            1
                        } else if cap < 4096 {
                            cap
                        } else {
                            1024
                        };
                        let new_cap = cap
                            .checked_add(grow)
                            .ok_or(DecodeError::Overflow("slice_filters capacity overflow"))?;
                        let old_filter_bytes = cap
                            .checked_mul(size_of::<SliceFilterMeta>())
                            .ok_or(DecodeError::Overflow("slice_filters bytes overflow"))?;
                        Some((grow, new_cap, old_filter_bytes))
                    } else {
                        None
                    };
                    let (target_filter_cap, extra_old_filter_bytes) =
                        grow_plan.map_or((cap, 0), |(_, new_cap, old_bytes)| (new_cap, old_bytes));
                    let total_pending = pending_bytes(
                        pending,
                        target_filter_cap,
                        extra_old_filter_bytes,
                        new_ref_bytes,
                    )?;
                    let budget = self.dpb.memory_budget_bytes();
                    let retained = self.dpb.retained_bytes();
                    if budget
                        .checked_sub(retained)
                        .is_none_or(|rem| total_pending > rem)
                    {
                        return Err(DecodeError::MemoryLimitExceeded);
                    }
                    if let Some((grow, _, _)) = grow_plan {
                        pending
                            .slice_filters
                            .try_reserve_exact(grow)
                            .map_err(|_| DecodeError::Allocation("slice_filters"))?;
                    }
                    pending.ref_lists = new_ref_lists;
                    pending.curr_slice_id = sh.slice_segment_address;
                    pending.prev_header = sh.clone();
                    pending
                        .slice_filters
                        .push(SliceFilterMeta::from_header(&sh));
                    pending.wpp_ctx = None;
                }
                self.decode_slice_body(raw_payload, rbsp, &sh)
            })();
            if let Err(err) = result {
                self.pending = None;
                return Err(err);
            }
        }

        if self.pending.as_ref().is_some_and(|p| p.complete)
            && let Some(mut finished) = self.pending.take()
        {
            finished
                .slice_filters
                .sort_unstable_by_key(|m| m.slice_addr);
            apply_deblock_picture(
                &mut finished.pic,
                &finished.sps,
                &finished.pps,
                &finished.slice_filters,
            );
            apply_sao_picture(
                &mut finished.pic,
                &finished.sps,
                &finished.pps,
                &finished.slice_filters,
                &finished.tile_grid.rs_to_ts,
            )?;
            let tid = usize::from(finished.sps.max_sub_layers_minus1);
            let ordering = finished.sps.ordering[tid];
            let is_ref = !finished.prev_header.nal_unit_type.is_non_ref();
            self.dpb.insert_and_bump(
                finished.pic,
                is_ref,
                usize::try_from(ordering.max_num_reorder_pics).unwrap_or(0),
                usize::try_from(ordering.max_dec_pic_buffering_minus1).unwrap_or(0),
            )?;
            self.prev_tid0_low = finished.pending_tid0.0;
            self.prev_tid0_high = finished.pending_tid0.1;
            self.first_pic_decoded = true;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single slice-segment CTB loop coordinating tile and WPP entry points"
    )]
    fn decode_slice_body(
        &mut self,
        raw_payload: &[u8],
        rbsp: &[u8],
        sh: &SliceHeader,
    ) -> DecodeResult<()> {
        let pending = self
            .pending
            .as_mut()
            .ok_or(DecodeError::Invalid("missing pending picture"))?;
        let slice_data = rbsp
            .get(sh.data_byte_offset..)
            .ok_or(DecodeError::Truncated("slice data offset past RBSP"))?;
        let mut ep_cursor = if sh.entry_point_offsets.is_empty() {
            None
        } else {
            Some(EntryPointCursor::new(raw_payload, sh.data_byte_offset)?)
        };
        let mut breaks_seen = 0_usize;
        let mut sub_end = if let (Some(cursor), Some(&raw_len)) =
            (ep_cursor.as_mut(), sh.entry_point_offsets.first())
        {
            cursor.advance(raw_len)?
        } else {
            slice_data.len()
        };
        let first_substream = slice_data
            .get(..sub_end)
            .ok_or(DecodeError::Truncated("substream past RBSP"))?;
        let mut cabac = CabacDecoder::new(first_substream)?;

        let start_rs = usize::try_from(sh.slice_segment_address)
            .map_err(|_| DecodeError::Overflow("slice_segment_address"))?;
        let mut ctb_ts = *pending
            .tile_grid
            .rs_to_ts
            .get(start_rs)
            .ok_or(DecodeError::Invalid(
                "slice_segment_address out of tile grid",
            ))?;
        if ctb_ts != pending.next_ctb_ts {
            return Err(DecodeError::Invalid("non-contiguous slice_segment_address"));
        }
        let total_ctbs = pending.tile_grid.ts_to_rs.len();
        let ctb_size =
            usize::try_from(pending.sps.ctb_size).map_err(|_| DecodeError::Overflow("ctb_size"))?;
        let pic_w_ctbs = pending.tile_grid.pic_w_ctbs;
        let wpp_enabled = pending.pps.entropy_coding_sync_enabled;
        let init_type = sh.slice_type.cabac_init_type(sh.cabac_init_flag);
        let start_tile = pending.tile_grid.tile_id_by_ts[ctb_ts];
        let at_tile_start =
            ctb_ts == 0 || pending.tile_grid.tile_id_by_ts[ctb_ts - 1] != start_tile;
        let at_wpp_row_start = wpp_enabled && start_rs.is_multiple_of(pic_w_ctbs);

        let (mut ctxs, mut slice_state) = if at_tile_start {
            pending.wpp_ctx = None;
            (
                CabacContexts::init(init_type, sh.slice_qp_y),
                SliceDecodeState::fresh(pending.curr_slice_id, start_tile, sh, ctb_size),
            )
        } else if at_wpp_row_start {
            let saved = pending.wpp_ctx.take();
            let ctxs = match saved {
                Some(s)
                    if wpp_top_right_available(
                        &pending.pic,
                        start_rs,
                        pic_w_ctbs,
                        ctb_size,
                        pending.curr_slice_id,
                        start_tile,
                    ) =>
                {
                    s
                }
                _ => CabacContexts::init(init_type, sh.slice_qp_y),
            };
            (
                ctxs,
                SliceDecodeState::fresh(pending.curr_slice_id, start_tile, sh, ctb_size),
            )
        } else if sh.dependent_slice_segment {
            let ctxs = pending
                .saved_ctxs
                .take()
                .unwrap_or_else(|| CabacContexts::init(init_type, sh.slice_qp_y));
            (
                ctxs,
                SliceDecodeState {
                    slice_id: pending.curr_slice_id,
                    tile_id: start_tile,
                    qp_y: pending.last_qp_y,
                    qp_y_prev: pending.last_qp_y_prev,
                    is_cu_qp_delta_coded: pending.last_is_cu_qp_delta_coded,
                    cu_qp_delta_val: pending.last_cu_qp_delta_val,
                    qg_qp_y_pred: pending.qg_qp_y_pred,
                    cb_qp_offset: sh.slice_cb_qp_offset,
                    cr_qp_offset: sh.slice_cr_qp_offset,
                    ctb_size,
                },
            )
        } else {
            pending.wpp_ctx = None;
            (
                CabacContexts::init(init_type, sh.slice_qp_y),
                SliceDecodeState::fresh(pending.curr_slice_id, start_tile, sh, ctb_size),
            )
        };

        let mut end_of_slice = false;
        while ctb_ts < total_ctbs {
            let raster_idx = pending.tile_grid.ts_to_rs[ctb_ts];
            let tile_id = pending.tile_grid.tile_id_by_ts[ctb_ts];
            let ctb_col = raster_idx % pic_w_ctbs;
            let ctb_row = raster_idx / pic_w_ctbs;
            let ctb_x = ctb_col * ctb_size;
            let ctb_y = ctb_row * ctb_size;
            slice_state.tile_id = tile_id;

            if sh.slice_sao_luma || sh.slice_sao_chroma {
                parse_sao_ctb(
                    &mut cabac,
                    &mut ctxs,
                    &pending.sps,
                    sh,
                    &mut pending.pic,
                    &pending.tile_grid,
                    ctb_col,
                    ctb_row,
                    pending.curr_slice_id,
                    tile_id,
                )?;
            }

            decode_coding_quadtree(
                &mut cabac,
                &mut ctxs,
                &pending.sps,
                &pending.pps,
                sh,
                &pending.ref_lists,
                &self.default_scaling,
                &mut pending.pic,
                &mut pending.cu_depth,
                &mut pending.skip_grid,
                &mut slice_state,
                ctb_x,
                ctb_y,
                pending.sps.log2_ctb_size,
                0,
            )?;

            // Snapshot CABAC probabilities after CTB column 1 for WPP row sync (§9.3.2.4).
            if wpp_enabled && ctb_col == 1 {
                pending.wpp_ctx = Some(ctxs.clone());
            }

            end_of_slice = cabac.decode_terminate()? != 0;
            ctb_ts += 1;
            if end_of_slice {
                break;
            }
            if ctb_ts < total_ctbs {
                let next_tile = pending.tile_grid.tile_id_by_ts[ctb_ts];
                let next_rs = pending.tile_grid.ts_to_rs[ctb_ts];
                let tile_break = next_tile != tile_id;
                let wpp_row_break = wpp_enabled && next_rs.is_multiple_of(pic_w_ctbs);
                if tile_break || wpp_row_break {
                    if cabac.decode_terminate()? == 0 {
                        return Err(DecodeError::Invalid("missing end_of_subset_one_bit"));
                    }
                    if breaks_seen >= sh.entry_point_offsets.len() {
                        return Err(DecodeError::Truncated("missing entry point offset"));
                    }
                    breaks_seen += 1;
                    let sub_start = sub_end;
                    sub_end = if let (Some(cursor), Some(&raw_len)) =
                        (ep_cursor.as_mut(), sh.entry_point_offsets.get(breaks_seen))
                    {
                        cursor.advance(raw_len)?
                    } else {
                        slice_data.len()
                    };
                    let next_data = slice_data
                        .get(sub_start..sub_end)
                        .ok_or(DecodeError::Truncated("substream past RBSP"))?;
                    cabac = CabacDecoder::new(next_data)?;
                    if tile_break {
                        ctxs.reinit(init_type, sh.slice_qp_y);
                        pending.wpp_ctx = None;
                    } else if let Some(saved) = pending.wpp_ctx.take() {
                        if wpp_top_right_available(
                            &pending.pic,
                            next_rs,
                            pic_w_ctbs,
                            ctb_size,
                            pending.curr_slice_id,
                            next_tile,
                        ) {
                            ctxs = saved;
                        } else {
                            ctxs.reinit(init_type, sh.slice_qp_y);
                        }
                    } else {
                        ctxs.reinit(init_type, sh.slice_qp_y);
                    }
                    slice_state.qp_y_prev = sh.slice_qp_y;
                    slice_state.qp_y = sh.slice_qp_y;
                    slice_state.is_cu_qp_delta_coded = false;
                    slice_state.cu_qp_delta_val = 0;
                    slice_state.qg_qp_y_pred = sh.slice_qp_y;
                }
            }
        }

        if !end_of_slice {
            return Err(DecodeError::Truncated("missing end_of_slice_segment_flag"));
        }
        if let Some(cursor) = ep_cursor.as_mut() {
            for &raw_len in sh
                .entry_point_offsets
                .iter()
                .skip(breaks_seen.saturating_add(1))
            {
                cursor.advance(raw_len)?;
            }
        }
        if breaks_seen != sh.entry_point_offsets.len() {
            return Err(DecodeError::Invalid("entry_point_offsets count mismatch"));
        }
        pending.saved_ctxs = Some(ctxs);
        pending.last_qp_y = slice_state.qp_y;
        pending.last_qp_y_prev = slice_state.qp_y_prev;
        pending.last_is_cu_qp_delta_coded = slice_state.is_cu_qp_delta_coded;
        pending.last_cu_qp_delta_val = slice_state.cu_qp_delta_val;
        pending.qg_qp_y_pred = slice_state.qg_qp_y_pred;
        pending.next_ctb_ts = ctb_ts;
        if ctb_ts >= total_ctbs {
            pending.complete = true;
        }
        Ok(())
    }
}

fn pending_bytes(
    pending: &PendingPic,
    filter_cap: usize,
    extra_old_filter_bytes: usize,
    extra_new_ref_bytes: usize,
) -> DecodeResult<usize> {
    let filter_bytes = filter_cap
        .checked_mul(size_of::<SliceFilterMeta>())
        .ok_or(DecodeError::Overflow("slice_filters bytes overflow"))?;
    let cur_ref_bytes = pending
        .ref_lists
        .byte_footprint()
        .ok_or(DecodeError::Overflow("ref_lists bytes overflow"))?;
    let rps_bytes = pending
        .rps
        .byte_footprint()
        .ok_or(DecodeError::Overflow("rps bytes overflow"))?;
    pending
        .pic
        .byte_footprint()
        .checked_add(pending.tile_grid.byte_footprint())
        .and_then(|v| v.checked_add(pending.cu_depth.capacity()))
        .and_then(|v| v.checked_add(pending.skip_grid.capacity()))
        .and_then(|v| v.checked_add(pending.sao_scratch_bytes))
        .and_then(|v| v.checked_add(pending.inter_scratch_bytes))
        .and_then(|v| v.checked_add(filter_bytes))
        .and_then(|v| v.checked_add(extra_old_filter_bytes))
        .and_then(|v| v.checked_add(cur_ref_bytes))
        .and_then(|v| v.checked_add(rps_bytes))
        .and_then(|v| v.checked_add(extra_new_ref_bytes))
        .ok_or(DecodeError::Overflow("pending picture bytes overflow"))
}

fn validate_slice_supported(sh: &SliceHeader) -> DecodeResult<()> {
    if sh.cu_chroma_qp_offset_enabled {
        return Err(DecodeError::Unsupported(
            "CU chroma QP offsets are not supported",
        ));
    }
    Ok(())
}

impl SliceFilterMeta {
    const fn from_header(sh: &SliceHeader) -> Self {
        Self {
            slice_addr: sh.slice_segment_address,
            deblocking_disabled: sh.deblocking_filter_disabled,
            beta_offset_div2: sh.beta_offset_div2,
            tc_offset_div2: sh.tc_offset_div2,
            loop_filter_across_slices: sh.loop_filter_across_slices_enabled,
            sao_luma: sh.slice_sao_luma,
            sao_chroma: sh.slice_sao_chroma,
        }
    }
}

fn wpp_top_right_available(
    pic: &Picture,
    raster_idx: usize,
    pic_w_ctbs: usize,
    ctb_size: usize,
    curr_slice_id: u32,
    tile_id: u32,
) -> bool {
    pic_w_ctbs >= 2
        && raster_idx >= pic_w_ctbs
        && pic
            .grid4_idx(ctb_size, (raster_idx / pic_w_ctbs - 1) * ctb_size)
            .is_some_and(|idx| {
                let dbf = pic.deblock[idx];
                dbf.has(DBF_DECODED) && dbf.slice_addr == curr_slice_id && dbf.tile_id == tile_id
            })
}

/// Zero-allocation cursor translating raw NAL `entry_point_offset` lengths
/// (measured with emulation-prevention bytes intact) into cumulative RBSP byte
/// offsets relative to `data_byte_offset`.
struct EntryPointCursor<'a> {
    raw_payload: &'a [u8],
    data_byte_offset: usize,
    raw_idx: usize,
    rbsp_idx: usize,
    zeros: u8,
}

impl<'a> EntryPointCursor<'a> {
    fn new(raw_payload: &'a [u8], data_byte_offset: usize) -> DecodeResult<Self> {
        let mut cursor = Self {
            raw_payload,
            data_byte_offset,
            raw_idx: 0,
            rbsp_idx: 0,
            zeros: 0,
        };
        while cursor.rbsp_idx < data_byte_offset {
            let &byte = cursor
                .raw_payload
                .get(cursor.raw_idx)
                .ok_or(DecodeError::Truncated("slice header past NAL"))?;
            cursor.consume_byte(byte);
        }
        Ok(cursor)
    }

    fn advance(&mut self, ep_len: usize) -> DecodeResult<usize> {
        let end_raw = self
            .raw_idx
            .checked_add(ep_len)
            .ok_or(DecodeError::Overflow("substream offset"))?;
        if end_raw > self.raw_payload.len() {
            return Err(DecodeError::Truncated("substream past NAL"));
        }
        while self.raw_idx < end_raw {
            let byte = self.raw_payload[self.raw_idx];
            self.consume_byte(byte);
        }
        Ok(self.rbsp_idx - self.data_byte_offset)
    }

    fn consume_byte(&mut self, byte: u8) {
        self.raw_idx += 1;
        if self.zeros >= 2 && byte == 0x03 {
            self.zeros = 0;
            return;
        }
        self.rbsp_idx += 1;
        self.zeros = if byte == 0 {
            self.zeros.saturating_add(1)
        } else {
            0
        };
    }
}

struct SliceDecodeState {
    slice_id: u32,
    tile_id: u32,
    qp_y: i32,
    qp_y_prev: i32,
    is_cu_qp_delta_coded: bool,
    cu_qp_delta_val: i32,
    qg_qp_y_pred: i32,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    ctb_size: usize,
}

impl SliceDecodeState {
    const fn fresh(slice_id: u32, tile_id: u32, sh: &SliceHeader, ctb_size: usize) -> Self {
        Self {
            slice_id,
            tile_id,
            qp_y: sh.slice_qp_y,
            qp_y_prev: sh.slice_qp_y,
            is_cu_qp_delta_coded: false,
            cu_qp_delta_val: 0,
            qg_qp_y_pred: sh.slice_qp_y,
            cb_qp_offset: sh.slice_cb_qp_offset,
            cr_qp_offset: sh.slice_cr_qp_offset,
            ctb_size,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_coding_quadtree(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    default_scaling: &ScalingLists,
    pic: &mut Picture,
    cu_depth: &mut [u8],
    skip_grid: &mut [bool],
    st: &mut SliceDecodeState,
    x0: usize,
    y0: usize,
    log2_cb_size: u8,
    cqt_depth: u8,
) -> DecodeResult<()> {
    let cb_size = 1_usize << log2_cb_size;
    let split = if x0 + cb_size <= pic.width
        && y0 + cb_size <= pic.height
        && log2_cb_size > sps.log2_min_cb_size
    {
        let left_split = if x0 > 0 {
            let idx = pic.grid4_idx(x0 - 1, y0).unwrap_or(0);
            let dbf = pic.deblock[idx];
            dbf.has(DBF_MODE_VALID)
                && dbf.slice_addr == st.slice_id
                && dbf.tile_id == st.tile_id
                && cu_depth[idx] > cqt_depth
        } else {
            false
        };
        let top_split = if y0 > 0 {
            let idx = pic.grid4_idx(x0, y0 - 1).unwrap_or(0);
            let dbf = pic.deblock[idx];
            dbf.has(DBF_MODE_VALID)
                && dbf.slice_addr == st.slice_id
                && dbf.tile_id == st.tile_id
                && cu_depth[idx] > cqt_depth
        } else {
            false
        };
        let inc = usize::from(left_split) + usize::from(top_split);
        cabac.decode_bin(&mut ctxs.models[ctx::SPLIT_CU_FLAG + inc])? != 0
    } else {
        log2_cb_size > sps.log2_min_cb_size
    };

    let qg_log2 = sps.log2_ctb_size.saturating_sub(pps.diff_cu_qp_delta_depth);
    if pps.cu_qp_delta_enabled && (log2_cb_size == qg_log2 || (log2_cb_size > qg_log2 && !split)) {
        st.is_cu_qp_delta_coded = false;
        st.cu_qp_delta_val = 0;
        st.qg_qp_y_pred = predict_qpy(pic, x0, y0, st.ctb_size, st.qp_y_prev);
    }

    if split {
        let half = cb_size / 2;
        let next_log2 = log2_cb_size - 1;
        let next_depth = cqt_depth + 1;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            let cx = x0 + dx;
            let cy = y0 + dy;
            if cx < pic.width && cy < pic.height {
                decode_coding_quadtree(
                    cabac,
                    ctxs,
                    sps,
                    pps,
                    sh,
                    ref_lists,
                    default_scaling,
                    pic,
                    cu_depth,
                    skip_grid,
                    st,
                    cx,
                    cy,
                    next_log2,
                    next_depth,
                )?;
            }
        }
    } else {
        decode_coding_unit(
            cabac,
            ctxs,
            sps,
            pps,
            sh,
            ref_lists,
            default_scaling,
            pic,
            cu_depth,
            skip_grid,
            st,
            x0,
            y0,
            log2_cb_size,
            cqt_depth,
        )?;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single §7.3.8.5 coding_unit skip/inter/intra dispatch"
)]
fn decode_coding_unit(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    default_scaling: &ScalingLists,
    pic: &mut Picture,
    cu_depth: &mut [u8],
    skip_grid: &mut [bool],
    st: &mut SliceDecodeState,
    x0: usize,
    y0: usize,
    log2_cb_size: u8,
    cqt_depth: u8,
) -> DecodeResult<()> {
    let cb_size = 1_usize << log2_cb_size;
    let transquant_bypass = if pps.transquant_bypass_enabled {
        cabac.decode_bin(&mut ctxs.models[ctx::CU_TRANSQUANT_BYPASS_FLAG])? != 0
    } else {
        false
    };

    if sh.slice_type != SliceType::I {
        let left_skip = x0 > 0
            && pic.grid4_idx(x0 - 1, y0).is_some_and(|idx| {
                let dbf = pic.deblock[idx];
                dbf.has(DBF_MODE_VALID)
                    && dbf.slice_addr == st.slice_id
                    && dbf.tile_id == st.tile_id
                    && skip_grid[idx]
            });
        let top_skip = y0 > 0
            && pic.grid4_idx(x0, y0 - 1).is_some_and(|idx| {
                let dbf = pic.deblock[idx];
                dbf.has(DBF_MODE_VALID)
                    && dbf.slice_addr == st.slice_id
                    && dbf.tile_id == st.tile_id
                    && skip_grid[idx]
            });
        let inc = usize::from(left_skip) + usize::from(top_skip);
        let is_skip = cabac.decode_bin(&mut ctxs.models[ctx::CU_SKIP_FLAG + inc])? != 0;
        if is_skip {
            let merge_idx = decode_merge_idx(cabac, ctxs, sh.max_num_merge_cand)?;
            let pu = PuCtx {
                cu_x0: x0,
                cu_y0: y0,
                cb_size,
                part_mode: PartMode::P2Nx2N,
                part_idx: 0,
                xp: x0,
                yp: y0,
                pw: cb_size,
                ph: cb_size,
                ctb_size: st.ctb_size,
                slice_id: st.slice_id,
                tile_id: st.tile_id,
                log2_par_merge: pps.log2_parallel_merge_level,
            };
            let mf = derive_merge_candidate(pic, sh, ref_lists, pu, merge_idx);
            mc_predict_pu(pic, sps, pps, sh, ref_lists, pu, mf)?;
            let qg_log2 = sps.log2_ctb_size.saturating_sub(pps.diff_cu_qp_delta_depth);
            let at_qg =
                x0.is_multiple_of(1_usize << qg_log2) && y0.is_multiple_of(1_usize << qg_log2);
            if pps.cu_qp_delta_enabled && at_qg {
                st.qp_y = derive_qpy(st.qg_qp_y_pred, 0, sps.qp_bd_offset_y);
            }
            stamp_inter_pu(
                pic,
                cu_depth,
                skip_grid,
                st,
                x0,
                y0,
                x0,
                y0,
                cb_size,
                cb_size,
                cqt_depth,
                mf,
                true,
                transquant_bypass,
            );
            st.qp_y_prev = st.qp_y;
            return Ok(());
        }
        let is_intra = cabac.decode_bin(&mut ctxs.models[ctx::PRED_MODE_FLAG])? != 0;
        if !is_intra {
            return decode_inter_cu(
                cabac,
                ctxs,
                sps,
                pps,
                sh,
                ref_lists,
                default_scaling,
                pic,
                cu_depth,
                skip_grid,
                st,
                x0,
                y0,
                log2_cb_size,
                cqt_depth,
                transquant_bypass,
            );
        }
    }

    decode_intra_cu(
        cabac,
        ctxs,
        sps,
        pps,
        default_scaling,
        pic,
        cu_depth,
        skip_grid,
        st,
        x0,
        y0,
        log2_cb_size,
        cqt_depth,
        transquant_bypass,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn decode_inter_cu(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    ref_lists: &RefPicLists,
    default_scaling: &ScalingLists,
    pic: &mut Picture,
    cu_depth: &mut [u8],
    skip_grid: &mut [bool],
    st: &mut SliceDecodeState,
    x0: usize,
    y0: usize,
    log2_cb_size: u8,
    cqt_depth: u8,
    transquant_bypass: bool,
) -> DecodeResult<()> {
    let cb_size = 1_usize << log2_cb_size;
    let part_mode = decode_inter_part_mode(cabac, ctxs, sps, log2_cb_size)?;
    let qg_log2 = sps.log2_ctb_size.saturating_sub(pps.diff_cu_qp_delta_depth);
    let at_qg = x0.is_multiple_of(1_usize << qg_log2) && y0.is_multiple_of(1_usize << qg_log2);
    if pps.cu_qp_delta_enabled && at_qg {
        st.qp_y = derive_qpy(st.qg_qp_y_pred, 0, sps.qp_bd_offset_y);
    }

    let mut first_merge = false;
    for part_idx in 0..part_mode.pu_count() {
        let (xp, yp, pw, ph) = part_mode.pu_rect(x0, y0, cb_size, part_idx);
        let pu = PuCtx {
            cu_x0: x0,
            cu_y0: y0,
            cb_size,
            part_mode,
            part_idx,
            xp,
            yp,
            pw,
            ph,
            ctb_size: st.ctb_size,
            slice_id: st.slice_id,
            tile_id: st.tile_id,
            log2_par_merge: pps.log2_parallel_merge_level,
        };
        let merge_flag = cabac.decode_bin(&mut ctxs.models[ctx::MERGE_FLAG])? != 0;
        if part_idx == 0 {
            first_merge = merge_flag;
        }
        let mf = if merge_flag {
            let merge_idx = decode_merge_idx(cabac, ctxs, sh.max_num_merge_cand)?;
            derive_merge_candidate(pic, sh, ref_lists, pu, merge_idx)
        } else {
            let (pred_l0, pred_l1) = if sh.slice_type == SliceType::B {
                if pw + ph == 12 {
                    let is_l1 = cabac.decode_bin(&mut ctxs.models[ctx::INTER_PRED_IDC + 4])? != 0;
                    (!is_l1, is_l1)
                } else {
                    let depth_ctx = usize::from(cqt_depth.min(3));
                    if cabac.decode_bin(&mut ctxs.models[ctx::INTER_PRED_IDC + depth_ctx])? != 0 {
                        (true, true)
                    } else {
                        let is_l1 =
                            cabac.decode_bin(&mut ctxs.models[ctx::INTER_PRED_IDC + 4])? != 0;
                        (!is_l1, is_l1)
                    }
                }
            } else {
                (true, false)
            };
            let mut mf = MvField {
                ref_idx: [-1, -1],
                pred_flag: [pred_l0, pred_l1],
                ..MvField::default()
            };
            if pred_l0 {
                let r_idx = decode_ref_idx(cabac, ctxs, sh.num_ref_idx_l0_active)?;
                let mvd = decode_mvd(cabac, ctxs)?;
                let mvp_flag = usize::from(cabac.decode_bin(&mut ctxs.models[ctx::MVP_FLAG])? != 0);
                let mvp = derive_amvp_mv(pic, sh, ref_lists, pu, 0, r_idx, mvp_flag);
                let entry = ref_lists
                    .l0
                    .get(r_idx)
                    .ok_or(DecodeError::Invalid("ref_idx_l0 out of range"))?;
                mf.ref_idx[0] = i8::try_from(r_idx).unwrap_or(0);
                mf.ref_poc[0] = entry.poc;
                mf.is_long_term[0] = entry.is_long_term;
                mf.mv[0] = wrap_mv(mvp, mvd);
            }
            if pred_l1 {
                let r_idx = decode_ref_idx(cabac, ctxs, sh.num_ref_idx_l1_active)?;
                let mvd = if sh.mvd_l1_zero && pred_l0 {
                    Mv::default()
                } else {
                    decode_mvd(cabac, ctxs)?
                };
                let mvp_flag = usize::from(cabac.decode_bin(&mut ctxs.models[ctx::MVP_FLAG])? != 0);
                let mvp = derive_amvp_mv(pic, sh, ref_lists, pu, 1, r_idx, mvp_flag);
                let entry = ref_lists
                    .l1
                    .get(r_idx)
                    .ok_or(DecodeError::Invalid("ref_idx_l1 out of range"))?;
                mf.ref_idx[1] = i8::try_from(r_idx).unwrap_or(0);
                mf.ref_poc[1] = entry.poc;
                mf.is_long_term[1] = entry.is_long_term;
                mf.mv[1] = wrap_mv(mvp, mvd);
            }
            mf
        };
        mc_predict_pu(pic, sps, pps, sh, ref_lists, pu, mf)?;
        stamp_inter_pu(
            pic,
            cu_depth,
            skip_grid,
            st,
            x0,
            y0,
            xp,
            yp,
            pw,
            ph,
            cqt_depth,
            mf,
            false,
            transquant_bypass,
        );
    }

    let rqt_root_cbf = if part_mode == PartMode::P2Nx2N && first_merge {
        true
    } else {
        cabac.decode_bin(&mut ctxs.models[ctx::RQT_ROOT_CBF])? != 0
    };
    if rqt_root_cbf {
        let max_trafo_depth = sps.max_transform_hierarchy_depth_inter;
        let force_root_split = max_trafo_depth == 0 && part_mode != PartMode::P2Nx2N;
        let mut tu_ctx = TuDecodeCtx {
            is_intra: false,
            is_nxn: false,
            force_root_split,
            max_trafo_depth,
            transquant_bypass,
            luma_modes: [MODE_DC; 4],
            chroma_mode: MODE_DC,
            cu_x0: x0,
            cu_y0: y0,
            cb_size,
        };
        decode_transform_tree(
            cabac,
            ctxs,
            sps,
            pps,
            default_scaling,
            pic,
            st,
            &mut tu_ctx,
            x0,
            y0,
            x0,
            y0,
            log2_cb_size,
            0,
            0,
            true,
            true,
        )?;
    }

    let qp_i8 = i8::try_from(st.qp_y.clamp(-128, 127)).unwrap_or(26);
    for by in (y0..y0 + cb_size).step_by(4) {
        for bx in (x0..x0 + cb_size).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                pic.deblock[idx].qp_y = qp_i8;
                if transquant_bypass {
                    pic.deblock[idx].set(DBF_NO_LOOP_FILTER);
                }
            }
        }
    }
    st.qp_y_prev = st.qp_y;
    Ok(())
}

fn wrap_mv(mvp: Mv, mvd: Mv) -> Mv {
    let wrap = |v: i32| -> i32 { ((v.wrapping_add(32768)) & 0xFFFF) - 32768 };
    Mv {
        x: wrap(mvp.x.wrapping_add(mvd.x)),
        y: wrap(mvp.y.wrapping_add(mvd.y)),
    }
}

fn decode_merge_idx(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    max_num_merge_cand: u8,
) -> DecodeResult<usize> {
    if max_num_merge_cand <= 1 {
        return Ok(0);
    }
    if cabac.decode_bin(&mut ctxs.models[ctx::MERGE_IDX])? == 0 {
        return Ok(0);
    }
    let rem = cabac.decode_tu_bypass(u32::from(max_num_merge_cand - 2))?;
    Ok(1 + usize::try_from(rem).unwrap_or(0))
}

fn decode_ref_idx(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    num_active: u8,
) -> DecodeResult<usize> {
    if num_active <= 1 {
        return Ok(0);
    }
    let max_idx = usize::from(num_active - 1);
    let mut val = 0_usize;
    while val < max_idx {
        let bit = if val < 2 {
            cabac.decode_bin(&mut ctxs.models[ctx::REF_IDX + val])?
        } else {
            cabac.decode_bypass()?
        };
        if bit == 0 {
            break;
        }
        val += 1;
    }
    Ok(val)
}

#[allow(clippy::too_many_arguments)]
fn stamp_inter_pu(
    pic: &mut Picture,
    cu_depth: &mut [u8],
    skip_grid: &mut [bool],
    st: &SliceDecodeState,
    cu_left: usize,
    cu_top: usize,
    xp: usize,
    yp: usize,
    pw: usize,
    ph: usize,
    cqt_depth: u8,
    mf: MvField,
    is_skip: bool,
    transquant_bypass: bool,
) {
    let qp_i8 = i8::try_from(st.qp_y.clamp(-128, 127)).unwrap_or(26);
    for by in (yp..yp + ph).step_by(4) {
        for bx in (xp..xp + pw).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                pic.pred_mode[idx] = BlockPredMode::Inter;
                pic.mv_field[idx] = mf;
                pic.deblock[idx].slice_addr = st.slice_id;
                pic.deblock[idx].tile_id = st.tile_id;
                pic.deblock[idx].qp_y = qp_i8;
                pic.deblock[idx].set(DBF_DECODED | DBF_MODE_VALID);
                if transquant_bypass {
                    pic.deblock[idx].set(DBF_NO_LOOP_FILTER);
                }
                if bx == xp {
                    pic.deblock[idx].set(DBF_VERT_PU_EDGE);
                }
                if by == yp {
                    pic.deblock[idx].set(DBF_HORIZ_PU_EDGE);
                }
                // Per §8.7.2.3, every CU boundary is also a TU edge even when
                // rqt_root_cbf == 0 / cu_skip_flag == 1 skips transform_tree.
                if bx == cu_left {
                    pic.deblock[idx].set(DBF_VERT_TU_EDGE);
                }
                if by == cu_top {
                    pic.deblock[idx].set(DBF_HORIZ_TU_EDGE);
                }
                cu_depth[idx] = cqt_depth;
                skip_grid[idx] = is_skip;
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single §7.3.8.5 intra CU decode sequence"
)]
fn decode_intra_cu(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    pps: &Pps,
    default_scaling: &ScalingLists,
    pic: &mut Picture,
    cu_depth: &mut [u8],
    skip_grid: &mut [bool],
    st: &mut SliceDecodeState,
    x0: usize,
    y0: usize,
    log2_cb_size: u8,
    cqt_depth: u8,
    transquant_bypass: bool,
) -> DecodeResult<()> {
    let cb_size = 1_usize << log2_cb_size;
    for by in (y0..y0 + cb_size).step_by(4) {
        for bx in (x0..x0 + cb_size).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                skip_grid[idx] = false;
            }
        }
    }
    let is_nxn = if log2_cb_size == sps.log2_min_cb_size {
        cabac.decode_bin(&mut ctxs.models[ctx::PART_MODE])? == 0
    } else {
        false
    };

    let qg_log2 = sps.log2_ctb_size.saturating_sub(pps.diff_cu_qp_delta_depth);
    let at_qg_boundary =
        x0.is_multiple_of(1_usize << qg_log2) && y0.is_multiple_of(1_usize << qg_log2);
    if pps.cu_qp_delta_enabled && at_qg_boundary {
        st.qp_y = derive_qpy(st.qg_qp_y_pred, 0, sps.qp_bd_offset_y);
    }

    if !is_nxn
        && sps.pcm_enabled
        && log2_cb_size >= sps.log2_min_pcm_cb_size
        && log2_cb_size <= sps.log2_max_pcm_cb_size
    {
        let pcm_flag = cabac.decode_terminate()? != 0;
        if pcm_flag {
            st.qp_y_prev = st.qp_y;
            return decode_pcm_cu(cabac, sps, pic, cu_depth, st, x0, y0, cb_size, cqt_depth);
        }
    }

    let pb_count = if is_nxn { 4_usize } else { 1_usize };
    let pb_offset = cb_size / 2;
    let mut prev_flags = [false; 4];
    for flag in &mut prev_flags[..pb_count] {
        *flag = cabac.decode_bin(&mut ctxs.models[ctx::PREV_INTRA_LUMA_PRED_FLAG])? != 0;
    }
    let mut mpm_idxs = [0_u8; 4];
    let mut rem_modes = [0_u8; 4];
    for i in 0..pb_count {
        if prev_flags[i] {
            let v = cabac.decode_tu_bypass(2)?;
            mpm_idxs[i] = u8::try_from(v).unwrap_or(0);
        } else {
            let v = cabac.decode_bypass_bins(5)?;
            rem_modes[i] = u8::try_from(v).unwrap_or(0);
        }
    }

    // Derive IntraPredModeY for each PB and stamp metadata onto 4×4 cells so
    // later PBs inside a PART_NxN CU see earlier PBs' modes!
    let mut luma_modes = [MODE_DC; 4];
    let pb_size = if is_nxn { pb_offset } else { cb_size };
    for i in 0..pb_count {
        let px = x0 + if i & 1 != 0 { pb_offset } else { 0 };
        let py = y0 + if i & 2 != 0 { pb_offset } else { 0 };
        let mpm = derive_luma_mpm_list(pic, px, py, st.ctb_size, st.slice_id, st.tile_id);
        let mode = resolve_luma_intra_mode(mpm, prev_flags[i], mpm_idxs[i], rem_modes[i]);
        luma_modes[i] = mode;
        mark_pb_mode(pic, cu_depth, st, px, py, pb_size, cqt_depth, mode);
    }

    let chroma_syntax = if cabac.decode_bin(&mut ctxs.models[ctx::INTRA_CHROMA_PRED_MODE])? == 0 {
        4_u8
    } else {
        let v = cabac.decode_bypass_bins(2)?;
        u8::try_from(v).unwrap_or(0)
    };
    let chroma_mode = derive_chroma_intra_mode(chroma_syntax, luma_modes[0]);

    let max_trafo_depth = sps.max_transform_hierarchy_depth_intra + u8::from(is_nxn);
    let mut tu_ctx = TuDecodeCtx {
        is_intra: true,
        is_nxn,
        force_root_split: is_nxn,
        max_trafo_depth,
        transquant_bypass,
        luma_modes,
        chroma_mode,
        cu_x0: x0,
        cu_y0: y0,
        cb_size,
    };
    decode_transform_tree(
        cabac,
        ctxs,
        sps,
        pps,
        default_scaling,
        pic,
        st,
        &mut tu_ctx,
        x0,
        y0,
        x0,
        y0,
        log2_cb_size,
        0,
        0,
        true,
        true,
    )?;

    // Ensure every 4×4 cell inside the CU records final qp_y and bypass flag.
    let qp_i8 = i8::try_from(st.qp_y.clamp(-128, 127)).unwrap_or(26);
    for by in (y0..y0 + cb_size).step_by(4) {
        for bx in (x0..x0 + cb_size).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                pic.deblock[idx].qp_y = qp_i8;
                if transquant_bypass {
                    pic.deblock[idx].set(DBF_NO_LOOP_FILTER);
                }
                if bx == x0 {
                    pic.deblock[idx].set(DBF_VERT_PU_EDGE);
                }
                if by == y0 {
                    pic.deblock[idx].set(DBF_HORIZ_PU_EDGE);
                }
                if is_nxn && bx == x0 + pb_offset {
                    pic.deblock[idx].set(DBF_VERT_PU_EDGE);
                }
                if is_nxn && by == y0 + pb_offset {
                    pic.deblock[idx].set(DBF_HORIZ_PU_EDGE);
                }
            }
        }
    }
    st.qp_y_prev = st.qp_y;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mark_pb_mode(
    pic: &mut Picture,
    cu_depth: &mut [u8],
    st: &SliceDecodeState,
    px: usize,
    py: usize,
    pb_size: usize,
    cqt_depth: u8,
    mode: u8,
) {
    for by in (py..py + pb_size).step_by(4) {
        for bx in (px..px + pb_size).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                pic.pred_mode[idx] = BlockPredMode::Intra;
                pic.intra_mode_y[idx] = mode;
                pic.deblock[idx].slice_addr = st.slice_id;
                pic.deblock[idx].tile_id = st.tile_id;
                // Mark mode valid here so subsequent PBs in the same PART_NxN
                // CU can read this PB's intra mode during MPM derivation;
                // DBF_DECODED is set only once reconstructed pixels are written.
                pic.deblock[idx].set(DBF_MODE_VALID);
                cu_depth[idx] = cqt_depth;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_pcm_cu(
    cabac: &mut CabacDecoder<'_>,
    sps: &Sps,
    pic: &mut Picture,
    cu_depth: &mut [u8],
    st: &mut SliceDecodeState,
    x0: usize,
    y0: usize,
    cb_size: usize,
    cqt_depth: u8,
) -> DecodeResult<()> {
    let start_byte = cabac.align_for_pcm();
    let tail = cabac.raw_tail(start_byte);
    let y_samples = cb_size * cb_size;
    let c_side = cb_size / 2;
    let c_samples = c_side * c_side;
    let luma_bits = usize::from(sps.pcm_bit_depth_luma);
    let chroma_bits = usize::from(sps.pcm_bit_depth_chroma);
    let total_bits = y_samples * luma_bits + 2 * c_samples * chroma_bits;
    let total_bytes = total_bits.div_ceil(8);
    if tail.len() < total_bytes {
        return Err(DecodeError::Truncated("truncated pcm_sample payload"));
    }

    let mut bit_pos = 0_usize;
    let mut read_sample = |bits: usize| -> u16 {
        let mut val = 0_u16;
        for _ in 0..bits {
            let byte = tail[bit_pos / 8];
            let shift = 7 - (bit_pos % 8);
            val = (val << 1) | u16::from((byte >> shift) & 1);
            bit_pos += 1;
        }
        val
    };

    let luma_shift = sps.bit_depth_luma.saturating_sub(sps.pcm_bit_depth_luma);
    let chroma_shift = sps
        .bit_depth_chroma
        .saturating_sub(sps.pcm_bit_depth_chroma);
    for dy in 0..cb_size {
        let dst_row = (y0 + dy) * pic.planes[0].stride + x0;
        for dx in 0..cb_size {
            pic.planes[0].data[dst_row + dx] = read_sample(luma_bits) << luma_shift;
        }
    }
    let cx0 = x0 / 2;
    let cy0 = y0 / 2;
    for plane in &mut pic.planes[1..=2] {
        for dy in 0..c_side {
            let dst_row = (cy0 + dy) * plane.stride + cx0;
            for dx in 0..c_side {
                plane.data[dst_row + dx] = read_sample(chroma_bits) << chroma_shift;
            }
        }
    }

    // Mark PCM cells as decoded, intra DC mode (per §8.4.2), preserving active QpY.
    let qp_i8 = i8::try_from(st.qp_y.clamp(-128, 127)).unwrap_or(26);
    for by in (y0..y0 + cb_size).step_by(4) {
        for bx in (x0..x0 + cb_size).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                pic.pred_mode[idx] = BlockPredMode::Intra;
                pic.intra_mode_y[idx] = MODE_DC;
                pic.deblock[idx].slice_addr = st.slice_id;
                pic.deblock[idx].tile_id = st.tile_id;
                pic.deblock[idx].qp_y = qp_i8;
                pic.deblock[idx].set(DBF_DECODED | DBF_MODE_VALID);
                if bx == x0 {
                    pic.deblock[idx].set(DBF_VERT_PU_EDGE | DBF_VERT_TU_EDGE);
                }
                if by == y0 {
                    pic.deblock[idx].set(DBF_HORIZ_PU_EDGE | DBF_HORIZ_TU_EDGE);
                }
                if sps.pcm_loop_filter_disabled {
                    pic.deblock[idx].set(DBF_NO_LOOP_FILTER);
                }
                cu_depth[idx] = cqt_depth;
            }
        }
    }
    // Restart CABAC immediately after the byte-aligned PCM payload.
    cabac.restart_at(start_byte + total_bytes)
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "orthogonal §7.3.8.8 transform_tree flags"
)]
struct TuDecodeCtx {
    is_intra: bool,
    is_nxn: bool,
    force_root_split: bool,
    max_trafo_depth: u8,
    transquant_bypass: bool,
    luma_modes: [u8; 4],
    chroma_mode: u8,
    cu_x0: usize,
    cu_y0: usize,
    cb_size: usize,
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "mirrors §7.3.8.8 transform_tree recursion directly"
)]
fn decode_transform_tree(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    pps: &Pps,
    default_scaling: &ScalingLists,
    pic: &mut Picture,
    st: &mut SliceDecodeState,
    tu: &mut TuDecodeCtx,
    x0: usize,
    y0: usize,
    x_base: usize,
    y_base: usize,
    log2_n: u8,
    trafo_depth: u8,
    blk_idx: u8,
    parent_blue_coded: bool,
    parent_red_coded: bool,
) -> DecodeResult<()> {
    let split = if log2_n <= sps.log2_max_tb_size
        && log2_n > sps.log2_min_tb_size
        && trafo_depth < tu.max_trafo_depth
        && !(tu.force_root_split && trafo_depth == 0)
    {
        let inc = usize::from(5_u8.saturating_sub(log2_n));
        cabac.decode_bin(&mut ctxs.models[ctx::SPLIT_TRANSFORM_FLAG + inc])? != 0
    } else {
        log2_n > sps.log2_max_tb_size || (tu.force_root_split && trafo_depth == 0)
    };

    let mut u_coded = false;
    let mut v_coded = false;
    if log2_n > 2 {
        if trafo_depth == 0 || parent_blue_coded {
            u_coded = cabac
                .decode_bin(&mut ctxs.models[ctx::CBF_CHROMA + usize::from(trafo_depth)])?
                != 0;
        }
        if trafo_depth == 0 || parent_red_coded {
            v_coded = cabac
                .decode_bin(&mut ctxs.models[ctx::CBF_CHROMA + usize::from(trafo_depth)])?
                != 0;
        }
    } else {
        u_coded = parent_blue_coded;
        v_coded = parent_red_coded;
    }

    if split {
        let half = 1_usize << (log2_n - 1);
        for (i, (dx, dy)) in [(0, 0), (half, 0), (0, half), (half, half)]
            .into_iter()
            .enumerate()
        {
            decode_transform_tree(
                cabac,
                ctxs,
                sps,
                pps,
                default_scaling,
                pic,
                st,
                tu,
                x0 + dx,
                y0 + dy,
                x0,
                y0,
                log2_n - 1,
                trafo_depth + 1,
                u8::try_from(i).unwrap_or(0),
                u_coded,
                v_coded,
            )?;
        }
        return Ok(());
    }

    // Leaf transform_unit (§7.3.8.10, Table 9-37): for inter root TU with
    // both chroma CBFs zero, cbf_luma is inferred 1 (rqt_root_cbf was 1).
    let cbf_luma = if !tu.is_intra && trafo_depth == 0 && !u_coded && !v_coded {
        true
    } else {
        let cbf_luma_ctx = usize::from(trafo_depth == 0);
        cabac.decode_bin(&mut ctxs.models[ctx::CBF_LUMA + cbf_luma_ctx])? != 0
    };

    let has_chroma = (log2_n > 2) || (blk_idx == 3);
    // Per §7.3.8.10 transform_unit, delta_qp checks cbf_luma || cbf_cb || cbf_cr
    // using the parent chroma CBF even for 4×4 luma TBs at blk_idx < 3.
    let any_coded = cbf_luma || u_coded || v_coded;
    if any_coded && pps.cu_qp_delta_enabled && !st.is_cu_qp_delta_coded {
        let abs = decode_cu_qp_delta_abs(cabac, ctxs)?;
        let val = if abs == 0 {
            0_i32
        } else {
            let sign = cabac.decode_bypass()?;
            if sign != 0 { -abs } else { abs }
        };
        st.is_cu_qp_delta_coded = true;
        st.cu_qp_delta_val = val;
        st.qp_y = derive_qpy(st.qg_qp_y_pred, val, sps.qp_bd_offset_y);
    }

    // Resolve intra mode for this TU: PART_NxN splits 4 quadrants; PART_2Nx2N shares mode 0.
    let luma_mode = if tu.is_nxn {
        let qx = usize::from(x0 >= tu.cu_x0 + tu.cb_size / 2);
        let qy = usize::from(y0 >= tu.cu_y0 + tu.cb_size / 2);
        tu.luma_modes[qy * 2 + qx]
    } else {
        tu.luma_modes[0]
    };

    // Reconstruct luma TB.
    let n_luma = 1_usize << log2_n;
    let mut pred_buf = [0_u16; 1024];
    let mut recon_buf = [0_u16; 1024];
    let mut coeff_buf = [0_i32; 1024];

    if tu.is_intra {
        let luma_ref_ctx = IntraRefCtx {
            x0,
            y0,
            n_tbs: n_luma,
            c_idx: 0,
            bit_depth: sps.bit_depth_luma,
            slice_id: st.slice_id,
            tile_id: st.tile_id,
            constrained_intra_pred: pps.constrained_intra_pred,
            strong_intra_smoothing: sps.strong_intra_smoothing_enabled,
            intra_smoothing_disabled: sps.rext.intra_smoothing_disabled,
        };
        predict_intra_block(
            pic,
            luma_ref_ctx,
            luma_mode,
            &mut pred_buf[..n_luma * n_luma],
        );
    } else if cbf_luma {
        read_block_from_plane(pic, 0, x0, y0, n_luma, &mut pred_buf[..n_luma * n_luma]);
    }
    if cbf_luma {
        let tskip = decode_residual_coding(
            cabac,
            ctxs,
            sps,
            pps,
            ResidualCtx {
                log2_n,
                c_idx: 0,
                is_intra: tu.is_intra,
                intra_mode: luma_mode,
                transquant_bypass: tu.transquant_bypass,
            },
            &mut coeff_buf,
        )?;
        reconstruct_tb(
            sps,
            pps,
            default_scaling,
            TransformCtx {
                log2_n,
                c_idx: 0,
                is_intra: tu.is_intra,
                bit_depth: sps.bit_depth_luma,
                qp_prime: st.qp_y + sps.qp_bd_offset_y,
                transquant_bypass: tu.transquant_bypass,
                transform_skip: tskip,
            },
            &coeff_buf[..n_luma * n_luma],
            &pred_buf[..n_luma * n_luma],
            &mut recon_buf[..n_luma * n_luma],
        );
        write_block_to_plane(pic, 0, x0, y0, n_luma, &recon_buf[..n_luma * n_luma]);
    } else if tu.is_intra {
        write_block_to_plane(pic, 0, x0, y0, n_luma, &pred_buf[..n_luma * n_luma]);
    }

    // Stamp TU edges and non-zero flag onto 4×4 grid.
    for by in (y0..y0 + n_luma).step_by(4) {
        for bx in (x0..x0 + n_luma).step_by(4) {
            if let Some(idx) = pic.grid4_idx(bx, by) {
                pic.deblock[idx].set(DBF_DECODED);
                if cbf_luma {
                    pic.deblock[idx].set(DBF_NON_ZERO_LUMA);
                }
                if bx == x0 {
                    pic.deblock[idx].set(DBF_VERT_TU_EDGE);
                }
                if by == y0 {
                    pic.deblock[idx].set(DBF_HORIZ_TU_EDGE);
                }
            }
        }
    }

    // Reconstruct chroma TBs (for 4×4 luma TUs, chroma stays 4×4 at blk_idx == 3).
    if has_chroma {
        let log2_c = if log2_n > 2 { log2_n - 1 } else { 2 };
        let n_c = 1_usize << log2_c;
        let cx0 = if log2_n > 2 { x0 / 2 } else { x_base / 2 };
        let cy0 = if log2_n > 2 { y0 / 2 } else { y_base / 2 };
        let chroma_specs = [
            (
                1_usize,
                u_coded,
                derive_qp_chroma_prime(
                    st.qp_y,
                    pps.cb_qp_offset,
                    st.cb_qp_offset,
                    0,
                    sps.qp_bd_offset_c,
                ),
            ),
            (
                2_usize,
                v_coded,
                derive_qp_chroma_prime(
                    st.qp_y,
                    pps.cr_qp_offset,
                    st.cr_qp_offset,
                    0,
                    sps.qp_bd_offset_c,
                ),
            ),
        ];
        for (c_idx, cbf, qp_prime) in chroma_specs {
            if tu.is_intra {
                let ref_ctx = IntraRefCtx {
                    x0: cx0,
                    y0: cy0,
                    n_tbs: n_c,
                    c_idx,
                    bit_depth: sps.bit_depth_chroma,
                    slice_id: st.slice_id,
                    tile_id: st.tile_id,
                    constrained_intra_pred: pps.constrained_intra_pred,
                    strong_intra_smoothing: sps.strong_intra_smoothing_enabled,
                    intra_smoothing_disabled: sps.rext.intra_smoothing_disabled,
                };
                predict_intra_block(pic, ref_ctx, tu.chroma_mode, &mut pred_buf[..n_c * n_c]);
            } else if cbf {
                read_block_from_plane(pic, c_idx, cx0, cy0, n_c, &mut pred_buf[..n_c * n_c]);
            }
            if cbf {
                let tskip = decode_residual_coding(
                    cabac,
                    ctxs,
                    sps,
                    pps,
                    ResidualCtx {
                        log2_n: log2_c,
                        c_idx,
                        is_intra: tu.is_intra,
                        intra_mode: tu.chroma_mode,
                        transquant_bypass: tu.transquant_bypass,
                    },
                    &mut coeff_buf,
                )?;
                reconstruct_tb(
                    sps,
                    pps,
                    default_scaling,
                    TransformCtx {
                        log2_n: log2_c,
                        c_idx,
                        is_intra: tu.is_intra,
                        bit_depth: sps.bit_depth_chroma,
                        qp_prime,
                        transquant_bypass: tu.transquant_bypass,
                        transform_skip: tskip,
                    },
                    &coeff_buf[..n_c * n_c],
                    &pred_buf[..n_c * n_c],
                    &mut recon_buf[..n_c * n_c],
                );
                write_block_to_plane(pic, c_idx, cx0, cy0, n_c, &recon_buf[..n_c * n_c]);
            } else if tu.is_intra {
                write_block_to_plane(pic, c_idx, cx0, cy0, n_c, &pred_buf[..n_c * n_c]);
            }
        }
    }
    Ok(())
}

fn read_block_from_plane(
    pic: &Picture,
    c_idx: usize,
    x0: usize,
    y0: usize,
    size: usize,
    dst: &mut [u16],
) {
    let plane = &pic.planes[c_idx];
    for y in 0..size {
        let sy = y0 + y;
        if sy >= plane.height {
            break;
        }
        let max_w = plane.width.saturating_sub(x0).min(size);
        let src_off = sy * plane.stride + x0;
        let dst_off = y * size;
        dst[dst_off..dst_off + max_w].copy_from_slice(&plane.data[src_off..src_off + max_w]);
    }
}

fn write_block_to_plane(
    pic: &mut Picture,
    c_idx: usize,
    x0: usize,
    y0: usize,
    size: usize,
    src: &[u16],
) {
    let plane = &mut pic.planes[c_idx];
    for y in 0..size {
        let dy = y0 + y;
        if dy >= plane.height {
            break;
        }
        let max_w = plane.width.saturating_sub(x0).min(size);
        let dst_off = dy * plane.stride + x0;
        let src_off = y * size;
        plane.data[dst_off..dst_off + max_w].copy_from_slice(&src[src_off..src_off + max_w]);
    }
}

fn decode_cu_qp_delta_abs(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
) -> DecodeResult<i32> {
    let mut prefix = 0_i32;
    while prefix < 5 {
        let inc = usize::from(prefix > 0);
        if cabac.decode_bin(&mut ctxs.models[ctx::CU_QP_DELTA_ABS + inc])? == 0 {
            return Ok(prefix);
        }
        prefix += 1;
    }
    // Exp-Golomb order 0 suffix for values >= 5 (§9.3.3.10).
    let mut k = 0_u32;
    while cabac.decode_bypass()? != 0 {
        k += 1;
        if k > MAX_QP_DELTA_K {
            return Err(DecodeError::Invalid("cu_qp_delta_abs overflow"));
        }
    }
    let suffix = cabac.decode_bypass_bins(k)?;
    let add = ((1_i32 << k) - 1)
        .checked_add(i32::try_from(suffix).unwrap_or(0))
        .ok_or(DecodeError::Overflow("cu_qp_delta_abs"))?;
    prefix
        .checked_add(add)
        .ok_or(DecodeError::Overflow("cu_qp_delta_abs"))
}

fn predict_qpy(pic: &Picture, x_qg: usize, y_qg: usize, ctb_size: usize, qp_y_prev: i32) -> i32 {
    let qp_a = if x_qg > 0 && !x_qg.is_multiple_of(ctb_size) {
        pic.grid4_idx(x_qg - 1, y_qg)
            .map_or(qp_y_prev, |idx| i32::from(pic.deblock[idx].qp_y))
    } else {
        qp_y_prev
    };
    let qp_b = if y_qg > 0 && !y_qg.is_multiple_of(ctb_size) {
        pic.grid4_idx(x_qg, y_qg - 1)
            .map_or(qp_y_prev, |idx| i32::from(pic.deblock[idx].qp_y))
    } else {
        qp_y_prev
    };
    (qp_a + qp_b + 1) >> 1
}

#[cfg(test)]
mod tests {
    use super::{Decoder, EntryPointCursor, validate_slice_supported};
    use crate::dec::DecodeError;
    use crate::dec::slice::SliceHeader;
    use crate::nal::annex_b_nalus;

    #[test]
    fn rejects_cu_chroma_qp_offset_slices() {
        let sh = SliceHeader {
            cu_chroma_qp_offset_enabled: true,
            ..SliceHeader::default()
        };
        assert!(matches!(
            validate_slice_supported(&sh),
            Err(DecodeError::Unsupported(_))
        ));
    }

    #[test]
    fn entry_point_offsets_skip_emulation_prevention_bytes() -> crate::dec::DecodeResult<()> {
        // Header: 00 00 03 01 (RBSP len 3: 00 00 01), then
        // substream 0 (raw len 5): 00 00 03 02 aa (RBSP len 4: 00 00 02 aa), then
        // substream 1 (raw len 4): 00 00 03 00 (RBSP len 3: 00 00 00).
        let raw = [
            0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x02, 0xaa, 0x00, 0x00, 0x03, 0x00,
        ];
        let mut cursor = EntryPointCursor::new(&raw, 3)?;
        assert_eq!(cursor.advance(5), Ok(4));
        assert_eq!(cursor.advance(4), Ok(7));
        Ok(())
    }

    #[test]
    fn flush_latches_truncation_for_unfinished_multislice_picture() {
        let wpp = include_bytes!("../../tests/fixtures/fc_h265_i8_128x128_slices_wpp.h265");
        let nalus = annex_b_nalus(wpp);
        let mut partial = Vec::new();
        // Keep VPS/SPS/PPS and only the first VCL slice segment.
        let mut vcl_seen = 0_usize;
        for nalu in nalus {
            let nal_type = (nalu[0] >> 1) & 0x3F;
            if nal_type < 32 {
                if vcl_seen > 0 {
                    break;
                }
                vcl_seen += 1;
            }
            partial.extend_from_slice(&[0, 0, 0, 1]);
            partial.extend_from_slice(nalu);
        }
        let mut dec = Decoder::new();
        assert!(dec.push_annexb(&partial, Some(0)).is_ok());
        assert!(dec.has_unfinished_picture());
        dec.flush();
        assert!(!dec.has_unfinished_picture());
        assert!(matches!(dec.next_frame(), Err(DecodeError::Truncated(_))));
    }
}
