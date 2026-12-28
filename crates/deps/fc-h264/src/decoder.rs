//! H.264 decoder core: Annex-B/AVCC input handling, parameter sets, slice
//! headers, picture assembly, DPB management (spec §7.3/§8.2/§8.4).

use crate::DecodeError;
use crate::YuvFrame;
use crate::bitstream::{BitReader, rbsp_from_nal, split_annex_b};
use crate::cavlc_dec::{CavlcSliceState, decode_mb_cavlc};
use crate::mb::{MbState, SliceCtx, SliceKind};
use crate::params::{PicParams, SeqParams};
use crate::pic::{Picture, PocState, RefEntry, default_ref_lists};

type Res<T> = Result<T, DecodeError>;

#[derive(Debug, Clone)]
struct SliceHeader {
    first_mb: u32,
    kind: SliceKind,
    pps_id: u32,
    frame_num: u32,
    idr: bool,
    nal_ref_idc: u32,
    direct_spatial: bool,
    num_ref_l0_override: Option<u32>,
    num_ref_l1_override: Option<u32>,
    modifications_l0: Vec<(u32, u32)>,
    modifications_l1: Vec<(u32, u32)>,
    /// `dec_ref_pic_marking`
    marking: Marking,
    cabac_init_idc: u32,
    slice_qp_delta: i32,
    /// Raw `disable_deblocking_filter_idc` (0 = filter across slice
    /// boundaries, 1 = disabled, 2 = disabled across slice boundaries).
    deblocking_idc: u32,
    redundant_pic_cnt: u32,
    /// `delta_pic_order_cnt_bottom` (0 when not signalled).
    poc_bottom_delta: i32,
    /// Frame POC: field minimum of top/bottom POCs (spec §8.2.1) used
    /// for reference-list ordering and DPB storage.
    frame_poc: i32,
    alpha_offset: i32,
    beta_offset: i32,
    weight_table0: Vec<crate::mb::WeightSet>,
    weight_table1: Vec<crate::mb::WeightSet>,
    poc: i32,
}

#[derive(Debug, Clone, Default)]
struct Marking {
    adaptive: bool,
    commands: Vec<(u32, u32, u32)>,
    no_output_prior: bool,
    long_term_ref_flag: bool,
}

/// Streaming H.264 decoder. Feed one access unit (Annex-B bytes, as
/// produced from AVCC by the caller) per `decode` call; a frame is
/// returned in decode order when its picture completes.
#[derive(Default)]
pub struct Decoder {
    sps_list: Vec<Option<SeqParams>>,
    pps_list: Vec<Option<PicParams>>,
    pps_sps: Vec<Option<usize>>,
    dpb: Vec<Picture>,
    poc_state: PocState,
    cur: Option<CurPicture>,
    cur_state: Option<MbState>,
    slice_counter: u32,
    /// Completed pictures not yet handed to the caller (more than one
    /// picture can complete inside a single `decode` call).
    frame_queue: std::collections::VecDeque<YuvFrame>,
    /// Caller-imposed peak-memory budget in bytes (0 = crate default
    /// per-picture geometry cap only, no aggregate charging).
    memory_budget_bytes: u64,
    /// POC of the most recently finished picture (not parser state,
    /// which may already have advanced to the next picture).
    last_finished_poc: i32,
    /// Running total of plane capacities held in `frame_queue`
    /// (maintained at enqueue/dequeue; admission must not rescan).
    queued_bytes: u64,
    /// Set when a discarded picture already restored its pre-picture
    /// POC snapshot (the per-call wrapper must not overwrite it with
    /// the-call-local snapshot, which includes this picture's commit).
    poc_restored: bool,
}

struct CurPicture {
    pic: Picture,
    frame_num: u32,
    poc: i32,
    idr: bool,
    slices: u32,
    mb_decoded: u32,
    header: SliceHeader,
    /// Parameter sets snapshot at the first slice: mid-picture SPS/PPS
    /// replacement must not change the geometry of the picture in progress.
    sps: SeqParams,
    pps: PicParams,
    /// Per-MB coverage flags: completion counts unique covered
    /// macroblocks, and overlapping slices are rejected.
    coverage: Vec<bool>,
    /// POC state from before this picture's first slice (restored when
    /// the picture is discarded after a slice error, so replacement
    /// pictures re-derive from the pre-picture state).
    poc_before: PocState,
}

impl Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a peak-memory budget (bytes) charged at picture creation:
    /// a per-sample working-set model for the incoming picture plus
    /// the actual retained DPB and queued-frame capacities.
    /// `0` restores the crate default (per-picture geometry cap only).
    pub fn set_memory_budget_bytes(&mut self, budget: u64) {
        self.memory_budget_bytes = budget;
    }

    /// POC of the most recently completed picture (for caller reordering).
    #[must_use]
    pub fn last_poc(&self) -> i32 {
        self.last_finished_poc
    }

    /// Whether a picture is still in progress (started but not completed).
    /// Callers draining at end-of-stream can treat a still-open picture
    /// as a truncated stream instead of silently dropping it.
    #[must_use]
    pub fn has_unfinished_picture(&self) -> bool {
        self.cur.is_some()
    }

    /// Actual retained DPB allocations (planes + motion fields).
    fn dpb_retained_bytes(&self) -> u64 {
        self.dpb
            .iter()
            .map(|p| {
                (p.y.capacity()
                    + p.u.capacity()
                    + p.v.capacity()
                    + p.mv_l0.capacity() * 8
                    + p.mv_l1.capacity() * 8
                    + p.ref_poc_blk_l0.capacity() * 4
                    + p.ref_poc_blk_l1.capacity() * 4
                    + p.ref_pocs_l0.capacity() * 4
                    + p.ref_pocs_l1.capacity() * 4
                    + p.ref_l0.capacity()
                    + p.ref_l1.capacity()
                    + p.mb_is_intra.capacity()) as u64
            })
            .sum()
    }

    fn enqueue_frame(&mut self, frame: YuvFrame) {
        self.queued_bytes = self.queued_bytes.saturating_add(frame_plane_bytes(&frame));
        self.frame_queue.push_back(frame);
    }

    /// Decode one access unit; returns the frame if a picture completed.
    ///
    /// # Errors
    /// Returns a [`DecodeError`] when the bitstream is truncated, misses a
    /// required parameter set, uses an unsupported feature, or violates a
    /// bitstream invariant.
    pub fn decode(&mut self, annex_b: &[u8]) -> Res<Option<YuvFrame>> {
        for nal in split_annex_b(annex_b)? {
            if let Some(frame) = self.decode_nal(nal.header, nal.payload)? {
                self.enqueue_frame(frame);
            }
        }
        let out = self.frame_queue.pop_front();
        if let Some(frame) = &out {
            self.queued_bytes = self.queued_bytes.saturating_sub(frame_plane_bytes(frame));
        }
        Ok(out)
    }

    fn decode_nal(&mut self, header: u8, payload: &[u8]) -> Res<Option<YuvFrame>> {
        let kind = u32::from(header & 0x1F);
        let nal_ref_idc = u32::from((header >> 5) & 0x3);
        match kind {
            7 => {
                let rbsp = rbsp_from_nal(payload)?;
                let mut r = BitReader::new(&rbsp);
                let sps = SeqParams::parse(&mut r)?;
                let id = sps.sps_id as usize;
                if id >= self.sps_list.len() {
                    self.sps_list.resize_with(id + 1, || None);
                }
                self.sps_list[id] = Some(sps);
                Ok(None)
            }
            8 => {
                let rbsp = rbsp_from_nal(payload)?;
                let mut r = BitReader::new(&rbsp);
                // Peek ids to locate the SPS first.
                let mut probe = BitReader::new(&rbsp);
                let _pps_id = probe.ue()?;
                let sps_id = probe.ue()? as usize;
                let sps = self
                    .sps_list
                    .get(sps_id)
                    .and_then(Option::as_ref)
                    .ok_or(DecodeError::MissingParameterSet)?
                    .clone();
                let pps = PicParams::parse(&mut r, &sps)?;
                let id = pps.pps_id as usize;
                if id >= self.pps_list.len() {
                    self.pps_list.resize_with(id + 1, || None);
                    self.pps_sps.resize_with(id + 1, || None);
                }
                self.pps_list[id] = Some(pps);
                self.pps_sps[id] = Some(sps_id);
                Ok(None)
            }
            // AUD
            // SEI ignored
            1 | 5 => self.decode_slice(kind == 5, nal_ref_idc, payload),
            _ => Ok(None),
        }
    }

    /// Continuation slices must describe the same geometry as the
    /// picture already in progress (snapshot taken at its first slice).
    fn check_continuation_geometry(&self, header: &SliceHeader) -> Res<()> {
        let (_pps_now, sps_now) = self.lookup_pps_sps(header.pps_id)?;
        let cur = self
            .cur
            .as_ref()
            .ok_or(DecodeError::Invalid("no picture"))?;
        if sps_now.mb_width != cur.sps.mb_width
            || sps_now.mb_height != cur.sps.mb_height
            || sps_now.width != cur.sps.width
            || sps_now.height != cur.sps.height
            || sps_now.crop_left != cur.sps.crop_left
            || sps_now.crop_right != cur.sps.crop_right
            || sps_now.crop_top != cur.sps.crop_top
            || sps_now.crop_bottom != cur.sps.crop_bottom
        {
            return Err(DecodeError::Invalid("parameter sets changed mid-picture"));
        }
        Ok(())
    }

    fn decode_slice(
        &mut self,
        idr: bool,
        nal_ref_idc: u32,
        payload: &[u8],
    ) -> Res<Option<YuvFrame>> {
        // Snapshot POC state so ANY failed slice rolls back the commit
        // made during header parsing (replacement pictures re-derive
        // from the pre-picture state; completed references/queued
        // frames are preserved). Whole-picture discards restore the
        // older per-picture snapshot instead (see decode_slice_inner).
        let poc_before = self.poc_state.clone();
        self.poc_restored = false;
        match self.decode_slice_inner(idr, nal_ref_idc, payload, &poc_before) {
            Ok(frame) => Ok(frame),
            Err(err) => {
                if !self.poc_restored {
                    self.poc_state = poc_before;
                }
                Err(err)
            }
        }
    }

    fn decode_slice_inner(
        &mut self,
        idr: bool,
        nal_ref_idc: u32,
        payload: &[u8],
        poc_before: &PocState,
    ) -> Res<Option<YuvFrame>> {
        let rbsp = rbsp_from_nal(payload)?;
        let mut r = BitReader::new(&rbsp);
        let header = self.parse_slice_header(&mut r, idr, nal_ref_idc, &rbsp)?;
        if header.redundant_pic_cnt > 0 {
            // Redundant slices repeat primary macroblocks; the primary
            // slices carry the picture (and its MB count/bookkeeping).
            return Ok(None);
        }
        // Picture boundary: new picture if key differs from current.
        let boundary = match &self.cur {
            None => false,
            Some(cur) => {
                header.first_mb == 0
                    && (cur.frame_num != header.frame_num
                        || cur.poc != header.poc
                        || cur.idr != header.idr)
            }
        };
        if boundary {
            // A replaced picture must be complete; never emit a partial
            // picture (undecoded macroblocks) as a normal frame.
            if let Some(cur) = &self.cur {
                let mb_total = u64::from(cur.sps.mb_width) * u64::from(cur.sps.mb_height);
                if u64::from(cur.mb_decoded) < mb_total {
                    return Err(DecodeError::Invalid("incomplete picture at boundary"));
                }
            }
            if let Some(flushed) = self.finish_picture()? {
                self.enqueue_frame(flushed);
            }
        }
        if self.cur.is_none() {
            // Access the SPS for geometry via pps_sps.
            let (pps_snap, sps_snap) = self.lookup_pps_sps(header.pps_id)?;
            if !sps_snap.frame_mbs_only && sps_snap.mb_adaptive_frame_field {
                return Err(DecodeError::Unsupported("MBAFF"));
            }
            let coded_w = sps_snap.mb_width as usize * 16;
            let coded_h = sps_snap.mb_height as usize * 16;
            let coded_samples = (coded_w as u64).saturating_mul(coded_h as u64);
            if self.memory_budget_bytes == 0 {
                // Default: per-picture geometry cap only (no aggregate
                // charging) — the pre-existing advertised behaviour.
                if coded_samples > crate::params::MAX_PICTURE_SAMPLES as u64 {
                    return Err(DecodeError::Invalid("coded picture exceeds limit"));
                }
            } else {
                // Peak working set model (bytes/sample): current planes
                // + filtered clone + cropped output + MB state ≈ 10,
                // plus ≈4 per retained reference (planes + motion
                // fields). Rejected before any allocation at this size.
                // Incoming working set ≈10 B/sample (planes + filtered
                // clone + MB state + cropped output); retained DPB and
                // queued pictures are charged at their actual current
                // capacities (DPB can exceed max_num_ref_frames under
                // adaptive marking, up to the hard ceiling).
                let dpb_bytes = self.dpb_retained_bytes();
                let charge = coded_samples
                    .saturating_mul(10)
                    .saturating_add(dpb_bytes)
                    .saturating_add(self.queued_bytes);
                if charge > self.memory_budget_bytes {
                    return Err(DecodeError::Invalid("coded picture exceeds limit"));
                }
            }
            let pic = Picture::new(coded_w, coded_h)?;
            let st = MbState::new(sps_snap.mb_width as usize, sps_snap.mb_height as usize)?;
            let mb_total = (sps_snap.mb_width as usize)
                .checked_mul(sps_snap.mb_height as usize)
                .ok_or(DecodeError::Invalid("mb count"))?;
            let mut coverage: Vec<bool> = Vec::new();
            coverage
                .try_reserve_exact(mb_total)
                .map_err(|_| DecodeError::Invalid("allocation"))?;
            coverage.resize(mb_total, false);
            self.cur = Some(CurPicture {
                pic,
                frame_num: header.frame_num,
                poc: header.poc,
                idr: header.idr,
                slices: 0,
                mb_decoded: 0,
                header: header.clone(),
                sps: sps_snap,
                pps: pps_snap,
                coverage,
                poc_before: poc_before.clone(),
            });
            self.cur_state = Some(st);
        } else {
            self.check_continuation_geometry(&header)?;
        }
        // On slice error, discard the partial picture so coverage and
        // completion bookkeeping stay consistent for any caller that
        // keeps using this decoder after an Err.
        let frame = match self.decode_slice_data(&mut r, &header) {
            Ok(frame) => frame,
            Err(err) => {
                // Discard the partial picture and restore the POC state
                // from before its first slice (not this call's snapshot,
                // which already includes the first slice's commit).
                if let Some(cur) = self.cur.take() {
                    self.poc_state = cur.poc_before;
                    self.poc_restored = true;
                }
                self.cur_state = None;
                return Err(err);
            }
        };
        Ok(frame)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
    )]
    fn parse_slice_header(
        &mut self,
        r: &mut BitReader<'_>,
        idr: bool,
        nal_ref_idc: u32,
        _rbsp: &[u8],
    ) -> Res<SliceHeader> {
        let first_mb = r.ue()?;
        let slice_type_raw = r.ue()?;
        if slice_type_raw > 9 {
            return Err(DecodeError::Invalid("slice_type"));
        }
        let pps_id = r.ue()?;
        let (pps, sps) = self.lookup_pps_sps(pps_id)?;
        let kind = SliceKind::from_raw(slice_type_raw);
        if matches!(kind, SliceKind::Sp | SliceKind::Si) {
            return Err(DecodeError::Unsupported("SP/SI slices"));
        }
        let frame_num = r.read_bits(sps.log2_max_frame_num)?;
        let mut field_pic = false;
        if !sps.frame_mbs_only {
            field_pic = r.read_bit()? == 1;
            if field_pic {
                let _bottom = r.read_bit()?;
                return Err(DecodeError::Unsupported("field pictures"));
            }
        }
        let _ = field_pic;
        if idr {
            let _idr_pic_id = r.ue()?;
        }
        let mut poc_lsb = 0_u32;
        let mut delta_poc_bottom = 0_i32;
        let mut delta_poc0 = 0_i32;
        match sps.poc_type {
            0 => {
                poc_lsb = r.read_bits(sps.log2_max_poc_lsb)?;
                if pps.bottom_field_poc_present {
                    delta_poc_bottom = r.se()?;
                }
            }
            1 if !sps.delta_pic_order_always_zero => {
                delta_poc0 = r.se()?;
                if pps.bottom_field_poc_present {
                    delta_poc_bottom = r.se()?;
                }
            }
            _ => {}
        }
        let mut redundant_pic_cnt = 0_u32;
        if pps.redundant_pic_cnt_present {
            redundant_pic_cnt = r.ue()?;
        }
        let mut direct_spatial = false;
        if kind == SliceKind::B {
            direct_spatial = r.read_bit()? == 1;
        }
        let (mut num_l0_ovr, mut num_l1_ovr) = (None, None);
        if matches!(kind, SliceKind::P | SliceKind::B) && r.read_bit()? == 1 {
            let n0 = r.ue()?.saturating_add(1);
            if n0 > 32 {
                return Err(DecodeError::Invalid("num_ref_idx_l0_override"));
            }
            num_l0_ovr = Some(n0);
            if kind == SliceKind::B {
                let n1 = r.ue()?.saturating_add(1);
                if n1 > 32 {
                    return Err(DecodeError::Invalid("num_ref_idx_l1_override"));
                }
                num_l1_ovr = Some(n1);
            }
        }
        // Reference picture list modification.
        let mut mods0: Vec<(u32, u32)> = Vec::new();
        let mut mods1: Vec<(u32, u32)> = Vec::new();
        if kind == SliceKind::P || kind == SliceKind::B {
            if r.read_bit()? == 1 {
                loop {
                    let idc = r.ue()?;
                    match idc {
                        0..=2 => {
                            let v = r.ue()?;
                            if idc <= 1 && v >= (1_u32 << sps.log2_max_frame_num) {
                                return Err(DecodeError::Invalid("modification value"));
                            }
                            mods0.push((idc, v));
                            if mods0.len() > 32 {
                                return Err(DecodeError::Invalid("modifications_l0"));
                            }
                        }
                        _ => break,
                    }
                }
            }
            if kind == SliceKind::B && r.read_bit()? == 1 {
                loop {
                    let idc = r.ue()?;
                    match idc {
                        0..=2 => {
                            let v = r.ue()?;
                            if idc <= 1 && v >= (1_u32 << sps.log2_max_frame_num) {
                                return Err(DecodeError::Invalid("modification value"));
                            }
                            mods1.push((idc, v));
                            if mods1.len() > 32 {
                                return Err(DecodeError::Invalid("modifications_l1"));
                            }
                        }
                        _ => break,
                    }
                }
            }
        }
        // Weighted prediction table.
        let (wt0, wt1) = if (kind == SliceKind::P && pps.weighted_pred)
            || (kind == SliceKind::B && pps.weighted_bipred_idc == 1)
        {
            let luma_log2wd = r.ue()?;
            let chroma_log2wd = r.ue()?;
            if luma_log2wd > 7 || chroma_log2wd > 7 {
                return Err(DecodeError::Invalid("log2_weight_denom"));
            }
            let n0 = num_l0_ovr.unwrap_or(pps.num_ref_l0_default) as usize;
            let mut t0 = Vec::new();
            for _ in 0..n0 {
                t0.push(read_weight_set(r, luma_log2wd, chroma_log2wd, true)?);
            }
            let t1 = if kind == SliceKind::B {
                let n1 = num_l1_ovr.unwrap_or(pps.num_ref_l1_default) as usize;
                let mut v = Vec::new();
                for _ in 0..n1 {
                    v.push(read_weight_set(r, luma_log2wd, chroma_log2wd, true)?);
                }
                v
            } else {
                Vec::new()
            };
            (t0, t1)
        } else {
            (Vec::new(), Vec::new())
        };
        // dec_ref_pic_marking.
        let mut marking = Marking::default();
        if nal_ref_idc != 0 {
            if idr {
                marking.no_output_prior = r.read_bit()? == 1;
                marking.long_term_ref_flag = r.read_bit()? == 1;
            } else if r.read_bit()? == 1 {
                marking.adaptive = true;
                loop {
                    // Spec §7.3.3.3: op 0 ends the loop; op 5 (Reset) carries
                    // no args and the loop continues.
                    let op = r.ue()?;
                    match op {
                        0 => break,
                        1 | 2 | 6 | 4 => {
                            let a = r.ue()?;
                            marking.commands.push((op, a, 0));
                        }
                        3 => {
                            let a = r.ue()?;
                            let b = r.ue()?;
                            marking.commands.push((op, a, b));
                        }
                        5 => marking.commands.push((op, 0, 0)),
                        _ => return Err(DecodeError::Invalid("mmco op")),
                    }
                    if marking.commands.len() > 128 {
                        return Err(DecodeError::Invalid("mmco runaway"));
                    }
                }
            }
        }
        let mut cabac_init_idc = 0_u32;
        if pps.entropy_cabac && !matches!(kind, SliceKind::I) {
            cabac_init_idc = r.ue()?;
            if cabac_init_idc > 2 {
                return Err(DecodeError::Invalid("cabac_init_idc"));
            }
        }
        let slice_qp_delta = r.se()?;
        // Validate the resulting SliceQPY (spec §7.4.3): the legal delta
        // range depends on pic_init_qp, so a fixed delta range is wrong.
        let slice_qpy = pps.pic_init_qp.saturating_add(slice_qp_delta);
        if !(0..=51).contains(&slice_qpy) {
            return Err(DecodeError::Invalid("slice_qp"));
        }
        let mut deblocking_idc = 0_u32;
        let (mut alpha_off, mut beta_off) = (0_i32, 0_i32);
        if pps.deblocking_control_present {
            let idc = r.ue()?;
            if idc > 2 {
                return Err(DecodeError::Invalid("disable_deblocking_filter_idc"));
            }
            deblocking_idc = idc;
            if idc != 1 {
                // FilterOffsetA/B = slice_*_offset_div2 << 1 (spec §8.7.2).
                let a = r.se()?;
                let b = r.se()?;
                if !(-6..=6).contains(&a) || !(-6..=6).contains(&b) {
                    return Err(DecodeError::Invalid("deblocking offsets"));
                }
                alpha_off = a * 2;
                beta_off = b * 2;
            }
        }
        // POC. State advances once per picture (first slice only);
        // continuation slices compute against a throwaway clone so a
        // multi-slice picture cannot advance the POC state repeatedly.
        let max_frame_num = 1_u32 << sps.log2_max_frame_num;
        // Redundant slices never commit POC state (their primary does).
        let commit_poc = first_mb == 0 && redundant_pic_cnt == 0;
        let mut poc_state = if commit_poc {
            std::mem::take(&mut self.poc_state)
        } else {
            self.poc_state.clone()
        };
        let poc = match sps.poc_type {
            0 => {
                if idr && commit_poc {
                    poc_state.reset_idr();
                }
                let max_lsb = 1_i32 << sps.log2_max_poc_lsb;
                let p = poc_state.poc_type0(poc_lsb, max_lsb, nal_ref_idc != 0);
                let _ = delta_poc_bottom;
                p
            }
            1 => {
                if idr && commit_poc {
                    poc_state.reset_idr();
                }
                poc_state.poc_type1(
                    frame_num,
                    max_frame_num,
                    sps.delta_pic_order_always_zero,
                    sps.offset_for_non_ref_pic,
                    &sps.offsets_cycle,
                    delta_poc0,
                    nal_ref_idc != 0,
                )
            }
            _ => poc_state.poc_type2(frame_num, max_frame_num, idr && commit_poc),
        };
        if commit_poc {
            self.poc_state = poc_state;
        }
        Ok(SliceHeader {
            first_mb,
            kind,
            pps_id,
            frame_num,
            idr,
            nal_ref_idc,
            direct_spatial,
            num_ref_l0_override: num_l0_ovr,
            num_ref_l1_override: num_l1_ovr,
            modifications_l0: mods0,
            modifications_l1: mods1,
            marking,
            cabac_init_idc,
            slice_qp_delta,
            deblocking_idc,
            redundant_pic_cnt,
            // Bottom-field POC difference: signalled delta plus, for
            // POC type 1, the SPS offset_for_top_to_bottom_field
            // (§8.2.1.2: bottom = top + offset + delta[1]).
            poc_bottom_delta: delta_poc_bottom.saturating_add(if sps.poc_type == 1 {
                sps.offset_for_top_to_bottom_field
            } else {
                0
            }),
            frame_poc: poc.min(poc.saturating_add(delta_poc_bottom.saturating_add(
                if sps.poc_type == 1 {
                    sps.offset_for_top_to_bottom_field
                } else {
                    0
                },
            ))),
            alpha_offset: alpha_off,
            beta_offset: beta_off,
            weight_table0: wt0,
            weight_table1: wt1,
            poc,
        })
    }

    fn lookup_pps_sps(&self, pps_id: u32) -> Res<(PicParams, SeqParams)> {
        let pps = self
            .pps_list
            .get(pps_id as usize)
            .and_then(Option::as_ref)
            .ok_or(DecodeError::MissingParameterSet)?
            .clone();
        let sps_idx = self
            .pps_sps
            .get(pps_id as usize)
            .and_then(Option::as_ref)
            .ok_or(DecodeError::MissingParameterSet)?;
        let sps = self.sps_list[*sps_idx]
            .as_ref()
            .ok_or(DecodeError::MissingParameterSet)?
            .clone();
        Ok((pps, sps))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
    )]
    fn decode_slice_data(
        &mut self,
        r: &mut BitReader<'_>,
        header: &SliceHeader,
    ) -> Res<Option<YuvFrame>> {
        // Snapshot params from the picture in progress (not a fresh
        // lookup): mid-picture SPS/PPS replacement must not resize the
        // slice loop against the existing picture/state.
        let (pps, sps) = {
            let cur = self
                .cur
                .as_ref()
                .ok_or(DecodeError::Invalid("no picture"))?;
            (cur.pps.clone(), cur.sps.clone())
        };
        // Build slice context with reference lists.
        let slice_qp = (pps.pic_init_qp + header.slice_qp_delta).clamp(0, 51);
        let (refs0, refs1) = self.build_ref_lists(header, &pps, header.frame_poc);
        let ctx = SliceCtx {
            kind: header.kind,
            qp: slice_qp,
            refs0: refs0.clone(),
            refs1: refs1.clone(),
            weighted_pred: pps.weighted_pred,
            weighted_bipred: pps.weighted_bipred_idc,
            pred_weight0: header.weight_table0.clone(),
            pred_weight1: header.weight_table1.clone(),
            direct_spatial: header.direct_spatial,
            num_ref_l0: header.num_ref_l0_override.unwrap_or(pps.num_ref_l0_default),
            num_ref_l1: header.num_ref_l1_override.unwrap_or(pps.num_ref_l1_default),
            poc_curr: header.frame_poc,
            direct_8x8_inference: sps.direct_8x8_inference,
        };
        let mb_total = (sps.mb_width * sps.mb_height) as usize;
        let mb_w = sps.mb_width as usize;
        let start_mb = header.first_mb as usize;
        if start_mb >= mb_total {
            return Err(DecodeError::Invalid("first_mb_in_slice"));
        }
        let mut state = CavlcSliceState::new(slice_qp);
        let poc_curr = header.frame_poc;
        let slice_id = self.slice_counter;
        // CABAC: align to byte boundary after header, skip alignment bits.
        if pps.entropy_cabac {
            r.skip_to_byte();
        }
        let mut completed: Option<YuvFrame> = None;
        {
            let cur_pic = self
                .cur
                .as_mut()
                .ok_or(DecodeError::Invalid("no current picture"))?;
            let st = self
                .cur_state
                .as_mut()
                .ok_or(DecodeError::Invalid("no mb state"))?;
            st.constrained_intra = pps.constrained_intra_pred;
            cur_pic.slices = cur_pic.slices.saturating_add(1);
            let scaling = pps.scaling.clone();
            if pps.entropy_cabac {
                let start_byte = r.byte_pos();
                let mut cabac_state =
                    crate::cabac::CabacState::new(ctx.kind, header.cabac_init_idc, slice_qp);
                let pos = crate::cabac::decode_slice_cabac(
                    r.bytes(),
                    &mut cabac_state,
                    start_byte,
                    &mut cur_pic.pic,
                    &self.dpb,
                    st,
                    &ctx,
                    &sps,
                    &pps,
                    &scaling,
                    slice_id,
                    start_mb,
                    poc_curr,
                    &mut cur_pic.coverage,
                )?;
                for idx in start_mb..pos {
                    st.mb_deblock_idc[idx] = u8::try_from(header.deblocking_idc).unwrap_or(0);
                    st.mb_alpha_off[idx] = header.alpha_offset;
                    st.mb_beta_off[idx] = header.beta_offset;
                }
                cur_pic.mb_decoded = cur_pic
                    .mb_decoded
                    .saturating_add(u32::try_from(pos - start_mb).unwrap_or(0));
            } else {
                let mut mb_idx = start_mb;
                while mb_idx < mb_total {
                    // Slice end at an MB boundary: only RBSP trailing bits
                    // remain in this NAL. (Checked only near the end of
                    // the RBSP so the scan stays O(1) per MB.)
                    if mb_idx > start_mb
                        && state.skip_run_left <= 0
                        && r.bits_left() <= 64
                        && r.at_trailing_only()
                    {
                        break;
                    }
                    let mb_x = i32::try_from(mb_idx % mb_w).unwrap_or(0);
                    let mb_y = i32::try_from(mb_idx / mb_w).unwrap_or(0);
                    // Reject already-covered macroblocks before writing
                    // them (post-decode checks would leave the rejected
                    // samples in the picture being reconstructed).
                    if cur_pic.coverage.get(mb_idx).copied().unwrap_or(true) {
                        return Err(DecodeError::Invalid("overlapping slice macroblocks"));
                    }
                    // A Truncated error mid-MB is a genuinely truncated
                    // slice: propagate it instead of emitting a partial
                    // picture as if complete.
                    decode_mb_cavlc(
                        r,
                        &mut cur_pic.pic,
                        &self.dpb,
                        st,
                        &ctx,
                        &sps,
                        &pps,
                        &scaling,
                        &mut state,
                        slice_id,
                        mb_x,
                        mb_y,
                        poc_curr,
                        true,
                    )?;
                    cur_pic.coverage[mb_idx] = true;
                    st.fill_ref_pics(mb_x, mb_y, &ctx.refs0, &ctx.refs1);
                    st.mb_deblock_idc[mb_idx] = u8::try_from(header.deblocking_idc).unwrap_or(0);
                    st.mb_alpha_off[mb_idx] = header.alpha_offset;
                    st.mb_beta_off[mb_idx] = header.beta_offset;
                    mb_idx += 1;
                }
                // The slice must end with rbsp_trailing_bits (a real stop
                // bit at the current position), whether the loop ended
                // at mb_total or via the trailing-bits break above.
                if !r.at_trailing_only() {
                    return Err(DecodeError::Invalid("rbsp_stop_one_bit"));
                }
                cur_pic.mb_decoded = cur_pic
                    .mb_decoded
                    .saturating_add(u32::try_from(mb_idx - start_mb).unwrap_or(0));
            }
        }
        self.slice_counter = self.slice_counter.saturating_add(1);
        // Picture complete?
        let done = self
            .cur
            .as_ref()
            .is_some_and(|c| c.mb_decoded as usize >= mb_total);
        if done {
            completed = self.finish_picture()?;
        }
        Ok(completed)
    }

    fn build_ref_lists(
        &self,
        header: &SliceHeader,
        pps: &PicParams,
        cur_poc: i32,
    ) -> (Vec<RefEntry>, Vec<RefEntry>) {
        let is_b = header.kind == SliceKind::B;
        let sps_idx = self
            .pps_sps
            .get(header.pps_id as usize)
            .and_then(Option::as_ref)
            .copied();
        let max_fn = sps_idx
            .and_then(|i| self.sps_list.get(i).and_then(Option::as_ref))
            .map_or(256, |s| 1_u32 << s.log2_max_frame_num);
        let (mut l0, mut l1) =
            default_ref_lists(&self.dpb, cur_poc, header.frame_num, max_fn, is_b);
        let n0 = header.num_ref_l0_override.unwrap_or(pps.num_ref_l0_default) as usize;
        let n1 = header.num_ref_l1_override.unwrap_or(pps.num_ref_l1_default) as usize;
        apply_modifications(
            &mut l0,
            &header.modifications_l0,
            header.frame_num,
            max_fn,
            &self.dpb,
        );
        if is_b {
            apply_modifications(
                &mut l1,
                &header.modifications_l1,
                header.frame_num,
                max_fn,
                &self.dpb,
            );
        }
        l0.truncate(n0.min(l0.len()));
        if is_b {
            l1.truncate(n1.min(l1.len()));
        } else {
            l1.clear();
        }
        (l0, l1)
    }

    fn finish_picture(&mut self) -> Res<Option<YuvFrame>> {
        let mut cur = self
            .cur
            .take()
            .ok_or(DecodeError::Invalid("finish without picture"))?;
        let st = self
            .cur_state
            .take()
            .ok_or(DecodeError::Invalid("finish without state"))?;
        let hdr = cur.header.clone();
        let (pps, sps) = (cur.pps.clone(), cur.sps.clone());
        // Store motion fields for temporal direct.
        cur.pic.mv_l0.clone_from(&st.mv_l0);
        cur.pic.mv_l1.clone_from(&st.mv_l1);
        cur.pic.ref_l0.clone_from(&st.ref_l0);
        cur.pic.ref_l1.clone_from(&st.ref_l1);
        // Per-block reference POCs recorded against each slice's own
        // reference list (fill_ref_pics): temporal-direct mapping must
        // resolve a block's stored index through the slice that coded it,
        // not the picture's first slice.
        cur.pic.ref_poc_blk_l0.clone_from(&st.ref0_pic);
        cur.pic.ref_poc_blk_l1.clone_from(&st.ref1_pic);
        cur.pic.mb_is_intra.clone_from(&st.mb_is_intra);
        // Deblock in place: every slice of this picture has been decoded,
        // so no further intra prediction reads the raw samples; motion
        // compensation and output both use the filtered picture. (The
        // former full-picture clone doubled peak plane allocations.)
        let mut filtered = cur.pic;
        // Per-slice deblocking control lives in MbState (mb_deblock_idc +
        // offsets recorded per MB at decode time); edges whose Q slice
        // disables filtering are skipped inside deblock_range.
        crate::mb::deblock_picture(
            &mut filtered,
            &st,
            pps.chroma_qp_offset,
            pps.second_chroma_qp_offset,
            hdr.kind == SliceKind::B,
        );
        let frame = crop_frame(&filtered, &sps);
        // DPB insertion.
        let is_ref = hdr.nal_ref_idc != 0;
        filtered.poc = hdr.frame_poc;
        filtered.frame_num = hdr.frame_num;
        filtered.is_ref = is_ref;
        let carries_mmco5 = hdr.marking.commands.iter().any(|&(op, _, _)| op == 5);
        self.insert_dpb(filtered, &hdr, &sps);
        if carries_mmco5 {
            // MMCO 5 rebases POCs so the minimum field POC becomes 0:
            // prevPicOrderCntLsb = TopFieldOrderCnt − min(top, bottom),
            // MSB/frame-number state zeroed (spec §8.2.5.4).
            let bottom = hdr.poc.saturating_add(hdr.poc_bottom_delta);
            let rebased_top = hdr.poc.saturating_sub(hdr.poc.min(bottom));
            // Frame POC is the field minimum, rebased to 0; the top-field
            // value survives only in the POC derivation state.
            if let Some(last) = self.dpb.last_mut()
                && last.frame_num == 0
                && last.poc == hdr.frame_poc
            {
                last.poc = 0;
            }
            self.poc_state.prev_poc_lsb = rebased_top;
            self.poc_state.prev_poc_msb = 0;
            self.poc_state.prev_frame_num = 0;
            self.poc_state.prev_frame_num_offset = 0;
            self.poc_state.prev_poc = rebased_top;
            self.last_finished_poc = 0;
        } else {
            self.last_finished_poc = hdr.frame_poc;
        }
        drop(st);
        Ok(Some(frame))
    }

    fn insert_dpb(&mut self, mut pic: Picture, hdr: &SliceHeader, sps: &SeqParams) {
        // Hard ceiling: adaptive marking (especially op 6 marking every
        // picture long-term, or max_num_ref_frames == 0) must never grow
        // the DPB without bound. 32 exceeds every level's MaxDpbFrames.
        const MAX_DPB_PICS: usize = 32;
        if hdr.idr {
            self.dpb.clear();
            pic.is_long_term = hdr.marking.long_term_ref_flag;
            if pic.is_long_term {
                pic.long_term_idx = 0;
            }
        }
        if hdr.nal_ref_idc == 0 {
            return;
        }
        let max_refs = sps.max_num_ref_frames as usize;
        pic.used_for_ref = true;
        if !hdr.marking.adaptive && !hdr.idr {
            // Sliding window: count short-term refs (including current).
            loop {
                let short_count = self
                    .dpb
                    .iter()
                    .filter(|p| p.used_for_ref && !p.is_long_term)
                    .count()
                    + usize::from(!pic.is_long_term);
                if short_count <= max_refs {
                    break;
                }
                // Remove oldest short-term (largest frame_num distance).
                let max_fn = 1_i64 << sps.log2_max_frame_num;
                let mut worst: Option<(usize, i64)> = None;
                for (i, p) in self.dpb.iter().enumerate() {
                    if p.used_for_ref && !p.is_long_term {
                        let dist =
                            (i64::from(hdr.frame_num) - i64::from(p.frame_num)).rem_euclid(max_fn);
                        if worst.is_none_or(|(_, d)| dist > d) {
                            worst = Some((i, dist));
                        }
                    }
                }
                match worst {
                    Some((i, _)) => {
                        self.dpb.remove(i);
                    }
                    None => break,
                }
            }
        }
        self.dpb.push(pic);
        if hdr.marking.adaptive {
            let max_fn = 1_u32 << sps.log2_max_frame_num;
            self.apply_mmco(&hdr.marking.commands, hdr.frame_num, max_fn);
        }
        while self.dpb.iter().filter(|p| p.used_for_ref).count() > MAX_DPB_PICS {
            let oldest_short = self
                .dpb
                .iter()
                .position(|p| p.used_for_ref && !p.is_long_term);
            let victim = oldest_short.or_else(|| self.dpb.iter().position(|p| p.used_for_ref));
            match victim {
                Some(i) => {
                    self.dpb.remove(i);
                }
                None => break,
            }
        }
        self.dpb.retain(|p| p.used_for_ref);
    }

    fn apply_mmco(&mut self, commands: &[(u32, u32, u32)], curr_frame_num: u32, max_fn: u32) {
        // Spec Table 7-9 / §8.2.5.4: picNumX = CurrPicNum − (diff + 1)
        // per command with CurrPicNum fixed for the picture (chaining
        // applies only to ref-list modification, §8.2.4.3.1). Runs after
        // the current picture was pushed, so op 6 targets `dpb.last()`
        // and op 5 must spare it (it becomes the short-term reference).
        let curr = i64::from(curr_frame_num);
        let maxf = i64::from(max_fn.max(1));
        for &(op, arg1, arg2) in commands {
            match op {
                // Mark short-term picture unused_for_ref.
                1 => {
                    let pred = (curr - i64::from(arg1) - 1).rem_euclid(maxf);
                    let target = u32::try_from(pred).unwrap_or(0);
                    for p in &mut self.dpb {
                        if p.used_for_ref && !p.is_long_term && p.frame_num == target {
                            p.used_for_ref = false;
                        }
                    }
                }
                // Mark long-term picture (long_term_pic_num == arg1) unused.
                2 => {
                    for p in &mut self.dpb {
                        if p.used_for_ref && p.is_long_term && p.long_term_idx == arg1 {
                            p.used_for_ref = false;
                        }
                    }
                }
                // Mark short-term picture as long-term with arg2.
                3 => {
                    let pred = (curr - i64::from(arg1) - 1).rem_euclid(maxf);
                    let target = u32::try_from(pred).unwrap_or(0);
                    for p in &mut self.dpb {
                        if p.is_long_term && p.long_term_idx == arg2 {
                            p.used_for_ref = false;
                        }
                    }
                    for p in &mut self.dpb {
                        if p.used_for_ref && !p.is_long_term && p.frame_num == target {
                            p.is_long_term = true;
                            p.long_term_idx = arg2;
                        }
                    }
                }
                // All long-term pictures with idx >= arg1 become unused.
                4 => {
                    for p in &mut self.dpb {
                        if p.is_long_term && p.long_term_idx >= arg1 {
                            p.used_for_ref = false;
                        }
                    }
                }
                // All earlier pictures become unused_for_ref; the current
                // picture (last entry) stays as a short-term reference.
                5 => {
                    let last_idx = self.dpb.len().saturating_sub(1);
                    for (i, p) in self.dpb.iter_mut().enumerate() {
                        if i != last_idx {
                            p.used_for_ref = false;
                        }
                    }
                    // The current picture is renumbered to frame_num 0
                    // for all subsequent PicNum computations (spec
                    // §8.2.5.4 MMCO 5 semantics). Its stored POC is
                    // rebased by finish_picture (top-field aware).
                    if let Some(last) = self.dpb.last_mut() {
                        last.frame_num = 0;
                    }
                }
                // Mark the current picture as long-term with idx arg1;
                // a previous holder of that idx becomes unused.
                6 => {
                    let last_idx = self.dpb.len().saturating_sub(1);
                    for (i, p) in self.dpb.iter_mut().enumerate() {
                        if i != last_idx && p.is_long_term && p.long_term_idx == arg1 {
                            p.used_for_ref = false;
                        }
                    }
                    if let Some(last) = self.dpb.last_mut() {
                        last.is_long_term = true;
                        last.long_term_idx = arg1;
                    }
                }
                _ => {}
            }
        }
        self.dpb.retain(|p| p.used_for_ref);
    }
}

fn read_weight_set(
    r: &mut BitReader<'_>,
    luma_log2wd: u32,
    chroma_log2wd: u32,
    has_chroma: bool,
) -> Res<crate::mb::WeightSet> {
    fn checked_pair(r: &mut BitReader<'_>) -> Res<(i32, i32)> {
        let w = r.se()?;
        let off = r.se()?;
        if !(-128..=127).contains(&w) || !(-128..=127).contains(&off) {
            return Err(DecodeError::Invalid("pred weight/offset"));
        }
        Ok((w, off))
    }
    let (luma_weight, luma_offset) = if r.read_bit()? == 1 {
        // Spec pred_weight_table order: weight first, then offset.
        checked_pair(r)?
    } else {
        (1_i32 << luma_log2wd.min(31), 0)
    };
    let (chroma_weight_u, chroma_weight_v, chroma_offset_u, chroma_offset_v) =
        if has_chroma && r.read_bit()? == 1 {
            let (wu, ou) = checked_pair(r)?;
            let (wv, ov) = checked_pair(r)?;
            (wu, wv, ou, ov)
        } else {
            (
                1_i32 << chroma_log2wd.min(31),
                1_i32 << chroma_log2wd.min(31),
                0,
                0,
            )
        };
    Ok(crate::mb::WeightSet {
        luma_log2wd,
        luma_weight,
        luma_offset,
        chroma_log2wd,
        chroma_weight_u,
        chroma_weight_v,
        chroma_offset_u,
        chroma_offset_v,
    })
}

fn apply_modifications(
    list: &mut Vec<RefEntry>,
    mods: &[(u32, u32)],
    curr_frame_num: u32,
    max_fn: u32,
    dpb: &[Picture],
) {
    // Spec §8.4.1.2: each modification selects a picture from the *initial*
    // list (by PicNum for idc 0/1, by LongTermFrameIdx for idc 2), inserts it
    // at the modification index, then removes the first later duplicate of
    // the same picture. (Remove-then-insert is a different list when a
    // picture moves to a higher index.)
    let init: Vec<RefEntry> = list.clone();
    let curr = i64::from(curr_frame_num);
    let maxf = i64::from(max_fn);
    let mut pic_num_pred = curr;
    let mut refidx = 0_usize;
    for &(idc, val) in mods {
        let found: Option<RefEntry> = if idc == 2 {
            init.iter().copied().find(|e| {
                e.is_long_term && dpb.get(e.dpb_index).is_some_and(|p| p.long_term_idx == val)
            })
        } else if idc <= 1 {
            let abs_diff = i64::from(val) + 1;
            let no_wrap = if idc == 0 {
                let x = pic_num_pred - abs_diff;
                if x < 0 { x + maxf } else { x }
            } else {
                let x = pic_num_pred + abs_diff;
                if x >= maxf { x - maxf } else { x }
            };
            pic_num_pred = no_wrap;
            let target = if no_wrap > curr {
                no_wrap - maxf
            } else {
                no_wrap
            };
            init.iter().copied().find(|e| {
                if e.is_long_term {
                    return false;
                }
                let f = i64::from(e.frame_num);
                let pn = if f > curr { f - maxf } else { f };
                pn == target
            })
        } else {
            None
        };
        let Some(found) = found else {
            continue;
        };
        if refidx > list.len() {
            break;
        }
        list.insert(refidx, found);
        if let Some(dup_pos) = list
            .iter()
            .enumerate()
            .skip(refidx + 1)
            .find(|(_, e)| e.dpb_index == found.dpb_index)
            .map(|(i, _)| i)
        {
            list.remove(dup_pos);
        }
        refidx += 1;
    }
}

fn crop_frame(pic: &Picture, sps: &SeqParams) -> YuvFrame {
    let width = sps.width as usize;
    let height = sps.height as usize;
    let cw = width / 2;
    let ch = height / 2;
    // 4:2:0 crop units: X = 2 samples, Y = 2 * (2 - frame_mbs_only).
    let unit_x = 2_usize;
    let unit_y = 2_usize * (2 - usize::from(sps.frame_mbs_only));
    let left = sps.crop_left as usize * unit_x;
    let top = sps.crop_top as usize * unit_y;
    let mut y = Vec::with_capacity(width * height);
    for row in 0..height {
        let start = (top + row) * pic.stride + left;
        match row_or_zeros(&pic.y, start, width) {
            Some(bytes) => y.extend_from_slice(bytes),
            None => y.extend(std::iter::repeat_n(0, width)),
        }
    }
    let mut u = Vec::with_capacity(cw * ch);
    let mut v = Vec::with_capacity(cw * ch);
    for row in 0..ch {
        let start = (top / 2 + row) * pic.stride_c + left / 2;
        match row_or_zeros(&pic.u, start, cw) {
            Some(bytes) => u.extend_from_slice(bytes),
            None => u.extend(std::iter::repeat_n(0, cw)),
        }
        match row_or_zeros(&pic.v, start, cw) {
            Some(bytes) => v.extend_from_slice(bytes),
            None => v.extend(std::iter::repeat_n(0, cw)),
        }
    }
    YuvFrame {
        width,
        height,
        y,
        u,
        v,
    }
}

/// Plane capacities of a completed frame (admission accounting).
fn frame_plane_bytes(frame: &YuvFrame) -> u64 {
    (frame.y.capacity() + frame.u.capacity() + frame.v.capacity()) as u64
}

/// Bounds-checked row slice for `crop_frame`: a mismatched snapshot must
/// degrade to zero-fill, never panic on slicing.
fn row_or_zeros(plane: &[u8], start: usize, len: usize) -> Option<&[u8]> {
    plane.get(start..start.saturating_add(len))
}
