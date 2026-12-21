//! H.264 decoder core: Annex-B/AVCC input handling, parameter sets, slice
//! headers, picture assembly, DPB management (spec §7.3/§8.2/§8.4).

use crate::DecodeError;
use crate::bitstream::{BitReader, rbsp_from_nal, split_annex_b};
use crate::cavlc_dec::{CavlcSliceState, decode_mb_cavlc};
use crate::mb::{List, MbState, SliceCtx, SliceKind, deblock_picture};
use crate::params::{PicParams, SeqParams};
use crate::pic::{Picture, PocState, RefEntry, default_ref_lists};
use crate::tables::CHROMA_QP8;
use crate::YuvFrame;

type Res<T> = Result<T, DecodeError>;

#[derive(Debug, Clone)]
struct SliceHeader {
    first_mb: u32,
    slice_type_raw: u32,
    kind: SliceKind,
    pps_id: u32,
    frame_num: u32,
    idr: bool,
    idr_pic_id: u32,
    poc_lsb: u32,
    delta_poc_bottom: i32,
    delta_poc0: i32,
    nal_ref_idc: u32,
    redundant_pic_cnt_present: bool,
    direct_spatial: bool,
    num_ref_l0_override: Option<u32>,
    num_ref_l1_override: Option<u32>,
    modifications_l0: Vec<(u32, u32)>,
    modifications_l1: Vec<(u32, u32)>,
    /// dec_ref_pic_marking
    marking: Marking,
    cabac_init_idc: u32,
    slice_qp_delta: i32,
    disable_deblock: bool,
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
    prev_ref_frame_num: u32,
    cur: Option<CurPicture>,
    cur_state: Option<MbState>,
    slice_counter: u32,
}

struct CurPicture {
    pic: Picture,
    frame_num: u32,
    poc: i32,
    idr: bool,
    is_ref: bool,
    slices: u32,
    mb_decoded: u32,
    header: SliceHeader,
    sps_id: usize,
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// POC of the most recently completed picture (for caller reordering).
    pub fn last_poc(&self) -> i32 {
        self.poc_state.prev_poc
    }

    /// Decode one access unit; returns the frame if a picture completed.
    pub fn decode(&mut self, annex_b: &[u8]) -> Res<Option<YuvFrame>> {
        let mut output: Option<YuvFrame> = None;
        for nal in split_annex_b(annex_b) {
            if let Some(frame) = self.decode_nal(&nal.header, nal.payload)? {
                output = Some(frame);
            }
        }
        Ok(output)
    }

    fn decode_nal(&mut self, header: &u8, payload: &[u8]) -> Res<Option<YuvFrame>> {
        let kind = u32::from(header & 0x1F);
        let nal_ref_idc = u32::from((header >> 5) & 0x3);
        match kind {
            7 => {
                let rbsp = rbsp_from_nal(payload);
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
                let rbsp = rbsp_from_nal(payload);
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
            9 => Ok(None), // AUD
            6 => Ok(None), // SEI ignored
            1 | 5 => self.decode_slice(kind == 5, nal_ref_idc, payload),
            _ => Ok(None),
        }
    }

    fn decode_slice(&mut self, idr: bool, nal_ref_idc: u32, payload: &[u8]) -> Res<Option<YuvFrame>> {
        let rbsp = rbsp_from_nal(payload);
        let mut r = BitReader::new(&rbsp);
        let header = self.parse_slice_header(&mut r, idr, nal_ref_idc, &rbsp)?;
        // Picture boundary: new picture if key differs from current.
        let boundary = match &self.cur {
            None => false,
            Some(cur) => {
                header.first_mb == 0
                    && (cur.frame_num != header.frame_num || cur.poc != header.poc || cur.idr != header.idr)
            }
        };
        let mut flushed: Option<YuvFrame> = None;
        if boundary {
            flushed = self.finish_picture()?;
        }
        if self.cur.is_none() {
            // Access the SPS for geometry via pps_sps.
            let sps_idx = *self
                .pps_sps
                .get(header.pps_id as usize)
                .and_then(Option::as_ref)
                .ok_or(DecodeError::MissingParameterSet)?;
            let sps = self.sps_list[sps_idx]
                .as_ref()
                .ok_or(DecodeError::MissingParameterSet)?;
            if !sps.frame_mbs_only && sps.mb_adaptive_frame_field {
                return Err(DecodeError::Unsupported("MBAFF"));
            }
            let coded_w = sps.mb_width as usize * 16;
            let coded_h = sps.mb_height as usize * 16;
            let pic = Picture::new(coded_w, coded_h)?;
            let st = MbState::new(sps.mb_width as usize, sps.mb_height as usize)?;
            self.cur = Some(CurPicture {
                pic,
                frame_num: header.frame_num,
                poc: header.poc,
                idr: header.idr,
                is_ref: nal_ref_idc != 0,
                slices: 0,
                mb_decoded: 0,
                header: header.clone(),
                sps_id: sps_idx,
            });
            self.cur_state = Some(st);
        }
        let frame = self.decode_slice_data(&mut r, header)?;
        if let Some(f) = frame {
            return Ok(Some(f));
        }
        Ok(flushed)
    }

    fn parse_slice_header(
        &mut self,
        r: &mut BitReader<'_>,
        idr: bool,
        nal_ref_idc: u32,
        _rbsp: &[u8],
    ) -> Res<SliceHeader> {
        let first_mb = r.ue()?;
        let slice_type_raw = r.ue()?;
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
        let idr_pic_id = if idr { r.ue()? } else { 0 };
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
            1 => {
                if !sps.delta_pic_order_always_zero {
                    delta_poc0 = r.se()?;
                    if pps.bottom_field_poc_present {
                        delta_poc_bottom = r.se()?;
                    }
                }
            }
            _ => {}
        }
        if pps.redundant_pic_cnt_present {
            let _redundant = r.ue()?;
        }
        let mut direct_spatial = false;
        if kind == SliceKind::B {
            direct_spatial = r.read_bit()? == 1;
        }
        let (mut num_l0_ovr, mut num_l1_ovr) = (None, None);
        if matches!(kind, SliceKind::P | SliceKind::B) {
            if r.read_bit()? == 1 {
                num_l0_ovr = Some(r.ue()?.saturating_add(1));
                if kind == SliceKind::B {
                    num_l1_ovr = Some(r.ue()?.saturating_add(1));
                }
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
                        0 | 1 | 2 => {
                            let v = r.ue()?;
                            mods0.push((idc, v));
                        }
                        _ => break,
                    }
                }
            }
            if kind == SliceKind::B && r.read_bit()? == 1 {
                loop {
                    let idc = r.ue()?;
                    match idc {
                        0 | 1 | 2 => {
                            let v = r.ue()?;
                            mods1.push((idc, v));
                        }
                        _ => break,
                    }
                }
            }
        }
        // Weighted prediction table.
        let (wt0, wt1) = if (kind == SliceKind::P && pps.weighted_pred) || (kind == SliceKind::B && pps.weighted_bipred_idc == 1) {
            let luma_log2wd = r.ue()?;
            let chroma_log2wd = r.ue()?;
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
                        1 => {
                            let a = r.ue()?;
                            marking.commands.push((op, a, 0));
                        }
                        2 | 6 => {
                            let a = r.ue()?;
                            marking.commands.push((op, a, 0));
                        }
                        3 => {
                            let a = r.ue()?;
                            let b = r.ue()?;
                            marking.commands.push((op, a, b));
                        }
                        4 => {
                            let a = r.ue()?;
                            marking.commands.push((op, a, 0));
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
        let mut disable_deblock = false;
        let (mut alpha_off, mut beta_off) = (0_i32, 0_i32);
        if pps.deblocking_control_present {
            let idc = r.ue()?;
            if idc > 2 {
                return Err(DecodeError::Invalid("disable_deblocking_filter_idc"));
            }
            disable_deblock = idc == 1;
            if idc != 1 {
                alpha_off = r.se()?;
                beta_off = r.se()?;
            }
        }
        // POC.
        let max_frame_num = 1_u32 << sps.log2_max_frame_num;
        let poc = match sps.poc_type {
            0 => {
                if idr {
                    self.poc_state.reset_idr();
                }
                let max_lsb = 1_i32 << sps.log2_max_poc_lsb;
                let p = self.poc_state.poc_type0(poc_lsb, max_lsb);
                let _ = delta_poc_bottom;
                p
            }
            1 => {
                if idr {
                    self.poc_state.reset_idr();
                }
                self.poc_state.poc_type1(
                    frame_num,
                    max_frame_num,
                    sps.delta_pic_order_always_zero,
                    sps.offset_for_non_ref_pic,
                    &sps.offsets_cycle,
                    delta_poc0,
                    nal_ref_idc != 0,
                )
            }
            _ => self.poc_state.poc_type2(frame_num, max_frame_num, idr),
        };
        Ok(SliceHeader {
            first_mb,
            slice_type_raw,
            kind,
            pps_id,
            frame_num,
            idr,
            idr_pic_id,
            poc_lsb,
            delta_poc_bottom,
            delta_poc0,
            nal_ref_idc,
            redundant_pic_cnt_present: pps.redundant_pic_cnt_present,
            direct_spatial,
            num_ref_l0_override: num_l0_ovr,
            num_ref_l1_override: num_l1_ovr,
            modifications_l0: mods0,
            modifications_l1: mods1,
            marking,
            cabac_init_idc,
            slice_qp_delta,
            disable_deblock,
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

    fn decode_slice_data(&mut self, r: &mut BitReader<'_>, header: SliceHeader) -> Res<Option<YuvFrame>> {
        let (pps, sps) = self.lookup_pps_sps(header.pps_id)?;
        // Build slice context with reference lists.
        let slice_qp = (pps.pic_init_qp + header.slice_qp_delta).clamp(0, 51);
        let qp_c = (i32::from(CHROMA_QP8[slice_qp.clamp(0, 51) as usize]) + pps.chroma_qp_offset).clamp(0, 51);
        let (refs0, refs1) = self.build_ref_lists(&header, &pps, header.poc);
        let ctx = SliceCtx {
            kind: header.kind,
            qp: slice_qp,
            qp_c,
            disable_deblock: header.disable_deblock,
            alpha_offset: header.alpha_offset,
            beta_offset: header.beta_offset,
            refs0: refs0.clone(),
            refs1: refs1.clone(),
            weighted_pred: pps.weighted_pred,
            weighted_bipred: pps.weighted_bipred_idc,
            pred_weight0: header.weight_table0.clone(),
            pred_weight1: header.weight_table1.clone(),
            direct_spatial: header.direct_spatial,
            cabac_init_idc: header.cabac_init_idc,
            num_ref_l0: header.num_ref_l0_override.unwrap_or(pps.num_ref_l0_default),
            num_ref_l1: header.num_ref_l1_override.unwrap_or(pps.num_ref_l1_default),
            poc_curr: header.poc,
            transform_8x8_allowed: pps.transform_8x8,
            direct_8x8_inference: sps.direct_8x8_inference,
        };
        let mb_total = (sps.mb_width * sps.mb_height) as usize;
        let mb_w = sps.mb_width as usize;
        let start_mb = header.first_mb as usize;
        if start_mb >= mb_total {
            return Err(DecodeError::Invalid("first_mb_in_slice"));
        }
        let mut state = CavlcSliceState::new(slice_qp);
        let poc_curr = header.poc;
        let slice_id = self.slice_counter;
        // CABAC: align to byte boundary after header, skip alignment bits.
        if pps.entropy_cabac {
            r.skip_to_byte();
        }
        let mut completed: Option<YuvFrame> = None;
        {
            let cur_pic = &mut self.cur.as_mut().ok_or(DecodeError::Invalid("no current picture"))?;
            let st = self.cur_state.as_mut().ok_or(DecodeError::Invalid("no mb state"))?;
            cur_pic.slices = cur_pic.slices.saturating_add(1);
            let scaling = pps.scaling.clone();
            if pps.entropy_cabac {
                let start_byte = r.byte_pos();
                let mut cabac_state = crate::cabac::CabacState::new(ctx.kind, header.cabac_init_idc, slice_qp);
                let pos = crate::cabac::decode_slice_cabac(
                    r, &mut cabac_state, start_byte, &mut cur_pic.pic, &self.dpb, st, &ctx, &sps, &pps, &scaling, slice_id, start_mb, poc_curr,
                )?;
                cur_pic.mb_decoded = pos as u32;
            } else {
                let mut mb_idx = start_mb;
                while mb_idx < mb_total {
                    let mb_x = (mb_idx % mb_w) as i32;
                    let mb_y = (mb_idx / mb_w) as i32;
                    decode_mb_cavlc(
                        r, &mut cur_pic.pic, &self.dpb, st, &ctx, &sps, &pps, &scaling, &mut state, slice_id, mb_x, mb_y, poc_curr, true,
                    )?;
                    mb_idx += 1;
                    // Check slice end: if next MB belongs to another slice,
                    // the bitstream signals via first_mb of next slice; we
                    // simply decode until picture end or RBSP exhaustion.
                    // CAVLC slices end at rbsp trailing bits; detect by
                    // remaining bits being only stop+padding — approximated
                    // by trying to read when bits remain beyond a byte.
                    if mb_idx < mb_total && state.skip_run_left <= 0 && r.bits_left() <= 8 {
                        // Could be end of slice; peek: if the remaining
                        // bits are just the trailing pattern, stop.
                        if is_rbsp_trailing_only(r) {
                            break;
                        }
                    }
                }
                cur_pic.mb_decoded = mb_idx as u32;
            }
        }
        self.slice_counter = self.slice_counter.saturating_add(1);
        // Picture complete?
        let done = self.cur.as_ref().map_or(false, |c| c.mb_decoded as usize >= mb_total);
        if done {
            completed = self.finish_picture()?;
        }
        Ok(completed)
    }

    fn build_ref_lists(&self, header: &SliceHeader, pps: &PicParams, cur_poc: i32) -> (Vec<RefEntry>, Vec<RefEntry>) {
        let is_b = header.kind == SliceKind::B;
        let (mut l0, mut l1) = default_ref_lists(&self.dpb, cur_poc, is_b);
        let max_frame_num = 1_u32; // replaced below via sps lookup
        let _ = max_frame_num;
        let sps_idx = self.pps_sps.get(header.pps_id as usize).and_then(Option::as_ref).copied();
        let max_fn = sps_idx
            .and_then(|i| self.sps_list.get(i).and_then(Option::as_ref))
            .map_or(256, |s| 1_u32 << s.log2_max_frame_num);
        let n0 = header.num_ref_l0_override.unwrap_or(pps.num_ref_l0_default) as usize;
        let n1 = header.num_ref_l1_override.unwrap_or(pps.num_ref_l1_default) as usize;
        apply_modifications(&mut l0, &header.modifications_l0, header.frame_num, max_fn, &self.dpb);
        if is_b {
            apply_modifications(&mut l1, &header.modifications_l1, header.frame_num, max_fn, &self.dpb);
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
        let mut cur = self.cur.take().ok_or(DecodeError::Invalid("finish without picture"))?;
        let mut st = self.cur_state.take().ok_or(DecodeError::Invalid("finish without state"))?;
        let hdr = cur.header.clone();
        let (pps, sps) = self.lookup_pps_sps(hdr.pps_id)?;
        let _ = &pps;
        // Store motion fields for temporal direct.
        cur.pic.mv_l0.clone_from(&st.mv_l0);
        cur.pic.mv_l1.clone_from(&st.mv_l1);
        cur.pic.ref_l0.clone_from(&st.ref_l0);
        cur.pic.ref_l1.clone_from(&st.ref_l1);
        cur.pic.mb_is_intra.clone_from(&st.mb_is_intra);
        // Deblock a clone for output/DPB: intra prediction uses the raw
        // (pre-filter) samples, motion compensation uses filtered refs.
        let mut filtered = cur.pic.clone();
        if !hdr.disable_deblock {
            crate::mb::deblock_picture(&mut filtered, &st, hdr.alpha_offset, hdr.beta_offset, pps.chroma_qp_offset, pps.second_chroma_qp_offset, hdr.kind == SliceKind::B);
        }
        let frame = crop_frame(&filtered, &sps);
        // DPB insertion.
        let is_ref = hdr.nal_ref_idc != 0;
        filtered.poc = hdr.poc;
        filtered.frame_num = hdr.frame_num;
        filtered.is_ref = is_ref;
        self.insert_dpb(filtered, &hdr, &sps);
        drop(st);
        Ok(Some(frame))
    }

    fn insert_dpb(&mut self, mut pic: Picture, hdr: &SliceHeader, sps: &SeqParams) {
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
        if !hdr.marking.adaptive && !hdr.idr {
            // Sliding window: count short-term refs (including current).
            loop {
                let short_count = self.dpb.iter().filter(|p| p.used_for_ref && !p.is_long_term).count()
                    + usize::from(!pic.is_long_term);
                if short_count <= max_refs || max_refs == 0 {
                    break;
                }
                // Remove oldest short-term (largest frame_num distance).
                let max_fn = 1_i64 << sps.log2_max_frame_num;
                let mut worst: Option<(usize, i64)> = None;
                for (i, p) in self.dpb.iter().enumerate() {
                    if p.used_for_ref && !p.is_long_term {
                        let dist = (i64::from(hdr.frame_num) - i64::from(p.frame_num)).rem_euclid(max_fn);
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
        pic.used_for_ref = true;
        // Reference POC lists used to decode this picture (captured before
        // insertion, for temporal-direct mapping by later pictures).
        if let Ok((pps2, _sps2)) = self.lookup_pps_sps(hdr.pps_id) {
            let (l0, l1) = self.build_ref_lists(hdr, &pps2, hdr.poc);
            pic.ref_pocs_l0 = l0.iter().map(|e| e.poc).collect();
            pic.ref_pocs_l1 = l1.iter().map(|e| e.poc).collect();
        }
        self.dpb.push(pic);
        if hdr.marking.adaptive {
            let max_fn = 1_u32 << sps.log2_max_frame_num;
            self.apply_mmco(&hdr.marking.commands, hdr.frame_num, max_fn);
        }
    }

    fn apply_mmco(&mut self, commands: &[(u32, u32, u32)], curr_frame_num: u32, max_fn: u32) {
        let mut pred = i64::from(curr_frame_num);
        let maxf = i64::from(max_fn);
        for &(op, arg1, arg2) in commands {
            match op {
                1 => {
                    pred = (pred - i64::from(arg1) - 1).rem_euclid(maxf);
                    let target = pred as u32;
                    for p in self.dpb.iter_mut() {
                        if p.used_for_ref && !p.is_long_term && p.frame_num == target {
                            p.is_long_term = true;
                            p.long_term_idx = arg2;
                        }
                    }
                }
                2 => {
                    if let Some(last) = self.dpb.last_mut() {
                        last.is_long_term = true;
                        last.long_term_idx = arg1;
                    }
                }
                3 => {
                    pred = (pred - i64::from(arg1) - 1).rem_euclid(maxf);
                    let target = pred as u32;
                    for p in self.dpb.iter_mut() {
                        if p.used_for_ref && p.is_long_term && p.frame_num == target {
                            p.is_long_term = false;
                        }
                    }
                }
                4 => {
                    for p in self.dpb.iter_mut() {
                        if p.is_long_term && p.long_term_idx >= arg1 {
                            p.used_for_ref = false;
                        }
                    }
                }
                5 => {
                    for p in self.dpb.iter_mut() {
                        p.used_for_ref = false;
                    }
                }
                6 => {
                    for p in self.dpb.iter_mut() {
                        if p.is_long_term && p.long_term_idx == arg1 {
                            p.used_for_ref = false;
                        }
                    }
                }
                _ => {}
            }
        }
        self.dpb.retain(|p| p.used_for_ref);
    }
}

fn read_weight_set(r: &mut BitReader<'_>, luma_log2wd: u32, chroma_log2wd: u32, has_chroma: bool) -> Res<crate::mb::WeightSet> {
    let (luma_weight, luma_offset) = if r.read_bit()? == 1 {
        // Spec pred_weight_table order: weight first, then offset.
        let w = r.se()?;
        let off = r.se()?;
        (w, off)
    } else {
        (1_i32 << luma_log2wd.min(31), 0)
    };
    let (chroma_weight_u, chroma_weight_v, chroma_offset_u, chroma_offset_v) = if has_chroma && r.read_bit()? == 1 {
        let wu = r.se()?;
        let ou = r.se()?;
        let wv = r.se()?;
        let ov = r.se()?;
        (wu, wv, ou, ov)
    } else {
        (1_i32 << chroma_log2wd.min(31), 1_i32 << chroma_log2wd.min(31), 0, 0)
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
                e.is_long_term
                    && dpb.get(e.dpb_index).is_some_and(|p| p.long_term_idx == val)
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
            let target = if no_wrap > curr { no_wrap - maxf } else { no_wrap };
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

fn is_rbsp_trailing_only(r: &BitReader<'_>) -> bool {
    // Remaining bits: a single 1 followed by zeros (stop bit + alignment).
    let mut seen_one = false;
    let mut pos = r.bit_pos();
    let _ = &mut pos;
    // Walk via a clone of position using peek through byte access is not
    // exposed; approximate using bits_left and peek pattern through a
    // temporary reader over the same slice is unavailable here, so use
    // the ceil rule: at most 8 bits and first non-zero is the stop bit.
    let peek = r.peek_bits(8.min(r.bits_left() as u32));
    let _ = seen_one;
    let bits = r.bits_left();
    if bits == 0 {
        return true;
    }
    // stop bit pattern: some zeros then 1 then zeros to byte end.
    let mut v = peek;
    let mut ones = 0_u32;
    while v > 0 {
        ones += v & 1;
        v >>= 1;
    }
    ones <= 1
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
        y.extend_from_slice(&pic.y[start..start + width]);
    }
    let mut u = Vec::with_capacity(cw * ch);
    let mut v = Vec::with_capacity(cw * ch);
    for row in 0..ch {
        let start = (top / 2 + row) * pic.stride_c + left / 2;
        u.extend_from_slice(&pic.u[start..start + cw]);
        v.extend_from_slice(&pic.v[start..start + cw]);
    }
    YuvFrame {
        width,
        height,
        y,
        u,
        v,
    }
}
