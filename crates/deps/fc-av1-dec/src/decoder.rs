//! Top-level AV1 decoder state machine: OBU loop, reference frame slots,
//! post-tile in-loop filtering, superres upsampling, film grain, and frame output queue.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::cdf::TileCdfs;
use crate::enums::{
    FrameType, INTRA_FRAME, LAST_FRAME, MAX_FRAME_BUFFER_BYTES, MAX_OBUS_PER_PACKET,
    NUM_REF_FRAMES, ObuType, PRIMARY_REF_NONE, REFMVS_LIMIT, RESTORE_NONE,
};
use crate::filters::{
    apply_cdef, apply_loop_filter, apply_loop_restoration, apply_superres, cdef_needs_copy,
};
use crate::frame::{
    DecodedFrame, MiInfo, PlaneData, RefSlot, RestorationUnit, SavedMv, get_relative_dist,
};
use crate::grain::{apply_film_grain, working_bytes as grain_working_bytes};
use crate::managed::{Error, Frame, MatrixCoefficients, Result, Settings};
use crate::mvs::{MotionField, motion_field_estimation};
use crate::obu::{
    FrameHeader, SequenceHeader, parse_frame_header, parse_obu, parse_sequence_header,
    parse_tile_group,
};
use crate::tile::TileCtx;

/// Internal decoder engine.
pub(crate) struct CoreDecoder {
    settings: Settings,
    seq: Option<SequenceHeader>,
    pending_hdr: Option<FrameHeader>,
    pending_planes: Option<[Vec<u16>; 3]>,
    pending_strides: [usize; 3],
    pending_mi: Vec<MiInfo>,
    pending_dlf: Vec<[i8; 4]>,
    pending_cdfs: Option<Box<TileCdfs>>,
    pending_update_cdfs: Option<Box<TileCdfs>>,
    pending_lr: [Vec<RestorationUnit>; 3],
    pending_lr_cols: [usize; 3],
    pending_lr_rows: [usize; 3],
    pending_mfmvs: MotionField,
    pending_tile_seen: Vec<bool>,
    prev_frame_id: u32,
    refs: [RefSlot; NUM_REF_FRAMES],
    out_queue: VecDeque<Frame>,
    tiles_decoded: usize,
}

impl CoreDecoder {
    pub(crate) fn new(settings: Settings) -> Result<Self> {
        if settings.max_frame_delay > 64 {
            return Err(Error::InvalidSettings(
                "max_frame_delay exceeds 64".to_owned(),
            ));
        }
        Ok(Self {
            settings,
            seq: None,
            pending_hdr: None,
            pending_planes: None,
            pending_strides: [0; 3],
            pending_mi: Vec::new(),
            pending_dlf: Vec::new(),
            pending_cdfs: None,
            pending_update_cdfs: None,
            pending_lr: [Vec::new(), Vec::new(), Vec::new()],
            pending_lr_cols: [0; 3],
            pending_lr_rows: [0; 3],
            pending_mfmvs: MotionField::empty(),
            pending_tile_seen: Vec::new(),
            prev_frame_id: 0,
            refs: std::array::from_fn(|_| RefSlot::default()),
            out_queue: VecDeque::new(),
            tiles_decoded: 0,
        })
    }

    pub(crate) fn decode(&mut self, data: &[u8]) -> Result<Option<Frame>> {
        if !data.is_empty() {
            self.process_obus(data)?;
        }
        Ok(self.out_queue.pop_front())
    }

    pub(crate) fn get_frame(&mut self) -> Result<Option<Frame>> {
        Ok(self.out_queue.pop_front())
    }

    pub(crate) fn flush(&mut self) -> Result<Vec<Frame>> {
        let out: Vec<Frame> = self.out_queue.drain(..).collect();
        self.seq = None;
        self.clear_pending();
        self.prev_frame_id = 0;
        self.refs = std::array::from_fn(|_| RefSlot::default());
        Ok(out)
    }

    fn clear_pending(&mut self) {
        self.pending_hdr = None;
        self.pending_planes = None;
        self.pending_strides = [0; 3];
        self.pending_mi = Vec::new();
        self.pending_dlf = Vec::new();
        self.pending_cdfs = None;
        self.pending_update_cdfs = None;
        self.pending_lr = [Vec::new(), Vec::new(), Vec::new()];
        self.pending_lr_cols = [0; 3];
        self.pending_lr_rows = [0; 3];
        self.pending_mfmvs = MotionField::empty();
        self.pending_tile_seen = Vec::new();
        self.tiles_decoded = 0;
    }

    /// Computes total heap bytes held across unique reference slots, queued
    /// outputs, and pending frame buffers (deduplicating shared `Arc`s).
    fn retained_bytes(&self) -> u64 {
        let mut total = 0_u64;
        let mut seen_frames: Vec<*const DecodedFrame> = Vec::new();
        let mut seen_segs: Vec<*const u8> = Vec::new();
        let mut seen_mvs: Vec<*const SavedMv> = Vec::new();
        let mut add_frame = |arc: &Arc<DecodedFrame>| -> u64 {
            let ptr = Arc::as_ptr(arc);
            if seen_frames.contains(&ptr) {
                0
            } else {
                seen_frames.push(ptr);
                arc.allocated_bytes()
            }
        };
        for slot in &self.refs {
            if let Some(frame) = &slot.frame {
                total = total.saturating_add(add_frame(frame));
            }
            if !slot.saved_seg_ids.is_empty() {
                let ptr = slot.saved_seg_ids.as_ptr();
                if !seen_segs.contains(&ptr) {
                    seen_segs.push(ptr);
                    total = total.saturating_add(
                        u64::try_from(slot.saved_seg_ids.len()).unwrap_or(u64::MAX),
                    );
                }
            }
            if !slot.saved_mvs.is_empty() {
                let ptr = slot.saved_mvs.as_ptr();
                if !seen_mvs.contains(&ptr) {
                    seen_mvs.push(ptr);
                    let bytes = slot
                        .saved_mvs
                        .len()
                        .saturating_mul(std::mem::size_of::<SavedMv>());
                    total = total.saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
                }
            }
        }
        for out in &self.out_queue {
            total = total.saturating_add(add_frame(&out.inner));
        }
        if let Some(planes) = &self.pending_planes {
            total = total.saturating_add(Self::planes_capacity_bytes(planes));
        }
        total = total.saturating_add(
            u64::try_from(
                self.pending_mi
                    .capacity()
                    .saturating_mul(std::mem::size_of::<MiInfo>()),
            )
            .unwrap_or(u64::MAX),
        );
        total = total.saturating_add(
            u64::try_from(
                self.pending_dlf
                    .capacity()
                    .saturating_mul(std::mem::size_of::<[i8; 4]>()),
            )
            .unwrap_or(u64::MAX),
        );
        total = total
            .saturating_add(u64::try_from(self.pending_tile_seen.capacity()).unwrap_or(u64::MAX));
        for lr in &self.pending_lr {
            total = total.saturating_add(
                u64::try_from(
                    lr.capacity()
                        .saturating_mul(std::mem::size_of::<RestorationUnit>()),
                )
                .unwrap_or(u64::MAX),
            );
        }
        if self.pending_cdfs.is_some() {
            total =
                total.saturating_add(u64::try_from(std::mem::size_of::<TileCdfs>()).unwrap_or(0));
        }
        if self.pending_update_cdfs.is_some() {
            total =
                total.saturating_add(u64::try_from(std::mem::size_of::<TileCdfs>()).unwrap_or(0));
        }
        total = total.saturating_add(self.pending_mfmvs.allocated_bytes());
        total
    }

    fn planes_capacity_bytes(planes: &[Vec<u16>; 3]) -> u64 {
        let cap = planes[0]
            .capacity()
            .saturating_add(planes[1].capacity())
            .saturating_add(planes[2].capacity())
            .saturating_mul(std::mem::size_of::<u16>());
        u64::try_from(cap).unwrap_or(u64::MAX)
    }

    fn existing_frame_grain_extra_bytes(
        frame: &DecodedFrame,
        sub_x: u8,
        sub_y: u8,
        mono: bool,
    ) -> Result<u64> {
        let (yw, yh, _) = frame.plane_dims(0);
        let (uvw, uvh, _) = if mono { (0, 0, 0) } else { frame.plane_dims(1) };
        let tmp_u16_bytes = u64::try_from(yw)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::try_from(yh).unwrap_or(u64::MAX))
            .saturating_add(
                u64::try_from(uvw)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(u64::try_from(uvh).unwrap_or(u64::MAX))
                    .saturating_mul(2),
            )
            .saturating_mul(u64::try_from(std::mem::size_of::<u16>()).unwrap_or(2));
        let grain_bytes = grain_working_bytes(yw, yh, sub_x, sub_y, mono)?;
        Ok(frame
            .allocated_bytes()
            .saturating_add(tmp_u16_bytes)
            .saturating_add(grain_bytes))
    }

    fn finalize_grain_extra_bytes(
        planes: &[Vec<u16>; 3],
        ref_frame: &DecodedFrame,
        grain_bytes: u64,
        refresh_frame_flags: u8,
    ) -> u64 {
        // When refresh_frame_flags == 0, ref_frame_arc is not yet in self.refs
        // (so retained_bytes() omits it) while both ref_frame_arc and its
        // out_frame clone coexist during film-grain synthesis.
        let ref_live = if refresh_frame_flags == 0 {
            ref_frame.allocated_bytes().saturating_mul(2)
        } else {
            ref_frame.allocated_bytes()
        };
        Self::planes_capacity_bytes(planes)
            .saturating_add(ref_live)
            .saturating_add(grain_bytes)
    }

    fn effective_memory_limit(&self) -> u64 {
        if self.settings.memory_limit_bytes == 0 {
            MAX_FRAME_BUFFER_BYTES
        } else {
            self.settings.memory_limit_bytes.min(MAX_FRAME_BUFFER_BYTES)
        }
    }

    fn check_budget(&self, extra_bytes: u64) -> Result<()> {
        let live = self.retained_bytes();
        let projected = live
            .checked_add(extra_bytes)
            .ok_or_else(|| Error::limit("decoder memory budget overflow"))?;
        let cap = self.effective_memory_limit();
        if projected > cap {
            return Err(Error::limit(format!(
                "decoder live memory {projected} bytes exceeds {cap}-byte shared budget"
            )));
        }
        Ok(())
    }

    fn process_obus(&mut self, data: &[u8]) -> Result<()> {
        let mut offset = 0_usize;
        let mut count = 0_usize;
        while offset < data.len() {
            count += 1;
            if count > MAX_OBUS_PER_PACKET {
                return Err(Error::limit("too many OBUs in one decode packet"));
            }
            let (obu_hdr, payload, next_off) = parse_obu(data, offset)?;
            offset = next_off;
            match obu_hdr.obu_type {
                ObuType::TemporalDelimiter | ObuType::Padding | ObuType::Metadata => {}
                ObuType::SequenceHeader => {
                    if self.pending_hdr.is_some() {
                        return Err(Error::invalid(
                            "sequence header received before previous frame completed",
                        ));
                    }
                    let seq = parse_sequence_header(payload)?;
                    if let Some(prev) = &self.seq
                        && (prev.bit_depth != seq.bit_depth
                            || prev.subsampling_x != seq.subsampling_x
                            || prev.subsampling_y != seq.subsampling_y
                            || prev.mono_chrome != seq.mono_chrome
                            || prev.num_planes != seq.num_planes)
                    {
                        self.refs = std::array::from_fn(|_| RefSlot::default());
                    }
                    self.seq = Some(seq);
                }
                ObuType::FrameHeader | ObuType::RedundantFrameHeader => {
                    if obu_hdr.obu_type == ObuType::RedundantFrameHeader
                        && self.pending_hdr.is_some()
                    {
                        continue;
                    }
                    self.handle_frame_header(payload, obu_hdr, false)?;
                }
                ObuType::TileGroup => {
                    self.handle_tile_group(payload)?;
                }
                ObuType::Frame => {
                    let hdr = self.handle_frame_header(payload, obu_hdr, true)?;
                    if !hdr.show_existing_frame {
                        let tg_payload = payload
                            .get(hdr.header_bytes..)
                            .ok_or_else(|| Error::invalid("Frame OBU missing tile group"))?;
                        self.handle_tile_group(tg_payload)?;
                        if self.pending_hdr.is_some() {
                            return Err(Error::invalid("Frame OBU did not contain all tiles"));
                        }
                    }
                }
                ObuType::TileList => {
                    return Err(Error::unsupported("large-scale tile list OBU"));
                }
                ObuType::Unknown(_) => {}
            }
        }
        Ok(())
    }

    fn handle_frame_header(
        &mut self,
        payload: &[u8],
        obu_hdr: crate::obu::ObuHeader,
        is_frame_obu: bool,
    ) -> Result<FrameHeader> {
        if self.pending_hdr.is_some() {
            return Err(Error::invalid(
                "new frame header received before previous frame completed",
            ));
        }
        let seq = self
            .seq
            .as_ref()
            .ok_or_else(|| Error::invalid("frame header before sequence header"))?;
        let hdr = parse_frame_header(
            payload,
            seq,
            obu_hdr,
            &self.refs,
            self.prev_frame_id,
            self.settings.frame_size_limit,
            is_frame_obu,
        )?;
        self.prev_frame_id = hdr.current_frame_id;
        if hdr.show_existing_frame {
            let idx = hdr.frame_to_show_map_idx;
            if !self.refs[idx].valid {
                return Err(Error::invalid("show_existing_frame references empty slot"));
            }
            if let Some(expected_id) = hdr.display_frame_id
                && self.refs[idx].frame_id != expected_id
            {
                return Err(Error::invalid(
                    "show_existing_frame display_frame_id mismatch",
                ));
            }
            let slot = self.refs[idx].clone();
            if slot.frame_type == FrameType::KeyFrame as u8 {
                for dst in &mut self.refs {
                    *dst = slot.clone();
                }
            }
            if let Some(frame_arc) = slot.frame {
                if seq.film_grain_params_present && slot.film_grain.apply_grain {
                    let slot_planes = if slot.mono_chrome { 1 } else { 3 };
                    let grain_extra = Self::existing_frame_grain_extra_bytes(
                        &frame_arc,
                        slot.subsampling_x,
                        slot.subsampling_y,
                        slot.mono_chrome,
                    )?;
                    self.check_budget(grain_extra)?;
                    let mut frame = frame_arc.try_clone()?;
                    let dw = frame.width as usize;
                    let dh = frame.height as usize;
                    let mut tmp = [Vec::new(), Vec::new(), Vec::new()];
                    let mut tmp_strides = [0_usize; 3];
                    for plane in 0..slot_planes {
                        let (pw, ph, st) = frame.plane_dims(plane);
                        let cap = pw
                            .checked_mul(ph)
                            .ok_or_else(|| Error::limit("film grain plane overflow"))?;
                        let mut buf = Vec::new();
                        buf.try_reserve_exact(cap).map_err(|_| Error::OutOfMemory)?;
                        if let Some(pl) = frame.plane(plane) {
                            for r in 0..ph {
                                for c in 0..pw {
                                    buf.push(pl.get(r * st + c));
                                }
                            }
                        }
                        tmp[plane] = buf;
                        tmp_strides[plane] = pw;
                    }
                    apply_film_grain(
                        &mut tmp,
                        tmp_strides,
                        dw,
                        dh,
                        slot_planes,
                        slot.subsampling_x,
                        slot.subsampling_y,
                        slot.bit_depth,
                        frame.color_info.matrix_coefficients == MatrixCoefficients::Identity,
                        &slot.film_grain,
                    )?;
                    for plane in 0..slot_planes {
                        let (pw, ph, st) = frame.plane_dims(plane);
                        if let Some(pl) = frame.plane_mut(plane) {
                            for r in 0..ph {
                                for c in 0..pw {
                                    pl.set(r * st + c, tmp[plane][r * pw + c]);
                                }
                            }
                        }
                    }
                    self.out_queue.push_back(Frame {
                        inner: Arc::new(frame),
                    });
                } else {
                    self.out_queue.push_back(Frame { inner: frame_arc });
                }
            }
            return Ok(hdr);
        }

        // Allocate working buffers padded to superblock boundary (128 px) with checked math + fallible reserve (R-MEM-01/02)
        let coded_w = (hdr.mi_cols * 4).next_multiple_of(128);
        let coded_h = (hdr.mi_rows * 4).next_multiple_of(128);
        let uv_w = coded_w.div_ceil(1_usize << seq.subsampling_x);
        let uv_h = coded_h.div_ceil(1_usize << seq.subsampling_y);
        let y_len = coded_w
            .checked_mul(coded_h)
            .ok_or_else(|| Error::limit("Y working buffer overflow"))?;
        let uv_len = if seq.mono_chrome {
            0
        } else {
            uv_w.checked_mul(uv_h)
                .ok_or_else(|| Error::limit("UV working buffer overflow"))?
        };
        let mi_total = hdr
            .mi_cols
            .checked_mul(hdr.mi_rows)
            .ok_or_else(|| Error::limit("MI grid overflow"))?;
        let working_bytes =
            y_len
                .checked_add(
                    uv_len
                        .checked_mul(2)
                        .ok_or_else(|| Error::limit("UV bytes overflow"))?,
                )
                .and_then(|s| s.checked_mul(std::mem::size_of::<u16>()))
                .and_then(|b| {
                    b.checked_add(mi_total.checked_mul(
                        std::mem::size_of::<MiInfo>() + std::mem::size_of::<[i8; 4]>(),
                    )?)
                })
                .ok_or_else(|| Error::limit("working buffer bytes overflow"))?;
        let mut lr_cols = [0_usize; 3];
        let mut lr_rows = [0_usize; 3];
        let mut lr_lens = [0_usize; 3];
        let mut lr_bytes = 0_u64;
        if hdr.uses_lr {
            for plane in 0..seq.num_planes {
                if hdr.frame_restoration_type[plane] == RESTORE_NONE {
                    continue;
                }
                let sx = if plane == 0 { 0 } else { seq.subsampling_x };
                let sy = if plane == 0 { 0 } else { seq.subsampling_y };
                let pw = (hdr.upscaled_width as usize).div_ceil(1 << sx);
                let ph = (hdr.frame_height as usize).div_ceil(1 << sy);
                let usz = hdr.loop_restoration_size[plane].max(1);
                let uc = ((pw + (usz >> 1)) / usz).max(1);
                let ur = ((ph + (usz >> 1)) / usz).max(1);
                lr_cols[plane] = uc;
                lr_rows[plane] = ur;
                let lr_len = uc
                    .checked_mul(ur)
                    .ok_or_else(|| Error::limit("loop restoration grid overflow"))?;
                lr_lens[plane] = lr_len;
                let b = lr_len
                    .checked_mul(std::mem::size_of::<RestorationUnit>())
                    .ok_or_else(|| Error::limit("loop restoration bytes overflow"))?;
                lr_bytes = lr_bytes.saturating_add(u64::try_from(b).unwrap_or(u64::MAX));
            }
        }
        let total_tiles = hdr.tile_cols * hdr.tile_rows;
        let mfmv_bytes = if !hdr.is_intra() && hdr.use_ref_frame_mvs {
            MotionField::estimate_bytes(hdr.mi_cols >> 1, hdr.mi_rows >> 1)
                .ok_or_else(|| Error::limit("motion field buffer overflow"))?
        } else {
            0
        };
        let cdfs_bytes = u64::try_from(std::mem::size_of::<TileCdfs>()).unwrap_or(0);
        let seen_bytes = u64::try_from(total_tiles).unwrap_or(u64::MAX);
        let total_working_bytes = u64::try_from(working_bytes)
            .unwrap_or(u64::MAX)
            .saturating_add(lr_bytes)
            .saturating_add(mfmv_bytes)
            .saturating_add(cdfs_bytes)
            .saturating_add(seen_bytes);
        self.check_budget(total_working_bytes)?;
        let mut y = Vec::new();
        y.try_reserve_exact(y_len).map_err(|_| Error::OutOfMemory)?;
        y.resize(y_len, 0);
        let mut u = Vec::new();
        u.try_reserve_exact(uv_len)
            .map_err(|_| Error::OutOfMemory)?;
        u.resize(uv_len, 0);
        let mut v = Vec::new();
        v.try_reserve_exact(uv_len)
            .map_err(|_| Error::OutOfMemory)?;
        v.resize(uv_len, 0);

        let mut mi = Vec::new();
        mi.try_reserve_exact(mi_total)
            .map_err(|_| Error::OutOfMemory)?;
        mi.resize(mi_total, MiInfo::default());
        let mut dlf = Vec::new();
        dlf.try_reserve_exact(mi_total)
            .map_err(|_| Error::OutOfMemory)?;
        dlf.resize(mi_total, [0_i8; 4]);

        let mut cdfs = TileCdfs::new_boxed(hdr.base_q_idx);
        if hdr.primary_ref_frame != PRIMARY_REF_NONE {
            let slot = usize::from(hdr.ref_frame_idx[usize::from(hdr.primary_ref_frame)]);
            if let Some(saved) = &self.refs[slot].saved_cdfs {
                cdfs.copy_from(saved);
            }
        }

        // Loop restoration unit grid
        let mut lr_units = [Vec::new(), Vec::new(), Vec::new()];
        for (plane, &lr_len) in lr_lens.iter().enumerate() {
            if lr_len == 0 {
                continue;
            }
            let mut vec = Vec::new();
            vec.try_reserve_exact(lr_len)
                .map_err(|_| Error::OutOfMemory)?;
            vec.resize(lr_len, RestorationUnit::default());
            lr_units[plane] = vec;
        }

        let mut seen = Vec::new();
        seen.try_reserve_exact(total_tiles)
            .map_err(|_| Error::OutOfMemory)?;
        seen.resize(total_tiles, false);
        let mfmvs = motion_field_estimation(seq, &hdr, &self.refs)?;
        self.pending_planes = Some([y, u, v]);
        self.pending_strides = [coded_w, uv_w, uv_w];
        self.pending_mi = mi;
        self.pending_dlf = dlf;
        self.pending_cdfs = Some(cdfs);
        self.pending_update_cdfs = None;
        self.pending_lr = lr_units;
        self.pending_lr_cols = lr_cols;
        self.pending_lr_rows = lr_rows;
        self.pending_mfmvs = mfmvs;
        self.pending_tile_seen = seen;
        self.pending_hdr = Some(hdr.clone());
        self.tiles_decoded = 0;
        Ok(hdr)
    }

    fn handle_tile_group(&mut self, payload: &[u8]) -> Result<()> {
        let seq = self
            .seq
            .as_ref()
            .ok_or_else(|| Error::invalid("tile group before sequence header"))?;
        let hdr = self
            .pending_hdr
            .as_ref()
            .ok_or_else(|| Error::invalid("tile group before frame header"))?;
        let (_, _, tiles) = parse_tile_group(payload, hdr)?;
        let total_tiles = hdr.tile_cols * hdr.tile_rows;
        let base_cdfs = self
            .pending_cdfs
            .as_ref()
            .ok_or_else(|| Error::invalid("missing CDF state"))?
            .clone();
        let mut saved_cdfs_out: Option<Box<TileCdfs>> = None;

        let planes = self
            .pending_planes
            .as_mut()
            .ok_or_else(|| Error::invalid("missing working frame buffers"))?;
        let prev_seg_ids: &[u8] =
            if hdr.primary_ref_frame != PRIMARY_REF_NONE && hdr.segmentation_enabled {
                let slot = usize::from(hdr.ref_frame_idx[usize::from(hdr.primary_ref_frame)]);
                let rslot = &self.refs[slot];
                if rslot.mi_cols == hdr.mi_cols && rslot.mi_rows == hdr.mi_rows {
                    &rslot.saved_seg_ids
                } else {
                    &[]
                }
            } else {
                &[]
            };

        for tile in tiles {
            let seen_slot = self
                .pending_tile_seen
                .get_mut(tile.tile_num)
                .ok_or_else(|| Error::invalid("tile index out of range"))?;
            if *seen_slot {
                return Err(Error::invalid("duplicate tile index in frame"));
            }
            let mut tile_cdfs = base_cdfs.clone();
            if hdr.is_intra() {
                tile_cdfs.reset_intra_frame_y_mode();
            }
            let mut ctx = TileCtx::new(
                seq,
                hdr,
                &self.refs,
                &self.pending_mfmvs,
                &mut tile_cdfs,
                planes,
                self.pending_strides,
                &mut self.pending_mi,
                &mut self.pending_dlf,
                prev_seg_ids,
                &mut self.pending_lr,
                self.pending_lr_cols,
                self.pending_lr_rows,
                tile.tile_row,
                tile.tile_col,
            )?;
            ctx.decode_tile(tile.data)?;
            if !hdr.disable_frame_end_update_cdf && tile.tile_num == hdr.context_update_tile_id {
                saved_cdfs_out = Some(tile_cdfs);
            }
            *seen_slot = true;
            self.tiles_decoded += 1;
        }
        if let Some(sc) = saved_cdfs_out {
            self.pending_update_cdfs = Some(sc);
        }
        if self.tiles_decoded == total_tiles {
            self.finalize_frame()?;
        }
        Ok(())
    }

    fn finalize_frame(&mut self) -> Result<()> {
        let res = self.finalize_frame_inner();
        self.clear_pending();
        res
    }

    fn finalize_frame_inner(&mut self) -> Result<()> {
        let seq = self
            .seq
            .as_ref()
            .ok_or_else(|| Error::invalid("missing sequence header"))?
            .clone();
        let hdr = self
            .pending_hdr
            .take()
            .ok_or_else(|| Error::invalid("missing frame header"))?;
        let mut planes = self
            .pending_planes
            .take()
            .ok_or_else(|| Error::invalid("missing working frame buffers"))?;
        let mut strides = self.pending_strides;
        // 1. Deblocking loop filter (Section 7.14)
        apply_loop_filter(
            &mut planes,
            strides,
            &hdr,
            &seq,
            &self.pending_mi,
            &self.pending_dlf,
        );

        // Save pre-CDEF copy only when loop restoration needs stripe boundaries (Section 7.17.6)
        let planes_bytes = Self::planes_capacity_bytes(&planes);
        let mut pre_cdef: [Vec<u16>; 3] = if hdr.uses_lr && !hdr.all_lossless && !hdr.allow_intrabc
        {
            self.check_budget(planes_bytes.saturating_mul(2))?;
            let clone_one = |src: &[u16]| -> Result<Vec<u16>> {
                let mut out = Vec::new();
                out.try_reserve_exact(src.len())
                    .map_err(|_| Error::OutOfMemory)?;
                out.extend_from_slice(src);
                Ok(out)
            };
            [
                clone_one(&planes[0])?,
                clone_one(&planes[1])?,
                clone_one(&planes[2])?,
            ]
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };

        // 2. CDEF (Section 7.15)
        if cdef_needs_copy(&hdr, &seq) {
            let live_copy = planes_bytes
                .saturating_mul(2)
                .saturating_add(Self::planes_capacity_bytes(&pre_cdef));
            self.check_budget(live_copy)?;
        }
        apply_cdef(&mut planes, strides, &hdr, &seq, &self.pending_mi)?;

        // 3. Superres horizontal upsampling (Section 7.16)
        if hdr.upscaled_width != hdr.frame_width {
            let mut up_bytes = 0_u64;
            for plane in 0..seq.num_planes {
                let sx = if plane == 0 { 0 } else { seq.subsampling_x };
                let sy = if plane == 0 { 0 } else { seq.subsampling_y };
                let src_h = (hdr.frame_height as usize).div_ceil(1 << sy);
                let dst_w = (hdr.upscaled_width as usize).div_ceil(1 << sx);
                let plane_len = dst_w
                    .checked_mul(src_h)
                    .ok_or_else(|| Error::limit("superres plane overflow"))?;
                let mult = if pre_cdef[plane].is_empty() { 1 } else { 2 };
                up_bytes = up_bytes.saturating_add(
                    u64::try_from(plane_len)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(2 * mult),
                );
            }
            self.check_budget(
                planes_bytes
                    .saturating_add(Self::planes_capacity_bytes(&pre_cdef))
                    .saturating_add(up_bytes),
            )?;
            let mut up_planes = [Vec::new(), Vec::new(), Vec::new()];
            let mut up_pre = [Vec::new(), Vec::new(), Vec::new()];
            let mut up_strides = strides;
            for plane in 0..seq.num_planes {
                let sx = if plane == 0 { 0 } else { seq.subsampling_x };
                let sy = if plane == 0 { 0 } else { seq.subsampling_y };
                let src_w = (hdr.frame_width as usize).div_ceil(1 << sx);
                let src_h = (hdr.frame_height as usize).div_ceil(1 << sy);
                let dst_w = (hdr.upscaled_width as usize).div_ceil(1 << sx);
                let max_x = ((hdr.mi_cols * 4) >> sx).saturating_sub(1);
                let plane_len = dst_w
                    .checked_mul(src_h)
                    .ok_or_else(|| Error::limit("superres plane overflow"))?;
                let mut out = Vec::new();
                out.try_reserve_exact(plane_len)
                    .map_err(|_| Error::OutOfMemory)?;
                out.resize(plane_len, 0);
                apply_superres(
                    &planes[plane],
                    strides[plane],
                    src_w,
                    src_h,
                    max_x,
                    &mut out,
                    dst_w,
                    dst_w,
                    hdr.superres_denom,
                    seq.bit_depth,
                );
                up_planes[plane] = out;
                if !pre_cdef[plane].is_empty() {
                    let mut pre_out = Vec::new();
                    pre_out
                        .try_reserve_exact(plane_len)
                        .map_err(|_| Error::OutOfMemory)?;
                    pre_out.resize(plane_len, 0);
                    apply_superres(
                        &pre_cdef[plane],
                        strides[plane],
                        src_w,
                        src_h,
                        max_x,
                        &mut pre_out,
                        dst_w,
                        dst_w,
                        hdr.superres_denom,
                        seq.bit_depth,
                    );
                    up_pre[plane] = pre_out;
                }
                up_strides[plane] = dst_w;
            }
            planes = up_planes;
            pre_cdef = up_pre;
            strides = up_strides;
        }

        // 4. Loop Restoration (Section 7.17)
        if hdr.uses_lr && !hdr.all_lossless && !hdr.allow_intrabc {
            self.check_budget(
                Self::planes_capacity_bytes(&planes)
                    .saturating_mul(2)
                    .saturating_add(Self::planes_capacity_bytes(&pre_cdef)),
            )?;
        }
        apply_loop_restoration(
            &mut planes,
            &pre_cdef,
            strides,
            &hdr,
            &seq,
            &self.pending_lr,
            self.pending_lr_cols,
            self.pending_lr_rows,
        )?;
        drop(pre_cdef);

        // Build clean reference DecodedFrame (before film grain!)
        let display_w = hdr.upscaled_width;
        let display_h = hdr.frame_height;
        let ref_sample_bytes = if seq.bit_depth == 8 { 1_u64 } else { 2_u64 };
        let disp_y = u64::from(display_w).saturating_mul(u64::from(display_h));
        let disp_uv = if seq.mono_chrome {
            0
        } else {
            u64::from(display_w.div_ceil(1_u32 << seq.subsampling_x))
                .saturating_mul(u64::from(display_h.div_ceil(1_u32 << seq.subsampling_y)))
        };
        let ref_bytes = disp_y
            .saturating_add(disp_uv.saturating_mul(2))
            .saturating_mul(ref_sample_bytes);
        let save_meta_bytes = if hdr.refresh_frame_flags != 0 {
            u64::try_from(
                self.pending_mi
                    .len()
                    .saturating_mul(1 + std::mem::size_of::<SavedMv>()),
            )
            .unwrap_or(u64::MAX)
        } else {
            0
        };
        self.check_budget(
            Self::planes_capacity_bytes(&planes)
                .saturating_add(ref_bytes)
                .saturating_add(save_meta_bytes),
        )?;
        let mut ref_frame = DecodedFrame::try_new(
            display_w,
            display_h,
            display_w as usize,
            display_h as usize,
            seq.subsampling_x,
            seq.subsampling_y,
            seq.mono_chrome,
            seq.bit_depth,
            seq.color_info,
        )?;
        for plane in 0..seq.num_planes {
            let (pw, ph, dst_stride) = ref_frame.plane_dims(plane);
            let src_stride = strides[plane];
            let src = &planes[plane];
            if let Some(dst_plane) = ref_frame.plane_mut(plane) {
                match dst_plane {
                    PlaneData::U8(buf) => {
                        for r in 0..ph {
                            let srow = &src[r * src_stride..r * src_stride + pw];
                            let drow = &mut buf[r * dst_stride..r * dst_stride + pw];
                            for (d, &s) in drow.iter_mut().zip(srow.iter()) {
                                #[allow(
                                    clippy::cast_possible_truncation,
                                    reason = "8-bit sample <= 255"
                                )]
                                {
                                    *d = s.min(255) as u8;
                                }
                            }
                        }
                    }
                    PlaneData::U16(buf) => {
                        for r in 0..ph {
                            buf[r * dst_stride..r * dst_stride + pw]
                                .copy_from_slice(&src[r * src_stride..r * src_stride + pw]);
                        }
                    }
                }
            }
        }

        // Update reference frame slots per refresh_frame_flags (Section 7.19 & 7.20)
        let saved_cdfs: Option<Arc<TileCdfs>> = self
            .pending_update_cdfs
            .take()
            .or_else(|| self.pending_cdfs.take())
            .map(Arc::from);
        self.pending_cdfs = None;
        let saved_seg: Arc<[u8]> = if hdr.refresh_frame_flags != 0 {
            let mut seg = Vec::new();
            seg.try_reserve_exact(self.pending_mi.len())
                .map_err(|_| Error::OutOfMemory)?;
            for m in &self.pending_mi {
                seg.push(m.segment_id);
            }
            Arc::from(seg)
        } else {
            Arc::from([])
        };
        let saved_mvs: Arc<[SavedMv]> = if hdr.refresh_frame_flags != 0 {
            let mut mvs = Vec::new();
            mvs.try_reserve_exact(self.pending_mi.len())
                .map_err(|_| Error::OutOfMemory)?;
            for m in &self.pending_mi {
                let mut best = SavedMv {
                    ref_frame: -1,
                    mv: crate::frame::MotionVector::ZERO,
                };
                if !hdr.is_intra() {
                    for list in 0..2 {
                        let r = m.ref_frame[list];
                        if r > INTRA_FRAME as i8 {
                            let ref_idx = usize::from(hdr.ref_frame_idx[r as usize - LAST_FRAME]);
                            let dist = get_relative_dist(
                                self.refs[ref_idx].order_hint,
                                hdr.order_hint,
                                &seq,
                            );
                            if dist < 0 {
                                let mv = m.mv[list];
                                if i32::from(mv.row).abs() <= REFMVS_LIMIT
                                    && i32::from(mv.col).abs() <= REFMVS_LIMIT
                                {
                                    best = SavedMv { ref_frame: r, mv };
                                }
                            }
                        }
                    }
                }
                mvs.push(best);
            }
            Arc::from(mvs)
        } else {
            Arc::from([])
        };
        let ref_frame_arc = Arc::new(ref_frame);
        for i in 0..NUM_REF_FRAMES {
            if (hdr.refresh_frame_flags & (1_u8 << i)) != 0 {
                let mut slot = RefSlot {
                    valid: true,
                    frame_type: hdr.frame_type as u8,
                    frame_id: hdr.current_frame_id,
                    order_hint: hdr.order_hint,
                    upscaled_width: hdr.upscaled_width,
                    frame_width: hdr.frame_width,
                    frame_height: hdr.frame_height,
                    render_width: hdr.render_width,
                    render_height: hdr.render_height,
                    mi_cols: hdr.mi_cols,
                    mi_rows: hdr.mi_rows,
                    subsampling_x: seq.subsampling_x,
                    subsampling_y: seq.subsampling_y,
                    bit_depth: seq.bit_depth,
                    mono_chrome: seq.mono_chrome,
                    frame: Some(Arc::clone(&ref_frame_arc)),
                    saved_cdfs: saved_cdfs.as_ref().map(Arc::clone),
                    saved_order_hints: hdr.order_hints,
                    saved_gm_params: hdr.gm_params,
                    saved_seg_ids: Arc::clone(&saved_seg),
                    saved_mvs: Arc::clone(&saved_mvs),
                    saved_lf_ref_deltas: hdr.loop_filter_ref_deltas,
                    saved_lf_mode_deltas: hdr.loop_filter_mode_deltas,
                    saved_feature_enabled: hdr.feature_enabled,
                    saved_feature_data: hdr.feature_data,
                    film_grain: hdr.film_grain.clone(),
                    showable_frame: hdr.showable_frame,
                };
                if hdr.frame_type as u8 == 0 {
                    slot.saved_order_hints[i] = hdr.order_hint;
                }
                self.refs[i] = slot;
            }
        }

        // 5. Film grain (applied only on displayed output, never ref frames!)
        if hdr.show_frame {
            if hdr.film_grain.apply_grain {
                let grain_bytes = grain_working_bytes(
                    display_w as usize,
                    display_h as usize,
                    seq.subsampling_x,
                    seq.subsampling_y,
                    seq.mono_chrome,
                )?;
                self.check_budget(Self::finalize_grain_extra_bytes(
                    &planes,
                    &ref_frame_arc,
                    grain_bytes,
                    hdr.refresh_frame_flags,
                ))?;
                let mut out_frame = ref_frame_arc.try_clone()?;
                apply_film_grain(
                    &mut planes,
                    strides,
                    display_w as usize,
                    display_h as usize,
                    seq.num_planes,
                    seq.subsampling_x,
                    seq.subsampling_y,
                    seq.bit_depth,
                    seq.color_info.matrix_coefficients == MatrixCoefficients::Identity,
                    &hdr.film_grain,
                )?;
                for plane in 0..seq.num_planes {
                    let (pw, ph, dst_stride) = out_frame.plane_dims(plane);
                    let src_stride = strides[plane];
                    let src = &planes[plane];
                    if let Some(dst_plane) = out_frame.plane_mut(plane) {
                        for r in 0..ph {
                            for c in 0..pw {
                                dst_plane.set(r * dst_stride + c, src[r * src_stride + c]);
                            }
                        }
                    }
                }
                self.out_queue.push_back(Frame {
                    inner: Arc::new(out_frame),
                });
            } else {
                self.out_queue.push_back(Frame {
                    inner: ref_frame_arc,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managed::{ColorInfo, ColorPrimaries, ColorRange, TransferCharacteristics};

    #[test]
    fn retained_bytes_deduplicates_arc_refs_and_enforces_shared_cap() -> Result<()> {
        let mut dec = CoreDecoder::new(Settings::default())?;
        let color = ColorInfo {
            primaries: ColorPrimaries::Unspecified,
            transfer_characteristics: TransferCharacteristics::Unspecified,
            matrix_coefficients: MatrixCoefficients::Unspecified,
            color_range: ColorRange::Limited,
        };
        let frame = Arc::new(DecodedFrame::try_new(
            64, 64, 64, 64, 1, 1, false, 8, color,
        )?);
        let one_bytes = frame.allocated_bytes();
        for slot in &mut dec.refs {
            slot.valid = true;
            slot.frame = Some(Arc::clone(&frame));
        }
        assert_eq!(dec.retained_bytes(), one_bytes);
        assert!(dec.check_budget(MAX_FRAME_BUFFER_BYTES - one_bytes).is_ok());
        assert!(matches!(
            dec.check_budget(MAX_FRAME_BUFFER_BYTES - one_bytes + 1),
            Err(Error::ResourceLimit(_))
        ));
        dec.pending_tile_seen.reserve_exact(64);
        assert!(dec.retained_bytes() >= one_bytes + 64);
        dec.clear_pending();
        assert_eq!(dec.retained_bytes(), one_bytes);

        // MotionField pre-allocation estimate must match actual allocated heap bytes.
        let mf_est = MotionField::estimate_bytes(16, 16);
        let mf = MotionField::try_new(16, 16)?;
        assert_eq!(mf_est, Some(mf.allocated_bytes()));
        assert!(mf.allocated_bytes() > 0);

        // Film grain scratch estimate must cover grain templates, noise_img, and stripes.
        let color_i32 =
            3 * 73 * 82 + 64 * 64 + 2 * (32 * 32) + 2 * (64 + 36) * 34 + 4 * (32 + 36) * 17;
        assert_eq!(
            grain_working_bytes(64, 64, 1, 1, false)?,
            u64::try_from(color_i32 * std::mem::size_of::<i32>()).unwrap_or(0)
        );
        let mono_frame = DecodedFrame::try_new(64, 64, 64, 64, 1, 1, true, 8, color)?;
        let mono_extra = CoreDecoder::existing_frame_grain_extra_bytes(&mono_frame, 1, 1, true)?;
        let mono_expected = mono_frame
            .allocated_bytes()
            .saturating_add(64 * 64 * 2)
            .saturating_add(grain_working_bytes(64, 64, 1, 1, true)?);
        assert_eq!(mono_extra, mono_expected);

        // When refresh_frame_flags == 0, both the unretained ref_frame_arc and
        // its out_frame clone must be charged against the shared budget.
        let mut p0 = Vec::new();
        p0.try_reserve_exact(64 * 64)
            .map_err(|_| Error::OutOfMemory)?;
        let planes = [p0, Vec::new(), Vec::new()];
        let planes_bytes = CoreDecoder::planes_capacity_bytes(&planes);
        let grain_b = grain_working_bytes(64, 64, 1, 1, true)?;
        let unretained_extra =
            CoreDecoder::finalize_grain_extra_bytes(&planes, &mono_frame, grain_b, 0);
        let retained_extra =
            CoreDecoder::finalize_grain_extra_bytes(&planes, &mono_frame, grain_b, 1);
        assert_eq!(
            unretained_extra,
            planes_bytes + mono_frame.allocated_bytes().saturating_mul(2) + grain_b
        );
        assert_eq!(
            retained_extra,
            planes_bytes + mono_frame.allocated_bytes() + grain_b
        );
        assert_eq!(
            unretained_extra - retained_extra,
            mono_frame.allocated_bytes()
        );

        // Caller-supplied memory_limit_bytes tightens the shared cap below 1 GiB.
        let capped_dec = CoreDecoder::new(Settings {
            memory_limit_bytes: 1024,
            ..Settings::default()
        })?;
        assert!(capped_dec.check_budget(1024).is_ok());
        assert!(matches!(
            capped_dec.check_budget(1025),
            Err(Error::ResourceLimit(_))
        ));

        // Failing finalize_frame must release all remaining pending allocations.
        let mut failing_dec = CoreDecoder::new(Settings::default())?;
        failing_dec.pending_tile_seen.reserve_exact(128);
        assert!(failing_dec.retained_bytes() >= 128);
        assert!(failing_dec.finalize_frame().is_err());
        assert_eq!(failing_dec.retained_bytes(), 0);
        Ok(())
    }

    #[test]
    fn intrabc_adapts_only_intrabc_mv_context_leaving_inter_untouched() -> Result<()> {
        const IBC_OBU: &[u8] = include_bytes!("../tests/intrabc_256x256.obu");
        let mut dec = CoreDecoder::new(Settings::default())?;
        assert!(dec.decode(IBC_OBU)?.is_some());
        let saved = dec.refs[0]
            .saved_cdfs
            .as_ref()
            .ok_or_else(|| Error::invalid("expected saved_cdfs on intrabc keyframe"))?;
        let default_mv = crate::cdf::MvCdfs::default_cdfs();
        // Inter MV context (0) must remain completely untouched after decoding intrabc blocks.
        assert_eq!(saved.mv[0], default_mv);
        // Intrabc MV context (1) must have adapted from the default tables.
        assert_ne!(saved.mv[1], default_mv);
        // Inheriting saved_cdfs into a subsequent inter frame preserves mv[0] untouched.
        let mut loaded = TileCdfs::new_boxed(0);
        loaded.copy_from(saved);
        assert_eq!(loaded.mv[0], default_mv);
        Ok(())
    }
}
