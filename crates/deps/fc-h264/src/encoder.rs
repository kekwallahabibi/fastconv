//! Constrained-Baseline CAVLC encoder: I slices (intra 4x4 / 16x16) and
//! P slices (integer-pel motion estimation with 16x16 / 16x8 / 8x16 / 8x8
//! partitions), local decode loop for reference reconstruction.

use crate::EncodeError;
use crate::YuvPlanes;
use crate::bitstream::{BitWriter, push_nal};
use crate::cavlc_enc::{encode_block, forward_dc4, forward_transform4, quantize4};
use crate::mb::{
    MbState, Picture, SliceCtx, SliceKind, gather_neighbours, predict_chroma, predict_intra4x4,
    predict_intra16x16,
};
use crate::params::{PicParams, ScalingLists, SeqParams};
use crate::pic::RefEntry;
use crate::reconstruct::{predict_inter_mb, scaling_list4_index};
use crate::tables::ZIGZAG4;

/// Encoder speed/quality preset (mirrors the upstream naming).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Preset {
    /// Fast integer-pel motion estimation, simple mode decisions.
    Fast,
    /// Balanced (default): same search, slightly wider refinement.
    #[default]
    Balanced,
    /// Quality: wider motion search window.
    Quality,
}

/// Encoder configuration (fields used by the pipeline are honoured;
/// lookahead/scenecut/mbtree are accepted for compatibility — this
/// encoder is strictly low-delay, one access unit per `encode_planes`).
#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub width: usize,
    pub height: usize,
    pub qp: u8,
    pub preset: Preset,
    pub gop_size: u32,
    pub framerate: f32,
    pub bitrate: u32,
    pub lookahead: u32,
    pub scenecut: u32,
    pub mbtree: bool,
}

impl EncoderConfig {
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            qp: 26,
            preset: Preset::Balanced,
            gop_size: 250,
            framerate: 30.0,
            bitrate: 0,
            lookahead: 40,
            scenecut: 40,
            mbtree: true,
        }
    }

    /// Estimated encoder working set in bytes.
    #[must_use]
    pub fn memory_estimate(&self) -> MemoryEstimate {
        let coded_w = self.width.div_ceil(16).saturating_mul(16);
        let coded_h = self.height.div_ceil(16).saturating_mul(16);
        let per_ref = coded_w.saturating_mul(coded_h) / 2 * 3;
        // MbState byte size measured from its fields: ~60 B/MB of scalar
        // arrays plus 36 B per 4x4 block (x16/MB) ≈ 660 B/MB (rounded up
        // to a conservative 672).
        let nmb = coded_w.saturating_mul(coded_h) / 256;
        let mb_arrays = nmb.saturating_mul(672);
        // Live set inside encode_picture: source + reconstruction +
        // previous reference pictures (3 frames), one MbState, the
        // slice writer's reserved bound, and the final access-unit
        // assembly buffer sized from actual payload lengths (charged
        // at 2 bytes/sample + slack, its reservation bound).
        let coded_pixels = coded_w.saturating_mul(coded_h);
        // Retained slice writer (can grow past its initial reservation
        // on high-entropy frames) + final assembly buffer, bounded
        // conservatively at 5 B/sample + slack.
        let scratch = coded_pixels.saturating_mul(5).saturating_add(32_768);
        MemoryEstimate {
            per_ref_frame: per_ref,
            ref_frames: 2,
            mb_arrays,
            hpel_cache: 0,
            scratch,
            total: per_ref
                .saturating_mul(3)
                .saturating_add(mb_arrays)
                .saturating_add(scratch),
        }
    }
}

/// Estimated memory footprint of an [`Encoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryEstimate {
    pub per_ref_frame: usize,
    pub ref_frames: usize,
    pub mb_arrays: usize,
    pub hpel_cache: usize,
    pub scratch: usize,
    pub total: usize,
}

/// Low-delay Baseline H.264 encoder.
pub struct Encoder {
    cfg: EncoderConfig,
    mb_w: usize,
    mb_h: usize,
    prev: Option<Picture>,
    frame_num: u32,
    since_idr: u32,
    idr_pic_id: u32,
    rc_qp: i32,
    prev_frame_bits: u64,
    scaling: ScalingLists,
}

type Res<T> = Result<T, EncodeError>;

impl Encoder {
    /// Create an encoder for `cfg`.
    ///
    /// # Errors
    /// Returns [`EncodeError::InvalidGeometry`] for zero/odd dimensions,
    /// [`EncodeError::InvalidQp`] for QP above 51, and
    /// [`EncodeError::InvalidRateControl`] for a positive bitrate with a
    /// non-positive framerate.
    pub fn new(cfg: EncoderConfig) -> Res<Self> {
        if cfg.width == 0
            || cfg.height == 0
            || !cfg.width.is_multiple_of(2)
            || !cfg.height.is_multiple_of(2)
        {
            return Err(EncodeError::InvalidGeometry);
        }
        if cfg.qp > 51 {
            return Err(EncodeError::InvalidQp);
        }
        if cfg.bitrate > 0 && (!cfg.framerate.is_finite() || cfg.framerate <= 0.0) {
            return Err(EncodeError::InvalidRateControl);
        }
        let mb_w = cfg.width.div_ceil(16);
        let mb_h = cfg.height.div_ceil(16);
        let rc_qp = i32::from(cfg.qp);
        Ok(Self {
            cfg,
            mb_w: mb_w.max(1),
            mb_h: mb_h.max(1),
            prev: None,
            frame_num: 0,
            since_idr: u32::MAX,
            idr_pic_id: 0,
            rc_qp,
            prev_frame_bits: 0,
            scaling: ScalingLists::default(),
        })
    }

    /// Encode one frame from borrowed planes; returns one Annex-B access
    /// unit (SPS/PPS included on IDR pictures).
    ///
    /// # Errors
    /// Returns [`EncodeError::InvalidGeometry`] when the plane geometry
    /// does not match the encoder configuration, and
    /// [`EncodeError::OutOfMemory`] when a fallible allocation fails.
    pub fn encode_planes(&mut self, planes: &YuvPlanes<'_>) -> Res<Vec<u8>> {
        if planes.width != self.cfg.width || planes.height != self.cfg.height {
            return Err(EncodeError::InvalidGeometry);
        }
        // YuvPlanes fields are public: re-validate lengths/strides here
        // (mirroring YuvPlanes::new) so a directly constructed value
        // cannot reach copy_planes with short buffers and panic.
        {
            let (w, h) = (planes.width, planes.height);
            let (cw, ch) = (w / 2, h / 2);
            let need_y = planes
                .stride_y
                .checked_mul(h.saturating_sub(1))
                .and_then(|v| v.checked_add(w));
            let need_c = planes
                .stride_c
                .checked_mul(ch.saturating_sub(1))
                .and_then(|v| v.checked_add(cw));
            let valid = planes.stride_y >= w
                && planes.stride_c >= cw
                && need_y.is_some_and(|n| planes.y.len() >= n)
                && need_c.is_some_and(|n| planes.u.len() >= n && planes.v.len() >= n);
            if !valid {
                return Err(EncodeError::InvalidGeometry);
            }
        }
        // Materialise coded-size source planes.
        let (sw, _sh) = (self.cfg.width, self.cfg.height);
        let mut src = Picture::new(sw.div_ceil(16) * 16, self.cfg.height.div_ceil(16) * 16)
            .map_err(|_| EncodeError::OutOfMemory)?;
        copy_planes(&mut src, planes);
        let is_idr = self.since_idr >= self.cfg.gop_size.max(1) || self.prev.is_none();
        // Rate control: adjust QP from previous frame size.
        let mut qp = if self.cfg.bitrate > 0 {
            if self.prev_frame_bits > 0 {
                // Bits per frame (bitrate is bps; framerate was validated
                // finite and positive in new() whenever bitrate > 0).
                let target = f64::from(self.cfg.bitrate) / f64::from(self.cfg.framerate);
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "prev_frame_bits is bounded by coded picture size (far below 2^52), so the f64 conversion is exact"
                )]
                let ratio = self.prev_frame_bits as f64 / target.max(1.0);
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "the rounded QP adjustment is clamped to the 4..=51 QP range on the next line"
                )]
                let adj = (6.0 * ratio.log2()).round() as i32;
                self.rc_qp = (self.rc_qp + adj).clamp(4, 51);
            }
            self.rc_qp
        } else {
            i32::from(self.cfg.qp)
        };
        let _ = &mut qp;
        // IDR pictures must signal frame_num == 0 (spec §7.4.3).
        if is_idr {
            self.frame_num = 0;
        }
        let out = self.encode_picture(&src, is_idr)?;
        self.prev_frame_bits = (out.len() as u64) * 8;
        if is_idr {
            // The IDR picture itself counts toward the GOP size.
            self.since_idr = 1;
            self.idr_pic_id = self.idr_pic_id.wrapping_add(1) & 0xffff;
        } else {
            self.since_idr = self.since_idr.saturating_add(1);
        }
        self.frame_num = self.frame_num.wrapping_add(1) % 256;
        Ok(out)
    }

    /// Encode an owned frame.
    ///
    /// # Errors
    /// As [`Encoder::encode_planes`], plus
    /// [`EncodeError::InvalidGeometry`] when the frame planes do not
    /// satisfy the tight-stride geometry checks.
    pub fn encode(&mut self, frame: &crate::YuvFrame) -> Res<Vec<u8>> {
        match YuvPlanes::tight(frame.width, frame.height, &frame.y, &frame.u, &frame.v) {
            Some(p) => self.encode_planes(&p),
            None => Err(EncodeError::InvalidGeometry),
        }
    }

    /// Flush (low-delay: nothing buffered).
    pub fn flush(&mut self) -> Vec<u8> {
        Vec::new()
    }

    fn encode_picture(&mut self, src: &Picture, is_idr: bool) -> Res<Vec<u8>> {
        let cfg = self.cfg.clone();
        let mut out: Vec<u8> = Vec::new();
        // NAL payloads are collected first; the assembly buffer is
        // reserved fallibly from their actual lengths before copying.
        let mut nals: Vec<(u8, Vec<u8>)> = Vec::new();
        if is_idr {
            let mut w = BitWriter::new();
            w.reserve_bound(1024);
            SeqParams::write_encoder_sps(
                &mut w,
                src.coded_w,
                src.coded_h,
                self.cfg.width,
                self.cfg.height,
            );
            w.rbsp_trailing();
            if w.failed() {
                return Err(EncodeError::OutOfMemory);
            }
            nals.push((0x67, w.into_bytes()));
            let mut w = BitWriter::new();
            w.reserve_bound(1024);
            PicParams::write_encoder_pps(&mut w);
            w.rbsp_trailing();
            if w.failed() {
                return Err(EncodeError::OutOfMemory);
            }
            nals.push((0x68, w.into_bytes()));
        }
        let qp = if cfg.bitrate > 0 {
            self.rc_qp
        } else {
            i32::from(cfg.qp)
        };
        let slice_kind = if is_idr { SliceKind::I } else { SliceKind::P };
        // Reconstruction picture + MB state (mirrors decoder).
        let mut recon =
            Picture::new(src.coded_w, src.coded_h).map_err(|_| EncodeError::OutOfMemory)?;
        let mut st =
            MbState::new(self.mb_w, self.mb_h).map_err(|_| EncodeError::InvalidGeometry)?;
        let sps_dummy = encoder_sps_stub(src.coded_w, src.coded_h);
        let pps_dummy = encoder_pps_stub();
        let mut w = BitWriter::new();
        // Reserve the whole slice packet bound once (CAVLC output is
        // well under 1 byte/sample plus emulation-prevention overhead).
        w.reserve_bound(
            src.coded_w
                .saturating_mul(src.coded_h)
                .saturating_mul(4)
                .saturating_div(3)
                .saturating_add(8192),
        );
        write_slice_header(
            &mut w,
            self.frame_num,
            slice_kind,
            is_idr,
            self.idr_pic_id,
            qp,
        );
        let dpb_prev: &[Picture] = match &self.prev {
            Some(p) => std::slice::from_ref(p),
            None => &[],
        };
        for mb_y in 0..i32::try_from(self.mb_h).unwrap_or(0) {
            for mb_x in 0..i32::try_from(self.mb_w).unwrap_or(0) {
                encode_mb(
                    &mut w,
                    src,
                    &mut recon,
                    &mut st,
                    dpb_prev,
                    slice_kind,
                    qp,
                    mb_x,
                    mb_y,
                    &sps_dummy,
                    &pps_dummy,
                    &self.scaling,
                    cfg.preset,
                );
            }
        }
        w.rbsp_trailing();
        if w.failed() {
            return Err(EncodeError::OutOfMemory);
        }
        let header = if is_idr { 0x65 } else { 0x41 };
        nals.push((header, w.into_bytes()));
        // Reserve the exact assembly total (start code + header byte +
        // payload per NAL) fallibly before copying anything.
        let mut total = 0_usize;
        for (_, payload) in &nals {
            total = total
                .checked_add(payload.len() + 5)
                .ok_or(EncodeError::OutOfMemory)?;
        }
        out.try_reserve_exact(total)
            .map_err(|_| EncodeError::OutOfMemory)?;
        for (hdr, payload) in &nals {
            push_nal(&mut out, *hdr, payload);
        }
        // Keep reconstruction as next reference (post-processed by caller
        // deblocking? encoder disables deblocking in-stream).
        self.prev = Some(recon);
        Ok(out)
    }
}

fn encoder_sps_stub(w: usize, h: usize) -> SeqParams {
    SeqParams {
        profile_idc: 66,
        level_idc: 30,
        sps_id: 0,
        log2_max_frame_num: 8,
        poc_type: 2,
        log2_max_poc_lsb: 0,
        delta_pic_order_always_zero: false,
        offset_for_non_ref_pic: 0,
        offset_for_top_to_bottom_field: 0,
        offsets_cycle: Vec::new(),
        max_num_ref_frames: 1,
        mb_width: u32::try_from(w.div_ceil(16)).unwrap_or(1),
        mb_height: u32::try_from(h.div_ceil(16)).unwrap_or(1),
        frame_mbs_only: true,
        mb_adaptive_frame_field: false,
        direct_8x8_inference: true,
        width: u32::try_from(w).unwrap_or(0),
        height: u32::try_from(h).unwrap_or(0),
        crop_left: 0,
        crop_right: 0,
        crop_top: 0,
        crop_bottom: 0,
        scaling: ScalingLists::default(),
        has_scaling: false,
    }
}

fn encoder_pps_stub() -> PicParams {
    PicParams {
        pps_id: 0,
        sps_id: 0,
        entropy_cabac: false,
        bottom_field_poc_present: false,
        num_ref_l0_default: 1,
        num_ref_l1_default: 1,
        weighted_pred: false,
        weighted_bipred_idc: 0,
        pic_init_qp: 26,
        chroma_qp_offset: 0,
        deblocking_control_present: true,
        constrained_intra_pred: false,
        redundant_pic_cnt_present: false,
        transform_8x8: false,
        second_chroma_qp_offset: 0,
        scaling: ScalingLists::default(),
    }
}

fn write_slice_header(
    w: &mut BitWriter,
    frame_num: u32,
    kind: SliceKind,
    idr: bool,
    idr_pic_id: u32,
    qp: i32,
) {
    w.ue(0); // first_mb_in_slice
    w.ue(match kind {
        SliceKind::I => 2,
        SliceKind::P => 0,
        SliceKind::B => 1,
        SliceKind::Sp => 3,
        SliceKind::Si => 4,
    });
    w.ue(0); // pps_id
    w.write_bits(frame_num % 256, 8);
    if idr {
        w.ue(idr_pic_id);
    }
    if matches!(kind, SliceKind::P | SliceKind::B) {
        w.write_bit(0); // num_ref_idx_active_override_flag
        w.write_bit(0); // ref_pic_list_modification_flag_l0
        if kind == SliceKind::B {
            w.write_bit(0); // ref_pic_list_modification_flag_l1
        }
    }
    // dec_ref_pic_marking (nal_ref_idc != 0 for our slices)
    if idr {
        w.write_bit(0); // no_output_of_prior_pics_flag
        w.write_bit(0); // long_term_reference_flag
    } else {
        w.write_bit(0); // adaptive_ref_pic_marking_mode_flag
    }
    w.se(qp - 26); // slice_qp_delta
    w.ue(1); // disable_deblocking_filter_idc = 1
}

fn copy_planes(dst: &mut Picture, planes: &YuvPlanes<'_>) {
    let grab =
        |src: &[u8], stride: usize, plane: &mut [u8], dst_stride: usize, w: usize, h: usize| {
            for y in 0..h {
                let s = y * stride;
                let d = y * dst_stride;
                plane[d..d + w].copy_from_slice(&src[s..s + w]);
            }
        };
    grab(
        planes.y,
        planes.stride_y,
        &mut dst.y,
        dst.stride,
        planes.width,
        planes.height,
    );
    grab(
        planes.u,
        planes.stride_c,
        &mut dst.u,
        dst.stride_c,
        planes.chroma_width(),
        planes.chroma_height(),
    );
    grab(
        planes.v,
        planes.stride_c,
        &mut dst.v,
        dst.stride_c,
        planes.chroma_width(),
        planes.chroma_height(),
    );
}

// ---------------------------------------------------------------------------
// MB encoding.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncShape {
    IntraNxN,
    Intra16,
    Inter16,
    Inter16x8,
    Inter8x16,
    Inter8x8,
}

#[derive(Debug, Clone, Copy)]
struct EncPart {
    bx: i32,
    by: i32,
    bw: i32,
    bh: i32,
    mv: (i32, i32),
}

struct MbDecision {
    shape: EncShape,
    intra4_modes: [i32; 16],
    intra16_mode: i32,
    chroma_mode: i32,
    parts: Vec<EncPart>,
}

fn sad_block(src: &[u8], src_stride: usize, pred: &[u8], pw: usize, ph: usize) -> i64 {
    let mut s: i64 = 0;
    for y in 0..ph {
        for x in 0..pw {
            s += i64::from(
                (i32::from(src[y * src_stride + x]) - i32::from(pred[y * pw + x])).unsigned_abs(),
            );
        }
    }
    s
}

fn src_block(src: &Picture, x0: usize, y0: usize, w: usize, h: usize, out: &mut [u8]) {
    for y in 0..h {
        out[y * w..(y + 1) * w]
            .copy_from_slice(&src.y[(y0 + y) * src.stride + x0..(y0 + y) * src.stride + x0 + w]);
    }
}

fn src_block_c(
    src: &Picture,
    comp: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    out: &mut [u8],
) {
    let (plane, stride) = if comp == 0 {
        (&src.u, src.stride_c)
    } else {
        (&src.v, src.stride_c)
    };
    for y in 0..h {
        out[y * w..(y + 1) * w]
            .copy_from_slice(&plane[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + w]);
    }
}

fn most_probable_mode_enc(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
) -> i32 {
    crate::cavlc_dec::most_probable_intra_mode(st, slice_id, mb_x, mb_y, bx, by, false)
}

/// Best intra4x4 mode for one block (by SAD on the current recon state).
#[allow(clippy::too_many_arguments)]
fn best_intra4_mode(
    src: &Picture,
    recon: &Picture,
    st: &MbState,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    tmp_src: &mut [u8; 16],
) -> (i32, i64, [u8; 16]) {
    src_block(
        src,
        (mb_x).cast_unsigned() as usize * 16 + (bx).cast_unsigned() as usize * 4,
        (mb_y).cast_unsigned() as usize * 16 + (by).cast_unsigned() as usize * 4,
        4,
        4,
        tmp_src,
    );
    let nb = gather_neighbours(
        recon,
        st,
        0,
        mb_x,
        mb_y,
        mb_x * 16 + bx * 4,
        mb_y * 16 + by * 4,
        4,
        4,
        0,
    );
    let (ta, la) = intra_avail_enc(st, mb_x, mb_y);
    let ta = ta || by > 0;
    let la = la || bx > 0;
    let mut best_mode = 2_i32;
    let mut best_cost = i64::MAX;
    let mut best_pred = [128_u8; 16];
    for mode in 0..9_i32 {
        // Availability restrictions (spec §8.3.4.4): modes needing the top
        // row are {0,3,4,5,6,7}; modes needing the left column are {1,4,5,6,8}.
        if !ta && matches!(mode, 0 | 3 | 4 | 5 | 6 | 7) {
            continue;
        }
        if !la && matches!(mode, 1 | 4 | 5 | 6 | 8) {
            continue;
        }
        let mut pred = [0_u8; 16];
        predict_intra4x4(&nb, mode, ta, la, &mut pred);
        let c = sad_block(tmp_src, 4, &pred, 4, 4);
        if c < best_cost {
            best_cost = c;
            best_mode = mode;
            best_pred = pred;
        }
    }
    (best_mode, best_cost, best_pred)
}

fn intra_avail_enc(st: &MbState, mb_x: i32, mb_y: i32) -> (bool, bool) {
    (
        st.mb_available(mb_x, mb_y - 1, 0).is_some(),
        st.mb_available(mb_x - 1, mb_y, 0).is_some(),
    )
}

fn best_chroma_mode(
    src: &Picture,
    recon: &Picture,
    st: &MbState,
    mb_x: i32,
    mb_y: i32,
) -> (i32, i64) {
    let mut us = [0_u8; 64];
    let mut vs = [0_u8; 64];
    src_block_c(
        src,
        0,
        (mb_x).cast_unsigned() as usize * 8,
        (mb_y).cast_unsigned() as usize * 8,
        8,
        8,
        &mut us,
    );
    src_block_c(
        src,
        1,
        (mb_x).cast_unsigned() as usize * 8,
        (mb_y).cast_unsigned() as usize * 8,
        8,
        8,
        &mut vs,
    );
    let (show, topre) = intra_avail_enc(st, mb_x, mb_y);
    let mut best = (2_i32, i64::MAX);
    for plane in [1_u8, 2_u8] {
        let nb = gather_neighbours(recon, st, 0, mb_x, mb_y, mb_x * 8, mb_y * 8, 8, 8, plane);
        for mode in 0..4_i32 {
            let mut pred = [0_u8; 64];
            predict_chroma(&nb, mode, show, topre, &mut pred);
            let target = if plane == 1 { &us } else { &vs };
            let c = sad_block(target, 8, &pred, 8, 8);
            if plane == 1 && c < best.1 {
                // combined eval below overrides; store per-plane best
            }
            let _ = (c, plane);
        }
    }
    // Combined U+V evaluation.
    let mut best_mode = 0_i32;
    let mut best_cost = i64::MAX;
    for mode in 0..4_i32 {
        // Chroma availability: Horizontal needs left, Vertical top, Plane both.
        if mode == 1 && !topre {
            continue;
        }
        if mode == 2 && !show {
            continue;
        }
        if mode == 3 && !(show && topre) {
            continue;
        }
        let mut total = 0_i64;
        for plane in [1_u8, 2_u8] {
            let nb = gather_neighbours(recon, st, 0, mb_x, mb_y, mb_x * 8, mb_y * 8, 8, 8, plane);
            let mut pred = [0_u8; 64];
            predict_chroma(&nb, mode, show, topre, &mut pred);
            let target = if plane == 1 { &us } else { &vs };
            total += sad_block(target, 8, &pred, 8, 8);
        }
        if total < best_cost {
            best_cost = total;
            best_mode = mode;
        }
    }
    best = (best_mode, best_cost);
    best
}

fn best_intra16_mode(
    src: &Picture,
    recon: &Picture,
    st: &MbState,
    mb_x: i32,
    mb_y: i32,
) -> (i32, i64) {
    let nb = gather_neighbours(recon, st, 0, mb_x, mb_y, mb_x * 16, mb_y * 16, 16, 16, 0);
    let (ta, la) = intra_avail_enc(st, mb_x, mb_y);
    let mut srcb = [0_u8; 256];
    src_block(
        src,
        (mb_x).cast_unsigned() as usize * 16,
        (mb_y).cast_unsigned() as usize * 16,
        16,
        16,
        &mut srcb,
    );
    let mut best = (2_i32, i64::MAX);
    for mode in 0..4_i32 {
        // Availability: Vertical needs top, Horizontal needs left, Plane both.
        if mode == 0 && !ta {
            continue;
        }
        if mode == 1 && !la {
            continue;
        }
        if mode == 3 && !(ta && la) {
            continue;
        }
        let mut pred = [0_u8; 256];
        predict_intra16x16(&nb, mode, ta, la, &mut pred);
        let c = sad_block(&srcb, 16, &pred, 16, 16);
        if c < best.1 {
            best = (mode, c);
        }
    }
    best
}

fn me_search(
    src: &Picture,
    prev: &Picture,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    range: i32,
) -> ((i32, i32), i64) {
    let mut best_mv = (0_i32, 0_i32);
    let mut best_cost = i64::MAX;
    let mut sbuf = [0_u8; 256];
    src_block(
        src,
        (x0).cast_unsigned() as usize,
        (y0).cast_unsigned() as usize,
        (w).cast_unsigned() as usize,
        (h).cast_unsigned() as usize,
        &mut sbuf[..(w * h).cast_unsigned() as usize],
    );
    for dy in -range..=range {
        for dx in -range..=range {
            let mut cost: i64 = 0;
            'outer: for yy in 0..h {
                for xx in 0..w {
                    let px = (x0 + dx + xx)
                        .clamp(0, i32::try_from(prev.coded_w).unwrap_or(0) - 1)
                        .cast_unsigned() as usize;
                    let py = (y0 + dy + yy)
                        .clamp(0, i32::try_from(prev.coded_h).unwrap_or(0) - 1)
                        .cast_unsigned() as usize;
                    let pv = prev.y[py * prev.stride + px];
                    let sv = sbuf[(yy * w + xx).cast_unsigned() as usize];
                    cost += i64::from((i32::from(sv) - i32::from(pv)).unsigned_abs());
                    if cost >= best_cost {
                        break 'outer;
                    }
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_mv = (dx * 4, dy * 4);
            }
        }
    }
    (best_mv, best_cost)
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
fn decide_mb(
    src: &Picture,
    recon: &mut Picture,
    st: &mut MbState,
    dpb: &[Picture],
    kind: SliceKind,
    mb_x: i32,
    mb_y: i32,
    qp: i32,
    preset: Preset,
) -> MbDecision {
    let intra_as_is =
        |shape: EncShape, modes: [i32; 16], m16: i32, chroma: i32, parts: Vec<EncPart>| {
            MbDecision {
                shape,
                intra4_modes: modes,
                intra16_mode: m16,
                chroma_mode: chroma,
                parts,
            }
        };
    // Intra NxN cost: evaluate greedily against the live reconstruction
    // (exact neighbour feedback), saving and restoring this MB's region
    // and state entries afterwards. The previous implementation cloned
    // the whole picture+state per MB (O(picture) per MB, quadratic).
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    let (saved_is_intra, saved_intra4x4) = (st.mb_is_intra[mb_idx], st.mb_intra4x4[mb_idx]);
    st.mb_is_intra[mb_idx] = true;
    st.mb_intra4x4[mb_idx] = true;
    let mut saved_intra4 = [0_i8; 16];
    let mut intra4_idxs = [0_usize; 16];
    for (n, &(bx, by)) in crate::mb::BLOCK4_ORDER.iter().enumerate() {
        let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
        intra4_idxs[n] = idx;
        saved_intra4[n] = st.intra4[idx];
    }
    let (ox0, oy0) = (
        (mb_x).cast_unsigned() as usize * 16,
        (mb_y).cast_unsigned() as usize * 16,
    );
    let mut saved_y = [0_u8; 256];
    for y in 0..16_usize {
        for x in 0..16_usize {
            saved_y[y * 16 + x] = recon.y[(oy0 + y) * recon.stride + ox0 + x];
        }
    }
    let mut saved_u = [0_u8; 64];
    let mut saved_v = [0_u8; 64];
    for y in 0..8_usize {
        for x in 0..8_usize {
            saved_u[y * 8 + x] = recon.u[(oy0 / 2 + y) * recon.stride_c + ox0 / 2 + x];
            saved_v[y * 8 + x] = recon.v[(oy0 / 2 + y) * recon.stride_c + ox0 / 2 + x];
        }
    }
    let mut modes = [2_i32; 16];
    let mut cost_nxn: i64 = 0;
    let mut tmp = [0_u8; 16];
    for &(bx, by) in &crate::mb::BLOCK4_ORDER {
        let (mode, _c, pred) = best_intra4_mode(src, recon, st, mb_x, mb_y, bx, by, &mut tmp);
        modes[(by * 4 + bx).cast_unsigned() as usize] = mode;
        let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
        st.intra4[idx] = i8::try_from(mode).unwrap_or(-1);
        // Exact reconstruction feedback: quantize the residual and write
        // the reconstructed block (not just the prediction) into scratch,
        // so later blocks decide against the same neighbours the decoder
        // will use. Cost accumulates reconstruction SAD, not prediction SAD.
        let mut resid = [0_i32; 16];
        for i in 0..16_usize {
            resid[i] = i32::from(tmp[i]) - i32::from(pred[i]);
        }
        let coeff = forward_transform4(&resid);
        // Encoder scaling lists are flat 16 (no signalling), matching simulate_mb's default lists.
        let flat = [16_u8; 16];
        let levels = quantize4(&coeff, qp, &flat);
        let mut deq = crate::reconstruct::dequant4(&levels, qp, &flat);
        let ox = (mb_x).cast_unsigned() as usize * 16 + (bx).cast_unsigned() as usize * 4;
        let oy = (mb_y).cast_unsigned() as usize * 16 + (by).cast_unsigned() as usize * 4;
        crate::reconstruct::add_residual4_to_pic(recon, ox, oy, &mut deq, &pred, 0, false);
        let mut recon_blk = [0_u8; 16];
        for y in 0..4_usize {
            for x in 0..4_usize {
                recon_blk[y * 4 + x] = recon.y[(oy + y) * recon.stride + ox + x];
            }
        }
        cost_nxn += sad_block(&tmp, 4, &recon_blk, 4, 4);
    }
    // Restore this MB's region/state: the chosen encoding replays the
    // decision into recon itself.
    for y in 0..16_usize {
        for x in 0..16_usize {
            recon.y[(oy0 + y) * recon.stride + ox0 + x] = saved_y[y * 16 + x];
        }
    }
    for y in 0..8_usize {
        for x in 0..8_usize {
            recon.u[(oy0 / 2 + y) * recon.stride_c + ox0 / 2 + x] = saved_u[y * 8 + x];
            recon.v[(oy0 / 2 + y) * recon.stride_c + ox0 / 2 + x] = saved_v[y * 8 + x];
        }
    }
    st.mb_is_intra[mb_idx] = saved_is_intra;
    st.mb_intra4x4[mb_idx] = saved_intra4x4;
    for (n, &idx) in intra4_idxs.iter().enumerate() {
        st.intra4[idx] = saved_intra4[n];
    }
    let (cmode, ccost) = best_chroma_mode(src, recon, st, mb_x, mb_y);
    cost_nxn += ccost;
    let (mode16, cost16raw) = best_intra16_mode(src, recon, st, mb_x, mb_y);
    let cost16 = cost16raw + ccost;
    let lambda = i64::from(qp) + 8;
    let intra_choice = if cost_nxn + lambda < cost16 {
        (EncShape::IntraNxN, cost_nxn)
    } else {
        (EncShape::Intra16, cost16)
    };
    if kind != SliceKind::P || dpb.is_empty() {
        return intra_as_is(intra_choice.0, modes, mode16, cmode, Vec::new());
    }
    let prev = &dpb[0];
    let range = match preset {
        Preset::Quality => 24,
        _ => 16,
    };
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    let (mv16, c16) = me_search(src, prev, x0, y0, 16, 16, range);
    let mut best = (
        c16 + lambda,
        EncShape::Inter16,
        vec![EncPart {
            bx: 0,
            by: 0,
            bw: 4,
            bh: 4,
            mv: mv16,
        }],
    );
    // 16x8
    {
        let (m0, c0) = me_search(src, prev, x0, y0, 16, 8, range);
        let (m1, c1) = me_search(src, prev, x0, y0 + 8, 16, 8, range);
        let c = c0 + c1 + 2 * lambda;
        if c < best.0 {
            best = (
                c,
                EncShape::Inter16x8,
                vec![
                    EncPart {
                        bx: 0,
                        by: 0,
                        bw: 4,
                        bh: 2,
                        mv: m0,
                    },
                    EncPart {
                        bx: 0,
                        by: 2,
                        bw: 4,
                        bh: 2,
                        mv: m1,
                    },
                ],
            );
        }
    }
    // 8x16
    {
        let (m0, c0) = me_search(src, prev, x0, y0, 8, 16, range);
        let (m1, c1) = me_search(src, prev, x0 + 8, y0, 8, 16, range);
        let c = c0 + c1 + 2 * lambda;
        if c < best.0 {
            best = (
                c,
                EncShape::Inter8x16,
                vec![
                    EncPart {
                        bx: 0,
                        by: 0,
                        bw: 2,
                        bh: 4,
                        mv: m0,
                    },
                    EncPart {
                        bx: 2,
                        by: 0,
                        bw: 2,
                        bh: 4,
                        mv: m1,
                    },
                ],
            );
        }
    }
    // 8x8
    {
        let r8 = range / 2;
        let mut parts = Vec::new();
        let mut c: i64 = 4 * lambda;
        for py in 0..2_i32 {
            for px in 0..2_i32 {
                let (m, cc) = me_search(src, prev, x0 + px * 8, y0 + py * 8, 8, 8, r8);
                c += cc;
                parts.push(EncPart {
                    bx: px * 2,
                    by: py * 2,
                    bw: 2,
                    bh: 2,
                    mv: m,
                });
            }
        }
        if c < best.0 {
            best = (c, EncShape::Inter8x8, parts);
        }
    }
    if best.0 < intra_choice.1 {
        intra_as_is(best.1, modes, mode16, cmode, best.2)
    } else {
        intra_as_is(intra_choice.0, modes, mode16, cmode, Vec::new())
    }
}

struct SimOut {
    luma_levels: [[i32; 16]; 16],
    luma_dc: [i32; 16],
    chroma_dc_u: [i32; 4],
    chroma_dc_v: [i32; 4],
    chroma_ac: [[i32; 16]; 8],
    cbp_luma: u8,
    cbp_chroma: u8,
    mvds: Vec<(i32, i32)>,
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
fn simulate_mb(
    src: &Picture,
    recon: &mut Picture,
    st: &mut MbState,
    dpb: &[Picture],
    ctx: &SliceCtx,
    dec: &MbDecision,
    qp: i32,
    scaling: &ScalingLists,
    mb_x: i32,
    mb_y: i32,
) -> SimOut {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    let x0 = (mb_x).cast_unsigned() as usize * 16;
    let y0 = (mb_y).cast_unsigned() as usize * 16;
    let mut out = SimOut {
        luma_levels: [[0; 16]; 16],
        luma_dc: [0; 16],
        chroma_dc_u: [0; 4],
        chroma_dc_v: [0; 4],
        chroma_ac: [[0; 16]; 8],
        cbp_luma: 0,
        cbp_chroma: 0,
        mvds: Vec::new(),
    };
    st.mb_slice[mb_idx] = 0;
    st.mb_qp[mb_idx] = u8::try_from(qp.clamp(0, 51)).unwrap_or(0);
    let is_intra = matches!(dec.shape, EncShape::IntraNxN | EncShape::Intra16);
    st.mb_is_intra[mb_idx] = is_intra;
    // Prediction.
    let mut pred = crate::reconstruct::MbPrediction::default();
    match dec.shape {
        EncShape::IntraNxN => {
            // Modes are written into st first (decoder order), prediction
            // then proceeds block by block inside the residual loop below
            // using the recon picture. Store modes now.
            for (i, &m) in dec.intra4_modes.iter().enumerate() {
                let idx = st
                    .block4_index(
                        mb_x * 4 + i32::try_from(i % 4).unwrap_or(0),
                        mb_y * 4 + i32::try_from(i / 4).unwrap_or(0),
                    )
                    .unwrap_or(0);
                st.intra4[idx] = i8::try_from(m).unwrap_or(-1);
            }
            st.chroma_mode[mb_idx] = i8::try_from(dec.chroma_mode).unwrap_or(-1);
            st.mb_intra4x4[mb_idx] = true;
        }
        EncShape::Intra16 => {
            st.intra16[mb_idx] = i8::try_from(dec.intra16_mode).unwrap_or(-1);
            st.chroma_mode[mb_idx] = i8::try_from(dec.chroma_mode).unwrap_or(-1);
            let pic_ref: &Picture = recon;
            crate::reconstruct::predict_intra16_mb(pic_ref, st, 0, mb_x, mb_y, &mut pred.luma);
        }
        _ => {
            // Fill MVs/refs and compute MV predictors (for syntax) in decoder
            // order: per partition, predict first (neighbours see only earlier
            // partitions, marked coded4), then commit this partition's MV.
            for part in &dec.parts {
                let dir = if part.bw == 4 && part.bh == 2 {
                    if part.by == 0 { 1 } else { 2 }
                } else if part.bw == 2 && part.bh == 4 {
                    if part.bx == 0 { 2 } else { 3 }
                } else {
                    0
                };
                let pred_mv = crate::mb::pred_motion(
                    st,
                    0,
                    mb_x,
                    mb_y,
                    mb_x * 4 + part.bx,
                    mb_y * 4 + part.by,
                    part.bw,
                    part.bh,
                    crate::mb::List::L0,
                    0,
                    dir,
                );
                out.mvds
                    .push((part.mv.0 - pred_mv.0, part.mv.1 - pred_mv.1));
                for yy in part.by..part.by + part.bh {
                    for xx in part.bx..part.bx + part.bw {
                        let idx = st.w4() * (mb_y * 4 + yy).cast_unsigned() as usize
                            + (mb_x * 4 + xx).cast_unsigned() as usize;
                        st.mv_l0[idx] = part.mv;
                        st.ref_l0[idx] = 0;
                        st.coded4[idx] = true;
                    }
                }
            }
            predict_inter_mb(st, dpb, ctx, mb_x, mb_y, &mut pred);
        }
    }
    // Luma residual.
    let mut srcb = [0_u8; 256];
    src_block(src, x0, y0, 16, 16, &mut srcb);
    if dec.shape == EncShape::Intra16 {
        // DC values from block means.
        let mut mean = [0_i32; 16];
        for (i, m) in mean.iter_mut().enumerate() {
            let (bx, by) = (i % 4, i / 4);
            let mut sum = 0_i32;
            for y in 0..4_usize {
                for x in 0..4_usize {
                    sum += i32::from(srcb[(by * 4 + y) * 16 + bx * 4 + x])
                        - i32::from(pred.luma[(by * 4 + y) * 16 + bx * 4 + x]);
                }
            }
            *m = (sum + 8) >> 4;
        }
        let qmul = (crate::mb::level_scale4(qp, 0) * i32::from(scaling.list4[0][0]))
            << (qp.div_euclid(6) + 2);
        let mut had = [0_i32; 16];
        for i in 0..16 {
            had[i] = (mean[i] * 16384) / qmul.max(1);
        }
        let dc_levels = forward_dc4(&had);
        // dc_levels currently = H(had); need H(had)/4 rounded per element:
        let mut dclev = [0_i32; 16];
        for i in 0..16 {
            let v = dc_levels[i];
            dclev[i] = if v >= 0 {
                (v + 8) >> 4
            } else {
                -((-v + 8) >> 4)
            };
        }
        out.luma_dc = dclev;
        let had_back = crate::mb::hadamard4_dc(&dclev);
        let mut any = false;
        for &(bx_i, by_i) in &crate::mb::BLOCK4_ORDER {
            let i = (by_i * 4 + bx_i).cast_unsigned() as usize;
            let (bx, by) = (
                (bx_i).cast_unsigned() as usize,
                (by_i).cast_unsigned() as usize,
            );
            let dc_val = ((had_back[i] * qmul) + 128) >> 8;
            // DC contribution per sample via idct of DC-only block.
            let contrib = dc_contrib(dc_val);
            let mut resid = [0_i32; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    let idx = y * 4 + x;
                    resid[idx] = i32::from(srcb[(by * 4 + y) * 16 + bx * 4 + x])
                        - i32::from(pred.luma[(by * 4 + y) * 16 + bx * 4 + x])
                        - contrib;
                }
            }
            let coeff = forward_transform4(&resid);
            let levels = quantize4(&coeff, qp, &scaling.list4[0]);
            // Zero the DC coefficient position (carried by DC block).
            let mut lv = levels;
            lv[0] = 0;
            out.luma_levels[i] = lv;
            if lv.iter().any(|&v| v != 0) {
                any = true;
            }
            let idx = st
                .block4_index(
                    mb_x * 4 + i32::try_from(bx).unwrap_or(0),
                    mb_y * 4 + i32::try_from(by).unwrap_or(0),
                )
                .unwrap_or(0);
            st.nz_luma4[idx] = u8::try_from(lv.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
            st.nz_luma_ac[mb_idx * 16 + i] = st.nz_luma4[idx];
            // Recon block.
            let mut deq = crate::reconstruct::dequant4(&lv, qp, &scaling.list4[0]);
            deq[0] = dc_val;
            let mut pb = [0_u8; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    pb[y * 4 + x] = pred.luma[(by * 4 + y) * 16 + bx * 4 + x];
                }
            }
            crate::reconstruct::add_residual4_to_pic(
                recon,
                x0 + bx * 4,
                y0 + by * 4,
                &mut deq,
                &pb,
                0,
                false,
            );
        }
        out.cbp_luma = if any { 15 } else { 0 };
        st.nz_luma_dc[mb_idx] =
            u8::try_from(dclev.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
    } else if dec.shape == EncShape::IntraNxN {
        for &(bx, by) in &crate::mb::BLOCK4_ORDER {
            let i = (by * 4 + bx).cast_unsigned() as usize;
            let mut pb = [0_u8; 16];
            {
                let pic_ref: &Picture = recon;
                crate::reconstruct::predict_intra_block4(
                    pic_ref, st, 0, mb_x, mb_y, bx, by, &mut pb,
                );
            }
            let mut resid = [0_i32; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    resid[y * 4 + x] = i32::from(
                        srcb[((by).cast_unsigned() as usize * 4 + y) * 16
                            + (bx).cast_unsigned() as usize * 4
                            + x],
                    ) - i32::from(pb[y * 4 + x]);
                }
            }
            let coeff = forward_transform4(&resid);
            let levels = quantize4(&coeff, qp, &scaling.list4[0]);
            out.luma_levels[i] = levels;
            let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
            let nz = u8::try_from(levels.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
            st.nz_luma4[idx] = nz;
            if nz > 0 {
                out.cbp_luma |= 1 << ((by / 2) * 2 + (bx / 2));
            }
            let mut deq = crate::reconstruct::dequant4(&levels, qp, &scaling.list4[0]);
            crate::reconstruct::add_residual4_to_pic(
                recon,
                x0 + (bx).cast_unsigned() as usize * 4,
                y0 + (by).cast_unsigned() as usize * 4,
                &mut deq,
                &pb,
                0,
                false,
            );
        }
    } else {
        for i in 0..16_usize {
            let (bx, by) = (i % 4, i / 4);
            let mut resid = [0_i32; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    resid[y * 4 + x] = i32::from(srcb[(by * 4 + y) * 16 + bx * 4 + x])
                        - i32::from(pred.luma[(by * 4 + y) * 16 + bx * 4 + x]);
                }
            }
            let coeff = forward_transform4(&resid);
            let levels = quantize4(&coeff, qp, &scaling.list4[scaling_list4_index(false, 0)]);
            out.luma_levels[i] = levels;
            let idx = st
                .block4_index(
                    mb_x * 4 + i32::try_from(bx).unwrap_or(0),
                    mb_y * 4 + i32::try_from(by).unwrap_or(0),
                )
                .unwrap_or(0);
            let nz = u8::try_from(levels.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
            st.nz_luma4[idx] = nz;
            if nz > 0 {
                out.cbp_luma |= 1 << ((by / 2) * 2 + (bx / 2));
            }
            let mut pb = [0_u8; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    pb[y * 4 + x] = pred.luma[(by * 4 + y) * 16 + bx * 4 + x];
                }
            }
            let mut deq = crate::reconstruct::dequant4(
                &levels,
                qp,
                &scaling.list4[scaling_list4_index(false, 0)],
            );
            crate::reconstruct::add_residual4_to_pic(
                recon,
                x0 + bx * 4,
                y0 + by * 4,
                &mut deq,
                &pb,
                0,
                false,
            );
        }
    }
    // Chroma.
    let qp_c = (i32::from(crate::tables::CHROMA_QP8[(qp.clamp(0, 51)).cast_unsigned() as usize]))
        .clamp(0, 51);
    let mut pred_u = [0_u8; 64];
    let mut pred_v = [0_u8; 64];
    if is_intra {
        let pic_ref: &Picture = recon;
        crate::reconstruct::predict_chroma_mb(pic_ref, st, 0, mb_x, mb_y, 1, &mut pred_u);
        crate::reconstruct::predict_chroma_mb(pic_ref, st, 0, mb_x, mb_y, 2, &mut pred_v);
    } else {
        pred_u.copy_from_slice(&pred.u);
        pred_v.copy_from_slice(&pred.v);
    }
    simulate_chroma(
        src, recon, st, scaling, is_intra, qp_c, mb_x, mb_y, &pred_u, &pred_v, &mut out,
    );
    st.cbp_luma[mb_idx] = out.cbp_luma;
    st.cbp_chroma[mb_idx] = out.cbp_chroma;
    out
}

const fn dc_contrib(dc_val: i32) -> i32 {
    // Sample contribution of a DC-only block through idct4 (+32 rounding).
    (dc_val + 32) >> 6
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter coordinates follow spec process notation (x/y/z block positions)"
)]
fn simulate_chroma(
    src: &Picture,
    recon: &mut Picture,
    st: &mut MbState,
    scaling: &ScalingLists,
    intra: bool,
    qp_c: i32,
    mb_x: i32,
    mb_y: i32,
    pred_u: &[u8; 64],
    pred_v: &[u8; 64],
    out: &mut SimOut,
) {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    let cx0 = (mb_x).cast_unsigned() as usize * 8;
    let cy0 = (mb_y).cast_unsigned() as usize * 8;
    let mut any_chroma = false;
    let mut any_ac = false;
    for comp in 0..2_usize {
        let pred = if comp == 0 { pred_u } else { pred_v };
        let list_idx = scaling_list4_index(intra, comp + 1);
        let mut srcp = [0_u8; 64];
        src_block_c(src, comp, cx0, cy0, 8, 8, &mut srcp);
        // Per-block means.
        let mut mean = [0_i32; 4];
        for (bi, m) in mean.iter_mut().enumerate() {
            let (cx, cy) = (bi % 2, bi / 2);
            let mut sum = 0_i32;
            for y in 0..4_usize {
                for x in 0..4_usize {
                    sum += i32::from(srcp[(cy * 4 + y) * 8 + cx * 4 + x])
                        - i32::from(pred[(cy * 4 + y) * 8 + cx * 4 + x]);
                }
            }
            *m = (sum + 8) >> 4;
        }
        let qmul = (crate::mb::level_scale4(qp_c, 0) * i32::from(scaling.list4[list_idx][0]))
            << (qp_c.div_euclid(6) + 2);
        // Desired z (post-Hadamard) values give contribution via
        // dc_out>>6 with dc_out=(z*qmul)>>7 → z ≈ D*8192/qmul.
        let mut z = [0_i32; 4];
        for bi in 0..4 {
            z[bi] = (mean[bi] * 8192) / qmul.max(1);
        }
        // Invert 2x2 Hadamard: dc = H2(z)/4 with H2 as in decoder.
        let (a, b, c, d) = (z[0], z[1], z[2], z[3]);
        let e = a - b;
        let aa = a + b;
        let bb = c - d;
        let cc = c + d;
        let _ = (e, aa, bb, cc);
        // Decoder: e'=a-b; aa'=a+b; bb'=c-d; cc'=c+d; out=(aa'+cc', e'+bb', aa'-cc', e'-bb')
        // Inverse is the same matrix /4.
        let inv = |v: i32| -> i32 {
            if v >= 0 {
                (v + 2) >> 2
            } else {
                -((-v + 2) >> 2)
            }
        };
        let dclev = [
            inv(a + b + c + d),
            inv(a - b + c - d),
            inv(a + b - c - d),
            inv(a - b - c + d),
        ];
        if comp == 0 {
            out.chroma_dc_u = dclev;
            st.nz_chroma_dc_u[mb_idx] =
                u8::try_from(dclev.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
        } else {
            out.chroma_dc_v = dclev;
            st.nz_chroma_dc_v[mb_idx] =
                u8::try_from(dclev.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
        }
        // Recompute decoder DC contributions from dclev (exact simulation).
        let (da, db, dc2, dd) = (dclev[0], dclev[1], dclev[2], dclev[3]);
        let e2 = da - db;
        let aa2 = da + db;
        let bb2 = dc2 - dd;
        let cc2 = dc2 + dd;
        let dc_out = [
            ((aa2 + cc2) * qmul) >> 7,
            ((e2 + bb2) * qmul) >> 7,
            ((aa2 - cc2) * qmul) >> 7,
            ((e2 - bb2) * qmul) >> 7,
        ];
        for bi in 0..4_usize {
            let (cx, cy) = (bi % 2, bi / 2);
            let contrib = dc_contrib(dc_out[bi]);
            let mut resid = [0_i32; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    resid[y * 4 + x] = i32::from(srcp[(cy * 4 + y) * 8 + cx * 4 + x])
                        - i32::from(pred[(cy * 4 + y) * 8 + cx * 4 + x])
                        - contrib;
                }
            }
            let coeff = forward_transform4(&resid);
            let levels = quantize4(&coeff, qp_c, &scaling.list4[list_idx]);
            let mut lv = levels;
            lv[0] = 0;
            out.chroma_ac[comp * 4 + bi] = lv;
            let nz = u8::try_from(lv.iter().filter(|&&v| v != 0).count()).unwrap_or(255);
            st.nz_chroma_ac[mb_idx * 8 + comp * 4 + bi] = nz;
            if nz > 0 {
                any_ac = true;
            }
            // Recon.
            let mut deq = crate::reconstruct::dequant4(&lv, qp_c, &scaling.list4[list_idx]);
            deq[0] = dc_out[bi];
            let mut o = [0_i32; 16];
            crate::mb::idct4(&mut deq, &mut o);
            for y in 0..4_usize {
                for x in 0..4_usize {
                    let idx = y * 4 + x;
                    let v = i32::from(pred[(cy * 4 + y) * 8 + cx * 4 + x]) + o[idx];
                    let py = cy0 + cy * 4 + y;
                    let px = cx0 + cx * 4 + x;
                    if comp == 0 {
                        recon.u[py * recon.stride_c + px] = crate::mb::clip1(v);
                    } else {
                        recon.v[py * recon.stride_c + px] = crate::mb::clip1(v);
                    }
                }
            }
        }
        if dclev.iter().any(|&v| v != 0) {
            any_chroma = true;
        }
    }
    out.cbp_chroma = if any_ac { 2 } else { u8::from(any_chroma) };
}

fn cbp_golomb_index(cbp_luma: u8, cbp_chroma: u8, intra_nxn: bool) -> u32 {
    let target = cbp_luma | (cbp_chroma << 4);
    let table: &[u8; 48] = if intra_nxn {
        &crate::tables::GOLOMB_TO_INTRA4X4_CBP
    } else {
        &crate::tables::GOLOMB_TO_INTER_CBP
    };
    table
        .iter()
        .position(|&v| v == target)
        .map_or(0, |i| u32::try_from(i).unwrap_or(0))
}

fn intra16_mb_type(mode: i32, cbp_luma: u8, cbp_chroma: u8) -> u32 {
    let cbp = cbp_luma | (cbp_chroma << 4);
    for mt in 1..=24_u32 {
        let v = (mt - 1) as usize;
        let m = i32::try_from(v % 4).unwrap_or(0);
        let c = [
            0_u8, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 15, 15, 15, 15, 31, 31, 31, 31, 47, 47,
            47, 47,
        ][v];
        if m == mode && c == cbp {
            return mt;
        }
    }
    1
}

fn n_c_of(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32, bx: i32, by: i32) -> i32 {
    crate::cavlc_dec::pred_non_zero(
        crate::cavlc_dec::neighbour_nz(st, slice_id, mb_x * 4 + bx - 1, mb_y * 4 + by),
        crate::cavlc_dec::neighbour_nz(st, slice_id, mb_x * 4 + bx, mb_y * 4 + by - 1),
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
fn encode_mb(
    w: &mut BitWriter,
    src: &Picture,
    recon: &mut Picture,
    st: &mut MbState,
    dpb: &[Picture],
    kind: SliceKind,
    qp: i32,
    mb_x: i32,
    mb_y: i32,
    _sps: &SeqParams,
    _pps: &PicParams,
    scaling: &ScalingLists,
    preset: Preset,
) {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    st.mb_slice[mb_idx] = 0;
    st.mb_skipped[mb_idx] = false;
    st.mb_direct[mb_idx] = false;
    st.intra16[mb_idx] = -1;
    let is_p = kind == SliceKind::P && !dpb.is_empty();
    let ctx = SliceCtx {
        kind,
        qp,
        refs0: if is_p {
            vec![RefEntry {
                dpb_index: 0,
                poc: 0,
                frame_num: 0,
                is_long_term: false,
                long_term_idx: 0,
            }]
        } else {
            Vec::new()
        },
        refs1: Vec::new(),
        weighted_pred: false,
        weighted_bipred: 0,
        pred_weight0: Vec::new(),
        pred_weight1: Vec::new(),
        direct_spatial: false,
        num_ref_l0: 1,
        num_ref_l1: 1,
        poc_curr: 0,
        direct_8x8_inference: true,
    };
    if kind == SliceKind::P {
        w.ue(0); // mb_skip_run (never skip)
    }
    let dec = decide_mb(src, recon, st, dpb, kind, mb_x, mb_y, qp, preset);
    let sim = simulate_mb(src, recon, st, dpb, &ctx, &dec, qp, scaling, mb_x, mb_y);
    // mb_type (intra types are offset in P/B slices).
    let intra_base: u32 = match kind {
        SliceKind::P | SliceKind::Sp => 5,
        SliceKind::B => 23,
        _ => 0,
    };
    match dec.shape {
        EncShape::IntraNxN => w.ue(intra_base),
        EncShape::Intra16 => {
            w.ue(intra_base + intra16_mb_type(dec.intra16_mode, sim.cbp_luma, sim.cbp_chroma));
        }
        EncShape::Inter16 => w.ue(0),
        EncShape::Inter16x8 => w.ue(1),
        EncShape::Inter8x16 => w.ue(2),
        EncShape::Inter8x8 => w.ue(3),
    }
    if dec.shape == EncShape::IntraNxN {
        for &(bx, by) in &crate::mb::BLOCK4_ORDER {
            let i = (by * 4 + bx).cast_unsigned() as usize;
            let pred = most_probable_mode_enc(st, 0, mb_x, mb_y, bx, by);
            let mode = dec.intra4_modes[i];
            if mode == pred {
                w.write_bit(1);
            } else {
                w.write_bit(0);
                let rem = mode - i32::from(mode > pred);
                w.write_bits(rem.cast_unsigned(), 3);
            }
        }
    }
    if matches!(dec.shape, EncShape::IntraNxN | EncShape::Intra16) {
        w.ue(dec.chroma_mode.max(0).cast_unsigned());
    }
    if dec.shape == EncShape::Inter8x8 {
        // All partitions use a single MV per 8x8 (sub_mb_type 0).
        for _ in 0..4 {
            w.ue(0);
        }
    }
    if !matches!(dec.shape, EncShape::IntraNxN | EncShape::Intra16) {
        for &(dx, dy) in &sim.mvds {
            w.se(dx);
            w.se(dy);
        }
    }
    if dec.shape != EncShape::Intra16 {
        let idx = cbp_golomb_index(
            sim.cbp_luma,
            sim.cbp_chroma,
            dec.shape == EncShape::IntraNxN,
        );
        w.ue(idx);
    }
    if sim.cbp_luma != 0 || sim.cbp_chroma != 0 || dec.shape == EncShape::Intra16 {
        w.se(0);
    }
    // Residuals.
    if dec.shape == EncShape::Intra16 {
        let nc = n_c_of(st, 0, mb_x, mb_y, 0, 0);
        // encode DC block (levels are dclev in raster order)
        encode_block(w, &sim.luma_dc, &ZIGZAG4, nc, false);
        if sim.cbp_luma != 0 {
            for &(bx, by) in &crate::mb::BLOCK4_ORDER {
                let i = (by * 4 + bx).cast_unsigned() as usize;
                let n_c = ac_count_enc(st, mb_x, mb_y, bx, by);
                encode_block(w, &sim.luma_levels[i], &ZIGZAG4[1..], n_c, false);
            }
        }
    } else {
        for (qi, &(bx, by)) in crate::mb::BLOCK4_ORDER.iter().enumerate() {
            if sim.cbp_luma & (1 << (qi / 4)) != 0 {
                let i = (by * 4 + bx).cast_unsigned() as usize;
                let n_c = n_c_of(st, 0, mb_x, mb_y, bx, by);
                encode_block(w, &sim.luma_levels[i], &ZIGZAG4, n_c, false);
            }
        }
    }
    if sim.cbp_chroma != 0 {
        let scan_dc: [u8; 4] = [0, 1, 2, 3];
        encode_block(w, &sim.chroma_dc_u, &scan_dc, 0, true);
        encode_block(w, &sim.chroma_dc_v, &scan_dc, 0, true);
        if sim.cbp_chroma == 2 {
            for comp in 0..2_usize {
                for bi in 0..4_usize {
                    let (cx, cy) = (
                        i32::try_from(bi % 2).unwrap_or(0),
                        i32::try_from(bi / 2).unwrap_or(0),
                    );
                    let n_c = chroma_ac_count_enc(st, mb_x, mb_y, comp, cx, cy);
                    encode_block(w, &sim.chroma_ac[comp * 4 + bi], &ZIGZAG4[1..], n_c, false);
                }
            }
        }
    }
    let _ = mb_idx;
    st.mark_mb_coded(mb_x, mb_y);
}

fn ac_count_enc(st: &MbState, mb_x: i32, mb_y: i32, bx: i32, by: i32) -> i32 {
    crate::cavlc_dec::pred_non_zero(
        crate::cavlc_dec::neighbour_nz(st, 0, mb_x * 4 + bx - 1, mb_y * 4 + by),
        crate::cavlc_dec::neighbour_nz(st, 0, mb_x * 4 + bx, mb_y * 4 + by - 1),
    )
}

fn chroma_ac_count_enc(st: &MbState, mb_x: i32, mb_y: i32, comp: usize, cx: i32, cy: i32) -> i32 {
    let get = |mx: i32, my: i32, ccx: usize, ccy: usize| -> i32 {
        match st.mb_available(mx, my, 0) {
            Some(i) => i32::from(st.nz_chroma_ac[i * 8 + comp * 4 + ccy * 2 + ccx]),
            None => 64,
        }
    };
    let a = if cx > 0 {
        get(
            mb_x,
            mb_y,
            (cx - 1).cast_unsigned() as usize,
            (cy).cast_unsigned() as usize,
        )
    } else {
        get(mb_x - 1, mb_y, 1, (cy).cast_unsigned() as usize)
    };
    let b = if cy > 0 {
        get(
            mb_x,
            mb_y,
            (cx).cast_unsigned() as usize,
            (cy - 1).cast_unsigned() as usize,
        )
    } else {
        get(mb_x, mb_y - 1, (cx).cast_unsigned() as usize, 1)
    };
    crate::cavlc_dec::pred_non_zero(a, b)
}
