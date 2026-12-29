//! Frame buffers, reference frame pool, per-MI block metadata, and motion
//! vector storage.

use std::sync::Arc;

use crate::cdf::TileCdfs;
use crate::enums::{
    FRAME_LF_COUNT, MAX_FRAME_BUFFER_BYTES, MAX_SEGMENTS, NUM_REF_FRAMES, REFS_PER_FRAME,
    RESTORE_NONE, SEG_LVL_MAX,
};
use crate::managed::{ColorInfo, Error, PixelLayout, Result};
use crate::obu::{FilmGrainParams, GlobalMotionParams, SequenceHeader};

/// Signed motion vector in 1/8-pixel luma precision (`mv[0]` = row/y, `mv[1]` = col/x).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MotionVector {
    pub(crate) row: i16,
    pub(crate) col: i16,
}

impl MotionVector {
    pub(crate) const ZERO: Self = Self { row: 0, col: 0 };

    pub(crate) const fn is_zero(self) -> bool {
        self.row == 0 && self.col == 0
    }
}

/// Per-plane backing storage (exact 8-bit `u8` or 10/12-bit `u16`).
#[derive(Clone, Debug)]
pub(crate) enum PlaneData {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl PlaneData {
    pub(crate) fn try_zeroed_u8(len: usize) -> Result<Self> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
        buf.resize(len, 0);
        Ok(Self::U8(buf))
    }

    pub(crate) fn try_zeroed_u16(len: usize) -> Result<Self> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
        buf.resize(len, 0);
        Ok(Self::U16(buf))
    }

    pub(crate) fn try_zeroed(len: usize, bit_depth: u8) -> Result<Self> {
        if bit_depth == 8 {
            Self::try_zeroed_u8(len)
        } else {
            Self::try_zeroed_u16(len)
        }
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> u16 {
        match self {
            Self::U8(v) => u16::from(v[idx]),
            Self::U16(v) => v[idx],
        }
    }

    #[inline]
    pub(crate) fn set(&mut self, idx: usize, val: u16) {
        match self {
            Self::U8(v) => {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "8-bit plane stores 0..=255"
                )]
                {
                    v[idx] = val.min(255) as u8;
                }
            }
            Self::U16(v) => v[idx] = val,
        }
    }

    pub(crate) fn as_u8(&self) -> &[u8] {
        match self {
            Self::U8(v) => v.as_slice(),
            Self::U16(_) => &[],
        }
    }

    pub(crate) fn as_u16(&self) -> &[u16] {
        match self {
            Self::U16(v) => v.as_slice(),
            Self::U8(_) => &[],
        }
    }
}

/// Owned planar decoded frame (padded to coded `mi_cols * 4` x `mi_rows * 4`
/// during reconstruction, exposed at display `width x height` via `Frame`).
#[derive(Clone, Debug)]
pub(crate) struct DecodedFrame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) uv_width: u32,
    pub(crate) uv_height: u32,
    pub(crate) y_stride: usize,
    pub(crate) uv_stride: usize,
    pub(crate) bit_depth: u8,
    pub(crate) layout: PixelLayout,
    pub(crate) color_info: ColorInfo,
    pub(crate) y: PlaneData,
    pub(crate) u: Option<PlaneData>,
    pub(crate) v: Option<PlaneData>,
}

impl DecodedFrame {
    /// Allocates a new frame with checked byte budget before reservation (`R-MEM-01/02`).
    pub(crate) fn try_new(
        display_w: u32,
        display_h: u32,
        stride_y: usize,
        rows_y: usize,
        sub_x: u8,
        sub_y: u8,
        mono_chrome: bool,
        bit_depth: u8,
        color_info: ColorInfo,
    ) -> Result<Self> {
        let layout = match (mono_chrome, sub_x, sub_y) {
            (true, _, _) => PixelLayout::I400,
            (false, 1, 1) => PixelLayout::I420,
            (false, 1, 0) => PixelLayout::I422,
            (false, _, _) => PixelLayout::I444,
        };
        let uv_width = if mono_chrome {
            0
        } else {
            display_w.div_ceil(1_u32 << sub_x)
        };
        let uv_height = if mono_chrome {
            0
        } else {
            display_h.div_ceil(1_u32 << sub_y)
        };
        let uv_stride = if mono_chrome {
            0
        } else {
            stride_y.div_ceil(1_usize << sub_x)
        };
        let uv_rows = if mono_chrome {
            0
        } else {
            rows_y.div_ceil(1_usize << sub_y)
        };
        let y_len = stride_y
            .checked_mul(rows_y)
            .ok_or_else(|| Error::limit("Y plane size overflow"))?;
        let uv_len = uv_stride
            .checked_mul(uv_rows)
            .ok_or_else(|| Error::limit("UV plane size overflow"))?;
        let sample_bytes = if bit_depth == 8 { 1_u64 } else { 2_u64 };
        let total_samples = u64::try_from(y_len)
            .ok()
            .and_then(|yl| {
                u64::try_from(uv_len).ok().and_then(|uvl| {
                    yl.checked_add(uvl.checked_mul(2)?)?
                        .checked_mul(sample_bytes)
                })
            })
            .ok_or_else(|| Error::limit("frame buffer bytes overflow"))?;
        if total_samples > MAX_FRAME_BUFFER_BYTES {
            return Err(Error::limit("frame buffer exceeds 1 GiB cap"));
        }
        let y = PlaneData::try_zeroed(y_len, bit_depth)?;
        let (u, v) = if mono_chrome {
            (None, None)
        } else {
            (
                Some(PlaneData::try_zeroed(uv_len, bit_depth)?),
                Some(PlaneData::try_zeroed(uv_len, bit_depth)?),
            )
        };
        Ok(Self {
            width: display_w,
            height: display_h,
            uv_width,
            uv_height,
            y_stride: stride_y,
            uv_stride,
            bit_depth,
            layout,
            color_info,
            y,
            u,
            v,
        })
    }

    pub(crate) fn try_clone(&self) -> Result<Self> {
        let clone_plane = |p: &PlaneData| -> Result<PlaneData> {
            match p {
                PlaneData::U8(v) => {
                    let mut out = Vec::new();
                    out.try_reserve_exact(v.len())
                        .map_err(|_| Error::OutOfMemory)?;
                    out.extend_from_slice(v);
                    Ok(PlaneData::U8(out))
                }
                PlaneData::U16(v) => {
                    let mut out = Vec::new();
                    out.try_reserve_exact(v.len())
                        .map_err(|_| Error::OutOfMemory)?;
                    out.extend_from_slice(v);
                    Ok(PlaneData::U16(out))
                }
            }
        };
        Ok(Self {
            width: self.width,
            height: self.height,
            uv_width: self.uv_width,
            uv_height: self.uv_height,
            y_stride: self.y_stride,
            uv_stride: self.uv_stride,
            bit_depth: self.bit_depth,
            layout: self.layout,
            color_info: self.color_info,
            y: clone_plane(&self.y)?,
            u: self.u.as_ref().map(clone_plane).transpose()?,
            v: self.v.as_ref().map(clone_plane).transpose()?,
        })
    }

    /// Returns exact heap capacity held by this frame's plane buffers (bytes).
    pub(crate) fn allocated_bytes(&self) -> u64 {
        let plane_bytes = |p: &PlaneData| -> usize {
            match p {
                PlaneData::U8(v) => v.capacity(),
                PlaneData::U16(v) => v.capacity().saturating_mul(std::mem::size_of::<u16>()),
            }
        };
        let total = plane_bytes(&self.y)
            .saturating_add(self.u.as_ref().map_or(0, plane_bytes))
            .saturating_add(self.v.as_ref().map_or(0, plane_bytes));
        u64::try_from(total).unwrap_or(u64::MAX)
    }

    pub(crate) fn y_u8(&self) -> &[u8] {
        self.y.as_u8()
    }

    pub(crate) fn u_u8(&self) -> Option<&[u8]> {
        self.u.as_ref().map(PlaneData::as_u8)
    }

    pub(crate) fn v_u8(&self) -> Option<&[u8]> {
        self.v.as_ref().map(PlaneData::as_u8)
    }

    pub(crate) fn y_u16(&self) -> &[u16] {
        self.y.as_u16()
    }

    pub(crate) fn u_u16(&self) -> Option<&[u16]> {
        self.u.as_ref().map(PlaneData::as_u16)
    }

    pub(crate) fn v_u16(&self) -> Option<&[u16]> {
        self.v.as_ref().map(PlaneData::as_u16)
    }

    pub(crate) fn plane(&self, p: usize) -> Option<&PlaneData> {
        match p {
            0 => Some(&self.y),
            1 => self.u.as_ref(),
            2 => self.v.as_ref(),
            _ => None,
        }
    }

    pub(crate) fn plane_mut(&mut self, p: usize) -> Option<&mut PlaneData> {
        match p {
            0 => Some(&mut self.y),
            1 => self.u.as_mut(),
            2 => self.v.as_mut(),
            _ => None,
        }
    }

    pub(crate) fn plane_dims(&self, p: usize) -> (usize, usize, usize) {
        if p == 0 {
            (self.width as usize, self.height as usize, self.y_stride)
        } else {
            (
                self.uv_width as usize,
                self.uv_height as usize,
                self.uv_stride,
            )
        }
    }

    pub(crate) fn read_sample(&self, p: usize, x: usize, y: usize) -> u16 {
        let (_, _, stride) = self.plane_dims(p);
        self.plane(p).map_or(0, |pl| pl.get(y * stride + x))
    }

    pub(crate) fn write_sample(&mut self, p: usize, x: usize, y: usize, val: u16) {
        let (_, _, stride) = self.plane_dims(p);
        if let Some(pl) = self.plane_mut(p) {
            pl.set(y * stride + x, val);
        }
    }
}

/// Per-4x4-MI block metadata stored across the frame (used by neighbor
/// contexts, deblocking loop filter, CDEF, and temporal MV projection).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MiInfo {
    pub(crate) y_mode: u8,
    pub(crate) uv_mode: u8,
    pub(crate) mi_size: u8,
    pub(crate) is_inter: bool,
    pub(crate) skip: bool,
    pub(crate) skip_mode: bool,
    pub(crate) segment_id: u8,
    pub(crate) ref_frame: [i8; 2],
    pub(crate) mv: [MotionVector; 2],
    pub(crate) interp_filter: [u8; 2],
    pub(crate) tx_size: u8,
    pub(crate) lf_tx_size_uv: u8,
    pub(crate) inter_tx_size: u8,
    pub(crate) tx_type: u8,
    pub(crate) lf_level: [u8; FRAME_LF_COUNT],
    pub(crate) palette_size: [u8; 2],
    pub(crate) compound_type: u8,
    pub(crate) comp_group_idx: u8,
    pub(crate) compound_idx: u8,
    pub(crate) motion_mode: u8,
    pub(crate) use_intrabc: bool,
    pub(crate) cdef_idx: i8,
    pub(crate) decoded: bool,
}

impl Default for MiInfo {
    fn default() -> Self {
        Self {
            y_mode: 0,
            uv_mode: 0,
            mi_size: 0,
            is_inter: false,
            skip: false,
            skip_mode: false,
            segment_id: 0,
            ref_frame: [0, -1],
            mv: [MotionVector::ZERO; 2],
            interp_filter: [0; 2],
            tx_size: 0,
            lf_tx_size_uv: 0,
            inter_tx_size: 0,
            tx_type: 0,
            lf_level: [0; FRAME_LF_COUNT],
            palette_size: [0; 2],
            compound_type: 0,
            comp_group_idx: 0,
            compound_idx: 1,
            motion_mode: 0,
            use_intrabc: false,
            cdef_idx: -1,
            decoded: false,
        }
    }
}

/// Loop restoration unit parameters for one restoration unit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RestorationUnit {
    pub(crate) rtype: u8,
    pub(crate) wiener_v: [i32; 3],
    pub(crate) wiener_h: [i32; 3],
    pub(crate) sgr_set: usize,
    pub(crate) sgr_xqd: [i32; 2],
}

impl Default for RestorationUnit {
    fn default() -> Self {
        Self {
            rtype: RESTORE_NONE,
            wiener_v: [0, 0, 0],
            wiener_h: [0, 0, 0],
            sgr_set: 0,
            sgr_xqd: [0, 0],
        }
    }
}

/// Motion vector entry saved for temporal MFMV projection in reference frames.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SavedMv {
    pub(crate) ref_frame: i8,
    pub(crate) mv: MotionVector,
}

/// A frame retained in one of the 8 reference frame slots.
#[derive(Clone, Debug)]
pub(crate) struct RefSlot {
    pub(crate) valid: bool,
    pub(crate) frame_type: u8,
    pub(crate) frame_id: u32,
    pub(crate) order_hint: u32,
    pub(crate) upscaled_width: u32,
    pub(crate) frame_width: u32,
    pub(crate) frame_height: u32,
    pub(crate) render_width: u32,
    pub(crate) render_height: u32,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
    pub(crate) subsampling_x: u8,
    pub(crate) subsampling_y: u8,
    pub(crate) bit_depth: u8,
    pub(crate) mono_chrome: bool,
    pub(crate) frame: Option<Arc<DecodedFrame>>,
    pub(crate) saved_cdfs: Option<Arc<TileCdfs>>,
    pub(crate) saved_order_hints: [u32; NUM_REF_FRAMES],
    pub(crate) saved_gm_params: [GlobalMotionParams; NUM_REF_FRAMES],
    pub(crate) saved_seg_ids: Arc<[u8]>,
    pub(crate) saved_mvs: Arc<[SavedMv]>,
    pub(crate) saved_lf_ref_deltas: [i8; NUM_REF_FRAMES],
    pub(crate) saved_lf_mode_deltas: [i8; 2],
    pub(crate) saved_feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(crate) saved_feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(crate) film_grain: FilmGrainParams,
    pub(crate) showable_frame: bool,
}

impl Default for RefSlot {
    fn default() -> Self {
        Self {
            valid: false,
            frame_type: 0,
            frame_id: 0,
            order_hint: 0,
            upscaled_width: 0,
            frame_width: 0,
            frame_height: 0,
            render_width: 0,
            render_height: 0,
            mi_cols: 0,
            mi_rows: 0,
            subsampling_x: 1,
            subsampling_y: 1,
            bit_depth: 8,
            mono_chrome: false,
            frame: None,
            saved_cdfs: None,
            saved_order_hints: [0; NUM_REF_FRAMES],
            saved_gm_params: [GlobalMotionParams::identity(); NUM_REF_FRAMES],
            saved_seg_ids: Arc::from([]),
            saved_mvs: Arc::from([]),
            saved_lf_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            saved_lf_mode_deltas: [0; 2],
            saved_feature_enabled: [[false; SEG_LVL_MAX]; MAX_SEGMENTS],
            saved_feature_data: [[0; SEG_LVL_MAX]; MAX_SEGMENTS],
            film_grain: FilmGrainParams::default(),
            showable_frame: false,
        }
    }
}

/// Validates that a reference slot is initialized, format-compatible, and
/// within AV1 Section 6.8.4 scaling bounds (`rw <= 2 * fw`, `fw <= 16 * rw`,
/// and equivalent bounds for height).
pub(crate) fn validate_ref_slot<'a>(
    slot: &'a RefSlot,
    frame_w: u32,
    frame_h: u32,
    seq: &SequenceHeader,
) -> Result<&'a DecodedFrame> {
    if !slot.valid {
        return Err(Error::invalid("inter block references empty slot"));
    }
    let rf = slot
        .frame
        .as_deref()
        .ok_or_else(|| Error::invalid("inter block reference slot missing frame"))?;
    if slot.bit_depth != seq.bit_depth
        || slot.subsampling_x != seq.subsampling_x
        || slot.subsampling_y != seq.subsampling_y
        || slot.mono_chrome != seq.mono_chrome
    {
        return Err(Error::invalid(
            "inter block references slot with mismatched format",
        ));
    }
    let rw = u64::from(slot.upscaled_width);
    let rh = u64::from(slot.frame_height);
    let fw = u64::from(frame_w);
    let fh = u64::from(frame_h);
    if rw == 0 || rh == 0 || rw > 2 * fw || fw > 16 * rw || rh > 2 * fh || fh > 16 * rh {
        return Err(Error::invalid(
            "reference frame dimensions exceed AV1 scaling limits",
        ));
    }
    Ok(rf)
}

/// Computes `get_relative_dist(a, b)` per Section 7.2.
#[must_use]
pub(crate) fn get_relative_dist(a: u32, b: u32, seq: &SequenceHeader) -> i32 {
    if !seq.enable_order_hint {
        return 0;
    }
    let m = 1_i32 << (seq.order_hint_bits - 1);
    #[allow(clippy::cast_possible_wrap, reason = "order_hint_bits <= 8")]
    let diff = (a as i32) - (b as i32);
    (diff & (m - 1)) - (diff & m)
}

/// Returns the index `0..7` in `ref_frame_idx` for a `LAST_FRAME..=ALTREF_FRAME` slot.
#[must_use]
pub(crate) const fn ref_slot_of(
    ref_frame: i8,
    ref_frame_idx: &[u8; REFS_PER_FRAME],
) -> Option<usize> {
    if ref_frame >= 1 && ref_frame <= 7 {
        #[allow(clippy::cast_sign_loss, reason = "checked 1..=7")]
        let idx = ref_frame_idx[(ref_frame - 1) as usize] as usize;
        Some(idx)
    } else {
        None
    }
}

/// Mirror helper for border extension: `Clip3(0, max_idx, coord)`.
#[inline]
#[must_use]
pub(crate) const fn clip_coord(coord: isize, len: usize) -> usize {
    if coord <= 0 || len == 0 {
        0
    } else {
        #[allow(clippy::cast_sign_loss, reason = "coord > 0")]
        let u = coord as usize;
        if u >= len { len - 1 } else { u }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managed::{ColorPrimaries, ColorRange, MatrixCoefficients, TransferCharacteristics};

    #[test]
    fn validate_ref_slot_uses_normative_scaling_direction() -> Result<()> {
        let seq = SequenceHeader {
            seq_profile: 0,
            still_picture: false,
            reduced_still_picture_header: false,
            equal_picture_interval: false,
            decoder_model_info_present_flag: false,
            buffer_delay_length_minus_1: 0,
            buffer_removal_time_length_minus_1: 0,
            frame_presentation_time_length_minus_1: 0,
            operating_points_cnt_minus_1: 0,
            operating_point_idc: [0; 32],
            decoder_model_present_for_this_op: [false; 32],
            frame_width_bits: 12,
            frame_height_bits: 12,
            max_frame_width: 3840,
            max_frame_height: 2160,
            frame_id_numbers_present_flag: false,
            delta_frame_id_length_minus_2: 0,
            additional_frame_id_length_minus_1: 0,
            use_128x128_superblock: false,
            enable_filter_intra: false,
            enable_intra_edge_filter: false,
            enable_interintra_compound: false,
            enable_masked_compound: false,
            enable_warped_motion: false,
            enable_dual_filter: false,
            enable_order_hint: false,
            enable_jnt_comp: false,
            enable_ref_frame_mvs: false,
            seq_force_screen_content_tools: 0,
            seq_force_integer_mv: 0,
            order_hint_bits: 0,
            enable_superres: false,
            enable_cdef: false,
            enable_restoration: false,
            bit_depth: 8,
            mono_chrome: false,
            num_planes: 3,
            subsampling_x: 1,
            subsampling_y: 1,
            chroma_sample_position: 0,
            separate_uv_delta_q: false,
            film_grain_params_present: false,
            color_info: ColorInfo {
                primaries: ColorPrimaries::Unspecified,
                transfer_characteristics: TransferCharacteristics::Unspecified,
                matrix_coefficients: MatrixCoefficients::Unspecified,
                color_range: ColorRange::Limited,
            },
        };
        let frame = Arc::new(DecodedFrame::try_new(
            640,
            360,
            640,
            360,
            1,
            1,
            false,
            8,
            seq.color_info,
        )?);
        let slot = RefSlot {
            valid: true,
            upscaled_width: 640,
            frame_height: 360,
            bit_depth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            mono_chrome: false,
            frame: Some(frame),
            ..RefSlot::default()
        };
        // Valid 3x upscale from 640x360 ref to 1920x1080 current frame.
        assert!(validate_ref_slot(&slot, 1920, 1080, &seq).is_ok());
        // Invalid >2x downscale from 640x360 ref to 319x180 current frame.
        assert!(validate_ref_slot(&slot, 319, 180, &seq).is_err());
        Ok(())
    }
}
