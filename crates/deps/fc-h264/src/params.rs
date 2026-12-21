//! Sequence/picture parameter sets (ITU-T H.264 §7.3.2.1/§7.3.2.2):
//! parsing with scaling-list resolution, and writing for the encoder.

use crate::DecodeError;
use crate::bitstream::{BitReader, BitWriter};
use crate::tables::{DEFAULT_SCALE4, DEFAULT_SCALE8, ZIGZAG4, ZIGZAG8_FRAME};

/// Hard caps guarding every allocation derived from signalled geometry
/// (R-MEM-01/02): coded pictures at most 8192x8192 luma samples.
pub(crate) const MAX_MBS: u32 = 8192;
pub(crate) const MAX_PICTURE_SAMPLES: usize = 1 << 26;

/// Effective (post-prediction) scaling lists, stored in raster order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScalingLists {
    /// 4x4 lists: [I_Y, I_Cb, I_Cr, P_Y, P_Cb, P_Cr].
    pub list4: [[u8; 16]; 6],
    /// 8x8 lists: [I_Y, P_Y].
    pub list8: [[u8; 64]; 2],
}

impl Default for ScalingLists {
    /// Flat 16 everywhere: the effective lists when no scaling matrices
    /// are signalled (spec §7.3.2.1.1.2).
    fn default() -> Self {
        Self {
            list4: [[16_u8; 16]; 6],
            list8: [[16_u8; 64]; 2],
        }
    }
}

/// Preset default scaling lists (spec Tables 7-6/7-7), rasterized; used
/// only as fallbacks inside scaling-list parsing.
fn preset_scaling_lists() -> ScalingLists {
    let mut list4 = [[16_u8; 16]; 6];
    for (dst, src) in list4.iter_mut().zip(DEFAULT_SCALE4.chunks_exact(16)) {
        for i in 0..16 {
            dst[usize::from(ZIGZAG4[i])] = src[i];
        }
    }
    let mut list8 = [[16_u8; 64]; 2];
    for (dst, src) in list8.iter_mut().zip(DEFAULT_SCALE8.chunks_exact(64)) {
        for i in 0..64 {
            dst[usize::from(ZIGZAG8_FRAME[i])] = src[i];
        }
    }
    ScalingLists { list4, list8 }
}

/// One scaling list from the bitstream; `present=false` keeps the
/// predicted/fallback list chosen by the caller (spec Table 7-2/7-3 rules).
fn read_scaling_list(
    r: &mut BitReader<'_>,
    size: usize,
    fallback: &[u8],
    default: &[u8],
) -> Result<Vec<u8>, DecodeError> {
    let present = r.read_bit()? == 1;
    if !present {
        return Ok(fallback.to_vec());
    }
    let mut list = vec![16_u8; size];
    let mut last_scale: i32 = 8;
    let mut next_scale: i32 = 8;
    for (j, slot) in list.iter_mut().enumerate() {
        if next_scale != 0 {
            let delta = r.se()?;
            next_scale = (last_scale + delta + 256) % 256;
        }
        let use_default = j == 0 && next_scale == 0;
        let value = if use_default {
            default[j]
        } else if next_scale == 0 {
            u8::try_from(last_scale).map_err(|_| DecodeError::Invalid("scaling list"))?
        } else {
            u8::try_from(next_scale).map_err(|_| DecodeError::Invalid("scaling list"))?
        };
        *slot = value;
        last_scale = i32::from(value);
    }
    Ok(list)
}

/// Fallback chain from spec §7.3.2.1.1.2 for the 4x4 lists.
fn fallback4(idx: usize, lists: &ScalingLists) -> [u8; 16] {
    match idx {
        0 => preset_scaling_lists().list4[0],
        1 => lists.list4[0],
        2 => lists.list4[1],
        3 => preset_scaling_lists().list4[3],
        4 => lists.list4[3],
        _ => lists.list4[4],
    }
}

/// Decoded SPS subset supporting 8-bit 4:2:0 progressive streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeqParams {
    pub profile_idc: u32,
    pub level_idc: u32,
    pub sps_id: u32,
    pub log2_max_frame_num: u32,
    pub poc_type: u32,
    pub log2_max_poc_lsb: u32,
    pub delta_pic_order_always_zero: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offsets_cycle: Vec<i32>,
    pub max_num_ref_frames: u32,
    pub mb_width: u32,
    pub mb_height: u32,
    pub frame_mbs_only: bool,
    pub mb_adaptive_frame_field: bool,
    pub direct_8x8_inference: bool,
    /// Cropped display width/height in luma samples.
    pub width: u32,
    pub height: u32,
    pub crop_left: u32,
    pub crop_right: u32,
    pub crop_top: u32,
    pub crop_bottom: u32,
    pub scaling: ScalingLists,
}

impl SeqParams {
    pub(crate) fn parse(r: &mut BitReader<'_>) -> Result<Self, DecodeError> {
        let profile_idc = r.read_bits(8)?;
        let _constraint_flags = r.read_bits(8)?;
        let level_idc = r.read_bits(8)?;
        let sps_id = r.ue()?;
        let mut chroma_format_idc = 1_u32;
        let mut separate_colour = false;
        let mut bit_depth_luma = 0_u32;
        let mut bit_depth_chroma = 0_u32;
        let mut seq_scaling_present = false;
        let high_profile = matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135);
        if high_profile {
            chroma_format_idc = r.ue()?;
            if chroma_format_idc == 3 {
                separate_colour = r.read_bit()? == 1;
            }
            bit_depth_luma = r.ue()?;
            bit_depth_chroma = r.ue()?;
            let _qpprime_bypass = r.read_bit()? == 1;
            seq_scaling_present = r.read_bit()? == 1;
        }
        if separate_colour {
            return Err(DecodeError::Unsupported("separate_colour_plane"));
        }
        if chroma_format_idc != 1 {
            return Err(DecodeError::Unsupported("non-4:2:0 chroma format"));
        }
        if bit_depth_luma != 0 || bit_depth_chroma != 0 {
            return Err(DecodeError::Unsupported("bit depth above 8"));
        }
        let mut scaling = ScalingLists::default();
        if seq_scaling_present {
            let defaults = preset_scaling_lists();
            for idx in 0..6 {
                let fb = fallback4(idx, &scaling);
                let default_scan: Vec<u8> = (0..16).map(|i| defaults.list4[idx][usize::from(ZIGZAG4[i])]).collect();
                let fb_scan: Vec<u8> = (0..16).map(|i| fb[usize::from(ZIGZAG4[i])]).collect();
                let list = read_scaling_list(r, 16, &fb_scan, &default_scan)?;
                for (i, &v) in list.iter().enumerate() {
                    // Stored back in raster order.
                    let fb_raster = fb;
                    let _ = fb_raster;
                    scaling.list4[idx][usize::from(ZIGZAG4[i])] = v;
                }
            }
            for idx in 0..2 {
                let fb = scaling.list8[idx];
                let default_scan: Vec<u8> = (0..64).map(|i| defaults.list8[idx][usize::from(ZIGZAG8_FRAME[i])]).collect();
                let fb_scan: Vec<u8> = (0..64).map(|i| fb[usize::from(ZIGZAG8_FRAME[i])]).collect();
                let list = read_scaling_list(r, 64, &fb_scan, &default_scan)?;
                for (i, &v) in list.iter().enumerate() {
                    scaling.list8[idx][usize::from(ZIGZAG8_FRAME[i])] = v;
                }
            }
        }
        let log2_max_frame_num = r.ue()?.saturating_add(4);
        if log2_max_frame_num > 16 {
            return Err(DecodeError::Invalid("log2_max_frame_num"));
        }
        let poc_type = r.ue()?;
        let mut log2_max_poc_lsb = 0_u32;
        let mut delta_always_zero = false;
        let mut offset_non_ref = 0_i32;
        let mut offset_top_bottom = 0_i32;
        let mut cycle: Vec<i32> = Vec::new();
        match poc_type {
            0 => {
                log2_max_poc_lsb = r.ue()?.saturating_add(4);
                if log2_max_poc_lsb > 16 {
                    return Err(DecodeError::Invalid("log2_max_poc_lsb"));
                }
            }
            1 => {
                delta_always_zero = r.read_bit()? == 1;
                offset_non_ref = r.se()?;
                offset_top_bottom = r.se()?;
                let n = r.ue()?;
                if n > 255 {
                    return Err(DecodeError::Invalid("poc cycle length"));
                }
                for _ in 0..n {
                    cycle.push(r.se()?);
                }
            }
            2 => {}
            _ => return Err(DecodeError::Invalid("poc_type")),
        }
        let max_num_ref_frames = r.ue()?;
        if max_num_ref_frames > 16 {
            return Err(DecodeError::Invalid("max_num_ref_frames"));
        }
        let _gaps = r.read_bit()?;
        let mb_width = r.ue()?.saturating_add(1);
        let mb_height_map = r.ue()?.saturating_add(1);
        if mb_width == 0 || mb_width > MAX_MBS || mb_height_map > MAX_MBS {
            return Err(DecodeError::Invalid("picture size"));
        }
        let frame_mbs_only = r.read_bit()? == 1;
        let mut mb_adaptive = false;
        if !frame_mbs_only {
            mb_adaptive = r.read_bit()? == 1;
        }
        let direct_8x8 = r.read_bit()? == 1;
        let (crop_l, crop_r, crop_t, crop_b) = if r.read_bit()? == 1 {
            (r.ue()?, r.ue()?, r.ue()?, r.ue()?)
        } else {
            (0, 0, 0, 0)
        };
        let mb_height = if frame_mbs_only { mb_height_map } else { mb_height_map / 2 };
        let coded_w = mb_width.saturating_mul(16);
        let coded_h = mb_height.saturating_mul(16);
        // 4:2:0 crop units: X = 2, Y = 2 * (2 - frame_mbs_only).
        let unit_x = 2_u32;
        let unit_y = 2_u32.saturating_mul(2_u32.saturating_sub(u32::from(frame_mbs_only)));
        let width = coded_w
            .checked_sub(crop_l.saturating_add(crop_r).saturating_mul(unit_x))
            .ok_or(DecodeError::Invalid("crop"))?;
        let height = coded_h
            .checked_sub(crop_t.saturating_add(crop_b).saturating_mul(unit_y))
            .ok_or(DecodeError::Invalid("crop"))?;
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("zero picture"));
        }
        let samples = usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| DecodeError::Invalid("picture too large"))?;
        if samples > MAX_PICTURE_SAMPLES {
            return Err(DecodeError::Invalid("picture too large"));
        }
        Ok(Self {
            profile_idc,
            level_idc,
            sps_id,
            log2_max_frame_num,
            poc_type,
            log2_max_poc_lsb,
            delta_pic_order_always_zero: delta_always_zero,
            offset_for_non_ref_pic: offset_non_ref,
            offset_for_top_to_bottom_field: offset_top_bottom,
            offsets_cycle: cycle,
            max_num_ref_frames,
            mb_width,
            mb_height,
            frame_mbs_only,
            mb_adaptive_frame_field: mb_adaptive,
            direct_8x8_inference: direct_8x8,
            width,
            height,
            crop_left: crop_l,
            crop_right: crop_r,
            crop_top: crop_t,
            crop_bottom: crop_b,
            scaling,
        })
    }

    /// Write an SPS for the encoder: Constrained Baseline, POC type 2.
    pub(crate) fn write_encoder_sps(w: &mut BitWriter, width: usize, height: usize) {
        w.write_bits(66, 8); // profile_idc = Baseline
        w.write_bits(0xC0, 8); // constraint_set0/1 (CAVLC, no B slices)
        w.write_bits(30, 8); // level 3.0
        w.ue(0); // sps_id
        w.ue(4); // log2_max_frame_num_minus4 (=> 8 bits)
        w.ue(2); // pic_order_cnt_type = 2
        w.ue(1); // max_num_ref_frames
        w.write_bit(0); // gaps_in_frame_num_value_allowed_flag
        w.ue(u32::try_from(width / 16).unwrap_or(0).saturating_sub(1));
        w.ue(u32::try_from(height / 16).unwrap_or(0).saturating_sub(1));
        w.write_bit(1); // frame_mbs_only_flag
        w.write_bit(1); // direct_8x8_inference_flag
        w.write_bit(0); // frame_cropping_flag
        w.write_bit(0); // vui_parameters_present_flag
    }
}

/// Decoded PPS subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PicParams {
    pub pps_id: u32,
    pub sps_id: u32,
    pub entropy_cabac: bool,
    pub bottom_field_poc_present: bool,
    pub num_ref_l0_default: u32,
    pub num_ref_l1_default: u32,
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u32,
    pub pic_init_qp: i32,
    pub chroma_qp_offset: i32,
    pub deblocking_control_present: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8: bool,
    pub second_chroma_qp_offset: i32,
    pub scaling: ScalingLists,
}

impl PicParams {
    pub(crate) fn parse(r: &mut BitReader<'_>, sps: &SeqParams) -> Result<Self, DecodeError> {
        let pps_id = r.ue()?;
        let sps_id = r.ue()?;
        if sps_id != sps.sps_id {
            return Err(DecodeError::Invalid("pps references unknown sps"));
        }
        let entropy_cabac = r.read_bit()? == 1;
        let bottom_field_poc_present = r.read_bit()? == 1;
        let slice_groups = r.ue()?;
        if slice_groups != 0 {
            return Err(DecodeError::Unsupported("FMO slice groups"));
        }
        let num_ref_l0_default = r.ue()?.saturating_add(1);
        let num_ref_l1_default = r.ue()?.saturating_add(1);
        if num_ref_l0_default > 32 || num_ref_l1_default > 32 {
            return Err(DecodeError::Invalid("default ref counts"));
        }
        let weighted_pred = r.read_bit()? == 1;
        let weighted_bipred_idc = r.read_bits(2)?;
        let pic_init_qp = r.se()?.saturating_add(26);
        let _pic_init_qs = r.se()?;
        let chroma_qp_offset = r.se()?;
        let deblocking_control_present = r.read_bit()? == 1;
        let constrained_intra_pred = r.read_bit()? == 1;
        let redundant_pic_cnt_present = r.read_bit()? == 1;
        let mut transform_8x8 = false;
        let mut second_chroma_qp_offset = chroma_qp_offset;
        let mut scaling = sps.scaling.clone();
        if more_rbsp_data(r) {
            transform_8x8 = r.read_bit()? == 1;
            if r.read_bit()? == 1 {
                // pic_scaling_matrix_present_flag: 6 (+2) lists, predicted
                // from SPS lists by the spec fallback chain.
                let defaults = preset_scaling_lists();
                for idx in 0..6 {
                    let fb = fallback4(idx, &scaling);
                    let default_scan: Vec<u8> =
                        (0..16).map(|i| defaults.list4[idx][usize::from(ZIGZAG4[i])]).collect();
                    let fb_scan: Vec<u8> = (0..16).map(|i| fb[usize::from(ZIGZAG4[i])]).collect();
                    let list = read_scaling_list(r, 16, &fb_scan, &default_scan)?;
                    for (i, &v) in list.iter().enumerate() {
                        scaling.list4[idx][usize::from(ZIGZAG4[i])] = v;
                    }
                }
                if transform_8x8 {
                    for idx in 0..2 {
                        let fb = scaling.list8[idx];
                        let default_scan: Vec<u8> =
                            (0..64).map(|i| defaults.list8[idx][usize::from(ZIGZAG8_FRAME[i])]).collect();
                        let fb_scan: Vec<u8> = (0..64).map(|i| fb[usize::from(ZIGZAG8_FRAME[i])]).collect();
                        let list = read_scaling_list(r, 64, &fb_scan, &default_scan)?;
                        for (i, &v) in list.iter().enumerate() {
                            scaling.list8[idx][usize::from(ZIGZAG8_FRAME[i])] = v;
                        }
                    }
                }
            }
            if more_rbsp_data(r) {
                second_chroma_qp_offset = r.se()?;
            }
        }
        Ok(Self {
            pps_id,
            sps_id,
            entropy_cabac,
            bottom_field_poc_present,
            num_ref_l0_default,
            num_ref_l1_default,
            weighted_pred,
            weighted_bipred_idc,
            pic_init_qp,
            chroma_qp_offset,
            deblocking_control_present,
            constrained_intra_pred,
            redundant_pic_cnt_present,
            transform_8x8,
            second_chroma_qp_offset,
            scaling,
        })
    }

    /// Write a PPS for the encoder (CAVLC, no weighted prediction).
    pub(crate) fn write_encoder_pps(w: &mut BitWriter) {
        w.ue(0); // pps_id
        w.ue(0); // sps_id
        w.write_bit(0); // entropy_coding_mode_flag = CAVLC
        w.write_bit(0); // bottom_field_pic_order_in_frame_present_flag
        w.ue(0); // num_slice_groups_minus1
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.write_bit(0); // weighted_pred_flag
        w.write_bits(0, 2); // weighted_bipred_idc
        w.se(0); // pic_init_qp_minus26
        w.se(0); // pic_init_qs_minus26
        w.se(0); // chroma_qp_index_offset
        w.write_bit(1); // deblocking_filter_control_present_flag
        w.write_bit(0); // constrained_intra_pred_flag
        w.write_bit(0); // redundant_pic_cnt_present_flag
        w.write_bit(0); // transform_8x8_mode_flag
        w.write_bit(0); // pic_scaling_matrix_present_flag
        w.se(0); // second_chroma_qp_index_offset
    }
}

/// `more_rbsp_data()` (spec §7.3.2.2): true when bits remain beyond the
/// RBSP trailing stop bit and zero alignment.
fn more_rbsp_data(r: &BitReader<'_>) -> bool {
    let left = r.bits_left();
    if left > 8 {
        return true;
    }
    if left == 0 {
        return false;
    }
    let shown = r.peek_bits(left as u32);
    let mask: u32 = if left >= 32 { u32::MAX } else { (1_u32 << (left - 1)) - 1 };
    shown & mask != 0
}
