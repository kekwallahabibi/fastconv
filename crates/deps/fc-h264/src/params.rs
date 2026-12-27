//! Sequence/picture parameter sets (ITU-T H.264 §7.3.2.1/§7.3.2.2):
//! parsing with scaling-list resolution, and writing for the encoder.

use crate::DecodeError;
#[cfg(feature = "decoder")]
use crate::bitstream::BitReader;
#[cfg(feature = "encoder")]
use crate::bitstream::BitWriter;
use crate::tables::{DEFAULT_SCALE4, DEFAULT_SCALE8, ZIGZAG4, ZIGZAG8_FRAME};

/// Hard caps guarding every allocation derived from signalled geometry
/// (R-MEM-01/02): coded pictures at most 8192x8192 luma samples.
#[cfg(feature = "decoder")]
pub(crate) const MAX_MBS: u32 = 8192;
#[cfg(feature = "decoder")]
pub(crate) const MAX_PICTURE_SAMPLES: usize = 1 << 26;

/// Effective (post-prediction) scaling lists, stored in raster order and
/// indexed in signalling (transmission) order: list4 = [`I_Y`, `P_Y`,
/// `I_Cb`, `P_Cb`, `I_Cr`, `P_Cr`], list8 = [`I_Y`, `P_Y`]
/// (spec §7.3.2.1.1.2 / §8.5.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScalingLists {
    pub list4: [[u8; 16]; 6],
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

/// Default 4x4 scaling list in raster order (spec Table 7-6):
/// `intra` selects the first table list, otherwise the second.
#[cfg(feature = "decoder")]
fn default4_raster(intra: bool) -> [u8; 16] {
    let base = if intra { 0 } else { 16 };
    let mut out = [0_u8; 16];
    out.copy_from_slice(&DEFAULT_SCALE4[base..base + 16]);
    out
}

/// Default 8x8 scaling list in raster order (spec Table 7-7).
#[cfg(feature = "decoder")]
fn default8_raster(intra: bool) -> [u8; 64] {
    let base = if intra { 0 } else { 64 };
    let mut out = [0_u8; 64];
    out.copy_from_slice(&DEFAULT_SCALE8[base..base + 64]);
    out
}

/// Parse one signalled scaling list (spec §7.3.2.1.1.1) in scan order.
/// Returns the coefficients and whether the use-default flag fired at
/// position 0 (the caller then substitutes the Table 7-6/7-7 default).
#[cfg(feature = "decoder")]
fn parse_scaling_list(r: &mut BitReader<'_>, size: usize) -> Result<(Vec<u8>, bool), DecodeError> {
    let mut list = vec![16_u8; size];
    let mut last_scale: i32 = 8;
    let mut next_scale: i32 = 8;
    let mut use_default = false;
    for (j, slot) in list.iter_mut().enumerate() {
        if next_scale != 0 {
            let delta = r.se()?;
            if !(-128..=127).contains(&delta) {
                return Err(DecodeError::Invalid("scaling delta"));
            }
            next_scale = (last_scale + delta + 256) % 256;
            if j == 0 && next_scale == 0 {
                use_default = true;
            }
        }
        let value = if next_scale == 0 {
            last_scale
        } else {
            next_scale
        };
        *slot = u8::try_from(value).map_err(|_| DecodeError::Invalid("scaling list"))?;
        last_scale = value;
    }
    Ok((list, use_default))
}

/// Decoded SPS subset supporting 8-bit 4:2:0 progressive streams.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror SPS/PPS syntax elements in spec order"
)]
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
    /// `seq_scaling_matrix_present_flag` was set (SPS lists are signalled,
    /// not the flat-16 defaults) — PPS fallback rule B distinguishes them.
    pub has_scaling: bool,
}

impl SeqParams {
    #[cfg(feature = "decoder")]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
    )]
    pub(crate) fn parse(r: &mut BitReader<'_>) -> Result<Self, DecodeError> {
        let profile_idc = r.read_bits(8)?;
        let _constraint_flags = r.read_bits(8)?;
        let level_idc = r.read_bits(8)?;
        let sps_id = r.ue()?;
        if sps_id > 31 {
            return Err(DecodeError::Invalid("sps_id"));
        }
        let mut chroma_format_idc = 1_u32;
        let mut separate_colour = false;
        let mut bit_depth_luma = 0_u32;
        let mut bit_depth_chroma = 0_u32;
        let mut seq_scaling_present = false;
        let high_profile = matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        );
        if high_profile {
            chroma_format_idc = r.ue()?;
            if chroma_format_idc == 3 {
                separate_colour = r.read_bit()? == 1;
            }
            bit_depth_luma = r.ue()?;
            bit_depth_chroma = r.ue()?;
            let qpprime_bypass = r.read_bit()? == 1;
            if qpprime_bypass {
                return Err(DecodeError::Unsupported("qpprime_y_zero_transform_bypass"));
            }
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
            // Transmission order: 0=I_Y, 1=P_Y, 2=I_Cb, 3=P_Cb, 4=I_Cr,
            // 5=P_Cr (4x4), then I_Y/P_Y (8x8). Absent lists fall back per
            // spec §7.3.2.1.1.2; use-default lists take Table 7-6/7-7.
            for idx in 0..6_usize {
                if r.read_bit()? == 1 {
                    let (scan, use_default) = parse_scaling_list(r, 16)?;
                    scaling.list4[idx] = if use_default {
                        default4_raster(idx % 2 == 0)
                    } else {
                        let mut raster = [0_u8; 16];
                        for (i, &v) in scan.iter().enumerate() {
                            raster[usize::from(ZIGZAG4[i])] = v;
                        }
                        raster
                    };
                } else {
                    // Fallback rule A (spec §7.3.2.1.1.2): list 0/1 take the
                    // Table 7-6 defaults; later lists take the list two
                    // transmission slots back (the previous same-kind list).
                    scaling.list4[idx] = match idx {
                        0 => default4_raster(true),
                        1 => default4_raster(false),
                        _ => scaling.list4[idx - 2],
                    };
                }
            }
            for (idx, slot) in scaling.list8.iter_mut().enumerate() {
                if r.read_bit()? == 1 {
                    let (scan, use_default) = parse_scaling_list(r, 64)?;
                    *slot = if use_default {
                        default8_raster(idx == 0)
                    } else {
                        let mut raster = [0_u8; 64];
                        for (i, &v) in scan.iter().enumerate() {
                            raster[usize::from(ZIGZAG8_FRAME[i])] = v;
                        }
                        raster
                    };
                } else {
                    *slot = default8_raster(idx == 0);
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
        // PicHeightInMbs = (2 - frame_mbs_only_flag) * PicHeightInMapUnits.
        let mb_height = if frame_mbs_only {
            mb_height_map
        } else {
            mb_height_map.saturating_mul(2)
        };
        // Cap the coded area, not just the cropped display size: a tiny
        // crop window over a huge coded picture must not allocate first.
        let coded_samples = u64::from(mb_width)
            .saturating_mul(u64::from(mb_height))
            .saturating_mul(256);
        if coded_samples > u64::try_from(MAX_PICTURE_SAMPLES).unwrap_or(u64::MAX) {
            return Err(DecodeError::Invalid("coded picture too large"));
        }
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
            has_scaling: seq_scaling_present,
        })
    }

    /// Write an SPS for the encoder: Constrained Baseline, POC type 2.
    #[cfg(feature = "encoder")]
    pub(crate) fn write_encoder_sps(
        w: &mut BitWriter,
        width: usize,
        height: usize,
        display_width: usize,
        display_height: usize,
    ) {
        w.write_bits(66, 8); // profile_idc = Baseline
        w.write_bits(0xC0, 8); // constraint_set0/1 (CAVLC, no B slices)
        // Pick the smallest level whose MaxFS (luma samples) covers the
        // coded size (level MB-rate limits are framerate-dependent, so
        // this is a floor, never below the size requirement).
        let coded_mbs = (width / 16).saturating_mul(height / 16);
        let level_idc: u32 = if coded_mbs <= 1_620 {
            30
        } else if coded_mbs <= 3_600 {
            31
        } else if coded_mbs <= 8_192 {
            40
        } else if coded_mbs <= 8_704 {
            41
        } else if coded_mbs <= 22_080 {
            50
        } else {
            51
        };
        w.write_bits(level_idc, 8);
        w.ue(0); // sps_id
        w.ue(4); // log2_max_frame_num_minus4 (=> 8 bits)
        w.ue(2); // pic_order_cnt_type = 2
        w.ue(1); // max_num_ref_frames
        w.write_bit(0); // gaps_in_frame_num_value_allowed_flag
        w.ue(u32::try_from(width / 16).unwrap_or(0).saturating_sub(1));
        w.ue(u32::try_from(height / 16).unwrap_or(0).saturating_sub(1));
        w.write_bit(1); // frame_mbs_only_flag
        w.write_bit(1); // direct_8x8_inference_flag
        // frame_cropping_flag: signal when the display size is smaller
        // than the coded size (crop units: X=2, Y=2 for 4:2:0 frames).
        let crop_right = u32::try_from(width.saturating_sub(display_width) / 2).unwrap_or(u32::MAX);
        let crop_bottom =
            u32::try_from(height.saturating_sub(display_height) / 2).unwrap_or(u32::MAX);
        if crop_right > 0 || crop_bottom > 0 {
            w.write_bit(1);
            w.ue(0); // frame_crop_left_offset
            w.ue(crop_right);
            w.ue(0); // frame_crop_top_offset
            w.ue(crop_bottom);
        } else {
            w.write_bit(0);
        }
        w.write_bit(0); // vui_parameters_present_flag
    }
}

/// Decoded PPS subset.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror SPS/PPS syntax elements in spec order"
)]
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
    #[cfg(feature = "decoder")]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
    )]
    pub(crate) fn parse(r: &mut BitReader<'_>, sps: &SeqParams) -> Result<Self, DecodeError> {
        let pps_id = r.ue()?;
        if pps_id > 255 {
            return Err(DecodeError::Invalid("pps_id"));
        }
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
        let pic_init_qp_minus26 = r.se()?;
        if !(-26..=25).contains(&pic_init_qp_minus26) {
            return Err(DecodeError::Invalid("pic_init_qp_minus26"));
        }
        let pic_init_qp = pic_init_qp_minus26.saturating_add(26);
        let _pic_init_qs = r.se()?;
        let chroma_qp_offset = r.se()?;
        if !(-12..=12).contains(&chroma_qp_offset) {
            return Err(DecodeError::Invalid("chroma_qp_index_offset"));
        }
        let deblocking_control_present = r.read_bit()? == 1;
        let constrained_intra_pred = r.read_bit()? == 1;
        let redundant_pic_cnt_present = r.read_bit()? == 1;
        let mut transform_8x8 = false;
        let mut second_chroma_qp_offset = chroma_qp_offset;
        let mut scaling = sps.scaling.clone();
        if more_rbsp_data(r) {
            transform_8x8 = r.read_bit()? == 1;
            if r.read_bit()? == 1 {
                // pic_scaling_matrix_present_flag: 6 (+2) lists in
                // transmission order. Absent lists resolve by fallback
                // rule B against the SPS lists (spec §8.5.9): list 0/3
                // take the SPS list when SPS scaling is signalled, else
                // the Table 7-6 default; other lists take the previous
                // effective list.
                for idx in 0..6_usize {
                    if r.read_bit()? == 1 {
                        let (scan, use_default) = parse_scaling_list(r, 16)?;
                        scaling.list4[idx] = if use_default {
                            default4_raster(idx % 2 == 0)
                        } else {
                            let mut raster = [0_u8; 16];
                            for (i, &v) in scan.iter().enumerate() {
                                raster[usize::from(ZIGZAG4[i])] = v;
                            }
                            raster
                        };
                    } else {
                        // Fallback rule B: first two lists take the SPS list
                        // (or the Table 7-6 default when SPS scaling is
                        // absent); later lists take the previous effective
                        // same-kind list.
                        scaling.list4[idx] = match idx {
                            0 if sps.has_scaling => scaling.list4[0],
                            0 => default4_raster(true),
                            1 if sps.has_scaling => scaling.list4[1],
                            1 => default4_raster(false),
                            _ => scaling.list4[idx - 2],
                        };
                    }
                }
                if transform_8x8 {
                    for (idx, slot) in scaling.list8.iter_mut().enumerate() {
                        if r.read_bit()? == 1 {
                            let (scan, use_default) = parse_scaling_list(r, 64)?;
                            *slot = if use_default {
                                default8_raster(idx == 0)
                            } else {
                                let mut raster = [0_u8; 64];
                                for (i, &v) in scan.iter().enumerate() {
                                    raster[usize::from(ZIGZAG8_FRAME[i])] = v;
                                }
                                raster
                            };
                        } else if !sps.has_scaling {
                            *slot = default8_raster(idx == 0);
                        }
                    }
                }
            }
            if more_rbsp_data(r) {
                second_chroma_qp_offset = r.se()?;
                if !(-12..=12).contains(&second_chroma_qp_offset) {
                    return Err(DecodeError::Invalid("second_chroma_qp_index_offset"));
                }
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
    #[cfg(feature = "encoder")]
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
#[cfg(feature = "decoder")]
fn more_rbsp_data(r: &BitReader<'_>) -> bool {
    let left = r.bits_left();
    if left > 8 {
        return true;
    }
    if left == 0 {
        return false;
    }
    let shown = r.peek_bits(u32::try_from(left).unwrap_or(0));
    let mask: u32 = if left >= 32 {
        u32::MAX
    } else {
        (1_u32 << (left - 1)) - 1
    };
    shown & mask != 0
}
