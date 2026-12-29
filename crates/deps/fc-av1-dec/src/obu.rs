//! AV1 Section 5.3–5.11 OBU framing, Sequence Header, Frame Header, and Tile Group parsing.

use crate::bits::{BitReader, clip3_i32, tile_log2};
use crate::enums::{
    AFFINE, DEFAULT_MAX_FRAME_PIXELS, FRAME_LF_COUNT, FrameType, GM_ABS_ALPHA_BITS,
    GM_ABS_TRANS_BITS, GM_ABS_TRANS_ONLY_BITS, GM_ALPHA_PREC_BITS, GM_TRANS_ONLY_PREC_BITS,
    GM_TRANS_PREC_BITS, IDENTITY, LAST_FRAME, MAX_SEGMENTS, MAX_TILE_AREA, MAX_TILE_COLS,
    MAX_TILE_ROWS, MAX_TILE_WIDTH, NUM_REF_FRAMES, ONLY_4X4, ObuType, PRIMARY_REF_NONE,
    REFS_PER_FRAME, RESTORATION_TILESIZE_MAX, RESTORE_NONE, ROTZOOM, SEG_LVL_MAX,
    SELECT_INTEGER_MV, SELECT_SCREEN_CONTENT_TOOLS, SUPERRES_DENOM_MIN, SUPERRES_NUM, SWITCHABLE,
    TRANSLATION, TX_MODE_LARGEST, TX_MODE_SELECT, WARPEDMODEL_PREC_BITS,
};
use crate::frame::{RefSlot, get_relative_dist};
use crate::managed::{
    ColorInfo, ColorPrimaries, ColorRange, Error, MatrixCoefficients, Result,
    TransferCharacteristics,
};
use crate::tables_gen::{
    REMAP_LR_TYPE, SEGMENTATION_FEATURE_BITS, SEGMENTATION_FEATURE_MAX, SEGMENTATION_FEATURE_SIGNED,
};

/// Parsed OBU header (Section 5.3.2 & 5.3.3).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ObuHeader {
    pub(crate) obu_type: ObuType,
    pub(crate) has_size_field: bool,
    pub(crate) temporal_id: u8,
    pub(crate) spatial_id: u8,
}

/// Parses one OBU header and returns `(header, payload_slice, next_offset)`.
pub(crate) fn parse_obu(data: &[u8], offset: usize) -> Result<(ObuHeader, &[u8], usize)> {
    let slice = data
        .get(offset..)
        .ok_or_else(|| Error::invalid("OBU offset out of bounds"))?;
    let mut br = BitReader::new(slice)?;
    let forbidden = br.read_bit()?;
    if forbidden != 0 {
        return Err(Error::invalid("obu_forbidden_bit must be 0"));
    }
    let obu_type = ObuType::from_u8(br.read_u8(4)?);
    let extension_flag = br.read_bool()?;
    let has_size_field = br.read_bool()?;
    let _reserved = br.read_bit()?;
    let (temporal_id, spatial_id) = if extension_flag {
        let tid = br.read_u8(3)?;
        let sid = br.read_u8(2)?;
        let _ext_res = br.read_u8(3)?;
        (tid, sid)
    } else {
        (0, 0)
    };
    let obu_size = if has_size_field {
        usize::try_from(br.read_leb128()?)
            .map_err(|_| Error::limit("OBU payload size overflows usize"))?
    } else {
        slice.len().saturating_sub(br.byte_pos())
    };
    let header_len = br.byte_pos();
    let payload_start = offset
        .checked_add(header_len)
        .ok_or_else(|| Error::invalid("OBU payload start overflow"))?;
    let payload_end = payload_start
        .checked_add(obu_size)
        .ok_or_else(|| Error::invalid("OBU payload end overflow"))?;
    let payload = data
        .get(payload_start..payload_end)
        .ok_or_else(|| Error::invalid("truncated OBU payload"))?;
    Ok((
        ObuHeader {
            obu_type,
            has_size_field,
            temporal_id,
            spatial_id,
        },
        payload,
        payload_end,
    ))
}

/// Parsed AV1 Sequence Header (Section 5.5).
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors AV1 sequence header syntax flags directly"
)]
pub(crate) struct SequenceHeader {
    pub(crate) seq_profile: u8,
    pub(crate) still_picture: bool,
    pub(crate) reduced_still_picture_header: bool,
    pub(crate) equal_picture_interval: bool,
    pub(crate) decoder_model_info_present_flag: bool,
    pub(crate) buffer_delay_length_minus_1: u8,
    pub(crate) buffer_removal_time_length_minus_1: u8,
    pub(crate) frame_presentation_time_length_minus_1: u8,
    pub(crate) operating_points_cnt_minus_1: u8,
    pub(crate) operating_point_idc: [u16; 32],
    pub(crate) decoder_model_present_for_this_op: [bool; 32],
    pub(crate) frame_width_bits: u8,
    pub(crate) frame_height_bits: u8,
    pub(crate) max_frame_width: u32,
    pub(crate) max_frame_height: u32,
    pub(crate) frame_id_numbers_present_flag: bool,
    pub(crate) delta_frame_id_length_minus_2: u8,
    pub(crate) additional_frame_id_length_minus_1: u8,
    pub(crate) use_128x128_superblock: bool,
    pub(crate) enable_filter_intra: bool,
    pub(crate) enable_intra_edge_filter: bool,
    pub(crate) enable_interintra_compound: bool,
    pub(crate) enable_masked_compound: bool,
    pub(crate) enable_warped_motion: bool,
    pub(crate) enable_dual_filter: bool,
    pub(crate) enable_order_hint: bool,
    pub(crate) enable_jnt_comp: bool,
    pub(crate) enable_ref_frame_mvs: bool,
    pub(crate) seq_force_screen_content_tools: u8,
    pub(crate) seq_force_integer_mv: u8,
    pub(crate) order_hint_bits: u8,
    pub(crate) enable_superres: bool,
    pub(crate) enable_cdef: bool,
    pub(crate) enable_restoration: bool,
    pub(crate) film_grain_params_present: bool,
    pub(crate) bit_depth: u8,
    pub(crate) mono_chrome: bool,
    pub(crate) num_planes: usize,
    pub(crate) subsampling_x: u8,
    pub(crate) subsampling_y: u8,
    pub(crate) chroma_sample_position: u8,
    pub(crate) separate_uv_delta_q: bool,
    pub(crate) color_info: ColorInfo,
}

impl SequenceHeader {
    pub(crate) const fn frame_id_len(&self) -> u8 {
        self.delta_frame_id_length_minus_2 + 2 + self.additional_frame_id_length_minus_1 + 1
    }

    pub(crate) const fn sb_shift(&self) -> usize {
        if self.use_128x128_superblock { 5 } else { 4 }
    }

    pub(crate) const fn sb_size_mi(&self) -> usize {
        if self.use_128x128_superblock { 32 } else { 16 }
    }
}

/// Parses `sequence_header_obu()` (Section 5.5.1).
pub(crate) fn parse_sequence_header(payload: &[u8]) -> Result<SequenceHeader> {
    let mut br = BitReader::new(payload)?;
    let seq_profile = br.read_u8(3)?;
    if seq_profile > 2 {
        return Err(Error::unsupported(format!("AV1 profile {seq_profile}")));
    }
    let still_picture = br.read_bool()?;
    let reduced_still_picture_header = br.read_bool()?;
    if reduced_still_picture_header && !still_picture {
        return Err(Error::invalid(
            "reduced_still_picture_header requires still_picture=1",
        ));
    }

    let mut decoder_model_info_present_flag = false;
    let mut buffer_delay_length_minus_1 = 0_u8;
    let mut buffer_removal_time_length_minus_1 = 0_u8;
    let mut frame_presentation_time_length_minus_1 = 0_u8;
    let mut operating_points_cnt_minus_1 = 0_u8;
    let mut operating_point_idc = [0_u16; 32];
    let mut decoder_model_present_for_this_op = [false; 32];
    let mut timing_info_present_flag = false;
    let mut equal_picture_interval = false;
    let mut initial_display_delay_present_flag = false;

    if reduced_still_picture_header {
        let _seq_level_idx_0 = br.read_u8(5)?;
    } else {
        timing_info_present_flag = br.read_bool()?;
        if timing_info_present_flag {
            let _num_units_in_display_tick = br.read_u32(32)?;
            let _time_scale = br.read_u32(32)?;
            equal_picture_interval = br.read_bool()?;
            if equal_picture_interval {
                let _num_ticks_per_picture_minus_1 = br.read_uvlc()?;
            }
            decoder_model_info_present_flag = br.read_bool()?;
            if decoder_model_info_present_flag {
                buffer_delay_length_minus_1 = br.read_u8(5)?;
                let _num_units_in_decoding_tick = br.read_u32(32)?;
                buffer_removal_time_length_minus_1 = br.read_u8(5)?;
                frame_presentation_time_length_minus_1 = br.read_u8(5)?;
            }
        }
        initial_display_delay_present_flag = br.read_bool()?;
        operating_points_cnt_minus_1 = br.read_u8(5)?;
        for i in 0..=usize::from(operating_points_cnt_minus_1) {
            operating_point_idc[i] = br.read_u16(12)?;
            let seq_level_idx = br.read_u8(5)?;
            if seq_level_idx > 7 {
                let _seq_tier = br.read_bit()?;
            }
            if decoder_model_info_present_flag {
                let present = br.read_bool()?;
                decoder_model_present_for_this_op[i] = present;
                if present {
                    let n = buffer_delay_length_minus_1 + 1;
                    let _dec_delay = br.read_bits(n)?;
                    let _enc_delay = br.read_bits(n)?;
                    let _low_delay = br.read_bit()?;
                }
            }
            if initial_display_delay_present_flag {
                let idd_present = br.read_bool()?;
                if idd_present {
                    let _idd_minus_1 = br.read_u8(4)?;
                }
            }
        }
    }
    let _ = timing_info_present_flag;
    let _ = initial_display_delay_present_flag;

    let frame_width_bits = br.read_u8(4)? + 1;
    let frame_height_bits = br.read_u8(4)? + 1;
    let max_frame_width = br.read_u32(frame_width_bits)? + 1;
    let max_frame_height = br.read_u32(frame_height_bits)? + 1;

    let (
        frame_id_numbers_present_flag,
        delta_frame_id_length_minus_2,
        additional_frame_id_length_minus_1,
    ) = if reduced_still_picture_header {
        (false, 0, 0)
    } else {
        let present = br.read_bool()?;
        if present {
            let delta_minus_2 = br.read_u8(4)?;
            let add_minus_1 = br.read_u8(3)?;
            if delta_minus_2 + 2 + add_minus_1 + 1 > 16 {
                return Err(Error::invalid("frame_id_length exceeds 16 bits"));
            }
            (true, delta_minus_2, add_minus_1)
        } else {
            (false, 0, 0)
        }
    };

    let use_128x128_superblock = br.read_bool()?;
    let enable_filter_intra = br.read_bool()?;
    let enable_intra_edge_filter = br.read_bool()?;

    let (
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
    ) = if reduced_still_picture_header {
        (
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            SELECT_SCREEN_CONTENT_TOOLS,
            SELECT_INTEGER_MV,
            0_u8,
        )
    } else {
        let interintra = br.read_bool()?;
        let masked = br.read_bool()?;
        let warped = br.read_bool()?;
        let dual = br.read_bool()?;
        let order_hint = br.read_bool()?;
        let (jnt, ref_mvs) = if order_hint {
            (br.read_bool()?, br.read_bool()?)
        } else {
            (false, false)
        };
        let choose_sct = br.read_bool()?;
        let force_sct = if choose_sct {
            SELECT_SCREEN_CONTENT_TOOLS
        } else {
            br.read_u8(1)?
        };
        let force_int_mv = if force_sct > 0 {
            let choose_imv = br.read_bool()?;
            if choose_imv {
                SELECT_INTEGER_MV
            } else {
                br.read_u8(1)?
            }
        } else {
            SELECT_INTEGER_MV
        };
        let oh_bits = if order_hint { br.read_u8(3)? + 1 } else { 0 };
        (
            interintra,
            masked,
            warped,
            dual,
            order_hint,
            jnt,
            ref_mvs,
            force_sct,
            force_int_mv,
            oh_bits,
        )
    };

    let enable_superres = br.read_bool()?;
    let enable_cdef = br.read_bool()?;
    let enable_restoration = br.read_bool()?;

    // Section 5.5.2 color_config()
    let high_bitdepth = br.read_bool()?;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if br.read_bool()? { 12 } else { 10 }
    } else if seq_profile <= 2 {
        if high_bitdepth { 10 } else { 8 }
    } else {
        return Err(Error::unsupported("invalid seq_profile/bit_depth"));
    };
    let mono_chrome = if seq_profile == 1 {
        false
    } else {
        br.read_bool()?
    };
    let num_planes = if mono_chrome { 1 } else { 3 };
    let color_description_present_flag = br.read_bool()?;
    let (cp, tc, mc) = if color_description_present_flag {
        (br.read_u8(8)?, br.read_u8(8)?, br.read_u8(8)?)
    } else {
        (2, 2, 2)
    };
    let (color_range, subsampling_x, subsampling_y, chroma_sample_position) = if mono_chrome {
        let full = br.read_bool()?;
        (
            if full {
                ColorRange::Full
            } else {
                ColorRange::Limited
            },
            1_u8,
            1_u8,
            0_u8,
        )
    } else if cp == 1 && tc == 13 && mc == 0 {
        // sRGB identity matrix implies full range 4:4:4
        if seq_profile == 0 {
            return Err(Error::invalid("profile 0 cannot carry sRGB 4:4:4"));
        }
        (ColorRange::Full, 0_u8, 0_u8, 0_u8)
    } else {
        let full = br.read_bool()?;
        let (sx, sy) = if seq_profile == 0 {
            (1_u8, 1_u8)
        } else if seq_profile == 1 {
            (0_u8, 0_u8)
        } else if bit_depth == 12 {
            let sx = br.read_u8(1)?;
            let sy = if sx != 0 { br.read_u8(1)? } else { 0 };
            (sx, sy)
        } else {
            (1_u8, 0_u8)
        };
        let csp = if sx != 0 && sy != 0 {
            br.read_u8(2)?
        } else {
            0
        };
        (
            if full {
                ColorRange::Full
            } else {
                ColorRange::Limited
            },
            sx,
            sy,
            csp,
        )
    };
    let separate_uv_delta_q = if mono_chrome { false } else { br.read_bool()? };
    let film_grain_params_present = br.read_bool()?;
    br.trailing_bits()?;

    Ok(SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        equal_picture_interval,
        decoder_model_info_present_flag,
        buffer_delay_length_minus_1,
        buffer_removal_time_length_minus_1,
        frame_presentation_time_length_minus_1,
        operating_points_cnt_minus_1,
        operating_point_idc,
        decoder_model_present_for_this_op,
        frame_width_bits,
        frame_height_bits,
        max_frame_width,
        max_frame_height,
        frame_id_numbers_present_flag,
        delta_frame_id_length_minus_2,
        additional_frame_id_length_minus_1,
        use_128x128_superblock,
        enable_filter_intra,
        enable_intra_edge_filter,
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
        enable_superres,
        enable_cdef,
        enable_restoration,
        film_grain_params_present,
        bit_depth,
        mono_chrome,
        num_planes,
        subsampling_x,
        subsampling_y,
        chroma_sample_position,
        separate_uv_delta_q,
        color_info: ColorInfo {
            primaries: ColorPrimaries::from_u8(cp),
            transfer_characteristics: TransferCharacteristics::from_u8(tc),
            matrix_coefficients: MatrixCoefficients::from_u8(mc),
            color_range,
        },
    })
}

/// Global motion parameters for one reference frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlobalMotionParams {
    pub(crate) gm_type: u8,
    pub(crate) params: [i32; 6],
    pub(crate) invalid: bool,
    pub(crate) alpha: i16,
    pub(crate) beta: i16,
    pub(crate) gamma: i16,
    pub(crate) delta: i16,
}

impl GlobalMotionParams {
    pub(crate) const fn identity() -> Self {
        Self {
            gm_type: IDENTITY,
            params: [
                0,
                0,
                1 << WARPEDMODEL_PREC_BITS,
                0,
                0,
                1 << WARPEDMODEL_PREC_BITS,
            ],
            invalid: false,
            alpha: 0,
            beta: 0,
            gamma: 0,
            delta: 0,
        }
    }
}

/// Film grain parameters (Section 5.9.30).
#[derive(Clone, Debug, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors AV1 film_grain_params syntax"
)]
pub(crate) struct FilmGrainParams {
    pub(crate) apply_grain: bool,
    pub(crate) grain_seed: u16,
    pub(crate) num_y_points: usize,
    pub(crate) point_y_value: [u8; 14],
    pub(crate) point_y_scaling: [u8; 14],
    pub(crate) chroma_scaling_from_luma: bool,
    pub(crate) num_cb_points: usize,
    pub(crate) point_cb_value: [u8; 10],
    pub(crate) point_cb_scaling: [u8; 10],
    pub(crate) num_cr_points: usize,
    pub(crate) point_cr_value: [u8; 10],
    pub(crate) point_cr_scaling: [u8; 10],
    pub(crate) grain_scaling_minus_8: u8,
    pub(crate) ar_coeff_lag: u8,
    pub(crate) ar_coeffs_y_plus_128: [i16; 24],
    pub(crate) ar_coeffs_cb_plus_128: [i16; 25],
    pub(crate) ar_coeffs_cr_plus_128: [i16; 25],
    pub(crate) ar_coeff_shift_minus_6: u8,
    pub(crate) grain_scale_shift: u8,
    pub(crate) cb_mult: u8,
    pub(crate) cb_luma_mult: u8,
    pub(crate) cb_offset: u16,
    pub(crate) cr_mult: u8,
    pub(crate) cr_luma_mult: u8,
    pub(crate) cr_offset: u16,
    pub(crate) overlap_flag: bool,
    pub(crate) clip_to_restricted_range: bool,
}

/// Parsed AV1 frame header (Section 5.9).
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors AV1 uncompressed_header syntax fields directly"
)]
pub(crate) struct FrameHeader {
    pub(crate) show_existing_frame: bool,
    pub(crate) frame_to_show_map_idx: usize,
    pub(crate) display_frame_id: Option<u32>,
    pub(crate) frame_type: FrameType,
    pub(crate) show_frame: bool,
    pub(crate) showable_frame: bool,
    pub(crate) error_resilient_mode: bool,
    pub(crate) disable_cdf_update: bool,
    pub(crate) allow_screen_content_tools: bool,
    pub(crate) force_integer_mv: bool,
    pub(crate) current_frame_id: u32,
    pub(crate) order_hint: u32,
    pub(crate) primary_ref_frame: u8,
    pub(crate) refresh_frame_flags: u8,
    pub(crate) frame_width: u32,
    pub(crate) upscaled_width: u32,
    pub(crate) frame_height: u32,
    pub(crate) render_width: u32,
    pub(crate) render_height: u32,
    pub(crate) superres_denom: u32,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
    pub(crate) allow_intrabc: bool,
    pub(crate) allow_high_precision_mv: bool,
    pub(crate) interpolation_filter: u8,
    pub(crate) is_motion_mode_switchable: bool,
    pub(crate) use_ref_frame_mvs: bool,
    pub(crate) disable_frame_end_update_cdf: bool,
    pub(crate) ref_frame_idx: [u8; REFS_PER_FRAME],
    pub(crate) order_hints: [u32; NUM_REF_FRAMES],
    pub(crate) ref_frame_sign_bias: [bool; NUM_REF_FRAMES],
    // Tile info
    pub(crate) tile_cols: usize,
    pub(crate) tile_rows: usize,
    pub(crate) tile_cols_log2: u32,
    pub(crate) tile_rows_log2: u32,
    pub(crate) mi_col_starts: Vec<usize>,
    pub(crate) mi_row_starts: Vec<usize>,
    pub(crate) context_update_tile_id: usize,
    pub(crate) tile_size_bytes: usize,
    // Quantization
    pub(crate) base_q_idx: u8,
    pub(crate) delta_q_y_dc: i32,
    pub(crate) delta_q_u_dc: i32,
    pub(crate) delta_q_u_ac: i32,
    pub(crate) delta_q_v_dc: i32,
    pub(crate) delta_q_v_ac: i32,
    pub(crate) using_qmatrix: bool,
    pub(crate) qm_y: u8,
    pub(crate) qm_u: u8,
    pub(crate) qm_v: u8,
    pub(crate) seg_qm_level: [[u8; MAX_SEGMENTS]; 3],
    pub(crate) coded_lossless: bool,
    pub(crate) all_lossless: bool,
    pub(crate) lossless_array: [bool; MAX_SEGMENTS],
    // Segmentation
    pub(crate) segmentation_enabled: bool,
    pub(crate) segmentation_update_map: bool,
    pub(crate) segmentation_temporal_update: bool,
    pub(crate) segmentation_update_data: bool,
    pub(crate) seg_id_pre_skip: bool,
    pub(crate) last_active_seg_id: u8,
    pub(crate) feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(crate) feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
    // Delta Q / LF
    pub(crate) delta_q_present: bool,
    pub(crate) delta_q_res: u8,
    pub(crate) delta_lf_present: bool,
    pub(crate) delta_lf_res: u8,
    pub(crate) delta_lf_multi: bool,
    // Loop filter
    pub(crate) loop_filter_level: [u8; FRAME_LF_COUNT],
    pub(crate) loop_filter_sharpness: u8,
    pub(crate) loop_filter_delta_enabled: bool,
    pub(crate) loop_filter_ref_deltas: [i8; NUM_REF_FRAMES],
    pub(crate) loop_filter_mode_deltas: [i8; 2],
    // CDEF
    pub(crate) cdef_damping: u8,
    pub(crate) cdef_bits: u8,
    pub(crate) cdef_y_pri_strength: [u8; 8],
    pub(crate) cdef_y_sec_strength: [u8; 8],
    pub(crate) cdef_uv_pri_strength: [u8; 8],
    pub(crate) cdef_uv_sec_strength: [u8; 8],
    // Loop restoration
    pub(crate) frame_restoration_type: [u8; 3],
    pub(crate) uses_lr: bool,
    pub(crate) loop_restoration_size: [usize; 3],
    // Tx / inter mode
    pub(crate) tx_mode: u8,
    pub(crate) reference_select: bool,
    pub(crate) skip_mode_present: bool,
    pub(crate) skip_mode_frame: [usize; 2],
    pub(crate) allow_warped_motion: bool,
    pub(crate) reduced_tx_set: bool,
    // Global motion
    pub(crate) gm_params: [GlobalMotionParams; NUM_REF_FRAMES],
    // Film grain
    pub(crate) film_grain: FilmGrainParams,
    // Bit offset where tile_group payload begins (within a Frame OBU).
    pub(crate) header_bytes: usize,
}

impl FrameHeader {
    pub(crate) const fn is_intra(&self) -> bool {
        self.frame_type.is_intra_only()
    }

    pub(crate) fn get_qindex(
        &self,
        ignore_delta_q: bool,
        current_q_index: i32,
        segment_id: usize,
    ) -> u8 {
        let mut q = if ignore_delta_q {
            i32::from(self.base_q_idx)
        } else {
            current_q_index
        };
        if self.segmentation_enabled && self.feature_enabled[segment_id][0] {
            q += i32::from(self.feature_data[segment_id][0]);
        }
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "clamped to 0..=255"
        )]
        let clamped = clip3_i32(q, 0, 255) as u8;
        clamped
    }

    pub(crate) fn seg_feature_active(&self, segment_id: usize, feature: usize) -> bool {
        self.segmentation_enabled && self.feature_enabled[segment_id][feature]
    }
}

/// Parses `frame_header_obu()` / `uncompressed_header()` (Section 5.9.2).
#[allow(
    clippy::too_many_lines,
    reason = "single sequential AV1 Section 5.9.2 header grammar"
)]
pub(crate) fn parse_frame_header(
    payload: &[u8],
    seq: &SequenceHeader,
    obu_hdr: ObuHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
    prev_frame_id: u32,
    frame_size_limit: u32,
    is_frame_obu: bool,
) -> Result<FrameHeader> {
    let mut br = BitReader::new(payload)?;
    let id_len = if seq.frame_id_numbers_present_flag {
        seq.frame_id_len()
    } else {
        0
    };
    let all_frames = (1_u8 << 7) | 0x7F; // 0xFF
    let mut hdr = FrameHeader {
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        display_frame_id: None,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        showable_frame: false,
        error_resilient_mode: false,
        disable_cdf_update: false,
        allow_screen_content_tools: false,
        force_integer_mv: false,
        current_frame_id: prev_frame_id,
        order_hint: 0,
        primary_ref_frame: PRIMARY_REF_NONE,
        refresh_frame_flags: all_frames,
        frame_width: 0,
        upscaled_width: 0,
        frame_height: 0,
        render_width: 0,
        render_height: 0,
        superres_denom: SUPERRES_NUM,
        mi_cols: 0,
        mi_rows: 0,
        allow_intrabc: false,
        allow_high_precision_mv: false,
        interpolation_filter: 0,
        is_motion_mode_switchable: false,
        use_ref_frame_mvs: false,
        disable_frame_end_update_cdf: false,
        ref_frame_idx: [0; REFS_PER_FRAME],
        order_hints: [0; NUM_REF_FRAMES],
        ref_frame_sign_bias: [false; NUM_REF_FRAMES],
        tile_cols: 1,
        tile_rows: 1,
        tile_cols_log2: 0,
        tile_rows_log2: 0,
        mi_col_starts: Vec::new(),
        mi_row_starts: Vec::new(),
        context_update_tile_id: 0,
        tile_size_bytes: 1,
        base_q_idx: 0,
        delta_q_y_dc: 0,
        delta_q_u_dc: 0,
        delta_q_u_ac: 0,
        delta_q_v_dc: 0,
        delta_q_v_ac: 0,
        using_qmatrix: false,
        qm_y: 15,
        qm_u: 15,
        qm_v: 15,
        seg_qm_level: [[15; MAX_SEGMENTS]; 3],
        coded_lossless: false,
        all_lossless: false,
        lossless_array: [false; MAX_SEGMENTS],
        segmentation_enabled: false,
        segmentation_update_map: false,
        segmentation_temporal_update: false,
        segmentation_update_data: false,
        seg_id_pre_skip: false,
        last_active_seg_id: 0,
        feature_enabled: [[false; SEG_LVL_MAX]; MAX_SEGMENTS],
        feature_data: [[0; SEG_LVL_MAX]; MAX_SEGMENTS],
        delta_q_present: false,
        delta_q_res: 0,
        delta_lf_present: false,
        delta_lf_res: 0,
        delta_lf_multi: false,
        loop_filter_level: [0; FRAME_LF_COUNT],
        loop_filter_sharpness: 0,
        loop_filter_delta_enabled: false,
        loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
        loop_filter_mode_deltas: [0; 2],
        cdef_damping: 3,
        cdef_bits: 0,
        cdef_y_pri_strength: [0; 8],
        cdef_y_sec_strength: [0; 8],
        cdef_uv_pri_strength: [0; 8],
        cdef_uv_sec_strength: [0; 8],
        frame_restoration_type: [RESTORE_NONE; 3],
        uses_lr: false,
        loop_restoration_size: [RESTORATION_TILESIZE_MAX as usize; 3],
        tx_mode: TX_MODE_SELECT,
        reference_select: false,
        skip_mode_present: false,
        skip_mode_frame: [0; 2],
        allow_warped_motion: false,
        reduced_tx_set: false,
        gm_params: [GlobalMotionParams::identity(); NUM_REF_FRAMES],
        film_grain: FilmGrainParams::default(),
        header_bytes: 0,
    };

    let frame_size_override_flag;
    if seq.reduced_still_picture_header {
        hdr.show_existing_frame = false;
        hdr.frame_type = FrameType::KeyFrame;
        hdr.show_frame = true;
        hdr.showable_frame = false;
        hdr.error_resilient_mode = false;
        frame_size_override_flag = false;
    } else {
        hdr.show_existing_frame = br.read_bool()?;
        if hdr.show_existing_frame {
            hdr.frame_to_show_map_idx = usize::from(br.read_u8(3)?);
            if seq.decoder_model_info_present_flag && !seq.equal_picture_interval {
                let n = seq.frame_presentation_time_length_minus_1 + 1;
                let _fpt = br.read_bits(n)?;
            }
            if seq.frame_id_numbers_present_flag {
                hdr.display_frame_id = Some(br.read_u32(id_len)?);
            }
            if !is_frame_obu {
                br.trailing_bits()?;
            } else {
                br.byte_alignment()?;
            }
            hdr.header_bytes = br.byte_pos();
            return Ok(hdr);
        }
        hdr.frame_type = FrameType::from_u8(br.read_u8(2)?);
        hdr.show_frame = br.read_bool()?;
        if hdr.show_frame
            && seq.decoder_model_info_present_flag
            && !seq.reduced_still_picture_header
            && !seq.equal_picture_interval
        {
            let n = seq.frame_presentation_time_length_minus_1 + 1;
            let _fpt = br.read_bits(n)?;
        }
        if hdr.show_frame {
            hdr.showable_frame = hdr.frame_type != FrameType::KeyFrame;
        } else {
            hdr.showable_frame = br.read_bool()?;
        }
        if hdr.frame_type == FrameType::SwitchFrame
            || (hdr.frame_type == FrameType::KeyFrame && hdr.show_frame)
        {
            hdr.error_resilient_mode = true;
        } else {
            hdr.error_resilient_mode = br.read_bool()?;
        }
        frame_size_override_flag = true; // placeholder replaced below
    }
    let _ = frame_size_override_flag;
    hdr.disable_cdf_update = br.read_bool()?;
    hdr.allow_screen_content_tools =
        if seq.seq_force_screen_content_tools == SELECT_SCREEN_CONTENT_TOOLS {
            br.read_bool()?
        } else {
            seq.seq_force_screen_content_tools != 0
        };
    if hdr.allow_screen_content_tools {
        hdr.force_integer_mv = if seq.seq_force_integer_mv == SELECT_INTEGER_MV {
            br.read_bool()?
        } else {
            seq.seq_force_integer_mv != 0
        };
    } else {
        hdr.force_integer_mv = false;
    }
    if hdr.is_intra() {
        hdr.force_integer_mv = true;
    }
    if seq.frame_id_numbers_present_flag {
        hdr.current_frame_id = br.read_u32(id_len)?;
    }
    let frame_size_override_flag = if hdr.frame_type == FrameType::SwitchFrame {
        true
    } else if seq.reduced_still_picture_header {
        false
    } else {
        br.read_bool()?
    };
    if seq.enable_order_hint {
        hdr.order_hint = br.read_u32(seq.order_hint_bits)?;
    }
    if hdr.is_intra() || hdr.error_resilient_mode {
        hdr.primary_ref_frame = PRIMARY_REF_NONE;
    } else {
        hdr.primary_ref_frame = br.read_u8(3)?;
    }
    if seq.decoder_model_info_present_flag {
        let brt_present = br.read_bool()?;
        if brt_present {
            for op in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                if seq.decoder_model_present_for_this_op[op] {
                    let idc = seq.operating_point_idc[op];
                    let in_t = (idc >> obu_hdr.temporal_id) & 1;
                    let in_s = (idc >> (obu_hdr.spatial_id + 8)) & 1;
                    if idc == 0 || (in_t != 0 && in_s != 0) {
                        let n = seq.buffer_removal_time_length_minus_1 + 1;
                        let _brt = br.read_bits(n)?;
                    }
                }
            }
        }
    }
    if hdr.frame_type == FrameType::SwitchFrame
        || (hdr.frame_type == FrameType::KeyFrame && hdr.show_frame)
    {
        hdr.refresh_frame_flags = all_frames;
    } else {
        hdr.refresh_frame_flags = br.read_u8(8)?;
    }
    if (!hdr.is_intra() || hdr.refresh_frame_flags != all_frames)
        && hdr.error_resilient_mode
        && seq.enable_order_hint
    {
        for _ in 0..NUM_REF_FRAMES {
            let _roh = br.read_u32(seq.order_hint_bits)?;
        }
    }
    if hdr.is_intra() {
        parse_frame_size(
            &mut br,
            seq,
            &mut hdr,
            frame_size_override_flag,
            frame_size_limit,
        )?;
        parse_render_size(&mut br, &mut hdr)?;
        if hdr.allow_screen_content_tools && hdr.upscaled_width == hdr.frame_width {
            hdr.allow_intrabc = br.read_bool()?;
        }
    } else {
        let frame_refs_short_signaling = if !seq.enable_order_hint {
            false
        } else {
            br.read_bool()?
        };
        if frame_refs_short_signaling {
            let last_idx = br.read_u8(3)?;
            let gold_idx = br.read_u8(3)?;
            set_frame_refs(
                seq,
                refs,
                hdr.order_hint,
                last_idx,
                gold_idx,
                &mut hdr.ref_frame_idx,
            )?;
        }
        for i in 0..REFS_PER_FRAME {
            if !frame_refs_short_signaling {
                hdr.ref_frame_idx[i] = br.read_u8(3)?;
            }
            if seq.frame_id_numbers_present_flag {
                let n = seq.delta_frame_id_length_minus_2 + 2;
                let _dfi = br.read_u32(n)?;
            }
        }
        if frame_size_override_flag && !hdr.error_resilient_mode {
            parse_frame_size_with_refs(
                &mut br,
                seq,
                refs,
                &mut hdr,
                frame_size_override_flag,
                frame_size_limit,
            )?;
        } else {
            parse_frame_size(
                &mut br,
                seq,
                &mut hdr,
                frame_size_override_flag,
                frame_size_limit,
            )?;
            parse_render_size(&mut br, &mut hdr)?;
        }
        hdr.allow_high_precision_mv = if hdr.force_integer_mv {
            false
        } else {
            br.read_bool()?
        };
        let is_filter_switchable = br.read_bool()?;
        hdr.interpolation_filter = if is_filter_switchable {
            SWITCHABLE
        } else {
            br.read_u8(2)?
        };
        hdr.is_motion_mode_switchable = br.read_bool()?;
        hdr.use_ref_frame_mvs = if hdr.error_resilient_mode || !seq.enable_ref_frame_mvs {
            false
        } else {
            br.read_bool()?
        };
        for i in 0..REFS_PER_FRAME {
            let rf = LAST_FRAME + i;
            let slot = usize::from(hdr.ref_frame_idx[i]);
            let hint = refs[slot].order_hint;
            hdr.order_hints[rf] = hint;
            hdr.ref_frame_sign_bias[rf] =
                seq.enable_order_hint && get_relative_dist(hint, hdr.order_hint, seq) > 0;
        }
    }
    hdr.disable_frame_end_update_cdf = if seq.reduced_still_picture_header || hdr.disable_cdf_update
    {
        true
    } else {
        br.read_bool()?
    };

    // Load prior loop-filter deltas and segmentation features from primary ref
    if hdr.primary_ref_frame != PRIMARY_REF_NONE {
        let slot = usize::from(hdr.ref_frame_idx[usize::from(hdr.primary_ref_frame)]);
        if !refs[slot].valid {
            return Err(Error::invalid("primary_ref_frame references empty slot"));
        }
        hdr.loop_filter_ref_deltas = refs[slot].saved_lf_ref_deltas;
        hdr.loop_filter_mode_deltas = refs[slot].saved_lf_mode_deltas;
        hdr.feature_enabled = refs[slot].saved_feature_enabled;
        hdr.feature_data = refs[slot].saved_feature_data;
    }

    parse_tile_info(&mut br, seq, &mut hdr)?;
    parse_quantization_params(&mut br, seq, &mut hdr)?;
    parse_segmentation_params(&mut br, &mut hdr)?;
    parse_delta_q_lf_params(&mut br, &mut hdr)?;

    // CodedLossless / AllLossless / SegQMLevel (Section 5.9.2)
    hdr.coded_lossless = true;
    for seg_id in 0..MAX_SEGMENTS {
        let qindex = hdr.get_qindex(true, i32::from(hdr.base_q_idx), seg_id);
        let lossless = qindex == 0
            && hdr.delta_q_y_dc == 0
            && hdr.delta_q_u_ac == 0
            && hdr.delta_q_u_dc == 0
            && hdr.delta_q_v_ac == 0
            && hdr.delta_q_v_dc == 0;
        hdr.lossless_array[seg_id] = lossless;
        if !lossless {
            hdr.coded_lossless = false;
        }
        if hdr.using_qmatrix {
            if lossless {
                hdr.seg_qm_level[0][seg_id] = 15;
                hdr.seg_qm_level[1][seg_id] = 15;
                hdr.seg_qm_level[2][seg_id] = 15;
            } else {
                hdr.seg_qm_level[0][seg_id] = hdr.qm_y;
                hdr.seg_qm_level[1][seg_id] = hdr.qm_u;
                hdr.seg_qm_level[2][seg_id] = hdr.qm_v;
            }
        }
    }
    hdr.all_lossless = hdr.coded_lossless && (hdr.frame_width == hdr.upscaled_width);

    parse_loop_filter_params(&mut br, seq, &mut hdr)?;
    parse_cdef_params(&mut br, seq, &mut hdr)?;
    parse_lr_params(&mut br, seq, &mut hdr)?;
    // read_tx_mode()
    hdr.tx_mode = if hdr.coded_lossless {
        ONLY_4X4
    } else if br.read_bool()? {
        TX_MODE_SELECT
    } else {
        TX_MODE_LARGEST
    };
    // frame_reference_mode()
    hdr.reference_select = if hdr.is_intra() {
        false
    } else {
        br.read_bool()?
    };
    parse_skip_mode_params(&mut br, seq, refs, &mut hdr)?;
    hdr.allow_warped_motion =
        if hdr.is_intra() || hdr.error_resilient_mode || !seq.enable_warped_motion {
            false
        } else {
            br.read_bool()?
        };
    hdr.reduced_tx_set = br.read_bool()?;
    parse_global_motion_params(&mut br, refs, &mut hdr)?;
    parse_film_grain_params(&mut br, seq, refs, &mut hdr)?;

    if is_frame_obu {
        br.byte_alignment()?;
    } else {
        br.trailing_bits()?;
    }
    hdr.header_bytes = br.byte_pos();
    Ok(hdr)
}

fn check_frame_dims(w: u32, h: u32, seq: &SequenceHeader, limit: u32) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(Error::invalid("zero frame dimensions"));
    }
    if w > seq.max_frame_width || h > seq.max_frame_height {
        return Err(Error::invalid("frame dimensions exceed sequence maximum"));
    }
    let pixels = u64::from(w) * u64::from(h);
    let max_pixels = if limit > 0 {
        u64::from(limit).min(DEFAULT_MAX_FRAME_PIXELS)
    } else {
        DEFAULT_MAX_FRAME_PIXELS
    };
    if pixels > max_pixels {
        return Err(Error::limit(format!(
            "frame {w}x{h} ({pixels} px) exceeds limit {max_pixels}"
        )));
    }
    Ok(())
}

fn parse_frame_size(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
    frame_size_override_flag: bool,
    limit: u32,
) -> Result<()> {
    if frame_size_override_flag {
        hdr.frame_width = br.read_u32(seq.frame_width_bits)? + 1;
        hdr.frame_height = br.read_u32(seq.frame_height_bits)? + 1;
    } else {
        hdr.frame_width = seq.max_frame_width;
        hdr.frame_height = seq.max_frame_height;
    }
    check_frame_dims(hdr.frame_width, hdr.frame_height, seq, limit)?;
    parse_superres_params(br, seq, hdr)?;
    hdr.mi_cols = 2 * ((hdr.frame_width as usize + 7) >> 3);
    hdr.mi_rows = 2 * ((hdr.frame_height as usize + 7) >> 3);
    Ok(())
}

fn parse_superres_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
) -> Result<()> {
    let use_superres = seq.enable_superres && br.read_bool()?;
    hdr.superres_denom = if use_superres {
        br.read_u32(3)? + SUPERRES_DENOM_MIN
    } else {
        SUPERRES_NUM
    };
    hdr.upscaled_width = hdr.frame_width;
    hdr.frame_width =
        (hdr.upscaled_width * SUPERRES_NUM + (hdr.superres_denom / 2)) / hdr.superres_denom;
    Ok(())
}

fn parse_render_size(br: &mut BitReader<'_>, hdr: &mut FrameHeader) -> Result<()> {
    if br.read_bool()? {
        hdr.render_width = br.read_u32(16)? + 1;
        hdr.render_height = br.read_u32(16)? + 1;
    } else {
        hdr.render_width = hdr.upscaled_width;
        hdr.render_height = hdr.frame_height;
    }
    Ok(())
}

fn parse_frame_size_with_refs(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
    hdr: &mut FrameHeader,
    frame_size_override_flag: bool,
    limit: u32,
) -> Result<()> {
    let mut found = false;
    for i in 0..REFS_PER_FRAME {
        if br.read_bool()? {
            let slot = usize::from(hdr.ref_frame_idx[i]);
            if !refs[slot].valid {
                return Err(Error::invalid("found_ref points to invalid reference slot"));
            }
            hdr.upscaled_width = refs[slot].upscaled_width;
            hdr.frame_width = hdr.upscaled_width;
            hdr.frame_height = refs[slot].frame_height;
            hdr.render_width = refs[slot].render_width;
            hdr.render_height = refs[slot].render_height;
            found = true;
            break;
        }
    }
    if !found {
        parse_frame_size(br, seq, hdr, frame_size_override_flag, limit)?;
        parse_render_size(br, hdr)?;
    } else {
        check_frame_dims(hdr.frame_width, hdr.frame_height, seq, limit)?;
        parse_superres_params(br, seq, hdr)?;
        hdr.mi_cols = 2 * ((hdr.frame_width as usize + 7) >> 3);
        hdr.mi_rows = 2 * ((hdr.frame_height as usize + 7) >> 3);
    }
    Ok(())
}

fn parse_tile_info(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
) -> Result<()> {
    let sb_shift = seq.sb_shift();
    let sb_size = sb_shift + 2;
    let sb_cols = (hdr.mi_cols + (1 << sb_shift) - 1) >> sb_shift;
    let sb_rows = (hdr.mi_rows + (1 << sb_shift) - 1) >> sb_shift;
    let max_tile_width_sb = (MAX_TILE_WIDTH >> sb_size) as usize;
    let max_tile_area_sb = (MAX_TILE_AREA >> (2 * sb_size)) as usize;
    let min_log2_tile_cols = tile_log2(max_tile_width_sb as u32, sb_cols as u32);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS) as u32);
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS) as u32);
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(
        max_tile_area_sb as u32,
        (sb_rows * sb_cols) as u32,
    ));

    let uniform = br.read_bool()?;
    hdr.mi_col_starts.clear();
    hdr.mi_row_starts.clear();
    if uniform {
        hdr.tile_cols_log2 = min_log2_tile_cols;
        while hdr.tile_cols_log2 < max_log2_tile_cols && br.read_bool()? {
            hdr.tile_cols_log2 += 1;
        }
        let tile_w_sb = (sb_cols + (1 << hdr.tile_cols_log2) - 1) >> hdr.tile_cols_log2;
        let mut start_sb = 0_usize;
        while start_sb < sb_cols {
            hdr.mi_col_starts.push(start_sb << sb_shift);
            start_sb += tile_w_sb;
        }
        hdr.mi_col_starts.push(hdr.mi_cols);
        hdr.tile_cols = hdr.mi_col_starts.len() - 1;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(hdr.tile_cols_log2);
        hdr.tile_rows_log2 = min_log2_tile_rows;
        while hdr.tile_rows_log2 < max_log2_tile_rows && br.read_bool()? {
            hdr.tile_rows_log2 += 1;
        }
        let tile_h_sb = (sb_rows + (1 << hdr.tile_rows_log2) - 1) >> hdr.tile_rows_log2;
        let mut start_sb = 0_usize;
        while start_sb < sb_rows {
            hdr.mi_row_starts.push(start_sb << sb_shift);
            start_sb += tile_h_sb;
        }
        hdr.mi_row_starts.push(hdr.mi_rows);
        hdr.tile_rows = hdr.mi_row_starts.len() - 1;
    } else {
        let mut widest_sb = 0_usize;
        let mut start_sb = 0_usize;
        while start_sb < sb_cols {
            if hdr.mi_col_starts.len() >= MAX_TILE_COLS {
                return Err(Error::invalid("tile_cols exceeds 64"));
            }
            hdr.mi_col_starts.push(start_sb << sb_shift);
            let max_w = (sb_cols - start_sb).min(max_tile_width_sb);
            let size_sb = br.read_ns(max_w as u32)? as usize + 1;
            widest_sb = widest_sb.max(size_sb);
            start_sb += size_sb;
        }
        hdr.mi_col_starts.push(hdr.mi_cols);
        hdr.tile_cols = hdr.mi_col_starts.len() - 1;
        hdr.tile_cols_log2 = tile_log2(1, hdr.tile_cols as u32);
        let max_area_sb = if min_log2_tiles > 0 {
            (sb_rows * sb_cols) >> (min_log2_tiles + 1)
        } else {
            sb_rows * sb_cols
        };
        let max_tile_h_sb = (max_area_sb / widest_sb.max(1)).max(1);
        let mut start_sb = 0_usize;
        while start_sb < sb_rows {
            if hdr.mi_row_starts.len() >= MAX_TILE_ROWS {
                return Err(Error::invalid("tile_rows exceeds 64"));
            }
            hdr.mi_row_starts.push(start_sb << sb_shift);
            let max_h = (sb_rows - start_sb).min(max_tile_h_sb);
            let size_sb = br.read_ns(max_h as u32)? as usize + 1;
            start_sb += size_sb;
        }
        hdr.mi_row_starts.push(hdr.mi_rows);
        hdr.tile_rows = hdr.mi_row_starts.len() - 1;
        hdr.tile_rows_log2 = tile_log2(1, hdr.tile_rows as u32);
    }

    if hdr.tile_cols == 0
        || hdr.tile_rows == 0
        || hdr.tile_cols > MAX_TILE_COLS
        || hdr.tile_rows > MAX_TILE_ROWS
    {
        return Err(Error::invalid("tile grid exceeds AV1 spec limits"));
    }

    if hdr.tile_cols_log2 > 0 || hdr.tile_rows_log2 > 0 {
        let n = (hdr.tile_rows_log2 + hdr.tile_cols_log2) as u8;
        hdr.context_update_tile_id = br.read_u32(n)? as usize;
        if hdr.context_update_tile_id >= hdr.tile_cols * hdr.tile_rows {
            return Err(Error::invalid("context_update_tile_id out of range"));
        }
        hdr.tile_size_bytes = usize::from(br.read_u8(2)?) + 1;
    } else {
        hdr.context_update_tile_id = 0;
        hdr.tile_size_bytes = 1;
    }
    Ok(())
}

fn read_delta_q(br: &mut BitReader<'_>) -> Result<i32> {
    if br.read_bool()? {
        br.read_su(7)
    } else {
        Ok(0)
    }
}

fn parse_quantization_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
) -> Result<()> {
    hdr.base_q_idx = br.read_u8(8)?;
    hdr.delta_q_y_dc = read_delta_q(br)?;
    if seq.num_planes > 1 {
        let diff_uv = seq.separate_uv_delta_q && br.read_bool()?;
        hdr.delta_q_u_dc = read_delta_q(br)?;
        hdr.delta_q_u_ac = read_delta_q(br)?;
        if diff_uv {
            hdr.delta_q_v_dc = read_delta_q(br)?;
            hdr.delta_q_v_ac = read_delta_q(br)?;
        } else {
            hdr.delta_q_v_dc = hdr.delta_q_u_dc;
            hdr.delta_q_v_ac = hdr.delta_q_u_ac;
        }
    }
    hdr.using_qmatrix = br.read_bool()?;
    if hdr.using_qmatrix {
        hdr.qm_y = br.read_u8(4)?;
        hdr.qm_u = br.read_u8(4)?;
        hdr.qm_v = if seq.separate_uv_delta_q {
            br.read_u8(4)?
        } else {
            hdr.qm_u
        };
    }
    Ok(())
}

fn parse_segmentation_params(br: &mut BitReader<'_>, hdr: &mut FrameHeader) -> Result<()> {
    hdr.segmentation_enabled = br.read_bool()?;
    if hdr.segmentation_enabled {
        if hdr.primary_ref_frame == PRIMARY_REF_NONE {
            hdr.segmentation_update_map = true;
            hdr.segmentation_temporal_update = false;
            hdr.segmentation_update_data = true;
        } else {
            hdr.segmentation_update_map = br.read_bool()?;
            hdr.segmentation_temporal_update = hdr.segmentation_update_map && br.read_bool()?;
            hdr.segmentation_update_data = br.read_bool()?;
        }
        if hdr.segmentation_update_data {
            for i in 0..MAX_SEGMENTS {
                for j in 0..SEG_LVL_MAX {
                    let en = br.read_bool()?;
                    hdr.feature_enabled[i][j] = en;
                    let mut val = 0_i16;
                    if en {
                        let bits = SEGMENTATION_FEATURE_BITS[j];
                        let limit = i32::from(SEGMENTATION_FEATURE_MAX[j]);
                        let raw = if SEGMENTATION_FEATURE_SIGNED[j] != 0 {
                            clip3_i32(br.read_su(1 + bits)?, -limit, limit)
                        } else if bits > 0 {
                            clip3_i32(br.read_su_unsigned_check(bits)?, 0, limit)
                        } else {
                            0
                        };
                        #[allow(clippy::cast_possible_truncation, reason = "clamped to <= 255")]
                        {
                            val = raw as i16;
                        }
                    }
                    hdr.feature_data[i][j] = val;
                }
            }
        }
    } else {
        hdr.feature_enabled = [[false; SEG_LVL_MAX]; MAX_SEGMENTS];
        hdr.feature_data = [[0; SEG_LVL_MAX]; MAX_SEGMENTS];
    }
    hdr.seg_id_pre_skip = false;
    hdr.last_active_seg_id = 0;
    for i in 0..MAX_SEGMENTS {
        for j in 0..SEG_LVL_MAX {
            if hdr.feature_enabled[i][j] {
                #[allow(clippy::cast_possible_truncation, reason = "i < 8")]
                {
                    hdr.last_active_seg_id = i as u8;
                }
                if j >= 5 {
                    hdr.seg_id_pre_skip = true;
                }
            }
        }
    }
    Ok(())
}

impl BitReader<'_> {
    fn read_su_unsigned_check(&mut self, bits: u8) -> Result<i32> {
        let v = self.read_u32(bits)?;
        i32::try_from(v).map_err(|_| Error::invalid("feature value overflow"))
    }
}

fn parse_delta_q_lf_params(br: &mut BitReader<'_>, hdr: &mut FrameHeader) -> Result<()> {
    hdr.delta_q_present = hdr.base_q_idx > 0 && br.read_bool()?;
    hdr.delta_q_res = if hdr.delta_q_present {
        br.read_u8(2)?
    } else {
        0
    };
    hdr.delta_lf_present = hdr.delta_q_present && !hdr.allow_intrabc && br.read_bool()?;
    if hdr.delta_lf_present {
        hdr.delta_lf_res = br.read_u8(2)?;
        hdr.delta_lf_multi = br.read_bool()?;
    } else {
        hdr.delta_lf_res = 0;
        hdr.delta_lf_multi = false;
    }
    Ok(())
}

fn parse_loop_filter_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
) -> Result<()> {
    if hdr.coded_lossless || hdr.allow_intrabc {
        hdr.loop_filter_level = [0; FRAME_LF_COUNT];
        hdr.loop_filter_ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
        hdr.loop_filter_mode_deltas = [0; 2];
        return Ok(());
    }
    hdr.loop_filter_level[0] = br.read_u8(6)?;
    hdr.loop_filter_level[1] = br.read_u8(6)?;
    if seq.num_planes > 1 && (hdr.loop_filter_level[0] != 0 || hdr.loop_filter_level[1] != 0) {
        hdr.loop_filter_level[2] = br.read_u8(6)?;
        hdr.loop_filter_level[3] = br.read_u8(6)?;
    } else {
        hdr.loop_filter_level[2] = 0;
        hdr.loop_filter_level[3] = 0;
    }
    hdr.loop_filter_sharpness = br.read_u8(3)?;
    hdr.loop_filter_delta_enabled = br.read_bool()?;
    if hdr.loop_filter_delta_enabled && br.read_bool()? {
        for i in 0..NUM_REF_FRAMES {
            if br.read_bool()? {
                #[allow(clippy::cast_possible_truncation, reason = "su(7) fits i8")]
                {
                    hdr.loop_filter_ref_deltas[i] = br.read_su(7)? as i8;
                }
            }
        }
        for i in 0..2 {
            if br.read_bool()? {
                #[allow(clippy::cast_possible_truncation, reason = "su(7) fits i8")]
                {
                    hdr.loop_filter_mode_deltas[i] = br.read_su(7)? as i8;
                }
            }
        }
    }
    Ok(())
}

fn parse_cdef_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
) -> Result<()> {
    if hdr.coded_lossless || hdr.allow_intrabc || !seq.enable_cdef {
        hdr.cdef_damping = 3;
        hdr.cdef_bits = 0;
        hdr.cdef_y_pri_strength = [0; 8];
        hdr.cdef_y_sec_strength = [0; 8];
        hdr.cdef_uv_pri_strength = [0; 8];
        hdr.cdef_uv_sec_strength = [0; 8];
        return Ok(());
    }
    hdr.cdef_damping = br.read_u8(2)? + 3;
    hdr.cdef_bits = br.read_u8(2)?;
    for i in 0..(1_usize << hdr.cdef_bits) {
        hdr.cdef_y_pri_strength[i] = br.read_u8(4)?;
        let mut sec = br.read_u8(2)?;
        if sec == 3 {
            sec += 1;
        }
        hdr.cdef_y_sec_strength[i] = sec;
        if seq.num_planes > 1 {
            hdr.cdef_uv_pri_strength[i] = br.read_u8(4)?;
            let mut usec = br.read_u8(2)?;
            if usec == 3 {
                usec += 1;
            }
            hdr.cdef_uv_sec_strength[i] = usec;
        }
    }
    Ok(())
}

fn parse_lr_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    hdr: &mut FrameHeader,
) -> Result<()> {
    if hdr.all_lossless || hdr.allow_intrabc || !seq.enable_restoration {
        hdr.frame_restoration_type = [RESTORE_NONE; 3];
        hdr.uses_lr = false;
        return Ok(());
    }
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    for i in 0..seq.num_planes {
        let lr_type = br.read_u8(2)?;
        let mapped = REMAP_LR_TYPE[usize::from(lr_type)];
        hdr.frame_restoration_type[i] = mapped;
        if mapped != RESTORE_NONE {
            uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    hdr.uses_lr = uses_lr;
    if uses_lr {
        let mut lr_unit_shift = br.read_u8(1)?;
        if seq.use_128x128_superblock {
            lr_unit_shift += 1;
        } else if lr_unit_shift != 0 {
            lr_unit_shift += br.read_u8(1)?;
        }
        let luma_size = (RESTORATION_TILESIZE_MAX >> (2 - lr_unit_shift)) as usize;
        let lr_uv_shift = if seq.subsampling_x != 0 && seq.subsampling_y != 0 && uses_chroma_lr {
            br.read_u8(1)?
        } else {
            0
        };
        hdr.loop_restoration_size[0] = luma_size;
        hdr.loop_restoration_size[1] = luma_size >> lr_uv_shift;
        hdr.loop_restoration_size[2] = luma_size >> lr_uv_shift;
    }
    Ok(())
}

fn parse_skip_mode_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
    hdr: &mut FrameHeader,
) -> Result<()> {
    let mut allowed = false;
    if !hdr.is_intra() && hdr.reference_select && seq.enable_order_hint {
        let mut fwd_idx: Option<usize> = None;
        let mut fwd_hint = 0_u32;
        let mut bwd_idx: Option<usize> = None;
        let mut bwd_hint = 0_u32;
        for i in 0..REFS_PER_FRAME {
            let ref_hint = refs[usize::from(hdr.ref_frame_idx[i])].order_hint;
            let rel = get_relative_dist(ref_hint, hdr.order_hint, seq);
            if rel < 0 {
                if fwd_idx.is_none() || get_relative_dist(ref_hint, fwd_hint, seq) > 0 {
                    fwd_idx = Some(i);
                    fwd_hint = ref_hint;
                }
            } else if rel > 0
                && (bwd_idx.is_none() || get_relative_dist(ref_hint, bwd_hint, seq) < 0)
            {
                bwd_idx = Some(i);
                bwd_hint = ref_hint;
            }
        }
        if let Some(fi) = fwd_idx {
            if let Some(bi) = bwd_idx {
                allowed = true;
                hdr.skip_mode_frame[0] = LAST_FRAME + fi.min(bi);
                hdr.skip_mode_frame[1] = LAST_FRAME + fi.max(bi);
            } else {
                let mut fwd2_idx: Option<usize> = None;
                let mut fwd2_hint = 0_u32;
                for i in 0..REFS_PER_FRAME {
                    let ref_hint = refs[usize::from(hdr.ref_frame_idx[i])].order_hint;
                    if get_relative_dist(ref_hint, fwd_hint, seq) < 0
                        && (fwd2_idx.is_none() || get_relative_dist(ref_hint, fwd2_hint, seq) > 0)
                    {
                        fwd2_idx = Some(i);
                        fwd2_hint = ref_hint;
                    }
                }
                if let Some(f2) = fwd2_idx {
                    allowed = true;
                    hdr.skip_mode_frame[0] = LAST_FRAME + fi.min(f2);
                    hdr.skip_mode_frame[1] = LAST_FRAME + fi.max(f2);
                }
            }
        }
    }
    hdr.skip_mode_present = allowed && br.read_bool()?;
    Ok(())
}

fn decode_subexp_bits(br: &mut BitReader<'_>, num_syms: i32) -> Result<i32> {
    let mut i = 0_i32;
    let mut mk = 0_i32;
    let k = 3_i32;
    loop {
        let b2 = if i != 0 { k + i - 1 } else { k };
        let a = 1_i32 << b2;
        if num_syms <= mk + 3 * a {
            #[allow(clippy::cast_sign_loss, reason = "num_syms > mk")]
            let v = br.read_ns((num_syms - mk) as u32)?;
            #[allow(clippy::cast_possible_wrap, reason = "v fits i32")]
            return Ok(v as i32 + mk);
        }
        if br.read_bool()? {
            i += 1;
            mk += a;
        } else {
            #[allow(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "b2 <= 20"
            )]
            let v = br.read_u32(b2 as u8)?;
            #[allow(clippy::cast_possible_wrap, reason = "v fits i32")]
            return Ok(v as i32 + mk);
        }
    }
}

const fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if (v & 1) != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

fn read_global_param(
    br: &mut BitReader<'_>,
    prev: i32,
    gm_type: u8,
    idx: usize,
    allow_hp: bool,
) -> Result<i32> {
    let (abs_bits, prec_bits) = if idx < 2 {
        if gm_type == TRANSLATION {
            (
                GM_ABS_TRANS_ONLY_BITS - u8::from(!allow_hp),
                GM_TRANS_ONLY_PREC_BITS - i32::from(!allow_hp),
            )
        } else {
            (GM_ABS_TRANS_BITS, GM_TRANS_PREC_BITS)
        }
    } else {
        (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS)
    };
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if idx == 2 || idx == 5 {
        1 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if idx == 2 || idx == 5 {
        1_i32 << prec_bits
    } else {
        0
    };
    let mx = 1_i32 << abs_bits;
    let r = (prev >> prec_diff) - sub;
    let low = -mx;
    let high = mx + 1;
    let range = high - low;
    let ref_u = r - low;
    let v = decode_subexp_bits(br, range)?;
    let x = if (ref_u << 1) <= range {
        inverse_recenter(ref_u, v)
    } else {
        range - 1 - inverse_recenter(range - 1 - ref_u, v)
    };
    Ok(((x + low) << prec_diff) + round)
}

fn parse_global_motion_params(
    br: &mut BitReader<'_>,
    refs: &[RefSlot; NUM_REF_FRAMES],
    hdr: &mut FrameHeader,
) -> Result<()> {
    hdr.gm_params = [GlobalMotionParams::identity(); NUM_REF_FRAMES];
    if hdr.is_intra() {
        return Ok(());
    }
    let prev_gm = if hdr.primary_ref_frame == PRIMARY_REF_NONE {
        [GlobalMotionParams::identity(); NUM_REF_FRAMES]
    } else {
        let slot = usize::from(hdr.ref_frame_idx[usize::from(hdr.primary_ref_frame)]);
        refs[slot].saved_gm_params
    };
    for rf in LAST_FRAME..NUM_REF_FRAMES {
        let is_global = br.read_bool()?;
        let gm_type = if is_global {
            if br.read_bool()? {
                ROTZOOM
            } else if br.read_bool()? {
                TRANSLATION
            } else {
                AFFINE
            }
        } else {
            IDENTITY
        };
        let mut gm = GlobalMotionParams::identity();
        gm.gm_type = gm_type;
        if gm_type >= ROTZOOM {
            gm.params[2] = read_global_param(
                br,
                prev_gm[rf].params[2],
                gm_type,
                2,
                hdr.allow_high_precision_mv,
            )?;
            gm.params[3] = read_global_param(
                br,
                prev_gm[rf].params[3],
                gm_type,
                3,
                hdr.allow_high_precision_mv,
            )?;
            if gm_type == AFFINE {
                gm.params[4] = read_global_param(
                    br,
                    prev_gm[rf].params[4],
                    gm_type,
                    4,
                    hdr.allow_high_precision_mv,
                )?;
                gm.params[5] = read_global_param(
                    br,
                    prev_gm[rf].params[5],
                    gm_type,
                    5,
                    hdr.allow_high_precision_mv,
                )?;
            } else {
                gm.params[4] = -gm.params[3];
                gm.params[5] = gm.params[2];
            }
        }
        if gm_type >= TRANSLATION {
            gm.params[0] = read_global_param(
                br,
                prev_gm[rf].params[0],
                gm_type,
                0,
                hdr.allow_high_precision_mv,
            )?;
            gm.params[1] = read_global_param(
                br,
                prev_gm[rf].params[1],
                gm_type,
                1,
                hdr.allow_high_precision_mv,
            )?;
        }
        if gm_type > TRANSLATION {
            let (invalid, alpha, beta, gamma, delta) = crate::mvs::setup_shear(&gm.params);
            gm.invalid = invalid;
            gm.alpha = alpha;
            gm.beta = beta;
            gm.gamma = gamma;
            gm.delta = delta;
        }
        hdr.gm_params[rf] = gm;
    }
    Ok(())
}

fn parse_film_grain_params(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
    hdr: &mut FrameHeader,
) -> Result<()> {
    if !seq.film_grain_params_present || (!hdr.show_frame && !hdr.showable_frame) {
        hdr.film_grain = FilmGrainParams::default();
        return Ok(());
    }
    let apply = br.read_bool()?;
    if !apply {
        hdr.film_grain = FilmGrainParams::default();
        return Ok(());
    }
    let seed = br.read_u16(16)?;
    let update = if hdr.frame_type == FrameType::InterFrame {
        br.read_bool()?
    } else {
        true
    };
    if !update {
        let ref_idx = usize::from(br.read_u8(3)?);
        if !refs[ref_idx].valid {
            return Err(Error::invalid("film grain references empty slot"));
        }
        let mut fg = refs[ref_idx].film_grain.clone();
        fg.grain_seed = seed;
        hdr.film_grain = fg;
        return Ok(());
    }
    let mut fg = FilmGrainParams {
        apply_grain: true,
        grain_seed: seed,
        ..FilmGrainParams::default()
    };
    fg.num_y_points = usize::from(br.read_u8(4)?);
    if fg.num_y_points > 14 {
        return Err(Error::invalid("num_y_points > 14"));
    }
    for i in 0..fg.num_y_points {
        fg.point_y_value[i] = br.read_u8(8)?;
        fg.point_y_scaling[i] = br.read_u8(8)?;
    }
    fg.chroma_scaling_from_luma = if seq.mono_chrome {
        false
    } else {
        br.read_bool()?
    };
    if !seq.mono_chrome
        && !fg.chroma_scaling_from_luma
        && !(seq.subsampling_x == 1 && seq.subsampling_y == 1 && fg.num_y_points == 0)
    {
        fg.num_cb_points = usize::from(br.read_u8(4)?);
        if fg.num_cb_points > 10 {
            return Err(Error::invalid("num_cb_points > 10"));
        }
        for i in 0..fg.num_cb_points {
            fg.point_cb_value[i] = br.read_u8(8)?;
            fg.point_cb_scaling[i] = br.read_u8(8)?;
        }
        fg.num_cr_points = usize::from(br.read_u8(4)?);
        if fg.num_cr_points > 10 {
            return Err(Error::invalid("num_cr_points > 10"));
        }
        for i in 0..fg.num_cr_points {
            fg.point_cr_value[i] = br.read_u8(8)?;
            fg.point_cr_scaling[i] = br.read_u8(8)?;
        }
    }
    fg.grain_scaling_minus_8 = br.read_u8(2)?;
    fg.ar_coeff_lag = br.read_u8(2)?;
    let num_pos_luma = usize::from(2 * fg.ar_coeff_lag * (fg.ar_coeff_lag + 1));
    let num_pos_chroma = if fg.num_y_points > 0 {
        for i in 0..num_pos_luma {
            fg.ar_coeffs_y_plus_128[i] = i16::from(br.read_u8(8)?);
        }
        num_pos_luma + 1
    } else {
        num_pos_luma
    };
    if fg.chroma_scaling_from_luma || fg.num_cb_points > 0 {
        for i in 0..num_pos_chroma {
            fg.ar_coeffs_cb_plus_128[i] = i16::from(br.read_u8(8)?);
        }
    }
    if fg.chroma_scaling_from_luma || fg.num_cr_points > 0 {
        for i in 0..num_pos_chroma {
            fg.ar_coeffs_cr_plus_128[i] = i16::from(br.read_u8(8)?);
        }
    }
    fg.ar_coeff_shift_minus_6 = br.read_u8(2)?;
    fg.grain_scale_shift = br.read_u8(2)?;
    if fg.num_cb_points > 0 {
        fg.cb_mult = br.read_u8(8)?;
        fg.cb_luma_mult = br.read_u8(8)?;
        fg.cb_offset = br.read_u16(9)?;
    }
    if fg.num_cr_points > 0 {
        fg.cr_mult = br.read_u8(8)?;
        fg.cr_luma_mult = br.read_u8(8)?;
        fg.cr_offset = br.read_u16(9)?;
    }
    fg.overlap_flag = br.read_bool()?;
    fg.clip_to_restricted_range = br.read_bool()?;
    hdr.film_grain = fg;
    Ok(())
}

/// Section 7.8 `set_frame_refs()`.
fn set_frame_refs(
    seq: &SequenceHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
    order_hint: u32,
    last_frame_idx: u8,
    gold_frame_idx: u8,
    out: &mut [u8; REFS_PER_FRAME],
) -> Result<()> {
    let mut used = [false; NUM_REF_FRAMES];
    let mut ref_idx = [i8::from(-1); REFS_PER_FRAME];
    ref_idx[0] = i8::try_from(last_frame_idx).map_err(|_| Error::invalid("bad last_frame_idx"))?;
    ref_idx[3] = i8::try_from(gold_frame_idx).map_err(|_| Error::invalid("bad gold_frame_idx"))?;
    used[usize::from(last_frame_idx)] = true;
    used[usize::from(gold_frame_idx)] = true;

    let mut shifted_hints = [0_i32; NUM_REF_FRAMES];
    let cur_oh = i32::try_from(order_hint).unwrap_or(0);
    for (i, slot) in refs.iter().enumerate() {
        shifted_hints[i] = cur_oh + get_relative_dist(slot.order_hint, order_hint, seq);
    }

    let find_latest_forward = |used: &[bool; NUM_REF_FRAMES], cur: i32| -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for (i, &u) in used.iter().enumerate() {
            let h = shifted_hints[i];
            if !u && h < cur && best.is_none_or(|(_, bh)| h >= bh) {
                best = Some((i, h));
            }
        }
        best.map(|(i, _)| i)
    };
    let find_latest_backward = |used: &[bool; NUM_REF_FRAMES], cur: i32| -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for (i, &u) in used.iter().enumerate() {
            let h = shifted_hints[i];
            if !u && h >= cur && best.is_none_or(|(_, bh)| h >= bh) {
                best = Some((i, h));
            }
        }
        best.map(|(i, _)| i)
    };
    let find_earliest_backward = |used: &[bool; NUM_REF_FRAMES], cur: i32| -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for (i, &u) in used.iter().enumerate() {
            let h = shifted_hints[i];
            if !u && h >= cur && best.is_none_or(|(_, bh)| h < bh) {
                best = Some((i, h));
            }
        }
        best.map(|(i, _)| i)
    };

    if let Some(alt) = find_latest_backward(&used, cur_oh) {
        #[allow(clippy::cast_possible_truncation, reason = "alt < 8")]
        {
            ref_idx[6] = alt as i8; // ALTREF
        }
        used[alt] = true;
    }
    if let Some(bwd) = find_earliest_backward(&used, cur_oh) {
        #[allow(clippy::cast_possible_truncation, reason = "bwd < 8")]
        {
            ref_idx[4] = bwd as i8; // BWDREF
        }
        used[bwd] = true;
    }
    if let Some(alt2) = find_earliest_backward(&used, cur_oh) {
        #[allow(clippy::cast_possible_truncation, reason = "alt2 < 8")]
        {
            ref_idx[5] = alt2 as i8; // ALTREF2
        }
        used[alt2] = true;
    }
    for slot_pos in [1_usize, 2, 4, 5, 6] {
        if ref_idx[slot_pos] < 0
            && let Some(cand) = find_latest_forward(&used, cur_oh)
        {
            #[allow(clippy::cast_possible_truncation, reason = "cand < 8")]
            {
                ref_idx[slot_pos] = cand as i8;
            }
            used[cand] = true;
        }
    }
    // Fallback: earliest overall
    let mut earliest_any = 0_usize;
    let mut earliest_oh = i32::MAX;
    for (i, &h) in shifted_hints.iter().enumerate() {
        if h < earliest_oh {
            earliest_oh = h;
            earliest_any = i;
        }
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let v = if ref_idx[i] < 0 {
            earliest_any
        } else {
            #[allow(clippy::cast_sign_loss, reason = "checked >= 0")]
            {
                ref_idx[i] as usize
            }
        };
        #[allow(clippy::cast_possible_truncation, reason = "v < 8")]
        {
            *dst = v as u8;
        }
    }
    Ok(())
}

/// One tile's byte slice and `(tile_num, tile_row, tile_col)` coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TileSlice<'a> {
    pub(crate) tile_num: usize,
    pub(crate) tile_row: usize,
    pub(crate) tile_col: usize,
    pub(crate) data: &'a [u8],
}

/// Parses `tile_group_obu(sz)` (Section 5.11.1) and returns tile slices.
pub(crate) fn parse_tile_group<'a>(
    payload: &'a [u8],
    hdr: &FrameHeader,
) -> Result<(usize, usize, Vec<TileSlice<'a>>)> {
    let mut br = BitReader::new(payload)?;
    let num_tiles = hdr.tile_cols * hdr.tile_rows;
    let (tg_start, tg_end) = if num_tiles > 1 && br.read_bool()? {
        let tile_bits = (hdr.tile_cols_log2 + hdr.tile_rows_log2) as u8;
        let s = br.read_u32(tile_bits)? as usize;
        let e = br.read_u32(tile_bits)? as usize;
        (s, e)
    } else {
        (0, num_tiles.saturating_sub(1))
    };
    if tg_start > tg_end || tg_end >= num_tiles {
        return Err(Error::invalid("invalid tile group range"));
    }
    br.byte_alignment()?;
    let mut sz = payload.len().saturating_sub(br.byte_pos());
    let count = tg_end - tg_start + 1;
    let mut tiles = Vec::new();
    tiles
        .try_reserve_exact(count)
        .map_err(|_| Error::OutOfMemory)?;
    for tile_num in tg_start..=tg_end {
        let tile_size = if tile_num == tg_end {
            sz
        } else {
            let le_bytes = br.read_bytes(hdr.tile_size_bytes)?;
            let mut val = 0_usize;
            for (i, &b) in le_bytes.iter().enumerate() {
                val |= usize::from(b) << (i * 8);
            }
            let size = val
                .checked_add(1)
                .ok_or_else(|| Error::invalid("tile size overflow"))?;
            sz = sz
                .checked_sub(hdr.tile_size_bytes)
                .ok_or_else(|| Error::invalid("tile header overruns tile group"))?;
            size
        };
        if tile_size > sz {
            return Err(Error::invalid(
                "tile size exceeds remaining tile group payload",
            ));
        }
        let data = br.read_bytes(tile_size)?;
        sz -= tile_size;
        tiles.push(TileSlice {
            tile_num,
            tile_row: tile_num / hdr.tile_cols,
            tile_col: tile_num % hdr.tile_cols,
            data,
        });
    }
    Ok((tg_start, tg_end, tiles))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_frame_refs_selects_altref_from_future_and_bwdref_before_altref2() -> Result<()> {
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
            frame_width_bits: 8,
            frame_height_bits: 8,
            max_frame_width: 64,
            max_frame_height: 64,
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
            enable_order_hint: true,
            enable_jnt_comp: false,
            enable_ref_frame_mvs: false,
            seq_force_screen_content_tools: 0,
            seq_force_integer_mv: 0,
            order_hint_bits: 8,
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
        let hints = [9_u32, 8, 7, 6, 5, 11, 12, 13];
        let refs: [RefSlot; NUM_REF_FRAMES] = std::array::from_fn(|i| RefSlot {
            order_hint: hints[i],
            ..RefSlot::default()
        });
        let mut out = [0_u8; REFS_PER_FRAME];
        set_frame_refs(&seq, &refs, 10, 0, 1, &mut out)?;
        assert_eq!(out[0], 0); // LAST
        assert_eq!(out[3], 1); // GOLDEN
        assert_eq!(out[6], 7); // ALTREF = latest backward (13)
        assert_eq!(out[4], 5); // BWDREF = earliest backward (11)
        assert_eq!(out[5], 6); // ALTREF2 = next earliest backward (12)
        assert_eq!(out[1], 2); // LAST2 = latest forward (7)
        assert_eq!(out[2], 3); // LAST3 = next latest forward (6)

        // Forward latest tie selects the higher slot index (AV1 §7.8 uses >=).
        let fwd_tie = [9_u32, 8, 7, 7, 5, 11, 12, 13];
        let fwd_refs: [RefSlot; NUM_REF_FRAMES] = std::array::from_fn(|i| RefSlot {
            order_hint: fwd_tie[i],
            ..RefSlot::default()
        });
        set_frame_refs(&seq, &fwd_refs, 10, 0, 1, &mut out)?;
        assert_eq!(out[1], 3); // LAST2 = slot 3 over tied slot 2

        // Backward latest tie selects the higher slot index (AV1 §7.8 uses >=).
        let bwd_tie = [9_u32, 8, 7, 6, 5, 11, 13, 13];
        let bwd_refs: [RefSlot; NUM_REF_FRAMES] = std::array::from_fn(|i| RefSlot {
            order_hint: bwd_tie[i],
            ..RefSlot::default()
        });
        set_frame_refs(&seq, &bwd_refs, 10, 0, 1, &mut out)?;
        assert_eq!(out[6], 7); // ALTREF = slot 7 over tied slot 6

        // All references in the past: remaining-fill loop assigns ALTREF (6) before fallback.
        let past_hints = [9_u32, 8, 7, 6, 5, 4, 3, 2];
        let past_refs: [RefSlot; NUM_REF_FRAMES] = std::array::from_fn(|i| RefSlot {
            order_hint: past_hints[i],
            ..RefSlot::default()
        });
        set_frame_refs(&seq, &past_refs, 10, 0, 1, &mut out)?;
        assert_eq!(out[6], 6); // ALTREF = latest remaining forward (hint 3, slot 6)

        // Equal-order references must be excluded from find_latest_forward (AV1 §7.8: hint < cur).
        let wrap_seq = SequenceHeader {
            order_hint_bits: 2,
            ..seq
        };
        let wrap_hints = [3_u32, 2, 0, 0, 0, 0, 0, 0];
        let wrap_refs: [RefSlot; NUM_REF_FRAMES] = std::array::from_fn(|i| RefSlot {
            order_hint: wrap_hints[i],
            ..RefSlot::default()
        });
        set_frame_refs(&wrap_seq, &wrap_refs, 0, 0, 1, &mut out)?;
        assert_eq!(out[1], 1); // LAST2 falls back to earliest_any (slot 1, hint 2 -> -2)
        assert_eq!(out[2], 1); // LAST3 falls back to earliest_any (slot 1, hint 2 -> -2)
        Ok(())
    }
}
