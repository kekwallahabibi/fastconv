//! AV1 sequence header, frame header, tile layout, and `av1C` builder
//! following AV1 Spec §5.5 / §5.9 and Annex A levels.

use crate::bitwriter::{BitWriteError, BitWriter};
use crate::types::color::{
    ChromaSampling, ColorDescription, ColorPrimaries, MatrixCoefficients, PixelRange,
    TransferCharacteristics,
};

/// True for the BT.709 / sRGB / Identity (RGB) combination, for which AV1
/// `color_config()` infers full range and 4:4:4 without coding `color_range`.
pub(crate) fn is_identity_rgb(desc: ColorDescription) -> bool {
    desc.color_primaries == ColorPrimaries::BT709
        && desc.transfer_characteristics == TransferCharacteristics::SRGB
        && desc.matrix_coefficients == MatrixCoefficients::Identity
}
use crate::types::{EncoderConfig, FrameType};

pub(crate) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(crate) const OBU_FRAME: u8 = 6;

pub(crate) const PRIMARY_REF_NONE: u8 = 7;

/// Computes the minimum AV1 Annex A level index supporting `width x height`
/// at `fps` (rounded up conservatively).
#[must_use]
pub(crate) fn select_level_idx(width: usize, height: usize, fps_num: u64, fps_den: u64) -> u8 {
    let pixels = (width as u64).saturating_mul(height as u64);
    let rate = if fps_den > 0 {
        (u128::from(pixels) * u128::from(fps_num)).div_ceil(u128::from(fps_den))
    } else {
        u128::from(pixels) * 30
    };
    let w = width as u64;
    let h = height as u64;
    // (idx, max_pic_size, max_h, max_v, max_display_rate)
    let levels: &[(u8, u64, u64, u64, u64)] = &[
        (0, 147_456, 2048, 1152, 4_423_680),           // 2.0
        (1, 278_784, 2816, 1584, 8_363_520),           // 2.1
        (4, 665_856, 4352, 2448, 19_975_680),          // 3.0
        (5, 1_065_024, 5504, 3096, 31_950_720),        // 3.1
        (8, 2_359_296, 6144, 3456, 70_778_880),        // 4.0
        (9, 2_359_296, 6144, 3456, 141_557_760),       // 4.1
        (12, 8_912_896, 8192, 4352, 267_386_880),      // 5.0
        (13, 8_912_896, 8192, 4352, 534_773_760),      // 5.1
        (14, 8_912_896, 8192, 4352, 1_069_547_520),    // 5.2
        (16, 35_651_584, 16_384, 8704, 1_069_547_520), // 6.0
        (17, 35_651_584, 16_384, 8704, 2_139_095_040), // 6.1
        (18, 35_651_584, 16_384, 8704, 4_278_190_080), // 6.2
        (19, 35_651_584, 16_384, 8704, 8_556_380_160), // 6.3
    ];
    for &(idx, max_pic, max_w, max_h, max_rate) in levels {
        if pixels <= max_pic && w <= max_w && h <= max_h && rate <= u128::from(max_rate) {
            return idx;
        }
    }
    31 // Maximum parameters
}

/// Returns the AV1 `seq_profile` for 8-bit chroma subsampling.
#[must_use]
pub(crate) const fn seq_profile(chroma: ChromaSampling) -> u8 {
    match chroma {
        ChromaSampling::Cs444 => 1,
        ChromaSampling::Cs420 | ChromaSampling::Cs400 | ChromaSampling::Cs422 => 0,
    }
}

/// Builds the 4-byte ISO/IEC 14496-15 / AV1-ISOBMFF `av1C` payload.
#[must_use]
pub(crate) fn build_av1c(cfg: &EncoderConfig) -> Vec<u8> {
    let profile = seq_profile(cfg.chroma_sampling);
    let level = select_level_idx(cfg.width, cfg.height, cfg.time_base.den, cfg.time_base.num);
    let mono = u8::from(cfg.chroma_sampling.is_monochrome());
    let (sub_x, sub_y) = match cfg.chroma_sampling {
        ChromaSampling::Cs444 => (0_u8, 0_u8),
        ChromaSampling::Cs422 => (1_u8, 0_u8),
        ChromaSampling::Cs420 | ChromaSampling::Cs400 => (1_u8, 1_u8),
    };
    let byte0 = 0x81_u8; // marker=1, version=1
    let byte1 = ((profile & 0x07) << 5) | (level & 0x1F);
    let byte2 = (mono << 4) | (sub_x << 3) | (sub_y << 2);
    let byte3 = 0x00_u8;
    vec![byte0, byte1, byte2, byte3]
}

fn bits_needed_for_minus1(dim: usize) -> u32 {
    let v = (dim.saturating_sub(1)) as u64;
    if v == 0 { 1 } else { 64 - v.leading_zeros() }
}

/// Encodes `sequence_header_obu()` payload (AV1 Spec §5.5.1).
pub(crate) fn write_sequence_header(cfg: &EncoderConfig) -> Result<Vec<u8>, BitWriteError> {
    let mut bw = BitWriter::with_capacity(32, 256);
    let profile = seq_profile(cfg.chroma_sampling);
    let reduced = cfg.still_picture;
    let level = select_level_idx(cfg.width, cfg.height, cfg.time_base.den, cfg.time_base.num);

    bw.write_bits(3, u64::from(profile));
    bw.write_bit(cfg.still_picture);
    bw.write_bit(reduced);
    if reduced {
        bw.write_bits(5, u64::from(level));
    } else {
        bw.write_bit(false); // timing_info_present_flag
        bw.write_bit(false); // initial_display_delay_present_flag
        bw.write_bits(5, 0); // operating_points_cnt_minus_1
        bw.write_bits(12, 0); // operating_point_idc[0]
        bw.write_bits(5, u64::from(level));
        if level > 7 {
            bw.write_bit(false); // seq_tier[0]
        }
    }

    let w_bits = bits_needed_for_minus1(cfg.width);
    let h_bits = bits_needed_for_minus1(cfg.height);
    bw.write_bits(4, u64::from(w_bits - 1));
    bw.write_bits(4, u64::from(h_bits - 1));
    bw.write_bits(w_bits, (cfg.width - 1) as u64);
    bw.write_bits(h_bits, (cfg.height - 1) as u64);

    if !reduced {
        bw.write_bit(false); // frame_id_numbers_present_flag
    }
    bw.write_bit(false); // use_128x128_superblock (64x64)
    bw.write_bit(false); // enable_filter_intra
    bw.write_bit(false); // enable_intra_edge_filter

    if !reduced {
        bw.write_bit(false); // enable_interintra_compound
        bw.write_bit(false); // enable_masked_compound
        bw.write_bit(false); // enable_warped_motion
        bw.write_bit(false); // enable_dual_filter
        bw.write_bit(false); // enable_order_hint
        bw.write_bit(false); // seq_choose_screen_content_tools
        bw.write_bit(false); // seq_force_screen_content_tools = 0
    }
    bw.write_bit(false); // enable_superres
    bw.write_bit(false); // enable_cdef
    bw.write_bit(false); // enable_restoration

    // color_config()
    bw.write_bit(false); // high_bitdepth (8-bit)
    if profile != 1 {
        bw.write_bit(cfg.chroma_sampling.is_monochrome());
    }
    if let Some(desc) = cfg.color_description {
        bw.write_bit(true); // color_description_present_flag
        bw.write_bits(8, u64::from(desc.color_primaries as u8));
        bw.write_bits(8, u64::from(desc.transfer_characteristics as u8));
        bw.write_bits(8, u64::from(desc.matrix_coefficients as u8));
    } else {
        bw.write_bit(false);
    }
    let is_full_range = matches!(cfg.pixel_range, PixelRange::Full);
    if cfg.chroma_sampling.is_monochrome() {
        bw.write_bit(is_full_range);
    } else {
        // Spec §5.5.2: the BT.709/sRGB/Identity combination implies full
        // range and 4:4:4, so neither color_range nor subsampling bits are
        // coded; only separate_uv_delta_q follows.
        let identity_rgb = cfg.color_description.is_some_and(is_identity_rgb);
        if !identity_rgb {
            bw.write_bit(is_full_range);
            if profile == 0 {
                // subsampling_x = 1, subsampling_y = 1 (implicit)
                bw.write_bits(2, 0); // chroma_sample_position = CSP_UNKNOWN
            }
        }
        bw.write_bit(false); // separate_uv_delta_q
    }

    bw.write_bit(false); // film_grain_params_present
    bw.trailing_bits();
    bw.into_bytes()
}

/// Computes `tile_log2(blk_size, target)` per AV1 Spec §5.9.15.
#[must_use]
pub(crate) const fn tile_log2(blk_size: usize, target: usize) -> u32 {
    let mut k = 0_u32;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

/// Uniform tile grid geometry in 64x64 superblock units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileGrid {
    pub(crate) cols_log2: u32,
    pub(crate) rows_log2: u32,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) min_cols_log2: u32,
    pub(crate) max_cols_log2: u32,
    pub(crate) max_rows_log2: u32,
    pub(crate) min_tiles_log2: u32,
    pub(crate) tile_size_bytes: u8,
}

impl TileGrid {
    /// Chooses a valid uniform AV1 tile grid close to `requested_tiles`.
    pub(crate) fn compute(sb_cols: usize, sb_rows: usize, requested_tiles: usize) -> Self {
        let max_tile_width_sb = 64_usize; // 4096 / 64
        let max_tile_area_sb = 2304_usize; // (4096 * 2304) / 4096
        let min_cols_log2 = tile_log2(max_tile_width_sb, sb_cols);
        let max_cols_log2 = tile_log2(1, sb_cols.min(64));
        let max_rows_log2 = tile_log2(1, sb_rows.min(64));
        let min_tiles_log2 = min_cols_log2.max(tile_log2(max_tile_area_sb, sb_cols * sb_rows));
        let min_rows_log2 = min_tiles_log2.saturating_sub(max_cols_log2);

        let target = requested_tiles.max(1);
        let mut cols_log2 = min_cols_log2;
        let mut rows_log2 = min_rows_log2;
        while ((1_usize << (cols_log2 + rows_log2)) < target)
            && (cols_log2 < max_cols_log2 || rows_log2 < max_rows_log2)
        {
            if (cols_log2 <= rows_log2 || rows_log2 == max_rows_log2) && cols_log2 < max_cols_log2 {
                cols_log2 += 1;
            } else if rows_log2 < max_rows_log2 {
                rows_log2 += 1;
            } else {
                break;
            }
        }
        // Guarantee minimum tile area requirement.
        while cols_log2 + rows_log2 < min_tiles_log2 {
            if rows_log2 < max_rows_log2 {
                rows_log2 += 1;
            } else if cols_log2 < max_cols_log2 {
                cols_log2 += 1;
            } else {
                break;
            }
        }

        // Compute exact tile counts matching Spec §5.9.15 uniform spacing loop.
        let tile_width_sb = sb_cols.div_ceil(1_usize << cols_log2);
        let cols = sb_cols.div_ceil(tile_width_sb);
        let tile_height_sb = sb_rows.div_ceil(1_usize << rows_log2);
        let rows = sb_rows.div_ceil(tile_height_sb);

        Self {
            cols_log2,
            rows_log2,
            cols,
            rows,
            min_cols_log2,
            max_cols_log2,
            max_rows_log2,
            min_tiles_log2,
            tile_size_bytes: 4, // up to 4 GiB tile size; clean & branch-free
        }
    }

    pub(crate) const fn count(self) -> usize {
        self.cols * self.rows
    }

    /// Returns `(sb_col_start, sb_col_end)` for tile column `tc`.
    pub(crate) fn col_range(self, sb_cols: usize, tc: usize) -> (usize, usize) {
        let step = sb_cols.div_ceil(1_usize << self.cols_log2);
        let start = tc * step;
        let end = (start + step).min(sb_cols);
        (start, end)
    }

    /// Returns `(sb_row_start, sb_row_end)` for tile row `tr`.
    pub(crate) fn row_range(self, sb_rows: usize, tr: usize) -> (usize, usize) {
        let step = sb_rows.div_ceil(1_usize << self.rows_log2);
        let start = tr * step;
        let end = (start + step).min(sb_rows);
        (start, end)
    }
}

/// Parameters controlling one frame's uncompressed header.
pub(crate) struct FrameHeaderParams {
    pub(crate) frame_type: FrameType,
    pub(crate) base_q_idx: u8,
    pub(crate) loop_filter_level: u8,
    pub(crate) reduced_tx_set: bool,
    pub(crate) disable_cdf_update: bool,
    pub(crate) disable_frame_end_update_cdf: bool,
    pub(crate) primary_ref_frame: u8,
    pub(crate) refresh_frame_flags: u8,
    pub(crate) ref_frame_idx: [u8; 7],
    pub(crate) context_update_tile_id: usize,
    pub(crate) tiles: TileGrid,
}

/// Writes `uncompressed_header()` followed by `byte_alignment()` into `bw`.
#[allow(
    clippy::too_many_lines,
    reason = "mirrors AV1 Spec §5.9.2 uncompressed_header() field sequence verbatim"
)]
pub(crate) fn write_frame_header(bw: &mut BitWriter, cfg: &EncoderConfig, p: &FrameHeaderParams) {
    let reduced = cfg.still_picture;
    let is_intra = matches!(p.frame_type, FrameType::KEY | FrameType::INTRA_ONLY);
    let is_key = matches!(p.frame_type, FrameType::KEY);
    let error_resilient = is_key; // Spec mandates error_resilient_mode=1 on KEY && show_frame

    if reduced {
        // reduced_still_picture_header == 1:
        // seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS, so
        // allow_screen_content_tools is explicitly coded.
        bw.write_bit(p.disable_cdf_update);
        bw.write_bit(false); // allow_screen_content_tools = 0
        bw.write_bit(false); // render_and_frame_size_different
    } else {
        bw.write_bit(false); // show_existing_frame
        let ft = match p.frame_type {
            FrameType::KEY => 0_u64,
            FrameType::INTER => 1_u64,
            FrameType::INTRA_ONLY => 2_u64,
            FrameType::SWITCH => 3_u64,
        };
        bw.write_bits(2, ft);
        bw.write_bit(true); // show_frame
        if !is_key {
            bw.write_bit(error_resilient);
        }
        bw.write_bit(p.disable_cdf_update);
        // seq_force_screen_content_tools == 0 => allow_screen_content_tools = 0, force_integer_mv = 0 (1 if intra)
        bw.write_bit(false); // frame_size_override_flag
        // enable_order_hint == 0 => no order_hint bits
        if !is_intra && !error_resilient {
            bw.write_bits(3, u64::from(p.primary_ref_frame));
        }
        if !is_key {
            bw.write_bits(8, u64::from(p.refresh_frame_flags));
        }
        if is_intra {
            bw.write_bit(false); // render_and_frame_size_different
        } else {
            // enable_order_hint == 0 => frame_refs_short_signaling = 0
            for &idx in &p.ref_frame_idx {
                bw.write_bits(3, u64::from(idx));
            }
            // frame_size_override_flag == 0 => frame_size() + render_size()
            bw.write_bit(false); // render_and_frame_size_different
            // force_integer_mv == 0
            bw.write_bit(false); // allow_high_precision_mv
            // read_interpolation_filter(): is_filter_switchable=0, interpolation_filter=0 (EIGHTTAP)
            bw.write_bit(false);
            bw.write_bits(2, 0);
            bw.write_bit(false); // is_motion_mode_switchable
            // enable_ref_frame_mvs == 0 => use_ref_frame_mvs = 0
        }
        if !p.disable_cdf_update {
            bw.write_bit(p.disable_frame_end_update_cdf);
        }
    }

    // tile_info() (Spec §5.9.15)
    let t = p.tiles;
    bw.write_bit(true); // uniform_tile_spacing_flag
    let mut k = t.min_cols_log2;
    while k < t.max_cols_log2 {
        let more = k < t.cols_log2;
        bw.write_bit(more);
        if !more {
            break;
        }
        k += 1;
    }
    let min_rows = t.min_tiles_log2.saturating_sub(t.cols_log2);
    let mut r = min_rows;
    while r < t.max_rows_log2 {
        let more = r < t.rows_log2;
        bw.write_bit(more);
        if !more {
            break;
        }
        r += 1;
    }
    if t.cols_log2 > 0 || t.rows_log2 > 0 {
        bw.write_bits(t.rows_log2 + t.cols_log2, p.context_update_tile_id as u64);
        bw.write_bits(2, u64::from(t.tile_size_bytes - 1));
    }

    // quantization_params()
    bw.write_bits(8, u64::from(p.base_q_idx));
    bw.write_bit(false); // DeltaQYDc coded = 0
    if !cfg.chroma_sampling.is_monochrome() {
        bw.write_bit(false); // DeltaQUDc coded = 0
        bw.write_bit(false); // DeltaQUAc coded = 0
    }
    bw.write_bit(false); // using_qmatrix = 0

    // segmentation_params()
    bw.write_bit(false); // segmentation_enabled = 0

    // delta_q_params()
    if p.base_q_idx > 0 {
        bw.write_bit(false); // delta_q_present = 0
    }
    // delta_lf_params() skipped because delta_q_present == 0

    let coded_lossless = p.base_q_idx == 0;
    // loop_filter_params()
    if !coded_lossless {
        bw.write_bits(6, u64::from(p.loop_filter_level)); // level[0]
        bw.write_bits(6, u64::from(p.loop_filter_level)); // level[1]
        if !cfg.chroma_sampling.is_monochrome() && p.loop_filter_level > 0 {
            bw.write_bits(6, u64::from(p.loop_filter_level)); // level[2]
            bw.write_bits(6, u64::from(p.loop_filter_level)); // level[3]
        }
        bw.write_bits(3, 0); // loop_filter_sharpness
        bw.write_bit(false); // loop_filter_delta_enabled
    }

    // cdef_params() skipped (enable_cdef == 0)
    // lr_params() skipped (enable_restoration == 0)

    // read_tx_mode()
    if !coded_lossless {
        bw.write_bit(false); // tx_mode_select = 0 => TX_MODE_LARGEST
    }

    // frame_reference_mode()
    if !is_intra {
        bw.write_bit(false); // reference_select = 0 => SINGLE_REFERENCE
    }

    // skip_mode_params(): enable_order_hint == 0 => skip_mode_present = 0

    // allow_warped_motion skipped (enable_warped_motion == 0)

    // reduced_tx_set
    bw.write_bit(p.reduced_tx_set);

    // global_motion_params()
    if !is_intra {
        for _ in 0..7 {
            bw.write_bit(false); // is_global = 0 (IDENTITY)
        }
    }

    // film_grain_params() skipped (film_grain_params_present == 0)

    bw.byte_alignment();
}
