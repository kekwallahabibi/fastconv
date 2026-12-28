//! Parsed frame header state (spec §6.2 uncompressed header + §6.3
//! compressed header results).

use crate::consts::{
    ALTREF_FRAME, EIGHTTAP_SMOOTH, GOLDEN_FRAME, LAST_FRAME, MAX_SEGMENTS, SEG_LVL_MAX,
    SINGLE_REFERENCE, TX_MODE_ONLY_4X4,
};

/// Segmentation state persisted across frames (spec §7.2.10).
#[derive(Debug, Clone)]
pub(crate) struct SegState {
    pub(crate) feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(crate) feature_data: [[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(crate) abs_or_delta: bool,
    pub(crate) tree_probs: [u8; 7],
    pub(crate) pred_prob: [u8; 3],
}

impl Default for SegState {
    fn default() -> Self {
        Self {
            feature_enabled: [[false; SEG_LVL_MAX]; MAX_SEGMENTS],
            feature_data: [[0; SEG_LVL_MAX]; MAX_SEGMENTS],
            abs_or_delta: false,
            tree_probs: [255; 7],
            pred_prob: [255; 3],
        }
    }
}

impl SegState {
    /// `setup_past_independence` reset for segmentation (spec §7.2.7).
    pub(crate) fn reset_past_independence(&mut self) {
        self.feature_enabled = [[false; SEG_LVL_MAX]; MAX_SEGMENTS];
        self.feature_data = [[0; SEG_LVL_MAX]; MAX_SEGMENTS];
        self.abs_or_delta = false;
    }

    #[must_use]
    pub(crate) fn feature_active(
        &self,
        seg_enabled: bool,
        segment_id: usize,
        level: usize,
    ) -> bool {
        seg_enabled
            && self
                .feature_enabled
                .get(segment_id)
                .and_then(|row| row.get(level))
                .copied()
                .unwrap_or(false)
    }
}

/// Everything the tile decoder needs from the frame headers.
#[derive(Debug, Clone)]
// Frame-header flags mirror the spec §6.2 state bits one-to-one.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct FrameHeader {
    pub(crate) profile: u32,
    pub(crate) show_existing: bool,
    pub(crate) frame_to_show: usize,
    pub(crate) is_key_frame: bool,
    pub(crate) show_frame: bool,
    pub(crate) error_resilient: bool,
    pub(crate) intra_only: bool,
    pub(crate) frame_is_intra: bool,
    pub(crate) bit_depth: u32,
    pub(crate) color_space: u32,
    pub(crate) color_range: u32,
    pub(crate) subsampling_x: u32,
    pub(crate) subsampling_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) refresh_flags: u32,
    pub(crate) reset_frame_context: u32,
    pub(crate) refresh_frame_context: bool,
    pub(crate) frame_parallel: bool,
    pub(crate) frame_context_idx: usize,
    pub(crate) ref_frame_idx: [usize; 3],
    pub(crate) ref_sign_bias: [bool; 4],
    pub(crate) allow_hp_mv: bool,
    pub(crate) interpolation_filter: usize,
    pub(crate) lf_level: i32,
    pub(crate) lf_sharpness: i32,
    pub(crate) lf_delta_enabled: bool,
    pub(crate) lf_delta_update: bool,
    pub(crate) base_q_idx: i32,
    pub(crate) delta_q_y_dc: i32,
    pub(crate) delta_q_uv_dc: i32,
    pub(crate) delta_q_uv_ac: i32,
    pub(crate) lossless: bool,
    pub(crate) seg_enabled: bool,
    pub(crate) seg_update_map: bool,
    pub(crate) seg_temporal_update: bool,
    pub(crate) tile_cols_log2: u32,
    pub(crate) tile_rows_log2: u32,
    pub(crate) header_size: usize,
    pub(crate) uncompressed_bytes: usize,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
    pub(crate) sb64_cols: usize,
    pub(crate) sb64_rows: usize,
    pub(crate) use_prev_frame_mvs: bool,
    // Compressed-header results.
    pub(crate) tx_mode: usize,
    pub(crate) reference_mode: usize,
    pub(crate) comp_fixed_ref: u8,
    pub(crate) comp_var_ref: [u8; 2],
}

impl Default for FrameHeader {
    fn default() -> Self {
        Self {
            profile: 0,
            show_existing: false,
            frame_to_show: 0,
            is_key_frame: false,
            show_frame: false,
            error_resilient: false,
            intra_only: false,
            frame_is_intra: false,
            bit_depth: 8,
            color_space: 0,
            color_range: 0,
            subsampling_x: 1,
            subsampling_y: 1,
            width: 0,
            height: 0,
            refresh_flags: 0,
            reset_frame_context: 0,
            refresh_frame_context: false,
            frame_parallel: false,
            frame_context_idx: 0,
            ref_frame_idx: [0; 3],
            ref_sign_bias: [false; 4],
            allow_hp_mv: false,
            interpolation_filter: EIGHTTAP_SMOOTH,
            lf_level: 0,
            lf_sharpness: 0,
            lf_delta_enabled: false,
            lf_delta_update: false,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
            seg_enabled: false,
            seg_update_map: false,
            seg_temporal_update: false,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            header_size: 0,
            uncompressed_bytes: 0,
            mi_cols: 0,
            mi_rows: 0,
            sb64_cols: 0,
            sb64_rows: 0,
            use_prev_frame_mvs: false,
            tx_mode: TX_MODE_ONLY_4X4,
            reference_mode: SINGLE_REFERENCE,
            comp_fixed_ref: ALTREF_FRAME,
            comp_var_ref: [LAST_FRAME, GOLDEN_FRAME],
        }
    }
}
