//! Per-tile and saved frame CDF contexts initialized from the normative AV1
//! default tables in [`crate::tables`].

use crate::tables::{
    DEFAULT_ANGLE_DELTA_CDF, DEFAULT_COEFF_BASE_CDF, DEFAULT_COEFF_BASE_EOB_CDF,
    DEFAULT_COEFF_BR_CDF, DEFAULT_DC_SIGN_CDF, DEFAULT_DRL_MODE_CDF, DEFAULT_EOB_EXTRA_CDF,
    DEFAULT_EOB_PT_16_CDF, DEFAULT_EOB_PT_64_CDF, DEFAULT_EOB_PT_256_CDF, DEFAULT_EOB_PT_1024_CDF,
    DEFAULT_INTER_TX_TYPE_SET3_CDF, DEFAULT_INTRA_FRAME_Y_MODE_CDF, DEFAULT_INTRA_TX_TYPE_SET1_CDF,
    DEFAULT_INTRA_TX_TYPE_SET2_CDF, DEFAULT_IS_INTER_CDF, DEFAULT_MV_BIT_CDF, DEFAULT_MV_CLASS_CDF,
    DEFAULT_MV_CLASS0_BIT_CDF, DEFAULT_MV_CLASS0_FR_CDF, DEFAULT_MV_FR_CDF, DEFAULT_MV_JOINT_CDF,
    DEFAULT_MV_SIGN_CDF, DEFAULT_NEW_MV_CDF, DEFAULT_PARTITION_W8_CDF, DEFAULT_PARTITION_W16_CDF,
    DEFAULT_PARTITION_W32_CDF, DEFAULT_PARTITION_W64_CDF, DEFAULT_REF_MV_CDF,
    DEFAULT_SINGLE_REF_CDF, DEFAULT_SKIP_CDF, DEFAULT_TXB_SKIP_CDF,
    DEFAULT_UV_MODE_CFL_ALLOWED_CDF, DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF, DEFAULT_Y_MODE_CDF,
    DEFAULT_ZERO_MV_CDF,
};

/// Active CDF arrays for the syntax subset emitted by `fc-av1-enc`.
#[derive(Clone)]
pub(crate) struct CdfContext {
    pub(crate) intra_frame_y_mode: [[[u16; 14]; 5]; 5],
    pub(crate) y_mode: [[u16; 14]; 4],
    pub(crate) uv_mode_cfl_not_allowed: [[u16; 14]; 13],
    pub(crate) uv_mode_cfl_allowed: [[u16; 15]; 13],
    pub(crate) angle_delta: [[u16; 8]; 8],
    pub(crate) partition_w8: [[u16; 5]; 4],
    pub(crate) partition_w16: [[u16; 11]; 4],
    pub(crate) partition_w32: [[u16; 11]; 4],
    pub(crate) partition_w64: [[u16; 11]; 4],
    pub(crate) skip: [[u16; 3]; 3],
    pub(crate) is_inter: [[u16; 3]; 4],
    pub(crate) single_ref: [[[u16; 3]; 6]; 3],
    pub(crate) new_mv: [[u16; 3]; 6],
    pub(crate) zero_mv: [[u16; 3]; 2],
    pub(crate) ref_mv: [[u16; 3]; 6],
    pub(crate) drl_mode: [[u16; 3]; 3],
    pub(crate) mv_joint: [u16; 5],
    pub(crate) mv_sign: [[u16; 3]; 2],
    pub(crate) mv_class: [[u16; 12]; 2],
    pub(crate) mv_class0_bit: [[u16; 3]; 2],
    pub(crate) mv_bit: [[[u16; 3]; 10]; 2],
    pub(crate) mv_class0_fr: [[[u16; 5]; 2]; 2],
    pub(crate) mv_fr: [[u16; 5]; 2],
    pub(crate) intra_tx_type_set1: [[[u16; 8]; 13]; 2],
    pub(crate) intra_tx_type_set2: [[[u16; 6]; 13]; 3],
    pub(crate) inter_tx_type_set3: [[u16; 3]; 4],
    pub(crate) txb_skip: [[[u16; 3]; 13]; 5],
    pub(crate) eob_pt_16: [[[u16; 6]; 2]; 2],
    pub(crate) eob_pt_64: [[[u16; 8]; 2]; 2],
    pub(crate) eob_pt_256: [[[u16; 10]; 2]; 2],
    pub(crate) eob_pt_1024: [[u16; 12]; 2],
    pub(crate) eob_extra: [[[[u16; 3]; 9]; 2]; 5],
    pub(crate) dc_sign: [[[u16; 3]; 3]; 2],
    pub(crate) coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
    pub(crate) coeff_base: [[[[u16; 5]; 42]; 2]; 5],
    pub(crate) coeff_br: [[[[u16; 5]; 21]; 2]; 5],
}

fn zero_counts_1d<const N: usize>(arr: &mut [u16; N]) {
    arr[N - 1] = 0;
}

fn zero_counts_2d<const M: usize, const N: usize>(arr: &mut [[u16; N]; M]) {
    for row in arr {
        zero_counts_1d(row);
    }
}

fn zero_counts_3d<const L: usize, const M: usize, const N: usize>(arr: &mut [[[u16; N]; M]; L]) {
    for slice in arr {
        zero_counts_2d(slice);
    }
}

fn zero_counts_4d<const K: usize, const L: usize, const M: usize, const N: usize>(
    arr: &mut [[[[u16; N]; M]; L]; K],
) {
    for cube in arr {
        zero_counts_3d(cube);
    }
}

impl CdfContext {
    /// Initializes all CDF tables for the given `base_q_idx` (Spec §6.8.2
    /// `init_non_coeff_cdfs` + `init_coeff_cdfs`).
    pub(crate) fn from_q_idx(base_q_idx: u8) -> Self {
        let q_ctx = if base_q_idx <= 20 {
            0
        } else if base_q_idx <= 60 {
            1
        } else if base_q_idx <= 120 {
            2
        } else {
            3
        };
        Self {
            intra_frame_y_mode: DEFAULT_INTRA_FRAME_Y_MODE_CDF,
            y_mode: DEFAULT_Y_MODE_CDF,
            uv_mode_cfl_not_allowed: DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl_allowed: DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: DEFAULT_ANGLE_DELTA_CDF,
            partition_w8: DEFAULT_PARTITION_W8_CDF,
            partition_w16: DEFAULT_PARTITION_W16_CDF,
            partition_w32: DEFAULT_PARTITION_W32_CDF,
            partition_w64: DEFAULT_PARTITION_W64_CDF,
            skip: DEFAULT_SKIP_CDF,
            is_inter: DEFAULT_IS_INTER_CDF,
            single_ref: DEFAULT_SINGLE_REF_CDF,
            new_mv: DEFAULT_NEW_MV_CDF,
            zero_mv: DEFAULT_ZERO_MV_CDF,
            ref_mv: DEFAULT_REF_MV_CDF,
            drl_mode: DEFAULT_DRL_MODE_CDF,
            mv_joint: DEFAULT_MV_JOINT_CDF,
            mv_sign: [DEFAULT_MV_SIGN_CDF, DEFAULT_MV_SIGN_CDF],
            mv_class: DEFAULT_MV_CLASS_CDF,
            mv_class0_bit: [DEFAULT_MV_CLASS0_BIT_CDF, DEFAULT_MV_CLASS0_BIT_CDF],
            mv_bit: [DEFAULT_MV_BIT_CDF, DEFAULT_MV_BIT_CDF],
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_CDF,
            mv_fr: DEFAULT_MV_FR_CDF,
            intra_tx_type_set1: DEFAULT_INTRA_TX_TYPE_SET1_CDF,
            intra_tx_type_set2: DEFAULT_INTRA_TX_TYPE_SET2_CDF,
            inter_tx_type_set3: DEFAULT_INTER_TX_TYPE_SET3_CDF,
            txb_skip: DEFAULT_TXB_SKIP_CDF[q_ctx],
            eob_pt_16: DEFAULT_EOB_PT_16_CDF[q_ctx],
            eob_pt_64: DEFAULT_EOB_PT_64_CDF[q_ctx],
            eob_pt_256: DEFAULT_EOB_PT_256_CDF[q_ctx],
            eob_pt_1024: DEFAULT_EOB_PT_1024_CDF[q_ctx],
            eob_extra: DEFAULT_EOB_EXTRA_CDF[q_ctx],
            dc_sign: DEFAULT_DC_SIGN_CDF[q_ctx],
            coeff_base_eob: DEFAULT_COEFF_BASE_EOB_CDF[q_ctx],
            coeff_base: DEFAULT_COEFF_BASE_CDF[q_ctx],
            coeff_br: DEFAULT_COEFF_BR_CDF[q_ctx],
        }
    }

    /// Resets every adaptation counter to `0` after `load_cdfs` (Spec §6.8.2).
    pub(crate) fn reset_counts(&mut self) {
        zero_counts_3d(&mut self.intra_frame_y_mode);
        zero_counts_2d(&mut self.y_mode);
        zero_counts_2d(&mut self.uv_mode_cfl_not_allowed);
        zero_counts_2d(&mut self.uv_mode_cfl_allowed);
        zero_counts_2d(&mut self.angle_delta);
        zero_counts_2d(&mut self.partition_w8);
        zero_counts_2d(&mut self.partition_w16);
        zero_counts_2d(&mut self.partition_w32);
        zero_counts_2d(&mut self.partition_w64);
        zero_counts_2d(&mut self.skip);
        zero_counts_2d(&mut self.is_inter);
        zero_counts_3d(&mut self.single_ref);
        zero_counts_2d(&mut self.new_mv);
        zero_counts_2d(&mut self.zero_mv);
        zero_counts_2d(&mut self.ref_mv);
        zero_counts_2d(&mut self.drl_mode);
        zero_counts_1d(&mut self.mv_joint);
        zero_counts_2d(&mut self.mv_sign);
        zero_counts_2d(&mut self.mv_class);
        zero_counts_2d(&mut self.mv_class0_bit);
        zero_counts_3d(&mut self.mv_bit);
        zero_counts_3d(&mut self.mv_class0_fr);
        zero_counts_2d(&mut self.mv_fr);
        zero_counts_3d(&mut self.intra_tx_type_set1);
        zero_counts_3d(&mut self.intra_tx_type_set2);
        zero_counts_2d(&mut self.inter_tx_type_set3);
        zero_counts_3d(&mut self.txb_skip);
        zero_counts_3d(&mut self.eob_pt_16);
        zero_counts_3d(&mut self.eob_pt_64);
        zero_counts_3d(&mut self.eob_pt_256);
        zero_counts_2d(&mut self.eob_pt_1024);
        zero_counts_4d(&mut self.eob_extra);
        zero_counts_3d(&mut self.dc_sign);
        zero_counts_4d(&mut self.coeff_base_eob);
        zero_counts_4d(&mut self.coeff_base);
        zero_counts_4d(&mut self.coeff_br);
    }
}
