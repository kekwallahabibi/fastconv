//! Normative AV1 constants, enums, and small derived helpers.

pub(crate) const NUM_REF_FRAMES: usize = 8;
pub(crate) const REFS_PER_FRAME: usize = 7;
pub(crate) const TOTAL_REFS_PER_FRAME: usize = 8;
pub(crate) const MAX_SEGMENTS: usize = 8;
pub(crate) const SEG_LVL_MAX: usize = 8;
pub(crate) const MAX_LOOP_FILTER: i32 = 63;
pub(crate) const MAX_TILE_WIDTH: u32 = 4096;
pub(crate) const MAX_TILE_AREA: u32 = 4096 * 2304;
pub(crate) const MAX_TILE_ROWS: usize = 64;
pub(crate) const MAX_TILE_COLS: usize = 64;
pub(crate) const PRIMARY_REF_NONE: u8 = 7;
pub(crate) const SUPERRES_NUM: u32 = 8;
pub(crate) const SUPERRES_DENOM_MIN: u32 = 9;
pub(crate) const RESTORATION_TILESIZE_MAX: u32 = 256;
pub(crate) const MAX_SB_SIZE: usize = 128;
pub(crate) const MI_SIZE: usize = 4;
pub(crate) const MI_SIZE_LOG2: usize = 2;
pub(crate) const FRAME_LF_COUNT: usize = 4;
pub(crate) const SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
pub(crate) const SELECT_INTEGER_MV: u8 = 2;
pub(crate) const MAX_FRAME_DISTANCE: i32 = 31;
pub(crate) const WARPEDMODEL_PREC_BITS: i32 = 16;
pub(crate) const WARPEDMODEL_TRANS_CLAMP: i32 = 1 << 23;
pub(crate) const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i32 = 1 << 13;
pub(crate) const GM_ABS_TRANS_BITS: u8 = 12;
pub(crate) const GM_ABS_TRANS_ONLY_BITS: u8 = 9;
pub(crate) const GM_ABS_ALPHA_BITS: u8 = 12;
pub(crate) const GM_ALPHA_PREC_BITS: i32 = 15;
pub(crate) const GM_TRANS_PREC_BITS: i32 = 6;
pub(crate) const GM_TRANS_ONLY_PREC_BITS: i32 = 3;
pub(crate) const DIV_LUT_PREC_BITS: i32 = 14;
pub(crate) const DIV_LUT_BITS: i32 = 8;
pub(crate) const WARP_PARAM_REDUCE_BITS: i32 = 6;
pub(crate) const SGRPROJ_PARAMS_BITS: u8 = 4;
pub(crate) const SGRPROJ_SGR_BITS: i32 = 8;
pub(crate) const SGRPROJ_PRJ_BITS: i32 = 7;
pub(crate) const SGRPROJ_RST_BITS: i32 = 4;
pub(crate) const SGRPROJ_RECIP_BITS: i32 = 12;
pub(crate) const WIENER_COEFF_BITS: i32 = 7;
pub(crate) const MAX_VARTX_DEPTH: usize = 2;
pub(crate) const MAX_ANGLE_DELTA: i32 = 3;
pub(crate) const ANGLE_STEP: i32 = 3;
pub(crate) const MAX_PALETTE_SIZE: usize = 8;
pub(crate) const PALETTE_MAX_BLOCK_SIZE: usize = 64;
pub(crate) const CFL_MAX_BLOCK_SIZE: usize = 32;
pub(crate) const MAX_TX_DEPTH: usize = 2;
pub(crate) const TX_SIZES_ALL: usize = 19;
pub(crate) const REF_MV_STACK_SIZE: usize = 8;
pub(crate) const MAX_REF_MV_STACK_SIZE: usize = 8;
pub(crate) const MFMV_STACK_SIZE: usize = 3;
pub(crate) const LS_MV_MAX: i32 = 256;
pub(crate) const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
pub(crate) const MV_BORDER: i32 = 128;
pub(crate) const REF_CAT_LEVEL: i32 = 640;
pub(crate) const MAX_OFFSET_WIDTH: isize = 8;
pub(crate) const MAX_OFFSET_HEIGHT: isize = 0;
pub(crate) const REFMVS_LIMIT: i32 = (1 << 12) - 1;
pub(crate) const REF_SCALE_SHIFT: u32 = 14;
pub(crate) const SUBPEL_BITS: u32 = 4;
pub(crate) const SCALE_SUBPEL_BITS: u32 = 10;

/// Built-in safety ceiling on decoded frame pixels (`128M` pixels matches fastconv).
pub(crate) const DEFAULT_MAX_FRAME_PIXELS: u64 = 128 * 1024 * 1024;
/// Built-in safety ceiling on decoded frame bytes per buffer (1 GiB).
pub(crate) const MAX_FRAME_BUFFER_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum OBUs processed per `decode()` call to avoid degenerate loops.
pub(crate) const MAX_OBUS_PER_PACKET: usize = 4096;

/// OBU types (Section 6.2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ObuType {
    SequenceHeader = 1,
    TemporalDelimiter = 2,
    FrameHeader = 3,
    TileGroup = 4,
    Metadata = 5,
    Frame = 6,
    RedundantFrameHeader = 7,
    TileList = 8,
    Padding = 15,
    Unknown(u8),
}

impl ObuType {
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::SequenceHeader,
            2 => Self::TemporalDelimiter,
            3 => Self::FrameHeader,
            4 => Self::TileGroup,
            5 => Self::Metadata,
            6 => Self::Frame,
            7 => Self::RedundantFrameHeader,
            8 => Self::TileList,
            15 => Self::Padding,
            other => Self::Unknown(other),
        }
    }
}

/// Frame types (Section 6.8.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FrameType {
    KeyFrame = 0,
    InterFrame = 1,
    IntraOnlyFrame = 2,
    SwitchFrame = 3,
}

impl FrameType {
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::KeyFrame,
            1 => Self::InterFrame,
            2 => Self::IntraOnlyFrame,
            _ => Self::SwitchFrame,
        }
    }

    pub(crate) const fn is_intra_only(self) -> bool {
        matches!(self, Self::KeyFrame | Self::IntraOnlyFrame)
    }
}

/// Reference frame slot names (Section 6.10.24).
pub(crate) const NONE_FRAME: i8 = -1;
pub(crate) const INTRA_FRAME: usize = 0;
pub(crate) const LAST_FRAME: usize = 1;
pub(crate) const LAST2_FRAME: usize = 2;
pub(crate) const LAST3_FRAME: usize = 3;
pub(crate) const GOLDEN_FRAME: usize = 4;
pub(crate) const BWDREF_FRAME: usize = 5;
pub(crate) const ALTREF2_FRAME: usize = 6;
pub(crate) const ALTREF_FRAME: usize = 7;

/// Segmentation feature indices (Section 6.8.13).
pub(crate) const SEG_LVL_ALT_Q: usize = 0;
pub(crate) const SEG_LVL_ALT_LF_Y_V: usize = 1;
pub(crate) const SEG_LVL_REF_FRAME: usize = 5;
pub(crate) const SEG_LVL_SKIP: usize = 6;
pub(crate) const SEG_LVL_GLOBALMV: usize = 7;

/// Block sizes (0..=21, plus 22 = BLOCK_INVALID).
pub(crate) const BLOCK_4X4: u8 = 0;
pub(crate) const BLOCK_4X8: u8 = 1;
pub(crate) const BLOCK_8X4: u8 = 2;
pub(crate) const BLOCK_8X8: u8 = 3;
pub(crate) const BLOCK_8X16: u8 = 4;
pub(crate) const BLOCK_16X8: u8 = 5;
pub(crate) const BLOCK_16X16: u8 = 6;
pub(crate) const BLOCK_16X32: u8 = 7;
pub(crate) const BLOCK_32X16: u8 = 8;
pub(crate) const BLOCK_32X32: u8 = 9;
pub(crate) const BLOCK_32X64: u8 = 10;
pub(crate) const BLOCK_64X32: u8 = 11;
pub(crate) const BLOCK_64X64: u8 = 12;
pub(crate) const BLOCK_64X128: u8 = 13;
pub(crate) const BLOCK_128X64: u8 = 14;
pub(crate) const BLOCK_128X128: u8 = 15;
pub(crate) const BLOCK_INVALID: u8 = 22;

/// Partition types (Section 6.10.3).
pub(crate) const PARTITION_NONE: u8 = 0;
pub(crate) const PARTITION_HORZ: u8 = 1;
pub(crate) const PARTITION_VERT: u8 = 2;
pub(crate) const PARTITION_SPLIT: u8 = 3;
pub(crate) const PARTITION_HORZ_A: u8 = 4;
pub(crate) const PARTITION_HORZ_B: u8 = 5;
pub(crate) const PARTITION_VERT_A: u8 = 6;
pub(crate) const PARTITION_VERT_B: u8 = 7;
pub(crate) const PARTITION_HORZ_4: u8 = 8;
pub(crate) const PARTITION_VERT_4: u8 = 9;

/// Transform sizes (0..=18).
pub(crate) const TX_4X4: u8 = 0;
pub(crate) const TX_8X8: u8 = 1;
pub(crate) const TX_16X16: u8 = 2;
pub(crate) const TX_32X32: u8 = 3;
pub(crate) const TX_64X64: u8 = 4;
pub(crate) const TX_4X8: u8 = 5;
pub(crate) const TX_8X4: u8 = 6;
pub(crate) const TX_8X16: u8 = 7;
pub(crate) const TX_16X8: u8 = 8;
pub(crate) const TX_16X32: u8 = 9;
pub(crate) const TX_32X16: u8 = 10;
pub(crate) const TX_32X64: u8 = 11;
pub(crate) const TX_64X32: u8 = 12;
pub(crate) const TX_4X16: u8 = 13;
pub(crate) const TX_16X4: u8 = 14;
pub(crate) const TX_8X32: u8 = 15;
pub(crate) const TX_32X8: u8 = 16;
pub(crate) const TX_16X64: u8 = 17;
pub(crate) const TX_64X16: u8 = 18;

/// `Split_Tx_Size[TX_SIZES_ALL]` (missing comma in HTML spec line 27872 corrected).
pub(crate) const SPLIT_TX_SIZE: [u8; TX_SIZES_ALL] = [
    TX_4X4, TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_16X16, TX_16X16,
    TX_32X32, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32, TX_32X16,
];

/// Transform mode (Section 6.8.21).
pub(crate) const ONLY_4X4: u8 = 0;
pub(crate) const TX_MODE_LARGEST: u8 = 1;
pub(crate) const TX_MODE_SELECT: u8 = 2;

/// Transform types (Section 6.10.22).
pub(crate) const DCT_DCT: u8 = 0;
pub(crate) const ADST_DCT: u8 = 1;
pub(crate) const DCT_ADST: u8 = 2;
pub(crate) const ADST_ADST: u8 = 3;
pub(crate) const FLIPADST_DCT: u8 = 4;
pub(crate) const DCT_FLIPADST: u8 = 5;
pub(crate) const FLIPADST_FLIPADST: u8 = 6;
pub(crate) const ADST_FLIPADST: u8 = 7;
pub(crate) const FLIPADST_ADST: u8 = 8;
pub(crate) const IDTX: u8 = 9;
pub(crate) const V_DCT: u8 = 10;
pub(crate) const H_DCT: u8 = 11;
pub(crate) const V_ADST: u8 = 12;
pub(crate) const H_ADST: u8 = 13;
pub(crate) const V_FLIPADST: u8 = 14;
pub(crate) const H_FLIPADST: u8 = 15;

/// Transform sets (Section 5.11.49 `get_tx_set`).
pub(crate) const TX_SET_DCTONLY: u8 = 0;
pub(crate) const TX_SET_INTER_1: u8 = 1;
pub(crate) const TX_SET_INTER_2: u8 = 2;
pub(crate) const TX_SET_INTER_3: u8 = 3;
pub(crate) const TX_SET_INTRA_1: u8 = 4;
pub(crate) const TX_SET_INTRA_2: u8 = 5;

/// Transform classes (Section 7.12.2).
pub(crate) const TX_CLASS_2D: u8 = 0;
pub(crate) const TX_CLASS_HORIZ: u8 = 1;
pub(crate) const TX_CLASS_VERT: u8 = 2;

/// Intra prediction modes (Section 6.10.24).
pub(crate) const DC_PRED: u8 = 0;
pub(crate) const V_PRED: u8 = 1;
pub(crate) const H_PRED: u8 = 2;
pub(crate) const D45_PRED: u8 = 3;
pub(crate) const D135_PRED: u8 = 4;
pub(crate) const D113_PRED: u8 = 5;
pub(crate) const D157_PRED: u8 = 6;
pub(crate) const D203_PRED: u8 = 7;
pub(crate) const D67_PRED: u8 = 8;
pub(crate) const SMOOTH_PRED: u8 = 9;
pub(crate) const SMOOTH_V_PRED: u8 = 10;
pub(crate) const SMOOTH_H_PRED: u8 = 11;
pub(crate) const PAETH_PRED: u8 = 12;
pub(crate) const UV_CFL_PRED: u8 = 13;

/// Inter prediction modes.
pub(crate) const NEARESTMV: u8 = 13;
pub(crate) const NEARMV: u8 = 14;
pub(crate) const GLOBALMV: u8 = 15;
pub(crate) const NEWMV: u8 = 16;
pub(crate) const NEAREST_NEARESTMV: u8 = 17;
pub(crate) const NEAR_NEARMV: u8 = 18;
pub(crate) const NEAREST_NEWMV: u8 = 19;
pub(crate) const NEW_NEARESTMV: u8 = 20;
pub(crate) const NEAR_NEWMV: u8 = 21;
pub(crate) const NEW_NEARMV: u8 = 22;
pub(crate) const GLOBAL_GLOBALMV: u8 = 23;
pub(crate) const NEW_NEWMV: u8 = 24;

/// Interpolation filters (Section 6.8.15).
pub(crate) const EIGHTTAP: u8 = 0;
pub(crate) const EIGHTTAP_SMOOTH: u8 = 1;
pub(crate) const EIGHTTAP_SHARP: u8 = 2;
pub(crate) const BILINEAR: u8 = 3;
pub(crate) const SWITCHABLE: u8 = 4;

/// Motion modes (Section 6.10.25).
pub(crate) const SIMPLE: u8 = 0;
pub(crate) const OBMC: u8 = 1;
pub(crate) const LOCALWARP: u8 = 2;

/// Compound types (Section 6.10.26).
pub(crate) const COMPOUND_WEDGE: u8 = 0;
pub(crate) const COMPOUND_DIFFWTD: u8 = 1;
pub(crate) const COMPOUND_AVERAGE: u8 = 2;
pub(crate) const COMPOUND_INTRA: u8 = 3;
pub(crate) const COMPOUND_DISTANCE: u8 = 4;

/// Inter-intra modes.
pub(crate) const II_DC_PRED: u8 = 0;
pub(crate) const II_V_PRED: u8 = 1;
pub(crate) const II_H_PRED: u8 = 2;
pub(crate) const II_SMOOTH_PRED: u8 = 3;

/// Restoration types (Section 6.10.15).
pub(crate) const RESTORE_NONE: u8 = 0;
pub(crate) const RESTORE_WIENER: u8 = 1;
pub(crate) const RESTORE_SGRPROJ: u8 = 2;
pub(crate) const RESTORE_SWITCHABLE: u8 = 3;

/// Global motion transformation types (Section 6.8.23).
pub(crate) const IDENTITY: u8 = 0;
pub(crate) const TRANSLATION: u8 = 1;
pub(crate) const ROTZOOM: u8 = 2;
pub(crate) const AFFINE: u8 = 3;

/// Wedge directions.
pub(crate) const WEDGE_HORIZONTAL: u8 = 0;
pub(crate) const WEDGE_VERTICAL: u8 = 1;
pub(crate) const WEDGE_OBLIQUE27: u8 = 2;
pub(crate) const WEDGE_OBLIQUE63: u8 = 3;
pub(crate) const WEDGE_OBLIQUE117: u8 = 4;
pub(crate) const WEDGE_OBLIQUE153: u8 = 5;

/// Section 5.11.49: `is_tx_type_in_set`.
#[must_use]
pub(crate) const fn is_tx_type_in_set(tx_set: u8, is_inter: bool, tx_type: u8) -> bool {
    if tx_type >= 16 {
        return false;
    }
    let mask: u16 = if is_inter {
        match tx_set {
            TX_SET_INTER_1 => 0xFFFF,
            TX_SET_INTER_2 => 0x0FFF,
            TX_SET_INTER_3 => 0x0201,
            _ => 0x0001,
        }
    } else {
        match tx_set {
            TX_SET_INTRA_1 => 0x0E0F, // bits 0,1,2,3,9,10,11
            TX_SET_INTRA_2 => 0x020F, // bits 0,1,2,3,9
            _ => 0x0001,
        }
    };
    (mask & (1_u16 << tx_type)) != 0
}

/// Section 5.11.49: `get_tx_set`.
#[must_use]
pub(crate) fn get_tx_set(tx_sz: u8, is_inter: bool, reduced_tx_set: bool) -> u8 {
    let sqr = crate::tables_gen::TX_SIZE_SQR[tx_sz as usize];
    let sqr_up = crate::tables_gen::TX_SIZE_SQR_UP[tx_sz as usize];
    if sqr_up == TX_64X64 {
        return TX_SET_DCTONLY;
    }
    if is_inter {
        if reduced_tx_set || sqr_up == TX_32X32 {
            TX_SET_INTER_3
        } else if sqr == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        }
    } else if sqr_up == TX_32X32 {
        TX_SET_DCTONLY
    } else if reduced_tx_set || sqr == TX_16X16 {
        TX_SET_INTRA_2
    } else {
        TX_SET_INTRA_1
    }
}

/// Section 5.11.40: `get_tx_class`.
#[must_use]
pub(crate) const fn get_tx_class(tx_type: u8) -> u8 {
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
        H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
        _ => TX_CLASS_2D,
    }
}

/// Section 5.11.41: `tx_type_to_scan_order`.
#[must_use]
pub(crate) fn tx_scan_order(tx_sz: u8, tx_type: u8) -> &'static [u16] {
    use crate::scan_tables::{
        DEFAULT_SCAN_4X4, DEFAULT_SCAN_4X8, DEFAULT_SCAN_4X16, DEFAULT_SCAN_8X4, DEFAULT_SCAN_8X8,
        DEFAULT_SCAN_8X16, DEFAULT_SCAN_8X32, DEFAULT_SCAN_16X4, DEFAULT_SCAN_16X8,
        DEFAULT_SCAN_16X16, DEFAULT_SCAN_16X32, DEFAULT_SCAN_32X8, DEFAULT_SCAN_32X16,
        DEFAULT_SCAN_32X32, MCOL_SCAN_4X4, MCOL_SCAN_4X8, MCOL_SCAN_4X16, MCOL_SCAN_8X4,
        MCOL_SCAN_8X8, MCOL_SCAN_8X16, MCOL_SCAN_16X4, MCOL_SCAN_16X8, MCOL_SCAN_16X16,
        MROW_SCAN_4X4, MROW_SCAN_4X8, MROW_SCAN_4X16, MROW_SCAN_8X4, MROW_SCAN_8X8, MROW_SCAN_8X16,
        MROW_SCAN_16X4, MROW_SCAN_16X8, MROW_SCAN_16X16,
    };
    let cls = get_tx_class(tx_type);
    let adj = crate::tables_gen::ADJUSTED_TX_SIZE[tx_sz as usize];
    match (adj, cls) {
        (TX_4X4, TX_CLASS_2D) => &DEFAULT_SCAN_4X4,
        (TX_4X4, TX_CLASS_VERT) => &MROW_SCAN_4X4,
        (TX_4X4, _) => &MCOL_SCAN_4X4,
        (TX_8X8, TX_CLASS_2D) => &DEFAULT_SCAN_8X8,
        (TX_8X8, TX_CLASS_VERT) => &MROW_SCAN_8X8,
        (TX_8X8, _) => &MCOL_SCAN_8X8,
        (TX_16X16, TX_CLASS_2D) => &DEFAULT_SCAN_16X16,
        (TX_16X16, TX_CLASS_VERT) => &MROW_SCAN_16X16,
        (TX_16X16, _) => &MCOL_SCAN_16X16,
        (TX_4X8, TX_CLASS_2D) => &DEFAULT_SCAN_4X8,
        (TX_4X8, TX_CLASS_VERT) => &MROW_SCAN_4X8,
        (TX_4X8, _) => &MCOL_SCAN_4X8,
        (TX_8X4, TX_CLASS_2D) => &DEFAULT_SCAN_8X4,
        (TX_8X4, TX_CLASS_VERT) => &MROW_SCAN_8X4,
        (TX_8X4, _) => &MCOL_SCAN_8X4,
        (TX_8X16, TX_CLASS_2D) => &DEFAULT_SCAN_8X16,
        (TX_8X16, TX_CLASS_VERT) => &MROW_SCAN_8X16,
        (TX_8X16, _) => &MCOL_SCAN_8X16,
        (TX_16X8, TX_CLASS_2D) => &DEFAULT_SCAN_16X8,
        (TX_16X8, TX_CLASS_VERT) => &MROW_SCAN_16X8,
        (TX_16X8, _) => &MCOL_SCAN_16X8,
        (TX_16X32, _) => &DEFAULT_SCAN_16X32,
        (TX_32X16, _) => &DEFAULT_SCAN_32X16,
        (TX_4X16, TX_CLASS_2D) => &DEFAULT_SCAN_4X16,
        (TX_4X16, TX_CLASS_VERT) => &MROW_SCAN_4X16,
        (TX_4X16, _) => &MCOL_SCAN_4X16,
        (TX_16X4, TX_CLASS_2D) => &DEFAULT_SCAN_16X4,
        (TX_16X4, TX_CLASS_VERT) => &MROW_SCAN_16X4,
        (TX_16X4, _) => &MCOL_SCAN_16X4,
        (TX_8X32, _) => &DEFAULT_SCAN_8X32,
        (TX_32X8, _) => &DEFAULT_SCAN_32X8,
        _ => &DEFAULT_SCAN_32X32,
    }
}

/// Section 5.11.44: `get_plane_residual_size`.
#[must_use]
pub(crate) fn get_plane_residual_size(subsize: u8, plane: usize, sub_x: u8, sub_y: u8) -> u8 {
    if plane == 0 {
        subsize
    } else {
        crate::tables_gen::SUBSAMPLED_SIZE[subsize as usize][sub_x as usize][sub_y as usize]
    }
}

/// Section 6.10.23: `is_directional_mode`.
#[must_use]
pub(crate) const fn is_directional_mode(mode: u8) -> bool {
    mode >= V_PRED && mode <= D67_PRED
}

/// Section 7.9.4: `has_nearmv` / inter compound helpers.
#[must_use]
pub(crate) const fn compound_mode_y_mode_0(mode: u8) -> u8 {
    match mode {
        NEAREST_NEARESTMV | NEAREST_NEWMV => NEARESTMV,
        NEAR_NEARMV | NEAR_NEWMV => NEARMV,
        NEW_NEARESTMV | NEW_NEARMV | NEW_NEWMV => NEWMV,
        _ => GLOBALMV,
    }
}

#[must_use]
pub(crate) const fn compound_mode_y_mode_1(mode: u8) -> u8 {
    match mode {
        NEAREST_NEARESTMV | NEW_NEARESTMV => NEARESTMV,
        NEAR_NEARMV | NEW_NEARMV => NEARMV,
        NEAREST_NEWMV | NEAR_NEWMV | NEW_NEWMV => NEWMV,
        _ => GLOBALMV,
    }
}

#[must_use]
pub(crate) const fn get_block_width(bsize: u8) -> usize {
    4_usize << crate::tables_gen::MI_WIDTH_LOG2[bsize as usize]
}

#[must_use]
pub(crate) const fn get_block_height(bsize: u8) -> usize {
    4_usize << crate::tables_gen::MI_HEIGHT_LOG2[bsize as usize]
}
