//! Normative ITU-T H.265 constant tables: CABAC state transitions & LPS
//! ranges (§9.3.4.3, Tables 9-43/9-44), context `initValue` arrays
//! (§9.3.2.2, Tables 9-5..9-37), coefficient scan orders (§6.5.3), default
//! scaling lists (Tables 7-5/7-6), chroma QP mapping (Table 8-10),
//! quantization/transform basis values (§8.6.3/§8.6.4), intra angular tables
//! (Tables 8-4/8-5), interpolation filters (Tables 8-6/8-7), and deblocking
//! thresholds (Table 8-12).
//!
//! All data is normative from the ITU-T H.265 specification; all decoding
//! logic in this crate is written from scratch.

/// Total number of CABAC context models tracked (Main/Main10 + 2 `RExt`
/// chroma QP offset contexts).
pub const NUM_CABAC_CTX: usize = 156;

/// Context model index offsets matching ITU-T H.265 §9.3.4.2 Table 9-4.
pub mod ctx {
    pub const SAO_MERGE_FLAG: usize = 0;
    pub const SAO_TYPE_IDX: usize = 1;
    pub const SPLIT_CU_FLAG: usize = 2;
    pub const CU_TRANSQUANT_BYPASS_FLAG: usize = 5;
    pub const CU_SKIP_FLAG: usize = 6;
    pub const CU_QP_DELTA_ABS: usize = 9;
    pub const PRED_MODE_FLAG: usize = 11;
    pub const PART_MODE: usize = 12;
    pub const PREV_INTRA_LUMA_PRED_FLAG: usize = 16;
    pub const INTRA_CHROMA_PRED_MODE: usize = 17;
    pub const RQT_ROOT_CBF: usize = 18;
    pub const MERGE_FLAG: usize = 19;
    pub const MERGE_IDX: usize = 20;
    pub const INTER_PRED_IDC: usize = 21;
    pub const REF_IDX: usize = 26;
    pub const MVP_FLAG: usize = 28;
    pub const SPLIT_TRANSFORM_FLAG: usize = 29;
    pub const CBF_LUMA: usize = 32;
    pub const CBF_CHROMA: usize = 34;
    pub const ABS_MVD_GREATER0: usize = 38;
    pub const ABS_MVD_GREATER1: usize = 39;
    pub const TRANSFORM_SKIP_FLAG: usize = 40;
    pub const LAST_SIG_COEFF_X_PREFIX: usize = 42;
    pub const LAST_SIG_COEFF_Y_PREFIX: usize = 60;
    pub const CODED_SUB_BLOCK_FLAG: usize = 78;
    pub const SIG_COEFF_FLAG: usize = 82;
    pub const COEFF_ABS_LEVEL_GREATER1_FLAG: usize = 124;
    pub const COEFF_ABS_LEVEL_GREATER2_FLAG: usize = 148;
    pub const CU_CHROMA_QP_OFFSET_FLAG: usize = 154;
    pub const CU_CHROMA_QP_OFFSET_IDX: usize = 155;
}

/// `rangeTabLPS[pStateIdx][qRangeIdx]` (ITU-T H.265 Table 9-43).
pub const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

/// `transIdxLPS[pStateIdx]` (ITU-T H.265 Table 9-44).
pub const TRANS_IDX_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// `transIdxMPS[pStateIdx]` (ITU-T H.265 Table 9-44).
pub const TRANS_IDX_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// CABAC context `initValue` arrays indexed by `[initType][ctx]` where
/// `initType`: `0 = I`, `1 = P`, `2 = B` (after applying `cabac_init_flag`).
///
/// Unused contexts in I-slices carry `154` (neutral placeholder; never read).
pub const INIT_VALUES: [[u8; NUM_CABAC_CTX]; 3] = [
    // initType = 0 (I slice)
    [
        // sao_merge_flag (1)
        153, // sao_type_idx (1)
        200, // split_cu_flag (3)
        139, 141, 157, // cu_transquant_bypass_flag (1)
        154, // cu_skip_flag (3, unused)
        154, 154, 154, // cu_qp_delta_abs (2)
        154, 154, // pred_mode_flag (1, unused)
        154, // part_mode (4; only bin 0 used in I slices)
        184, 154, 154, 154, // prev_intra_luma_pred_flag (1)
        184, // intra_chroma_pred_mode (1)
        63,  // rqt_root_cbf (1, unused)
        154, // merge_flag (1, unused)
        154, // merge_idx (1, unused)
        154, // inter_pred_idc (5, unused)
        154, 154, 154, 154, 154, // ref_idx (2, unused)
        154, 154, // mvp_flag (1, unused)
        154, // split_transform_flag (3)
        153, 138, 138, // cbf_luma (2)
        111, 141, // cbf_chroma (4)
        94, 138, 182, 154, // abs_mvd_greater0/1 (2, unused)
        154, 154, // transform_skip_flag (2)
        139, 139, // last_sig_coeff_x_prefix (18: 15 luma + 3 chroma)
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        // last_sig_coeff_y_prefix (18: 15 luma + 3 chroma)
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        // coded_sub_block_flag (4: 2 luma + 2 chroma)
        91, 171, 134, 141, // sig_coeff_flag (42: 27 luma + 15 chroma)
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141,
        179, 153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153,
        136, 139, 111, 136, 139, 111,
        // coeff_abs_level_greater1_flag (24: 16 luma + 8 chroma)
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166,
        182, 140, 227, 122, 197, // coeff_abs_level_greater2_flag (6: 4 luma + 2 chroma)
        138, 153, 136, 167, 152, 152, // cu_chroma_qp_offset_flag / idx (2, RExt)
        154, 154,
    ],
    // initType = 1 (P slice)
    [
        // sao_merge_flag (1)
        153, // sao_type_idx (1)
        185, // split_cu_flag (3)
        107, 139, 126, // cu_transquant_bypass_flag (1)
        154, // cu_skip_flag (3)
        197, 185, 201, // cu_qp_delta_abs (2)
        154, 154, // pred_mode_flag (1)
        149, // part_mode (4)
        154, 139, 154, 154, // prev_intra_luma_pred_flag (1)
        154, // intra_chroma_pred_mode (1)
        152, // rqt_root_cbf (1)
        79,  // merge_flag (1)
        110, // merge_idx (1)
        122, // inter_pred_idc (5)
        95, 79, 63, 31, 31, // ref_idx (2)
        153, 153, // mvp_flag (1)
        168, // split_transform_flag (3)
        124, 138, 94, // cbf_luma (2)
        153, 111, // cbf_chroma (4)
        149, 107, 167, 154, // abs_mvd_greater0/1 (2)
        140, 198, // transform_skip_flag (2)
        139, 139, // last_sig_coeff_x_prefix (18)
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        // last_sig_coeff_y_prefix (18)
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        // coded_sub_block_flag (4)
        121, 140, 61, 154, // sig_coeff_flag (42)
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167,
        151, 183, 140, 151, 183, 140, // coeff_abs_level_greater1_flag (24)
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194,
        166, 167, 154, 167, 137, 182, // coeff_abs_level_greater2_flag (6)
        107, 167, 91, 122, 107, 167, // cu_chroma_qp_offset_flag / idx (2, RExt)
        154, 154,
    ],
    // initType = 2 (B slice)
    [
        // sao_merge_flag (1)
        153, // sao_type_idx (1)
        160, // split_cu_flag (3)
        107, 139, 126, // cu_transquant_bypass_flag (1)
        154, // cu_skip_flag (3)
        197, 185, 201, // cu_qp_delta_abs (2)
        154, 154, // pred_mode_flag (1)
        134, // part_mode (4)
        154, 139, 154, 154, // prev_intra_luma_pred_flag (1)
        183, // intra_chroma_pred_mode (1)
        152, // rqt_root_cbf (1)
        79,  // merge_flag (1)
        154, // merge_idx (1)
        137, // inter_pred_idc (5)
        95, 79, 63, 31, 31, // ref_idx (2)
        153, 153, // mvp_flag (1)
        168, // split_transform_flag (3)
        224, 167, 122, // cbf_luma (2)
        153, 111, // cbf_chroma (4)
        149, 92, 167, 154, // abs_mvd_greater0/1 (2)
        169, 198, // transform_skip_flag (2)
        139, 139, // last_sig_coeff_x_prefix (18)
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        // last_sig_coeff_y_prefix (18)
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        // coded_sub_block_flag (4)
        121, 140, 61, 154, // sig_coeff_flag (42)
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167,
        151, 183, 140, 151, 183, 140, // coeff_abs_level_greater1_flag (24)
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208,
        166, 167, 154, 152, 167, 182, // coeff_abs_level_greater2_flag (6)
        107, 167, 91, 107, 107, 167, // cu_chroma_qp_offset_flag / idx (2, RExt)
        154, 154,
    ],
];

/// Up-right diagonal 2×2 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_DIAG_2X2: [(u8, u8); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

/// Up-right diagonal 4×4 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_DIAG_4X4: [(u8, u8); 16] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (0, 2),
    (1, 1),
    (2, 0),
    (0, 3),
    (1, 2),
    (2, 1),
    (3, 0),
    (1, 3),
    (2, 2),
    (3, 1),
    (2, 3),
    (3, 2),
    (3, 3),
];

/// Horizontal 4×4 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_HORIZ_4X4: [(u8, u8); 16] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (2, 2),
    (3, 2),
    (0, 3),
    (1, 3),
    (2, 3),
    (3, 3),
];

/// Vertical 4×4 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_VERT_4X4: [(u8, u8); 16] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 0),
    (2, 1),
    (2, 2),
    (2, 3),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
];

/// Up-right diagonal 8×8 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_DIAG_8X8: [(u8, u8); 64] = build_diag_8x8();

/// Horizontal 8×8 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_HORIZ_8X8: [(u8, u8); 64] = build_horiz_8x8();

/// Vertical 8×8 scan order (§6.5.3): `(x, y)` pairs.
pub const SCAN_VERT_8X8: [(u8, u8); 64] = build_vert_8x8();

const fn build_diag_8x8() -> [(u8, u8); 64] {
    let mut out = [(0_u8, 0_u8); 64];
    let mut i = 0_usize;
    let mut d = 0_u8;
    while d < 15 {
        let mut x = 0_u8;
        while x < 8 {
            if d >= x {
                let y = d - x;
                if y < 8 {
                    out[i] = (x, y);
                    i += 1;
                }
            }
            x += 1;
        }
        d += 1;
    }
    out
}

const fn build_horiz_8x8() -> [(u8, u8); 64] {
    let mut out = [(0_u8, 0_u8); 64];
    let mut y = 0_u8;
    while y < 8 {
        let mut x = 0_u8;
        while x < 8 {
            out[y as usize * 8 + x as usize] = (x, y);
            x += 1;
        }
        y += 1;
    }
    out
}

const fn build_vert_8x8() -> [(u8, u8); 64] {
    let mut out = [(0_u8, 0_u8); 64];
    let mut x = 0_u8;
    while x < 8 {
        let mut y = 0_u8;
        while y < 8 {
            out[x as usize * 8 + y as usize] = (x, y);
            y += 1;
        }
        x += 1;
    }
    out
}

/// Default 8×8 intra scaling list (raster order `[y*8+x]`, ITU-T H.265 Table 7-5).
pub const DEFAULT_SCALING_8X8_INTRA: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 21, 24, 16, 16, 16, 16, 17, 19, 22, 25, 16, 16, 17, 18, 20, 22, 25, 29,
    16, 16, 18, 21, 24, 27, 31, 36, 17, 17, 20, 24, 30, 35, 41, 47, 18, 19, 22, 27, 35, 44, 54, 65,
    21, 22, 25, 31, 41, 54, 70, 88, 24, 25, 29, 36, 47, 65, 88, 115,
];

/// Default 8×8 inter scaling list (raster order `[y*8+x]`, ITU-T H.265 Table 7-6).
pub const DEFAULT_SCALING_8X8_INTER: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 20, 24, 16, 16, 16, 17, 18, 20, 24, 25, 16, 16, 17, 18, 20, 24, 25, 28,
    16, 17, 18, 20, 24, 25, 28, 33, 17, 18, 20, 24, 25, 28, 33, 41, 18, 20, 24, 25, 28, 33, 41, 54,
    20, 24, 25, 28, 33, 41, 54, 71, 24, 25, 28, 33, 41, 54, 71, 91,
];

/// `QpC` as a function of `qPi` (`0..=57`) for `ChromaArrayType == 1`
/// (ITU-T H.265 Table 8-10).
pub const CHROMA_QP_TABLE: [u8; 58] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51,
];

/// Dequantization scale factors `levelScale[qp % 6]` (§8.6.3).
pub const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// `intraPredAngle` for intra prediction modes `0..=34` (Table 8-4).
pub const INTRA_PRED_ANGLE: [i8; 35] = [
    0, 0, // Planar (0), DC (1)
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// `invAngle` for negative-angle intra modes `11..=25` (Table 8-5).
pub const INV_ANGLE: [i16; 35] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0..=10
    -4096, -1638, -910, -630, -482, -390, -315, -256, // 11..=18
    -315, -390, -482, -630, -910, -1638, -4096, // 19..=25
    0, 0, 0, 0, 0, 0, 0, 0, 0, // 26..=34
];

/// 4×4 DST-VII inverse transform matrix (§8.6.4.2, eq. 8-281).
pub const DST_4: [[i16; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

/// Unified 32-point HEVC DCT-II basis values (§8.6.4.2), indexed by
/// `((2*n + 1) * k) mod 64` folded into `0..=31`. Sub-matrices for 4, 8, and
/// 16 points sample strides 8, 4, and 2 respectively.
pub const DCT_BASIS_32: [i16; 32] = [
    64, // 0
    90, 90, 90, 89, 88, 87, 85, // 1..=7
    83, 82, 80, 78, 75, 73, 70, 67, // 8..=15
    64, // 16
    61, 57, 54, 50, 46, 43, 38, // 17..=23
    36, 31, 25, 22, 18, 13, 9, 4, // 24..=31
];

/// Returns `T_N[k][n]` for HEVC `N`-point DCT-II (`N` in `{4, 8, 16, 32}`,
/// §8.6.4.2).
#[must_use]
pub const fn dct_coeff(n_size: usize, k: usize, n: usize) -> i16 {
    let stride = 32 / n_size;
    let mut idx = ((2 * n + 1) * k * stride) % 128;
    if idx >= 64 {
        idx = 128 - idx;
    }
    if idx == 32 {
        return 0;
    }
    if idx > 32 {
        -DCT_BASIS_32[64 - idx]
    } else {
        DCT_BASIS_32[idx]
    }
}

/// 8-tap luma fractional-sample interpolation filters (phases 0..=3,
/// ITU-T H.265 Table 8-6).
pub const LUMA_FILTER: [[i8; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// 4-tap chroma eighth-sample interpolation filters (phases 0..=7,
/// ITU-T H.265 Table 8-7).
pub const CHROMA_FILTER: [[i8; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// Deblocking threshold `beta` indexed by `Q` (`0..=51`, ITU-T H.265 Table 8-12).
pub const BETA_TABLE: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];

/// Deblocking clipping threshold `tC` indexed by `Q` (`0..=53`, ITU-T H.265 Table 8-12).
pub const TC_TABLE: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

/// `ctxIdxMap` for 4×4 transform blocks (ITU-T H.265 Table 9-40, indexed by
/// `(y << 2) | x`).
pub const CTX_IDX_MAP_4X4: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];

#[cfg(test)]
mod tests {
    use super::{
        BETA_TABLE, CHROMA_FILTER, CHROMA_QP_TABLE, DEFAULT_SCALING_8X8_INTER,
        DEFAULT_SCALING_8X8_INTRA, DST_4, INTRA_PRED_ANGLE, INV_ANGLE, LUMA_FILTER, RANGE_TAB_LPS,
        SCAN_DIAG_4X4, SCAN_DIAG_8X8, SCAN_HORIZ_4X4, SCAN_HORIZ_8X8, SCAN_VERT_4X4, SCAN_VERT_8X8,
        TC_TABLE, TRANS_IDX_LPS, TRANS_IDX_MPS, dct_coeff,
    };

    #[test]
    fn scans_are_bijections_onto_block_coordinates() {
        for scan in [SCAN_DIAG_4X4, SCAN_HORIZ_4X4, SCAN_VERT_4X4] {
            let mut seen = [false; 16];
            for (x, y) in scan {
                assert!(x < 4 && y < 4);
                let idx = usize::from(y) * 4 + usize::from(x);
                assert!(!seen[idx]);
                seen[idx] = true;
            }
            assert!(seen.iter().all(|&v| v));
        }
        for scan in [SCAN_DIAG_8X8, SCAN_HORIZ_8X8, SCAN_VERT_8X8] {
            let mut seen = [false; 64];
            for (x, y) in scan {
                assert!(x < 8 && y < 8);
                let idx = usize::from(y) * 8 + usize::from(x);
                assert!(!seen[idx]);
                seen[idx] = true;
            }
            assert!(seen.iter().all(|&v| v));
        }
        // Up-right diagonal 8x8 begins (0,0), (0,1), (1,0), (0,2), (1,1), (2,0).
        assert_eq!(
            &SCAN_DIAG_8X8[..6],
            &[(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
        );
    }

    #[test]
    fn interpolation_filter_rows_sum_to_64() {
        for row in LUMA_FILTER {
            assert_eq!(row.iter().map(|&v| i32::from(v)).sum::<i32>(), 64);
        }
        for row in CHROMA_FILTER {
            assert_eq!(row.iter().map(|&v| i32::from(v)).sum::<i32>(), 64);
        }
    }

    #[test]
    fn cabac_tables_respect_bounds_and_monotonicity() {
        for (state, row) in RANGE_TAB_LPS.iter().enumerate() {
            assert!(row[0] <= row[1] && row[1] <= row[2] && row[2] <= row[3]);
            if state < 63 {
                assert!(row[0] >= RANGE_TAB_LPS[state + 1][0]);
            }
            assert!(TRANS_IDX_LPS[state] < 64);
            assert!(TRANS_IDX_MPS[state] < 64);
        }
        assert_eq!(TRANS_IDX_LPS[63], 63);
        assert_eq!(TRANS_IDX_MPS[63], 63);
    }

    #[test]
    fn dct_and_dst_matrices_are_nearly_orthogonal() {
        for n in [4_usize, 8, 16, 32] {
            let target = i64::try_from(n * 4096).unwrap_or(0);
            for i in 0..n {
                for j in 0..n {
                    let dot: i64 = (0..n)
                        .map(|c| i64::from(dct_coeff(n, i, c)) * i64::from(dct_coeff(n, j, c)))
                        .sum();
                    if i == j {
                        assert!((dot - target).abs() <= 200, "DCT{n} diag {i}: {dot}");
                    } else {
                        assert!(dot.abs() <= 400, "DCT{n} off-diag ({i},{j}): {dot}");
                    }
                }
            }
        }
        for row_i in &DST_4 {
            for row_j in &DST_4 {
                let dot: i32 = row_i
                    .iter()
                    .zip(row_j.iter())
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum();
                if std::ptr::eq(row_i, row_j) {
                    assert!((dot - 16384).abs() <= 64);
                } else {
                    assert!(dot.abs() <= 32);
                }
            }
        }
    }

    #[test]
    fn scaling_qp_angle_and_deblock_table_invariants() {
        assert_eq!(DEFAULT_SCALING_8X8_INTRA[0], 16);
        assert_eq!(DEFAULT_SCALING_8X8_INTRA[63], 115);
        assert_eq!(DEFAULT_SCALING_8X8_INTER[0], 16);
        assert_eq!(DEFAULT_SCALING_8X8_INTER[63], 91);
        for (qp, &val) in CHROMA_QP_TABLE.iter().enumerate().take(30) {
            assert_eq!(usize::from(val), qp);
        }
        for (qp, &val) in CHROMA_QP_TABLE.iter().enumerate().skip(44) {
            assert_eq!(usize::from(val), qp - 6);
        }
        for mode in 11..=25 {
            let angle = i32::from(INTRA_PRED_ANGLE[mode]);
            let expected = -(256 * 32) / angle.abs();
            assert!((i32::from(INV_ANGLE[mode]) - expected).abs() <= 1);
        }
        assert!(BETA_TABLE.windows(2).all(|w| w[0] <= w[1]));
        assert!(TC_TABLE.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(BETA_TABLE[51], 64);
        assert_eq!(TC_TABLE[53], 24);
    }
}
