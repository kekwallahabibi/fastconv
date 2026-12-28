//! Small normative tables and enumerations from the VP9 specification
//! (§7 semantics, §9.3 tree tables, §6.5.1 MV-prediction tables).

/// Reference-frame kinds. `INTRA_FRAME` doubles as `NONE` for the second
/// compound slot (value 0 in both tables of spec §7.4.12).
/// Coefficient probability table shape: `[txSz][plane>0][is_inter][band][prev_ctx][node]` (spec §6.3.2).
pub(crate) type CoefProbs = [[[[[[u8; 3]; 6]; 6]; 2]; 2]; 4];

pub(crate) const INTRA_FRAME: u8 = 0;
pub(crate) const LAST_FRAME: u8 = 1;
pub(crate) const GOLDEN_FRAME: u8 = 2;
pub(crate) const ALTREF_FRAME: u8 = 3;
pub(crate) const NONE_FRAME: u8 = 0;

/// Number of reference frame slots.
pub(crate) const NUM_REF_FRAMES: usize = 8;
/// Maximum coded dimension accepted by the decoder. The header signals up to
/// 65536, but allocating ref slots at that size from an untrusted header is a
/// memory bomb; 16384 still covers every real stream (8K UHD is 7680x4320).
pub(crate) const MAX_DIMENSION: u32 = 16384;
/// Maximum luma samples per frame (2^26 ≈ 67 Mpixel, still covers 8K UHD at
/// 7680x4320). Validated before any geometry-sized allocation (R-MEM-02/03).
pub(crate) const MAX_PIXELS: u64 = 1 << 26;

// Block-size indices (spec §7.4.3): 4X4, 4X8, 8X4, 8X8, 8X16, 16X8, 16X16,
// 16X32, 32X16, 32X32, 32X64, 64X32, 64X64.
pub(crate) const BLOCK_4X4: usize = 0;
pub(crate) const BLOCK_4X8: usize = 1;
pub(crate) const BLOCK_8X4: usize = 2;
pub(crate) const BLOCK_8X8: usize = 3;
pub(crate) const BLOCK_8X16: usize = 4;
pub(crate) const BLOCK_16X8: usize = 5;
pub(crate) const BLOCK_16X16: usize = 6;
pub(crate) const BLOCK_16X32: usize = 7;
pub(crate) const BLOCK_32X16: usize = 8;
pub(crate) const BLOCK_32X32: usize = 9;
pub(crate) const BLOCK_32X64: usize = 10;
pub(crate) const BLOCK_64X32: usize = 11;
pub(crate) const BLOCK_64X64: usize = 12;
pub(crate) const BLOCK_INVALID: usize = 14;

pub(crate) const B_WIDTH_LOG2: [u32; 13] = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
pub(crate) const B_HEIGHT_LOG2: [u32; 13] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4];
pub(crate) const MI_WIDTH_LOG2: [u32; 13] = [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3];
pub(crate) const NUM_4X4_W: [usize; 13] = [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16];
pub(crate) const NUM_4X4_H: [usize; 13] = [1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16];
pub(crate) const NUM_8X8_W: [usize; 13] = [1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8];
pub(crate) const NUM_8X8_H: [usize; 13] = [1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8];
pub(crate) const SIZE_GROUP: [usize; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
pub(crate) const MAX_TXSIZE_LOOKUP: [usize; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];

/// (width, height) in pixels per block-size index.
pub(crate) const BLOCK_DIMS: [(usize, usize); 13] = [
    (4, 4),
    (4, 8),
    (8, 4),
    (8, 8),
    (8, 16),
    (16, 8),
    (16, 16),
    (16, 32),
    (32, 16),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
];

/// Map (log2 width, log2 height) in pixels to a block-size index.
#[must_use]
pub(crate) fn block_size_from_log2(w_log2: i32, h_log2: i32) -> usize {
    for (idx, (w, h)) in BLOCK_DIMS.iter().enumerate() {
        let wl = i32::try_from(w.trailing_zeros()).unwrap_or(0);
        let hl = i32::try_from(h.trailing_zeros()).unwrap_or(0);
        if wl == w_log2 && hl == h_log2 {
            return idx;
        }
    }
    BLOCK_INVALID
}

// Partitions (§7.4.3).
pub(crate) const PARTITION_NONE: usize = 0;
pub(crate) const PARTITION_HORZ: usize = 1;
pub(crate) const PARTITION_VERT: usize = 2;
pub(crate) const PARTITION_SPLIT: usize = 3;

/// `SUBSIZE_LOOKUP`[partition][bsize] (spec §10.2 table).
pub(crate) const SUBSIZE_LOOKUP: [[usize; 13]; 4] = [
    // PARTITION_NONE -> same size
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    // PARTITION_HORZ -> half height
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X32,
    ],
    // PARTITION_VERT -> half width
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X64,
    ],
    // PARTITION_SPLIT -> quarter
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X32,
    ],
];

// Transform kinds (spec §6.4.25 / §7 constants).
pub(crate) const TX_DCT_DCT: usize = 0;
pub(crate) const TX_ADST_DCT: usize = 1;
pub(crate) const TX_DCT_ADST: usize = 2;
pub(crate) const TX_ADST_ADST: usize = 3;

/// `MODE2TXFM_MAP`[mode] for intra modes 0..=9 and inter modes 10..=13
/// (spec §10.2): DC/V/H/D45/D135/D117/D153/D207/D63/TM then NEARESTMV,
/// NEARMV, ZEROMV, NEWMV.
pub(crate) const MODE2TXFM_MAP: [usize; 14] = [
    TX_DCT_DCT,   // DC_PRED
    TX_ADST_DCT,  // V_PRED
    TX_DCT_ADST,  // H_PRED
    TX_DCT_DCT,   // D45_PRED
    TX_ADST_ADST, // D135_PRED
    TX_ADST_DCT,  // D117_PRED
    TX_DCT_ADST,  // D153_PRED
    TX_DCT_ADST,  // D207_PRED
    TX_ADST_DCT,  // D63_PRED
    TX_ADST_ADST, // TM_PRED
    TX_DCT_DCT,   // NEARESTMV
    TX_DCT_DCT,   // NEARMV
    TX_DCT_DCT,   // ZEROMV
    TX_DCT_DCT,   // NEWMV
];

// tx_mode values (§7.3.1) and tx sizes (§7.4.8).
pub(crate) const TX_4X4: usize = 0;
pub(crate) const TX_8X8: usize = 1;
pub(crate) const TX_16X16: usize = 2;
pub(crate) const TX_32X32: usize = 3;
pub(crate) const TX_MODE_ONLY_4X4: usize = 0;
pub(crate) const TX_MODE_ALLOW_32X32: usize = 3;
pub(crate) const TX_MODE_SELECT: usize = 4;
pub(crate) const TX_MODE_TO_BIGGEST: [usize; 5] = [TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_32X32];

// Intra modes (§7.4.5).
pub(crate) const DC_PRED: usize = 0;
pub(crate) const V_PRED: usize = 1;
pub(crate) const H_PRED: usize = 2;
pub(crate) const D45_PRED: usize = 3;
pub(crate) const D135_PRED: usize = 4;
pub(crate) const D117_PRED: usize = 5;
pub(crate) const D153_PRED: usize = 6;
pub(crate) const D207_PRED: usize = 7;
pub(crate) const D63_PRED: usize = 8;
pub(crate) const TM_PRED: usize = 9;

// Inter modes (§7.4.11): y_mode = NEARESTMV + inter_mode.
pub(crate) const NEARESTMV: usize = 10;
pub(crate) const NEARMV: usize = 11;
pub(crate) const ZEROMV: usize = 12;
pub(crate) const NEWMV: usize = 13;

// Interpolation filters (§7.2.7).
pub(crate) const EIGHTTAP: usize = 0;
pub(crate) const EIGHTTAP_SMOOTH: usize = 1;
pub(crate) const EIGHTTAP_SHARP: usize = 2;
pub(crate) const BILINEAR: usize = 3;
pub(crate) const SWITCHABLE: usize = 4;

/// `literal_to_type` for `raw_interpolation_filter` (§6.2.7).
pub(crate) const LITERAL_TO_TYPE: [usize; 4] =
    [EIGHTTAP_SMOOTH, EIGHTTAP, EIGHTTAP_SHARP, BILINEAR];

// Reference modes (§7.3.6).
pub(crate) const SINGLE_REFERENCE: usize = 0;
pub(crate) const COMPOUND_REFERENCE: usize = 1;
pub(crate) const REFERENCE_MODE_SELECT: usize = 2;

// Segmentation feature levels (§6.2.11/§7.2.10).
pub(crate) const SEG_LVL_ALT_Q: usize = 0;
pub(crate) const SEG_LVL_ALT_L: usize = 1;
pub(crate) const SEG_LVL_REF_FRAME: usize = 2;
pub(crate) const SEG_LVL_SKIP: usize = 3;
pub(crate) const SEG_LVL_MAX: usize = 4;
pub(crate) const MAX_SEGMENTS: usize = 8;
pub(crate) const SEGMENT_FEATURE_BITS: [u32; 4] = [8, 6, 2, 0];
pub(crate) const SEGMENT_FEATURE_SIGNED: [bool; 4] = [true, true, false, false];

// Coefficient tokens (§7.4.16).
pub(crate) const ZERO_TOKEN: usize = 0;
pub(crate) const DCT_VAL_CATEGORY6: usize = 10;

/// `extra_bits`[token] = {cat, numExtra, `coef_base`} (§6.4.26).
pub(crate) const EXTRA_BITS: [[u32; 3]; 11] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 2],
    [0, 0, 3],
    [0, 0, 4],
    [1, 1, 5],
    [2, 2, 7],
    [3, 3, 11],
    [4, 4, 19],
    [5, 5, 35],
    [6, 14, 67],
];

/// `cat_probs`[cat][e] for coefficient LSB refinement (§6.4.26); rows padded
/// with 0 beyond their defined length (never read past numExtra).
pub(crate) const CAT_PROBS: [[u32; 14]; 7] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [159, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [165, 145, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [173, 148, 140, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [176, 155, 140, 135, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [180, 157, 141, 134, 130, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [
        254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129,
    ],
];

pub(crate) const ENERGY_CLASS: [usize; 12] = [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5];

// --- Decode trees (spec §9.3.1). Negative entries are leaves (value = -entry
// with the sign convention that tree decoding returns -n at a leaf).

pub(crate) const PARTITION_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];
pub(crate) const INTRA_MODE_TREE: [i32; 18] = [
    0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7,
];
pub(crate) const SEGMENT_TREE: [i32; 14] = [2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7];
pub(crate) const TX_SIZE_32_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];
pub(crate) const TX_SIZE_16_TREE: [i32; 4] = [0, 2, -1, -2];
pub(crate) const TX_SIZE_8_TREE: [i32; 2] = [0, -1];
// inter_mode leaves are (y_mode - NEARESTMV): ZERO=2, NEAREST=0, NEAR=1, NEW=3.
pub(crate) const INTER_MODE_TREE: [i32; 6] = [-2, 2, 0, 4, -1, -3];
pub(crate) const INTERP_FILTER_TREE: [i32; 4] = [0, 2, -1, -2];
pub(crate) const MV_JOINT_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];
pub(crate) const MV_CLASS_TREE: [i32; 20] = [
    0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10,
];
pub(crate) const MV_FR_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];
pub(crate) const TOKEN_TREE: [i32; 20] = [
    0, 2, -1, 4, 6, 10, -2, 8, -3, -4, 12, 14, -5, -6, 16, 18, -7, -8, -9, -10,
];

// MV-prediction tables (spec §6.5.1).
/// `mv_ref_blocks`[bsize][neighbour] = (dRow, dCol) in 8x8 units.
pub(crate) const MV_REF_BLOCKS: [[[i32; 2]; 8]; 13] = [
    [
        [-1, 0],
        [0, -1],
        [-1, -1],
        [-2, 0],
        [0, -2],
        [-2, -1],
        [-1, -2],
        [-2, -2],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, -1],
        [-2, 0],
        [0, -2],
        [-2, -1],
        [-1, -2],
        [-2, -2],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, -1],
        [-2, 0],
        [0, -2],
        [-2, -1],
        [-1, -2],
        [-2, -2],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, -1],
        [-2, 0],
        [0, -2],
        [-2, -1],
        [-1, -2],
        [-2, -2],
    ],
    [
        [0, -1],
        [-1, 0],
        [1, -1],
        [-1, -1],
        [0, -2],
        [-2, 0],
        [-2, -1],
        [-1, -2],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, 1],
        [-1, -1],
        [-2, 0],
        [0, -2],
        [-1, -2],
        [-2, -1],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, 1],
        [1, -1],
        [-1, -1],
        [-3, 0],
        [0, -3],
        [-3, -3],
    ],
    [
        [0, -1],
        [-1, 0],
        [2, -1],
        [-1, -1],
        [-1, 1],
        [0, -3],
        [-3, 0],
        [-3, -3],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, 2],
        [-1, -1],
        [1, -1],
        [-3, 0],
        [0, -3],
        [-3, -3],
    ],
    [
        [-1, 1],
        [1, -1],
        [-1, 2],
        [2, -1],
        [-1, -1],
        [-3, 0],
        [0, -3],
        [-3, -3],
    ],
    [
        [0, -1],
        [-1, 0],
        [4, -1],
        [-1, 2],
        [-1, -1],
        [0, -3],
        [-3, 0],
        [2, -1],
    ],
    [
        [-1, 0],
        [0, -1],
        [-1, 4],
        [2, -1],
        [-1, -1],
        [-3, 0],
        [0, -3],
        [-1, 2],
    ],
    [
        [-1, 3],
        [3, -1],
        [-1, 4],
        [4, -1],
        [-1, -1],
        [-1, 0],
        [0, -1],
        [-1, 6],
    ],
];

pub(crate) const MODE_2_COUNTER: [u32; 14] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 3, 1];

/// `counter_to_context` (spec §6.5.1): sums are in 0..=18. Values are the
/// spec constant values (`BOTH_ZERO=0`, `ZERO_PLUS_PREDICTED=1`,
/// `BOTH_PREDICTED=2`, `NEW_PLUS_NON_INTRA=3`, `BOTH_NEW=4`,
/// `INTRA_PLUS_NON_INTRA=5`, `BOTH_INTRA=6`); `INVALID_CASE` (=9, unreachable
/// for conforming streams) maps to 0 as a safe fallback.
pub(crate) const COUNTER_TO_CONTEXT: [usize; 19] = [
    2, // BOTH_PREDICTED
    3, // NEW_PLUS_NON_INTRA
    4, // BOTH_NEW
    1, // ZERO_PLUS_PREDICTED
    3, // NEW_PLUS_NON_INTRA
    0, // INVALID_CASE (unreachable)
    0, // BOTH_ZERO
    0, 0, // INVALID_CASE
    5, // INTRA_PLUS_NON_INTRA
    5, // INTRA_PLUS_NON_INTRA
    0, // INVALID_CASE
    5, // INTRA_PLUS_NON_INTRA
    0, 0, 0, 0, 0, // INVALID_CASE
    6, // BOTH_INTRA
];

pub(crate) const IDX_N_COLUMN_TO_SUBBLOCK: [[usize; 2]; 4] = [[1, 2], [1, 3], [3, 2], [3, 3]];

// Misc spec constants.
pub(crate) const MI_SIZE: i32 = 8;
pub(crate) const INTERP_EXTEND: i32 = 4;
pub(crate) const SUBPEL_BITS: i32 = 4;
pub(crate) const SUBPEL_SHIFTS: i32 = 16;
pub(crate) const SUBPEL_MASK: i32 = 15;
pub(crate) const REF_SCALE_SHIFT: i32 = 14;
pub(crate) const MV_BORDER: i32 = 128;
pub(crate) const BORDERINPIXELS: i32 = 160;
pub(crate) const COMPANDED_MVREF_THRESH: i32 = 8;
pub(crate) const MAX_LOOP_FILTER: i32 = 63;
pub(crate) const COUNT_SAT: i32 = 20;
pub(crate) const MAX_UPDATE_FACTOR: i32 = 128;
pub(crate) const COEF_COUNT_SAT: i32 = 24;
