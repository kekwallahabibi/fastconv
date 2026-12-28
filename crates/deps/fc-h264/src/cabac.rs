//! CABAC engine and slice decoding (spec §9.3.4, §9.3.3).
//!
//! Arithmetic decoding uses the spec's range/low-state formulation:
//! `range` stays in [128, 255] after renormalisation (510 at init) and
//! `low` holds the next 10 code bits, so interval sizes are compared
//! scaled by two.

use crate::DecodeError;
use crate::cavlc_dec::Partition;
use crate::mb::{List, MbState, SliceCtx, SliceKind, pred_motion};
use crate::params::{PicParams, ScalingLists, SeqParams};
use crate::pic::Picture;
use crate::tables::{
    CABAC_INIT_I1024, CABAC_INIT_PB01024, CABAC_INIT_PB11024, CABAC_INIT_PB21024,
    CABAC_LAST_COEFF_OFF8, CABAC_LPS_RANGE, CABAC_NEXT_STATE, ZIGZAG4, ZIGZAG8_FRAME,
};

type Res<T> = Result<T, DecodeError>;

const SIG_OFF_8X8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];

/// CABAC context state: 1024 contexts mirroring the published layout
/// (spec contexts 0..460 plus the extended slots used for 8x8 luma).
/// Arithmetic follows the reference 16-bit formulation: `range` stays in
/// [256, 510] after renormalisation and `low` carries lookahead bits.
#[derive(Debug, Clone)]
pub(crate) struct CabacState {
    ctx: [u8; 1024],
    range: u32,
    low: u32,
    /// Index of the next byte to fetch into `low`.
    bytestream: usize,
    /// Valid stream bits currently held in `low` (PCM alignment bookkeeping).
    bits_in_low: u32,
    start_byte: usize,
}

impl CabacState {
    pub(crate) fn new(kind: SliceKind, cabac_init_idc: u32, qp: i32) -> Self {
        let table: &[i8; 2048] = match kind {
            SliceKind::I | SliceKind::Si => &CABAC_INIT_I1024,
            _ => match cabac_init_idc {
                0 => &CABAC_INIT_PB01024,
                1 => &CABAC_INIT_PB11024,
                _ => &CABAC_INIT_PB21024,
            },
        };
        let mut ctx = [0_u8; 1024];
        let qp = qp.clamp(0, 51);
        for i in 0..1024 {
            let m = i32::from(table[i * 2]);
            let nu = i32::from(table[i * 2 + 1]);
            // Reference init mapping (pre2 = 2*pre-127, fold sign, clamp):
            // yields the state numbering used by the transition table.
            let mut pre = 2 * (((m * qp) >> 4) + nu) - 127;
            if pre < 0 {
                pre = !pre;
            }
            if pre > 124 {
                pre = 124 + (pre & 1);
            }
            ctx[i] = u8::try_from(pre).unwrap_or(0);
        }
        Self {
            ctx,
            range: 510,
            low: 0,
            bytestream: 0,
            bits_in_low: 0,
            start_byte: 0,
        }
    }

    fn refill(&mut self, data: &[u8]) {
        let b0 = u32::from(data.get(self.bytestream).copied().unwrap_or(0));
        let b1 = u32::from(data.get(self.bytestream + 1).copied().unwrap_or(0));
        self.low = self
            .low
            .wrapping_add((b0 << 9) + (b1 << 1))
            .wrapping_sub(0xFFFF);
        self.bytestream += 2;
        self.bits_in_low += 16;
    }

    fn refill2(&mut self, data: &[u8]) {
        // Insertion point below the lowest set bit (reference formulation).
        let x = self.low ^ self.low.wrapping_sub(1);
        // NORM_SHIFT has 512 entries; indexing the concatenated tables
        // past 512 yields range bytes (up to 240) and a negative shift.
        let idx = ((x >> 15) as usize).min(crate::tables::CABAC_NORM_SHIFT.len() - 1);
        let i = 7_i32 - i32::from(crate::tables::CABAC_NORM_SHIFT[idx]);
        let b0 = i32::from(data.get(self.bytestream).copied().unwrap_or(0));
        let b1 = i32::from(data.get(self.bytestream + 1).copied().unwrap_or(0));
        let add = (-0xFFFF_i32).wrapping_add((b0 << 9) + (b1 << 1));
        self.low = self.low.wrapping_add((add << i).cast_unsigned());
        self.bytestream += 2;
        self.bits_in_low += 16;
    }

    /// (Re)initialise the arithmetic decoder at a byte offset in `data`.
    pub(crate) fn init(&mut self, data: &[u8], start_byte: usize) {
        self.start_byte = start_byte;
        self.range = 510;
        let b0 = u32::from(data.get(start_byte).copied().unwrap_or(0));
        let b1 = u32::from(data.get(start_byte.saturating_add(1)).copied().unwrap_or(0));
        // Even-alignment branch of the reference init (decisions are
        // alignment-invariant; the marker bit sits below the valid bits).
        self.low = (b0 << 18) + (b1 << 10) + (1 << 9);
        self.bytestream = start_byte + 2;
        self.bits_in_low = 16;
    }

    /// Byte offset of the next unread stream byte (for PCM alignment).
    pub(crate) fn pcm_byte_offset(&self) -> usize {
        let fetched = u32::try_from(self.bytestream - self.start_byte).unwrap_or(0) * 8;
        let consumed = fetched.saturating_sub(self.bits_in_low);
        self.start_byte + (consumed.div_ceil(8) as usize)
    }

    fn renorm_once(&mut self, data: &[u8]) {
        let shift = ((self.range.wrapping_sub(0x100)) >> 31) & 1;
        self.range <<= shift;
        self.low <<= shift;
        self.bits_in_low = self.bits_in_low.saturating_sub(shift);
        if self.low.trailing_zeros() >= 16 {
            self.refill2(data);
        }
    }

    /// Decode one bin with context `ctx_idx`; returns the bin value.
    pub(crate) fn decode(&mut self, data: &[u8], ctx_idx: usize) -> u32 {
        let s = i32::from(self.ctx[ctx_idx]);
        let range_lps = i32::from(
            CABAC_LPS_RANGE[2 * (self.range & 0xC0) as usize + (s).cast_unsigned() as usize],
        );
        self.range -= range_lps.cast_unsigned();
        let lps_mask = ((self.range << 17).cast_signed() - self.low.cast_signed()) >> 31;
        self.low = self
            .low
            .wrapping_sub(((self.range << 17).cast_signed() & lps_mask).cast_unsigned());
        self.range = (self.range.cast_signed()
            + ((range_lps - self.range.cast_signed()) & lps_mask))
            .cast_unsigned();
        let s2 = s ^ lps_mask;
        self.ctx[ctx_idx] = CABAC_NEXT_STATE[(128 + s2).cast_unsigned() as usize];
        let bit = (s2 & 1).cast_unsigned();
        let shift = u32::from(crate::tables::CABAC_NORM_SHIFT[self.range as usize]);
        self.range <<= shift;
        self.low <<= shift;
        self.bits_in_low = self.bits_in_low.saturating_sub(shift);
        if self.low.trailing_zeros() >= 16 {
            self.refill2(data);
        }
        bit
    }

    /// Decode one bypass bin.
    pub(crate) fn bypass(&mut self, data: &[u8]) -> u32 {
        self.low = self.low.wrapping_add(self.low);
        self.bits_in_low = self.bits_in_low.saturating_sub(1);
        if self.low.trailing_zeros() >= 16 {
            self.refill(data);
        }
        let range = self.range << 17;

        if self.low < range {
            0
        } else {
            self.low -= range;
            1
        }
    }

    /// Decode a bypass sign for an absolute value (bit 1 → negative).
    pub(crate) fn bypass_sign(&mut self, data: &[u8], abs_val: i32) -> i32 {
        self.low = self.low.wrapping_add(self.low);
        self.bits_in_low = self.bits_in_low.saturating_sub(1);
        if self.low.trailing_zeros() >= 16 {
            self.refill(data);
        }
        let range = (self.range << 17).cast_signed();
        self.low = self.low.wrapping_sub(range.cast_unsigned());
        let mask = self.low.cast_signed() >> 31;
        self.low = self.low.wrapping_add((range & mask).cast_unsigned());
        // Reference form passes negated magnitude so bit 0 → positive.

        ((-abs_val) ^ mask) - mask
    }

    /// Decode the terminating bin (`end_of_slice_flag`).
    pub(crate) fn terminate(&mut self, data: &[u8]) -> u32 {
        self.range = self.range.saturating_sub(2);
        if self.low < (self.range << 17) {
            self.renorm_once(data);
            0
        } else {
            1
        }
    }
}

// ---------------------------------------------------------------------------
// CABAC macroblock decoding.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MbShape {
    IntraNxN,
    Intra16,
    Pcm,
    Inter16,
    Inter16x8,
    Inter8x16,
    Inter8x8,
    Direct,
}

pub(crate) struct CabacSliceState {
    pub qscale: i32,
    pub last_qscale_diff: i32,
}

impl CabacSliceState {
    pub(crate) fn new(slice_qp: i32) -> Self {
        Self {
            qscale: slice_qp,
            last_qscale_diff: 0,
        }
    }
}

const SIG_BASE: [usize; 6] = [105, 120, 134, 149, 152, 402];
const LAST_BASE: [usize; 6] = [166, 181, 195, 210, 213, 417];
const ABS_BASE: [usize; 6] = [227, 237, 247, 257, 266, 426];
const CBF_BASE: [usize; 6] = [85, 89, 93, 97, 101, 1012];
const LEVEL1_CTX: [usize; 8] = [1, 2, 3, 4, 0, 0, 0, 0];
const GT1_CTX: [usize; 8] = [5, 5, 5, 5, 6, 7, 8, 9];
const LEVEL_TRANS1: [usize; 8] = [1, 2, 3, 3, 4, 5, 6, 7];
const LEVEL_TRANS_GT1: [usize; 8] = [4, 4, 4, 4, 5, 6, 7, 7];

fn bin(cab: &mut CabacState, data: &[u8], ctx: usize) -> u32 {
    cab.decode(data, ctx)
}

fn neighbour_is_direct(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32) -> bool {
    match st.mb_available(mb_x, mb_y, slice_id) {
        Some(idx) => st.mb_direct[idx] || st.mb_skipped[idx],
        None => true,
    }
}

fn neighbour_is_skip(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32) -> bool {
    match st.mb_available(mb_x, mb_y, slice_id) {
        Some(idx) => st.mb_skipped[idx],
        None => true,
    }
}

/// Decode CABAC intra `mb_type`; returns the CAVLC-style `mb_type` value
/// (0 = `I_NxN`, 1..=24 = `I_16x16`, 25 = `I_PCM`).
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn decode_intra_mb_type_cabac(
    cab: &mut CabacState,
    data: &[u8],
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    ctx_base: usize,
    intra_slice: bool,
) -> u32 {
    let mut base = ctx_base;
    if intra_slice {
        let mut ctx = 0_usize;
        let is16 = |mx: i32, my: i32| -> bool {
            match st.mb_available(mx, my, slice_id) {
                // In I slices, I_NxN is stored as mb_type 0; I_16x16 and
                // I_PCM are stored nonzero (condTermFlag is 1 for both).
                Some(idx) => st.mb_type[idx] != 0,
                None => false,
            }
        };
        if is16(mb_x - 1, mb_y) {
            ctx += 1;
        }
        if is16(mb_x, mb_y - 1) {
            ctx += 1;
        }
        if bin(cab, data, base + ctx) == 0 {
            return 0;
        }
        base += 2;
    } else if bin(cab, data, base) == 0 {
        return 0;
    }
    if cab.terminate(data) == 1 {
        return 25;
    }
    let mut mb_type: u32 = 1;
    let cbp_luma_nz = bin(cab, data, base + 1);
    mb_type += 12 * cbp_luma_nz;
    if bin(cab, data, base + 2) == 1 {
        mb_type += 4 + 4 * bin(cab, data, base + 2 + usize::from(intra_slice));
    }
    mb_type += 2 * bin(cab, data, base + 3 + usize::from(intra_slice));
    mb_type += bin(cab, data, base + 3 + 2 * usize::from(intra_slice));
    mb_type
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn decode_ref_cabac(
    cab: &mut CabacState,
    data: &[u8],
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    list: List,
    is_b: bool,
) -> Res<i32> {
    let get_ref = |gx: i32, gy: i32, st: &MbState| -> i32 {
        let Some(mb_idx) = st.mb_index(gx.div_euclid(4), gy.div_euclid(4)) else {
            return -1;
        };
        if st.mb_slice[mb_idx] != slice_id {
            return -1;
        }
        // Direct/skipped neighbours contribute no ref>0 term to the
        // ref_idx ctxInc (whole-MB direct/skip and per-block direct
        // sub-partitions alike; their derived refIdx values must not
        // leak into later partitions' contexts).
        if is_b && (st.mb_direct[mb_idx] || st.mb_skipped[mb_idx]) {
            return -1;
        }
        let Some(idx) = st.block4_index(gx, gy) else {
            return -1;
        };
        if is_b && st.direct4[idx] {
            return -1;
        }
        let r = match list {
            List::L0 => st.ref_l0[idx],
            List::L1 => st.ref_l1[idx],
        };
        i32::from(r)
    };
    let ref_left = get_ref(mb_x * 4 + bx - 1, mb_y * 4 + by, st);
    let ref_top = get_ref(mb_x * 4 + bx, mb_y * 4 + by - 1, st);
    let mut ctx_idx = 0_usize;
    if ref_left > 0 {
        ctx_idx += 1;
    }
    if ref_top > 0 {
        ctx_idx += 2;
    }
    let mut reference = 0_i32;
    loop {
        if bin(cab, data, 54 + ctx_idx) == 0 {
            break;
        }
        reference += 1;
        ctx_idx = (ctx_idx >> 2) + 4;
        if reference >= 32 {
            return Err(DecodeError::Invalid("ref idx"));
        }
    }
    Ok(reference)
}

fn decode_mvd_cabac(
    cab: &mut CabacState,
    data: &[u8],
    ctxbase: usize,
    amvd: i32,
) -> Res<(i32, u16)> {
    let ctx_inc = usize::from(amvd > 2) + usize::from(amvd > 32);
    if bin(cab, data, ctxbase + ctx_inc) == 0 {
        return Ok((0, 0));
    }
    let mut mvd: i32 = 1;
    let mut ctxb = ctxbase + 3;
    while mvd < 9 {
        if bin(cab, data, ctxb) == 0 {
            break;
        }
        if mvd < 4 {
            ctxb += 1;
        }
        mvd += 1;
    }
    let abs_mvd = if mvd >= 9 {
        let mut k: u32 = 3;
        let mut v = mvd;
        loop {
            if cab.bypass(data) == 0 {
                break;
            }
            v = v.saturating_add(1_i32 << k.min(30));
            k += 1;
            if k > 24 {
                return Err(DecodeError::Invalid("mvd overflow"));
            }
        }
        while k > 0 {
            k -= 1;
            v += cab.bypass(data).cast_signed() << k;
        }
        v
    } else {
        mvd
    };
    let signed = if abs_mvd == 0 {
        0
    } else {
        cab.bypass_sign(data, abs_mvd)
    };
    let stored = u16::try_from(abs_mvd.min(70)).unwrap_or(70);
    Ok((signed, stored))
}

/// Decode one CABAC residual block into raster levels.
#[allow(clippy::too_many_arguments)]
fn decode_residual_block_cabac(
    cab: &mut CabacState,
    data: &[u8],
    cat: usize,
    max_coeff: usize,
    scan: &[u8],
    cbf_ctx: usize,
) -> Res<([i32; 64], u16)> {
    let mut levels = [0_i32; 64];
    // ctxBlockCat 5 (8x8 luma) has no coded_block_flag bin: presence comes
    // from the CBP luma bit for the 8x8 quadrant (spec Table 9-34 note).
    if cat != 5 && bin(cab, data, cbf_ctx) == 0 {
        return Ok((levels, 0));
    }
    // Significance + last flags.
    let mut indices: Vec<usize> = Vec::new();
    let mut found_last = false;
    for pos in 0..(max_coeff - 1) {
        let (sig_ctx, last_ctx) = if cat == 5 {
            (
                SIG_BASE[cat] + usize::from(SIG_OFF_8X8[pos]),
                LAST_BASE[cat] + usize::from(CABAC_LAST_COEFF_OFF8[pos]),
            )
        } else {
            (SIG_BASE[cat] + pos, LAST_BASE[cat] + pos)
        };
        if bin(cab, data, sig_ctx) == 1 {
            indices.push(pos);
            if bin(cab, data, last_ctx) == 1 {
                found_last = true;
                break;
            }
        }
    }
    if !found_last {
        indices.push(max_coeff - 1);
    }
    let total = u16::try_from(indices.len()).unwrap_or(u16::MAX);
    // Levels in reverse scan order.
    let mut node_ctx: usize = 0;
    for &pos in indices.iter().rev() {
        let ctx1 = ABS_BASE[cat] + LEVEL1_CTX[node_ctx];
        let level = if bin(cab, data, ctx1) == 0 {
            node_ctx = LEVEL_TRANS1[node_ctx];
            cab.bypass_sign(data, 1)
        } else {
            let ctxgt = ABS_BASE[cat] + GT1_CTX[node_ctx];
            node_ctx = LEVEL_TRANS_GT1[node_ctx];
            let mut coeff_abs: i32 = 2;
            while coeff_abs < 15 && bin(cab, data, ctxgt) == 1 {
                coeff_abs += 1;
            }
            if coeff_abs >= 15 {
                let mut j: u32 = 0;
                while cab.bypass(data) == 1 {
                    j = j.saturating_add(1);
                    if j > 20 {
                        return Err(DecodeError::Invalid("coeff_abs escape"));
                    }
                }
                let mut v: i64 = 1;
                while j > 0 {
                    j -= 1;
                    v = (v << 1) | i64::from(cab.bypass(data));
                }
                let escaped = v + 14;
                coeff_abs =
                    i32::try_from(escaped).map_err(|_| DecodeError::Invalid("coeff_abs escape"))?;
            }
            cab.bypass_sign(data, coeff_abs)
        };
        levels[usize::from(scan[pos])] = level;
    }
    Ok((levels, total))
}

fn cbf_ctx_for(cat: usize, nza: bool, nzb: bool) -> usize {
    CBF_BASE[cat] + usize::from(nza) + 2 * usize::from(nzb)
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn set_partition_mv_ref(
    st: &mut MbState,
    mb_x: i32,
    mb_y: i32,
    part: &Partition,
    list: List,
    mv: (i32, i32),
    mvd_abs: (u16, u16),
    ref_idx: i32,
) {
    for yy in part.by..part.by + part.bh {
        for xx in part.bx..part.bx + part.bw {
            let idx = st.w4() * (mb_y * 4 + yy).cast_unsigned() as usize
                + (mb_x * 4 + xx).cast_unsigned() as usize;
            st.coded4[idx] = true;
            match list {
                List::L0 => {
                    st.mv_l0[idx] = mv;
                    st.mvd_abs_l0[idx] = mvd_abs;
                    st.ref_l0[idx] = i8::try_from(ref_idx).unwrap_or(-1);
                }
                List::L1 => {
                    st.coded4_l1[idx] = true;
                    st.mv_l1[idx] = mv;
                    st.mvd_abs_l1[idx] = mvd_abs;
                    st.ref_l1[idx] = i8::try_from(ref_idx).unwrap_or(-1);
                }
            }
        }
    }
}

fn set_partition_ref_only(
    st: &mut MbState,
    mb_x: i32,
    mb_y: i32,
    part: &Partition,
    list: List,
    ref_idx: i32,
) {
    for yy in part.by..part.by + part.bh {
        for xx in part.bx..part.bx + part.bw {
            let idx = st.w4() * (mb_y * 4 + yy).cast_unsigned() as usize
                + (mb_x * 4 + xx).cast_unsigned() as usize;
            match list {
                List::L0 => st.ref_l0[idx] = i8::try_from(ref_idx).unwrap_or(-1),
                List::L1 => st.ref_l1[idx] = i8::try_from(ref_idx).unwrap_or(-1),
            }
        }
    }
}

fn partition_groups_cabac(
    cab: &mut CabacState,
    data: &[u8],
    ctx: &SliceCtx,
    shape: MbShape,
    mb_type_val: u32,
    mb_x: i32,
    mb_y: i32,
) -> (Vec<Vec<Partition>>, Vec<MbShape>) {
    let mut groups = Vec::new();
    let mut sub_shapes = Vec::new();
    if shape == MbShape::Inter8x8 {
        for i in 0..4_i32 {
            let (px, py) = ((i % 2) * 2, (i / 2) * 2);
            if ctx.kind == SliceKind::B {
                let stype = decode_b_sub_type_value(cab, data);
                let shp = shape_of_b_sub(stype);
                sub_shapes.push(shp);
                groups.push(b_sub_partitions_full(stype, px, py));
            } else {
                let shp = decode_p_sub_type_cabac(cab, data);
                sub_shapes.push(shp);
                let mut parts = Vec::new();
                push_sub_p(&mut parts, shp, px, py, false);
                groups.push(parts);
            }
        }
        let _ = (mb_type_val, mb_x, mb_y);
        return (groups, sub_shapes);
    }
    (groups, sub_shapes)
}

fn decode_p_sub_type_cabac(cab: &mut CabacState, data: &[u8]) -> MbShape {
    if bin(cab, data, 21) == 1 {
        return MbShape::Inter16;
    }
    if bin(cab, data, 22) == 0 {
        return MbShape::Inter16x8;
    }
    if bin(cab, data, 23) == 1 {
        return MbShape::Inter8x16;
    }
    MbShape::Inter8x8
}

/// Returns B `sub_mb_type` value 0..=12 using the spec prefix code.
fn decode_b_sub_type_value(cab: &mut CabacState, data: &[u8]) -> u32 {
    if bin(cab, data, 36) == 0 {
        return 0;
    }
    if bin(cab, data, 37) == 0 {
        return 1 + bin(cab, data, 39);
    }
    let mut typ: u32 = 3;
    if bin(cab, data, 38) == 1 {
        if bin(cab, data, 39) == 1 {
            return 11 + bin(cab, data, 39);
        }
        typ += 4;
    }
    typ += 2 * bin(cab, data, 39);
    typ += bin(cab, data, 39);
    typ
}

fn b_sub_partitions_full(stype: u32, px: i32, py: i32) -> Vec<Partition> {
    let p = |bx: i32, by: i32, bw: i32, bh: i32, l0: bool, l1: bool, d: bool| Partition {
        bx,
        by,
        bw,
        bh,
        use_l0: l0,
        use_l1: l1,
        direct: d,
    };
    match stype {
        0 => vec![p(px, py, 2, 2, true, true, true)],
        1 => vec![p(px, py, 2, 2, true, false, false)],
        2 => vec![p(px, py, 2, 2, false, true, false)],
        3 => vec![p(px, py, 2, 2, true, true, false)],
        4 => vec![
            p(px, py, 2, 1, true, false, false),
            p(px, py + 1, 2, 1, true, false, false),
        ],
        5 => vec![
            p(px, py, 1, 2, true, false, false),
            p(px + 1, py, 1, 2, true, false, false),
        ],
        6 => vec![
            p(px, py, 2, 1, false, true, false),
            p(px, py + 1, 2, 1, false, true, false),
        ],
        7 => vec![
            p(px, py, 1, 2, false, true, false),
            p(px + 1, py, 1, 2, false, true, false),
        ],
        8 => vec![
            p(px, py, 2, 1, true, true, false),
            p(px, py + 1, 2, 1, true, true, false),
        ],
        9 => vec![
            p(px, py, 1, 2, true, true, false),
            p(px + 1, py, 1, 2, true, true, false),
        ],
        10 => vec![
            p(px, py, 1, 1, true, false, false),
            p(px + 1, py, 1, 1, true, false, false),
            p(px, py + 1, 1, 1, true, false, false),
            p(px + 1, py + 1, 1, 1, true, false, false),
        ],
        11 => vec![
            p(px, py, 1, 1, false, true, false),
            p(px + 1, py, 1, 1, false, true, false),
            p(px, py + 1, 1, 1, false, true, false),
            p(px + 1, py + 1, 1, 1, false, true, false),
        ],
        _ => vec![
            p(px, py, 1, 1, true, true, false),
            p(px + 1, py, 1, 1, true, true, false),
            p(px, py + 1, 1, 1, true, true, false),
            p(px + 1, py + 1, 1, 1, true, true, false),
        ],
    }
}

fn shape_of_b_sub(stype: u32) -> MbShape {
    match stype {
        0 => MbShape::Direct,
        1..=3 => MbShape::Inter16,
        4 | 6 | 8 => MbShape::Inter16x8,
        5 | 7 | 9 => MbShape::Inter8x16,
        _ => MbShape::Inter8x8,
    }
}

fn push_sub_p(out: &mut Vec<Partition>, shape: MbShape, px: i32, py: i32, is_b: bool) {
    let p = |bx: i32, by: i32, bw: i32, bh: i32| Partition {
        bx,
        by,
        bw,
        bh,
        use_l0: true,
        use_l1: is_b,
        direct: false,
    };
    match shape {
        MbShape::Inter16 => out.push(p(px, py, 2, 2)),
        MbShape::Inter16x8 => {
            out.push(p(px, py, 2, 1));
            out.push(p(px, py + 1, 2, 1));
        }
        MbShape::Inter8x16 => {
            out.push(p(px, py, 1, 2));
            out.push(p(px + 1, py, 1, 2));
        }
        MbShape::Inter8x8 => {
            for sy in 0..2 {
                for sx in 0..2 {
                    out.push(p(px + sx, py + sy, 1, 1));
                }
            }
        }
        _ => {}
    }
}

fn neighbour_cb(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32, is_intra: bool) -> u32 {
    match st.mb_available(mb_x, mb_y, slice_id) {
        Some(idx) => u32::from(st.cbp_luma[idx]) | (u32::from(st.cbp_chroma[idx]) << 4),
        // Unavailable neighbour: substitute all-coded pattern for context
        // derivation (spec §9.3.3.1).
        None => {
            if is_intra {
                0x7CF
            } else {
                0x00F
            }
        }
    }
}

fn neighbour_transform8(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32) -> usize {
    let mut n = 0_usize;
    if let Some(idx) = st.mb_available(mb_x - 1, mb_y, slice_id)
        && st.transform8[idx]
    {
        n += 1;
    }
    if let Some(idx) = st.mb_available(mb_x, mb_y - 1, slice_id)
        && st.transform8[idx]
    {
        n += 1;
    }
    n
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_slice_cabac(
    data: &[u8],
    cab: &mut CabacState,
    start_byte: usize,
    pic: &mut Picture,
    dpb: &[Picture],
    st: &mut MbState,
    ctx: &SliceCtx,
    sps: &SeqParams,
    pps: &PicParams,
    scaling: &ScalingLists,
    slice_id: u32,
    start_mb: usize,
    poc_curr: i32,
    coverage: &mut [bool],
) -> Res<usize> {
    cab.init(data, start_byte);
    let mb_w = st.mb_w;
    let mb_total = st.mb_w * st.mb_h;
    let mut state = CabacSliceState::new(ctx.qp);
    let mut mb_idx = start_mb;
    let mut terminated = false;
    while mb_idx < mb_total {
        // Refill zero-pads past EOF forever; without this guard a short
        // truncated slice decodes the whole picture size in garbage MBs.
        if mb_idx > start_mb && cab.bytestream > data.len().saturating_add(8) {
            return Err(DecodeError::Truncated);
        }
        let mb_x = i32::try_from(mb_idx % mb_w).unwrap_or(0);
        let mb_y = i32::try_from(mb_idx / mb_w).unwrap_or(0);
        // Reject already-covered macroblocks before reconstructing them
        // (same order as the CAVLC path).
        if coverage.get(mb_idx).copied().unwrap_or(true) {
            return Err(DecodeError::Invalid("overlapping slice macroblocks"));
        }
        decode_mb_cabac(
            &mut CabacWrap { cab, data },
            pic,
            dpb,
            st,
            ctx,
            sps,
            pps,
            scaling,
            &mut state,
            slice_id,
            mb_x,
            mb_y,
            poc_curr,
        )?;
        coverage[mb_idx] = true;
        st.fill_ref_pics(mb_x, mb_y, &ctx.refs0, &ctx.refs1);
        mb_idx += 1;
        if cab.terminate(data) == 1 {
            terminated = true;
            break;
        }
    }
    // Reaching the macroblock limit without end_of_slice_flag means the
    // slice tail is malformed/missing its terminator.
    if mb_idx >= mb_total && !terminated {
        return Err(DecodeError::Invalid("cabac end_of_slice"));
    }
    Ok(mb_idx)
}

struct CabacWrap<'a> {
    cab: &'a mut CabacState,
    data: &'a [u8],
}

impl CabacWrap<'_> {
    fn bin(&mut self, ctx: usize) -> u32 {
        self.cab.decode(self.data, ctx)
    }
}

fn nz4(st: &MbState, slice_id: u32, gx: i32, gy: i32, unavail_nz: bool) -> bool {
    // Unavailable neighbours count as non-zero (64) only for intra
    // macroblocks in CABAC; inter macroblocks treat them as zero.
    let Some(mb) = st.mb_index(gx.div_euclid(4), gy.div_euclid(4)) else {
        return unavail_nz;
    };
    if st.mb_slice[mb] != slice_id {
        return unavail_nz;
    }
    match st.block4_index(gx, gy) {
        Some(idx) => st.nz_luma4[idx] > 0,
        None => unavail_nz,
    }
}
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
fn decode_mb_cabac(
    w: &mut CabacWrap<'_>,
    pic: &mut Picture,
    dpb: &[Picture],
    st: &mut MbState,
    ctx: &SliceCtx,
    sps: &SeqParams,
    pps: &PicParams,
    scaling: &ScalingLists,
    state: &mut CabacSliceState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    poc_curr: i32,
) -> Res<()> {
    let data = w.data;
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    st.mb_slice[mb_idx] = slice_id;
    // Non-zero counts are per-picture: uncoded blocks count as 0.
    for by4 in 0..4_i32 {
        for bx4 in 0..4_i32 {
            if let Some(idx) = st.block4_index(mb_x * 4 + bx4, mb_y * 4 + by4) {
                st.nz_luma4[idx] = 0;
                // MV/ref fields are per-picture too (see cavlc_dec).
                st.mv_l0[idx] = (0, 0);
                st.ref_l0[idx] = -1;
                st.mv_l1[idx] = (0, 0);
                st.ref_l1[idx] = -1;
                st.mvd_abs_l0[idx] = (0, 0);
                st.mvd_abs_l1[idx] = (0, 0);
            }
        }
    }
    // Per-MB flags read by neighbour context derivations (see cavlc_dec).
    st.mb_skipped[mb_idx] = false;
    st.mb_direct[mb_idx] = false;
    st.intra16[mb_idx] = -1;
    for i in 0..16_usize {
        st.nz_luma_ac[mb_idx * 16 + i] = 0;
    }
    for i in 0..8_usize {
        st.nz_chroma_ac[mb_idx * 8 + i] = 0;
    }
    st.nz_luma_dc[mb_idx] = 0;
    st.nz_chroma_dc_u[mb_idx] = 0;
    st.nz_chroma_dc_v[mb_idx] = 0;
    // Skip flag.
    if ctx.kind != SliceKind::I {
        let mut sctx = 0_usize;
        if !neighbour_is_skip(st, slice_id, mb_x - 1, mb_y) {
            sctx += 1;
        }
        if !neighbour_is_skip(st, slice_id, mb_x, mb_y - 1) {
            sctx += 1;
        }
        if ctx.kind == SliceKind::B {
            sctx += 13;
        }
        if w.bin(11 + sctx) == 1 {
            let qp_skip = state.qscale;
            let qp_chroma_b_skip = crate::mb::chroma_qp(qp_skip, pps.chroma_qp_offset);
            let qp_second_skip = crate::mb::chroma_qp(qp_skip, pps.second_chroma_qp_offset);
            crate::cavlc_dec::decode_skip_mb(
                pic,
                st,
                ctx,
                dpb,
                pps,
                scaling,
                slice_id,
                mb_x,
                mb_y,
                poc_curr,
                qp_skip,
                qp_chroma_b_skip,
                qp_second_skip,
            );
            st.mb_skipped[mb_idx] = true;
            state.last_qscale_diff = 0;
            return Ok(());
        }
    }
    // mb_type.
    let shape: MbShape;
    let mut partitions: Vec<Partition> = Vec::new();
    let mut intra16_mode: i32 = -1;
    let mut cbp_from_type: u8 = 0;
    let mut is_intra = false;
    let mb_type_val: u32;
    match ctx.kind {
        SliceKind::I | SliceKind::Si => {
            let mt = decode_intra_mb_type_cabac(w.cab, data, st, slice_id, mb_x, mb_y, 3, true);
            mb_type_val = mt;
            apply_intra_type(mt, &mut intra16_mode, &mut cbp_from_type);
            shape = intra_shape(mt);
            is_intra = true;
        }
        SliceKind::P | SliceKind::Sp => {
            if w.bin(14) == 0 {
                let mt = if w.bin(15) == 0 {
                    3 * w.bin(16)
                } else {
                    2 - w.bin(17)
                };
                mb_type_val = mt;
                shape = match mt {
                    0 => MbShape::Inter16,
                    1 => MbShape::Inter16x8,
                    2 => MbShape::Inter8x16,
                    _ => MbShape::Inter8x8,
                };
                partitions = inter_partitions(shape, mb_type_val);
            } else {
                let mt =
                    decode_intra_mb_type_cabac(w.cab, data, st, slice_id, mb_x, mb_y, 17, false);
                mb_type_val = mt;
                apply_intra_type(mt, &mut intra16_mode, &mut cbp_from_type);
                shape = intra_shape(mt);
                is_intra = true;
            }
        }
        SliceKind::B => {
            let mut dctx = 0_usize;
            if !neighbour_is_direct(st, slice_id, mb_x - 1, mb_y) {
                dctx += 1;
            }
            if !neighbour_is_direct(st, slice_id, mb_x, mb_y - 1) {
                dctx += 1;
            }
            if w.bin(27 + dctx) == 0 {
                shape = MbShape::Direct;
                mb_type_val = 0;
                partitions.push(Partition {
                    bx: 0,
                    by: 0,
                    bw: 4,
                    bh: 4,
                    use_l0: true,
                    use_l1: true,
                    direct: true,
                });
            } else if w.bin(30) == 0 {
                let mt = 1 + w.bin(32);
                mb_type_val = mt;
                shape = MbShape::Inter16;
                partitions = inter_partitions(shape, mt);
            } else {
                let bits = (w.bin(31) << 3) | (w.bin(32) << 2) | (w.bin(32) << 1) | w.bin(32);
                if bits < 8 {
                    mb_type_val = bits + 3;
                    shape = b_shape_of(mb_type_val);
                    partitions = b_partitions_of(mb_type_val);
                } else if bits == 13 {
                    let mt = decode_intra_mb_type_cabac(
                        w.cab, data, st, slice_id, mb_x, mb_y, 32, false,
                    );
                    mb_type_val = mt;
                    apply_intra_type(mt, &mut intra16_mode, &mut cbp_from_type);
                    shape = intra_shape(mt);
                    is_intra = true;
                } else if bits == 14 {
                    mb_type_val = 11;
                    shape = MbShape::Inter8x16;
                    partitions = b_partitions_of(11);
                } else if bits == 15 {
                    mb_type_val = 22;
                    shape = MbShape::Inter8x8;
                } else {
                    let bits2 = (bits << 1) | w.bin(32);
                    mb_type_val = bits2 - 4;
                    shape = b_shape_of(mb_type_val);
                    partitions = b_partitions_of(mb_type_val);
                }
            }
        }
    }
    st.mb_is_intra[mb_idx] = is_intra;
    st.mb_intra4x4[mb_idx] = shape == MbShape::IntraNxN;
    st.mb_type[mb_idx] = u16::try_from(mb_type_val).unwrap_or(0);
    if shape == MbShape::Pcm {
        // PCM samples follow flush in the byte stream.
        let start = w.cab.pcm_byte_offset();
        let oy = (mb_y).cast_unsigned() as usize * 16;
        let ox = (mb_x).cast_unsigned() as usize * 16;
        let mut pos = start;
        for y in 0..16_usize {
            for x in 0..16_usize {
                pic.y[(oy + y) * pic.stride + ox + x] =
                    *data.get(pos).ok_or(DecodeError::Truncated)?;
                pos += 1;
            }
        }
        for y in 0..8_usize {
            for x in 0..8_usize {
                pic.u[((mb_y).cast_unsigned() as usize * 8 + y) * pic.stride_c
                    + (mb_x).cast_unsigned() as usize * 8
                    + x] = *data.get(pos).ok_or(DecodeError::Truncated)?;
                pos += 1;
            }
        }
        for y in 0..8_usize {
            for x in 0..8_usize {
                pic.v[((mb_y).cast_unsigned() as usize * 8 + y) * pic.stride_c
                    + (mb_x).cast_unsigned() as usize * 8
                    + x] = *data.get(pos).ok_or(DecodeError::Truncated)?;
                pos += 1;
            }
        }
        // Reinitialise CABAC after PCM bytes (per spec flush/align).
        w.cab.init(data, pos);
        // I_PCM state (spec §7.4.5): QPY = 0 and full non-zero counts/CBP
        // for neighbour derivation.
        st.mb_qp[mb_idx] = 0;
        st.chroma_mode[mb_idx] = 0;
        // Running QP predictor preserved across I_PCM (see CAVLC path).
        let w4v = st.w4();
        for i in 0..16 {
            st.nz_luma4[((mb_y).cast_unsigned() as usize * 4 + i / 4) * w4v
                + ((mb_x).cast_unsigned() as usize * 4 + i % 4)] = 16;
        }
        st.nz_luma_dc[mb_idx] = 16;
        st.nz_chroma_dc_u[mb_idx] = 4;
        st.nz_chroma_dc_v[mb_idx] = 4;
        for i in 0..8 {
            st.nz_chroma_ac[mb_idx * 8 + i] = 16;
        }
        st.cbp_luma[mb_idx] = 15;
        st.cbp_chroma[mb_idx] = 2;
        st.mb_skipped[mb_idx] = false;
        state.last_qscale_diff = 0;
        st.mark_mb_coded(mb_x, mb_y);
        return Ok(());
    }
    let mut transform8_mb = false;
    let mut transform8_allowed = pps.transform_8x8;
    if shape == MbShape::IntraNxN {
        if pps.transform_8x8 {
            transform8_mb = w.bin(399 + neighbour_transform8(st, slice_id, mb_x, mb_y)) == 1;
        }
        if transform8_mb {
            for qy in 0..2_i32 {
                for qx in 0..2_i32 {
                    let pred = crate::cavlc_dec::most_probable_intra_mode(
                        st,
                        slice_id,
                        mb_x,
                        mb_y,
                        qx * 2,
                        qy * 2,
                        pps.constrained_intra_pred,
                    );
                    let mode = decode_intra4_mode_cabac(w, pred);
                    for sub_y in 0..2 {
                        for sub_x in 0..2 {
                            let idx = st
                                .block4_index(mb_x * 4 + qx * 2 + sub_x, mb_y * 4 + qy * 2 + sub_y)
                                .unwrap_or(0);
                            st.intra4[idx] = i8::try_from(mode).unwrap_or(-1);
                        }
                    }
                }
            }
        } else {
            for &(bx, by) in &crate::mb::BLOCK4_ORDER {
                let pred = crate::cavlc_dec::most_probable_intra_mode(
                    st,
                    slice_id,
                    mb_x,
                    mb_y,
                    bx,
                    by,
                    pps.constrained_intra_pred,
                );
                let mode = decode_intra4_mode_cabac(w, pred);
                let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
                st.intra4[idx] = i8::try_from(mode).unwrap_or(-1);
            }
        }
    }
    if shape == MbShape::Intra16 {
        st.intra16[mb_idx] = i8::try_from(intra16_mode).unwrap_or(-1);
    }
    if is_intra {
        let cmode = decode_chroma_mode_cabac(w, st, slice_id, mb_x, mb_y);
        st.chroma_mode[mb_idx] = i8::try_from(cmode).unwrap_or(-1);
    }
    // Inter syntax.
    if !is_intra && shape != MbShape::Direct {
        let (groups, sub_shapes) = if shape == MbShape::Inter8x8 {
            partition_groups_cabac(w.cab, data, ctx, shape, mb_type_val, mb_x, mb_y)
        } else {
            (partitions.iter().map(|p| vec![*p]).collect(), Vec::new())
        };
        if shape == MbShape::Inter8x8 {
            transform8_allowed = pps.transform_8x8
                && if sps.direct_8x8_inference {
                    !sub_shapes.iter().any(|sh| {
                        matches!(
                            sh,
                            MbShape::Inter16x8 | MbShape::Inter8x16 | MbShape::Inter8x8
                        )
                    })
                } else {
                    !sub_shapes.iter().any(|sh| {
                        matches!(
                            sh,
                            MbShape::Direct
                                | MbShape::Inter16x8
                                | MbShape::Inter8x16
                                | MbShape::Inter8x8
                        )
                    })
                };
            // Direct sub-partitions first (no syntax).
            for g in &groups {
                for part in g {
                    if part.direct {
                        decode_direct_partition_cabac(
                            st, ctx, dpb, slice_id, mb_x, mb_y, part, poc_curr,
                        );
                    }
                }
            }
        }
        // Refs.
        for list in [List::L0, List::L1] {
            let count = match list {
                List::L0 => ctx.num_ref_l0,
                List::L1 => ctx.num_ref_l1,
            };
            if list == List::L1 && ctx.kind != SliceKind::B {
                continue;
            }
            // Group-wise ref reading (once per group).
            for g in &groups {
                let uses = g.iter().any(|p| {
                    !p.direct
                        && (match list {
                            List::L0 => p.use_l0,
                            List::L1 => p.use_l1,
                        })
                });
                if !uses {
                    continue;
                }
                let ridx = if count > 1 {
                    decode_ref_cabac(
                        w.cab,
                        data,
                        st,
                        slice_id,
                        mb_x,
                        mb_y,
                        g[0].bx,
                        g[0].by,
                        list,
                        ctx.kind == SliceKind::B,
                    )?
                } else {
                    0
                };
                if u32::try_from(ridx).map_or(true, |v| v >= count) && count > 0 {
                    return Err(DecodeError::Invalid("ref idx"));
                }
                for part in g {
                    if !part.direct
                        && (match list {
                            List::L0 => part.use_l0,
                            List::L1 => part.use_l1,
                        })
                    {
                        set_partition_ref_only(st, mb_x, mb_y, part, list, ridx);
                    }
                }
            }
        }
        // MVDs.
        for list in [List::L0, List::L1] {
            if list == List::L1 && ctx.kind != SliceKind::B {
                continue;
            }
            for g in &groups {
                // This group's blocks become positionally coded at its
                // turn for the current list only: MVP availability
                // (C-to-D substitution, B/C copy-from-A) follows
                // partition order per list, so an earlier group counts
                // as available even when it has no MV for this list
                // (reads (0,0)/ref-1), while later groups stay
                // unavailable until their own turn for this list.
                // Marking both lists at the L0 turn would expose later
                // groups' reset L1 MVs as available during the L1 pass.
                for part in g {
                    for yy in part.by..part.by + part.bh {
                        for xx in part.bx..part.bx + part.bw {
                            let idx = st.w4() * (mb_y * 4 + yy).cast_unsigned() as usize
                                + (mb_x * 4 + xx).cast_unsigned() as usize;
                            match list {
                                List::L0 => st.coded4[idx] = true,
                                List::L1 => st.coded4_l1[idx] = true,
                            }
                        }
                    }
                }
                for part in g {
                    if part.direct {
                        continue;
                    }
                    let uses = match list {
                        List::L0 => part.use_l0,
                        List::L1 => part.use_l1,
                    };
                    if !uses {
                        continue;
                    }
                    let cur_ref = partition_ref_of(st, mb_x, mb_y, part, list);
                    let dir = if shape == MbShape::Inter16x8 && part.bw == 4 && part.bh == 2 {
                        if part.by == 0 { 1 } else { 2 }
                    } else if shape == MbShape::Inter8x16 && part.bw == 2 && part.bh == 4 {
                        if part.bx == 0 { 2 } else { 3 }
                    } else {
                        0
                    };
                    let pred = pred_motion(
                        st,
                        slice_id,
                        mb_x,
                        mb_y,
                        mb_x * 4 + part.bx,
                        mb_y * 4 + part.by,
                        part.bw,
                        part.bh,
                        list,
                        cur_ref,
                        dir,
                    );
                    let (amvd_x, amvd_y) =
                        amvd_of(st, slice_id, mb_x, mb_y, part.bx, part.by, list);
                    let (dmv_x, abs_mv_x) = decode_mvd_cabac(w.cab, data, 40, amvd_x)?;
                    let (dmv_y, abs_mv_y) = decode_mvd_cabac(w.cab, data, 47, amvd_y)?;
                    set_partition_mv_ref(
                        st,
                        mb_x,
                        mb_y,
                        part,
                        list,
                        (pred.0.saturating_add(dmv_x), pred.1.saturating_add(dmv_y)),
                        (abs_mv_x, abs_mv_y),
                        cur_ref,
                    );
                }
            }
        }
    }
    if shape == MbShape::Direct {
        let part = Partition {
            bx: 0,
            by: 0,
            bw: 4,
            bh: 4,
            use_l0: true,
            use_l1: true,
            direct: true,
        };
        decode_direct_partition_cabac(st, ctx, dpb, slice_id, mb_x, mb_y, &part, poc_curr);
        st.mark_partition_coded(mb_x, mb_y, &part);
        st.mb_direct[mb_idx] = true;
        transform8_allowed = pps.transform_8x8 && sps.direct_8x8_inference;
    }

    // CBP.
    let (cbp_luma, cbp_chroma) = if shape == MbShape::Intra16 {
        (cbp_from_type & 15, cbp_from_type >> 4)
    } else {
        let left_cbp = neighbour_cb(st, slice_id, mb_x - 1, mb_y, is_intra);
        let top_cbp = neighbour_cb(st, slice_id, mb_x, mb_y - 1, is_intra);
        let l = decode_cbp_luma_cabac(w, left_cbp, top_cbp);
        let cctx_a = (left_cbp >> 4) & 3;
        let cctx_b = (top_cbp >> 4) & 3;
        let ctx = usize::from(cctx_a > 0) + 2 * usize::from(cctx_b > 0);
        let chroma: u8 = if w.bin(77 + ctx) == 0 {
            0
        } else {
            let ctx2 = 4 + usize::from(cctx_a == 2) + 2 * usize::from(cctx_b == 2);
            1 + u8::try_from(w.bin(77 + ctx2)).unwrap_or(0)
        };
        (l, chroma)
    };
    st.cbp_luma[mb_idx] = cbp_luma;
    st.cbp_chroma[mb_idx] = cbp_chroma;
    if !is_intra && transform8_allowed && cbp_luma != 0 {
        transform8_mb = w.bin(399 + neighbour_transform8(st, slice_id, mb_x, mb_y)) == 1;
    }
    st.transform8[mb_idx] = transform8_mb;
    // QP delta.
    if cbp_luma != 0 || cbp_chroma != 0 || shape == MbShape::Intra16 {
        if w.bin(60 + usize::from(state.last_qscale_diff != 0)) == 1 {
            let mut val: i32 = 1;
            let mut dctx = 2_usize;
            loop {
                if w.bin(60 + dctx) == 0 {
                    break;
                }
                dctx = 3;
                val += 1;
                if val > 104 {
                    return Err(DecodeError::Invalid("qp delta"));
                }
            }
            let delta = if val % 2 == 1 {
                (val + 1) / 2
            } else {
                -((val + 1) / 2)
            };
            state.last_qscale_diff = delta;
            state.qscale = (state.qscale + delta).rem_euclid(52);
        } else {
            state.last_qscale_diff = 0;
        }
    } else {
        state.last_qscale_diff = 0;
    }
    let qp = state.qscale;
    st.mb_qp[mb_idx] = u8::try_from(qp.clamp(0, 51)).unwrap_or(0);
    let qp_chroma_b = crate::mb::chroma_qp(qp, pps.chroma_qp_offset);
    let qp_chroma_r = crate::mb::chroma_qp(qp, pps.second_chroma_qp_offset);
    // Residuals + reconstruction (shared shape with CAVLC path).
    let mut luma_levels: [[i32; 16]; 16] = [[0; 16]; 16];
    let mut luma_8x8_levels: [[i32; 64]; 4] = [[0; 64]; 4];
    let mut luma_dc_levels = [0_i32; 16];
    let mut chroma_dc_u = [0_i32; 4];
    let mut chroma_dc_v = [0_i32; 4];
    let mut chroma_ac_arr = [[0_i32; 16]; 8];
    let has_residual = cbp_luma != 0 || cbp_chroma != 0 || shape == MbShape::Intra16;
    if has_residual {
        decode_residuals_cabac(
            w,
            st,
            slice_id,
            mb_x,
            mb_y,
            shape,
            cbp_luma,
            cbp_chroma,
            is_intra,
            transform8_mb,
            &mut luma_levels,
            &mut luma_8x8_levels,
            &mut luma_dc_levels,
            &mut chroma_dc_u,
            &mut chroma_dc_v,
            &mut chroma_ac_arr,
        )?;
    }
    crate::cavlc_dec::reconstruct_mb_cavlc(
        pic,
        dpb,
        st,
        ctx,
        pps,
        scaling,
        slice_id,
        mb_x,
        mb_y,
        shape == MbShape::Intra16,
        transform8_mb,
        qp,
        qp_chroma_b,
        qp_chroma_r,
        &luma_levels,
        &luma_8x8_levels,
        &luma_dc_levels,
        &chroma_dc_u,
        &chroma_dc_v,
        &chroma_ac_arr,
    );
    if is_intra {
        st.mark_mb_coded(mb_x, mb_y);
    }
    Ok(())
}

fn apply_intra_type(mt: u32, mode: &mut i32, cbp: &mut u8) {
    if (1..=24).contains(&mt) {
        let v = (mt - 1) as usize;
        *mode = i32::try_from(v % 4).unwrap_or(0);
        *cbp = u8::try_from(
            [
                0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 15, 15, 15, 15, 31, 31, 31, 31, 47, 47,
                47, 47,
            ][v],
        )
        .unwrap_or(0);
    }
}

fn intra_shape(mt: u32) -> MbShape {
    if mt == 0 {
        MbShape::IntraNxN
    } else if mt == 25 {
        MbShape::Pcm
    } else {
        MbShape::Intra16
    }
}

fn inter_partitions(shape: MbShape, mb_type_val: u32) -> Vec<Partition> {
    let p = |bx: i32, by: i32, bw: i32, bh: i32, l0: bool, l1: bool| Partition {
        bx,
        by,
        bw,
        bh,
        use_l0: l0,
        use_l1: l1,
        direct: false,
    };
    match shape {
        MbShape::Inter16 => {
            if mb_type_val == 2 {
                vec![p(0, 0, 4, 4, false, true)]
            } else if mb_type_val == 3 {
                vec![p(0, 0, 4, 4, true, true)]
            } else {
                vec![p(0, 0, 4, 4, true, false)]
            }
        }
        MbShape::Inter16x8 => vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, true, false)],
        MbShape::Inter8x16 => vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, true, false)],
        _ => Vec::new(),
    }
}

fn b_shape_of(mt: u32) -> MbShape {
    match mt {
        1..=3 => MbShape::Inter16,
        4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 => MbShape::Inter16x8,
        5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 => MbShape::Inter8x16,
        _ => MbShape::Inter8x8,
    }
}

fn b_partitions_of(mt: u32) -> Vec<Partition> {
    // Delegate to the spec table used by the CAVLC path through a local
    // replica (mb_type values 1..=21).
    let p = |bx: i32, by: i32, bw: i32, bh: i32, l0: bool, l1: bool| Partition {
        bx,
        by,
        bw,
        bh,
        use_l0: l0,
        use_l1: l1,
        direct: false,
    };
    match mt {
        1 => vec![p(0, 0, 4, 4, true, false)],
        2 => vec![p(0, 0, 4, 4, false, true)],
        3 => vec![p(0, 0, 4, 4, true, true)],
        4 => vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, true, false)],
        5 => vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, true, false)],
        6 => vec![p(0, 0, 4, 2, false, true), p(0, 2, 4, 2, false, true)],
        7 => vec![p(0, 0, 2, 4, false, true), p(2, 0, 2, 4, false, true)],
        8 => vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, false, true)],
        9 => vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, false, true)],
        10 => vec![p(0, 0, 4, 2, false, true), p(0, 2, 4, 2, true, false)],
        11 => vec![p(0, 0, 2, 4, false, true), p(2, 0, 2, 4, true, false)],
        12 => vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, true, true)],
        13 => vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, true, true)],
        14 => vec![p(0, 0, 4, 2, false, true), p(0, 2, 4, 2, true, true)],
        15 => vec![p(0, 0, 2, 4, false, true), p(2, 0, 2, 4, true, true)],
        16 => vec![p(0, 0, 4, 2, true, true), p(0, 2, 4, 2, true, false)],
        17 => vec![p(0, 0, 2, 4, true, true), p(2, 0, 2, 4, true, false)],
        18 => vec![p(0, 0, 4, 2, true, true), p(0, 2, 4, 2, false, true)],
        19 => vec![p(0, 0, 2, 4, true, true), p(2, 0, 2, 4, false, true)],
        20 => vec![p(0, 0, 4, 2, true, true), p(0, 2, 4, 2, true, true)],
        21 => vec![p(0, 0, 2, 4, true, true), p(2, 0, 2, 4, true, true)],
        _ => Vec::new(),
    }
}

fn decode_intra4_mode_cabac(w: &mut CabacWrap<'_>, pred_mode: i32) -> i32 {
    if w.bin(68) == 1 {
        return pred_mode;
    }
    let mut mode = 0_i32;
    mode += w.bin(69).cast_signed();
    mode += 2 * w.bin(69).cast_signed();
    mode += 4 * w.bin(69).cast_signed();
    mode + i32::from(mode >= pred_mode)
}

fn decode_chroma_mode_cabac(
    w: &mut CabacWrap<'_>,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
) -> i32 {
    let mut ctx = 0_usize;
    let nz_mode = |mx: i32, my: i32| -> bool {
        match st.mb_available(mx, my, slice_id) {
            Some(idx) => st.mb_is_intra[idx] && st.chroma_mode[idx] != 0,
            None => false,
        }
    };
    if nz_mode(mb_x - 1, mb_y) {
        ctx += 1;
    }
    if nz_mode(mb_x, mb_y - 1) {
        ctx += 1;
    }
    if w.bin(64 + ctx) == 0 {
        return 0;
    }
    if w.bin(67) == 0 {
        return 1;
    }
    if w.bin(67) == 0 { 2 } else { 3 }
}

fn decode_cbp_luma_cabac(w: &mut CabacWrap<'_>, left_cbp: u32, top_cbp: u32) -> u8 {
    let mut cbp: u32 = 0;
    let ctx0 = usize::from(left_cbp & 2 == 0) + 2 * usize::from(top_cbp & 4 == 0);
    cbp += w.bin(73 + ctx0);
    let ctx1 = usize::from(cbp & 1 == 0) + 2 * usize::from(top_cbp & 8 == 0);
    cbp += w.bin(73 + ctx1) << 1;
    let ctx2 = usize::from(left_cbp & 8 == 0) + 2 * usize::from(cbp & 1 == 0);
    cbp += w.bin(73 + ctx2) << 2;
    let ctx3 = usize::from(cbp & 4 == 0) + 2 * usize::from(cbp & 2 == 0);
    cbp += w.bin(73 + ctx3) << 3;
    u8::try_from(cbp).unwrap_or(0)
}

fn partition_ref_of(st: &MbState, mb_x: i32, mb_y: i32, part: &Partition, list: List) -> i32 {
    let idx = st.w4() * (mb_y * 4 + part.by).cast_unsigned() as usize
        + (mb_x * 4 + part.bx).cast_unsigned() as usize;
    let r = match list {
        List::L0 => st.ref_l0[idx],
        List::L1 => st.ref_l1[idx],
    };
    i32::from(r.max(0))
}

fn amvd_of(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    list: List,
) -> (i32, i32) {
    // Spec §9.3.3.1.3: neighbour |mvd| sums count only inter neighbours in
    // the same slice (already decoded); intra/unavailable contribute 0.
    let get = |gx: i32, gy: i32| -> (i32, i32) {
        let Some(mb_idx) = st.mb_index(gx.div_euclid(4), gy.div_euclid(4)) else {
            return (0, 0);
        };
        if st.mb_slice[mb_idx] != slice_id {
            return (0, 0);
        }
        let Some(idx) = st.block4_index(gx, gy) else {
            return (0, 0);
        };
        let coded = match list {
            List::L0 => st.coded4[idx],
            List::L1 => st.coded4_l1[idx],
        };
        if !coded {
            return (0, 0);
        }
        match list {
            List::L0 => {
                if st.ref_l0[idx] < 0 {
                    (0, 0)
                } else {
                    (
                        i32::from(st.mvd_abs_l0[idx].0),
                        i32::from(st.mvd_abs_l0[idx].1),
                    )
                }
            }
            List::L1 => {
                if st.ref_l1[idx] < 0 {
                    (0, 0)
                } else {
                    (
                        i32::from(st.mvd_abs_l1[idx].0),
                        i32::from(st.mvd_abs_l1[idx].1),
                    )
                }
            }
        }
    };
    let (ax, ay) = get(mb_x * 4 + bx - 1, mb_y * 4 + by);
    let (bxv, byv) = get(mb_x * 4 + bx, mb_y * 4 + by - 1);
    (ax + bxv, ay + byv)
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn decode_direct_partition_cabac(
    st: &mut MbState,
    ctx: &SliceCtx,
    dpb: &[Picture],
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    part: &Partition,
    poc_curr: i32,
) {
    crate::cavlc_dec::decode_direct_partition(st, ctx, dpb, slice_id, mb_x, mb_y, part, poc_curr);
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
fn decode_residuals_cabac(
    w: &mut CabacWrap<'_>,
    st: &mut MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    shape: MbShape,
    cbp_luma: u8,
    cbp_chroma: u8,
    unavail_nz: bool,
    transform8_mb: bool,
    luma_levels: &mut [[i32; 16]; 16],
    luma_8x8_levels: &mut [[i32; 64]; 4],
    luma_dc_levels: &mut [i32; 16],
    chroma_dc_u: &mut [i32; 4],
    chroma_dc_v: &mut [i32; 4],
    chroma_ac_levels: &mut [[i32; 16]; 8],
) -> Res<()> {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    let data = w.data;
    if shape == MbShape::Intra16 {
        // DC block (cat 0).
        let nza = st
            .mb_available(mb_x - 1, mb_y, slice_id)
            .map_or(unavail_nz, |i| st.nz_luma_dc[i] > 0);
        let nzb = st
            .mb_available(mb_x, mb_y - 1, slice_id)
            .map_or(unavail_nz, |i| st.nz_luma_dc[i] > 0);
        let (blk, total) =
            decode_residual_block_cabac(w.cab, data, 0, 16, &ZIGZAG4, cbf_ctx_for(0, nza, nzb))?;
        luma_dc_levels.copy_from_slice(&blk[..16]);
        st.nz_luma_dc[mb_idx] = u8::try_from(total).unwrap_or(255);
        if cbp_luma != 0 {
            for &(bx, by) in &crate::mb::BLOCK4_ORDER {
                let i = (by * 4 + bx).cast_unsigned() as usize;
                let nza = ac_nz(st, slice_id, mb_x, mb_y, bx - 1, by, unavail_nz);
                let nzb = ac_nz(st, slice_id, mb_x, mb_y, bx, by - 1, unavail_nz);
                let (blk, total) = decode_residual_block_cabac(
                    w.cab,
                    data,
                    1,
                    15,
                    &ZIGZAG4[1..],
                    cbf_ctx_for(1, nza, nzb),
                )?;
                luma_levels[i].copy_from_slice(&blk[..16]);
                let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
                st.nz_luma4[idx] = u8::try_from(total).unwrap_or(255);
                st.nz_luma_ac[mb_idx * 16 + i] = u8::try_from(total).unwrap_or(255);
            }
        }
    } else if transform8_mb {
        for (q, levels8) in luma_8x8_levels.iter_mut().enumerate() {
            if cbp_luma & (1 << q) == 0 {
                continue;
            }
            let (qx, qy) = (
                i32::try_from(q % 2).unwrap_or(0),
                i32::try_from(q / 2).unwrap_or(0),
            );
            let nza = nz8_of(st, slice_id, mb_x, mb_y, qx * 2 - 1, qy * 2, unavail_nz);
            let nzb = nz8_of(st, slice_id, mb_x, mb_y, qx * 2, qy * 2 - 1, unavail_nz);
            let (blk, total) = decode_residual_block_cabac(
                w.cab,
                data,
                5,
                64,
                &ZIGZAG8_FRAME,
                cbf_ctx_for(5, nza, nzb),
            )?;
            levels8.copy_from_slice(&blk);
            // nz per 4x4 quadrant = total (matches reference accounting
            // used for later CBF contexts of neighbouring blocks).
            for sub in 0..4_usize {
                let idx = st
                    .block4_index(
                        mb_x * 4 + qx * 2 + i32::try_from(sub % 2).unwrap_or(0),
                        mb_y * 4 + qy * 2 + i32::try_from(sub / 2).unwrap_or(0),
                    )
                    .unwrap_or(0);
                st.nz_luma4[idx] = u8::try_from(total).unwrap_or(255);
            }
        }
    } else {
        for (qi, &(bx, by)) in crate::mb::BLOCK4_ORDER.iter().enumerate() {
            if cbp_luma & (1 << (qi / 4)) == 0 {
                continue;
            }
            let i = (by * 4 + bx).cast_unsigned() as usize;
            let nza = nz4(st, slice_id, mb_x * 4 + bx - 1, mb_y * 4 + by, unavail_nz);
            let nzb = nz4(st, slice_id, mb_x * 4 + bx, mb_y * 4 + by - 1, unavail_nz);
            let (blk, total) = decode_residual_block_cabac(
                w.cab,
                data,
                2,
                16,
                &ZIGZAG4,
                cbf_ctx_for(2, nza, nzb),
            )?;
            luma_levels[i].copy_from_slice(&blk[..16]);
            let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
            st.nz_luma4[idx] = u8::try_from(total).unwrap_or(255);
        }
    }
    if cbp_chroma != 0 {
        let scan_dc: [u8; 4] = [0, 1, 2, 3];
        for comp in 0..2_usize {
            let (nza, nzb) = if comp == 0 {
                (
                    st.mb_available(mb_x - 1, mb_y, slice_id)
                        .map_or(unavail_nz, |i| st.nz_chroma_dc_u[i] > 0),
                    st.mb_available(mb_x, mb_y - 1, slice_id)
                        .map_or(unavail_nz, |i| st.nz_chroma_dc_u[i] > 0),
                )
            } else {
                (
                    st.mb_available(mb_x - 1, mb_y, slice_id)
                        .map_or(unavail_nz, |i| st.nz_chroma_dc_v[i] > 0),
                    st.mb_available(mb_x, mb_y - 1, slice_id)
                        .map_or(unavail_nz, |i| st.nz_chroma_dc_v[i] > 0),
                )
            };
            let (blk, total) =
                decode_residual_block_cabac(w.cab, data, 3, 4, &scan_dc, cbf_ctx_for(3, nza, nzb))?;
            if comp == 0 {
                chroma_dc_u.copy_from_slice(&blk[..4]);
                st.nz_chroma_dc_u[mb_idx] = u8::try_from(total).unwrap_or(255);
            } else {
                chroma_dc_v.copy_from_slice(&blk[..4]);
                st.nz_chroma_dc_v[mb_idx] = u8::try_from(total).unwrap_or(255);
            }
        }
        if cbp_chroma == 2 {
            for comp in 0..2_usize {
                for bi in 0..4_usize {
                    let (cx, cy) = (
                        i32::try_from(bi % 2).unwrap_or(0),
                        i32::try_from(bi / 2).unwrap_or(0),
                    );
                    let (nza, nzb) =
                        chroma_ac_neighbours(st, slice_id, mb_x, mb_y, comp, cx, cy, unavail_nz);
                    let (blk, total) = decode_residual_block_cabac(
                        w.cab,
                        data,
                        4,
                        15,
                        &ZIGZAG4[1..],
                        cbf_ctx_for(4, nza, nzb),
                    )?;
                    chroma_ac_levels[comp * 4 + bi].copy_from_slice(&blk[..16]);
                    st.nz_chroma_ac[mb_idx * 8 + comp * 4 + bi] =
                        u8::try_from(total).unwrap_or(255);
                }
            }
        }
    }
    Ok(())
}

fn ac_nz(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    unavail_nz: bool,
) -> bool {
    let gx = mb_x * 4 + bx;
    let gy = mb_y * 4 + by;
    let Some(mb) = st.mb_index(gx.div_euclid(4), gy.div_euclid(4)) else {
        return unavail_nz;
    };
    if st.mb_slice[mb] != slice_id {
        return unavail_nz;
    }
    match st.block4_index(gx, gy) {
        Some(idx) => st.nz_luma4[idx] > 0,
        None => unavail_nz,
    }
}

fn nz8_of(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx4: i32,
    by4: i32,
    unavail_nz: bool,
) -> bool {
    // Neighbouring 8x8 block (given its top-left 4x4 coords of the edge
    // quadrant) has any non-zero coefficient.
    let gx = mb_x * 4 + bx4;
    let gy = mb_y * 4 + by4;
    let Some(mb) = st.mb_index(gx.div_euclid(4), gy.div_euclid(4)) else {
        return unavail_nz;
    };
    if st.mb_slice[mb] != slice_id {
        return unavail_nz;
    }
    // Any of the four 4x4 cells of that 8x8 block.
    let (ox, oy) = (gx.div_euclid(2) * 2, gy.div_euclid(2) * 2);
    for dy in 0..2 {
        for dx in 0..2 {
            if let Some(idx) = st.block4_index(ox + dx, oy + dy)
                && st.nz_luma4[idx] > 0
            {
                return true;
            }
        }
    }
    false
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn chroma_ac_neighbours(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    comp: usize,
    cx: i32,
    cy: i32,
    unavail_nz: bool,
) -> (bool, bool) {
    let get = |mx: i32, my: i32, ccx: usize, ccy: usize| -> bool {
        match st.mb_available(mx, my, slice_id) {
            Some(idx) => st.nz_chroma_ac[idx * 8 + comp * 4 + ccy * 2 + ccx] > 0,
            None => unavail_nz,
        }
    };
    let nza = if cx > 0 {
        get(
            mb_x,
            mb_y,
            (cx - 1).cast_unsigned() as usize,
            (cy).cast_unsigned() as usize,
        )
    } else {
        get(mb_x - 1, mb_y, 1, (cy).cast_unsigned() as usize)
    };
    let nzb = if cy > 0 {
        get(
            mb_x,
            mb_y,
            (cx).cast_unsigned() as usize,
            (cy - 1).cast_unsigned() as usize,
        )
    } else {
        get(mb_x, mb_y - 1, (cx).cast_unsigned() as usize, 1)
    };
    (nza, nzb)
}
