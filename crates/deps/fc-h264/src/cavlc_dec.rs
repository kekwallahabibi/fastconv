//! CAVLC slice/ macroblock decoding (spec §7.3.5, §9.3.3).

use crate::DecodeError;
use crate::bitstream::BitReader;
use crate::mb::{
    List, MbState, SliceCtx, SliceKind, direct_scale_factor, pred_motion, scale_mv_col,
};
use crate::params::{PicParams, SeqParams};
use crate::pic::Picture;
use crate::reconstruct::{
    MbPrediction, add_residual4_to_pic, dequant4, dequant8, predict_chroma_mb, predict_inter_mb,
    predict_intra_block4, predict_intra_block8, predict_intra16_mb, scaling_list4_index,
};
use crate::tables::{
    CAVLC_CHROMA_DC_END_BITS, CAVLC_CHROMA_DC_END_LEN, CAVLC_CHROMA_DC_TOKEN_BITS,
    CAVLC_CHROMA_DC_TOKEN_LEN, CAVLC_END_BITS, CAVLC_END_LEN, CAVLC_END_LEN_ROWS, CAVLC_RUN_BITS,
    CAVLC_RUN_LEN, CAVLC_TOKEN_BITS, CAVLC_TOKEN_LEN, GOLOMB_TO_INTER_CBP, GOLOMB_TO_INTRA4X4_CBP,
    ZIGZAG4, ZIGZAG8_CAVLC,
};

type Res<T> = Result<T, DecodeError>;

/// Decode one VLC symbol from (len, bits) tables by incremental matching.
fn vlc_decode(r: &mut BitReader<'_>, lens: &[u8], bits: &[u8]) -> Res<u32> {
    let mut code: u32 = 0;
    let mut len: u32 = 0;
    loop {
        let bit = r.read_bit()?;
        code = (code << 1) | bit;
        len = len.saturating_add(1);
        if len > 24 {
            return Err(DecodeError::Invalid("VLC code too long"));
        }
        for (i, &l) in lens.iter().enumerate() {
            if u32::from(l) == len && u32::from(bits[i]) == code {
                return Ok(u32::try_from(i).unwrap_or(0));
            }
        }
    }
}

/// nC → `coeff_token` table index (spec Table 9-6 thresholds).
const fn token_table(n_c: i32) -> usize {
    if n_c <= 1 {
        0
    } else if n_c <= 3 {
        1
    } else if n_c <= 7 {
        2
    } else {
        3
    }
}

/// Map a signed level code (post suffix assembly) to a level value
/// using the spec sign alternation (code 0→+1, 1→−1, 2→+2, 3→−2, …).
fn level_from_code(code: u32) -> i32 {
    let mask: i32 = if code & 1 == 1 { -1 } else { 0 };
    (i32::try_from((2_i64 + i64::from(code)) >> 1).unwrap_or(0) ^ mask) - mask
}

/// Decode one non-trailing level with the given suffix length
/// (spec §9.3.3.2.3), returning (level, prefix) for adaptation.
fn decode_level(r: &mut BitReader<'_>, suffix_len: u32) -> Res<(i32, u32)> {
    // Unary prefix: count zeros before the first one.
    let mut prefix: u32 = 0;
    loop {
        if r.read_bit()? == 1 {
            break;
        }
        prefix = prefix.saturating_add(1);
        if prefix > 28 {
            return Err(DecodeError::Invalid("level prefix"));
        }
    }
    let code: u32 = if prefix < 15 {
        let suffix = if suffix_len > 0 {
            r.read_bits(suffix_len)?
        } else {
            0
        };
        (prefix << suffix_len) + suffix
    } else {
        // prefix == 15/16..28 escape forms.
        let mut code = 15_u32 << suffix_len;
        if prefix >= 16 {
            code = code.saturating_add((1_u32 << (prefix - 3)).saturating_sub(4096));
        }
        code = code.saturating_add(r.read_bits(prefix.saturating_sub(3))?);
        code
    };
    Ok((level_from_code(code), prefix))
}

/// Decode the first non-trailing level (special suffix rule).
fn decode_first_level(r: &mut BitReader<'_>, total: u32, trailing: u32) -> Res<i32> {
    let sl0: u32 = u32::from(total > 10 && trailing < 3);
    let mut prefix: u32 = 0;
    loop {
        if r.read_bit()? == 1 {
            break;
        }
        prefix = prefix.saturating_add(1);
        if prefix > 28 {
            return Err(DecodeError::Invalid("level prefix"));
        }
    }
    let mut code: u32 = match prefix {
        0..=13 => {
            let suffix = if sl0 > 0 { r.read_bits(sl0)? } else { 0 };
            (prefix << sl0) + suffix
        }
        14 => {
            if sl0 == 1 {
                (prefix << 1) + r.read_bits(1)?
            } else {
                prefix + r.read_bits(4)?
            }
        }
        _ => {
            let mut code = 30_u32;
            if prefix >= 16 {
                code = code.saturating_add((1_u32 << (prefix - 3)).saturating_sub(4096));
            }
            code = code.saturating_add(r.read_bits(prefix.saturating_sub(3))?);
            code
        }
    };
    if trailing < 3 {
        code = code.saturating_add(2);
    }
    Ok(level_from_code(code))
}

const SUFFIX_LIMITS: [i32; 7] = [0, 3, 6, 12, 24, 48, i32::MAX];

/// Result of one CAVLC residual block: raster-ordered levels + count.
pub(crate) struct CavlcBlock {
    pub levels: [i32; 64],
    pub total: u32,
}

/// Decode one CAVLC block. `scan` maps scan-order index → raster position.
/// `max_coeff` is 16 (4x4), 4 (chroma DC) — 8x8 blocks are decoded as four
/// 16-coefficient segments by the caller.
pub(crate) fn decode_block(
    r: &mut BitReader<'_>,
    max_coeff: usize,
    scan: &[u8],
    n_c: i32,
) -> Res<CavlcBlock> {
    let mut out = CavlcBlock {
        levels: [0; 64],
        total: 0,
    };
    let (total, trailing) = if max_coeff == 4 {
        let token = vlc_decode(r, &CAVLC_CHROMA_DC_TOKEN_LEN, &CAVLC_CHROMA_DC_TOKEN_BITS)?;
        (token >> 2, token & 3)
    } else {
        let t = token_table(n_c);
        let lens = &CAVLC_TOKEN_LEN[t * 68..(t + 1) * 68];
        let bits = &CAVLC_TOKEN_BITS[t * 68..(t + 1) * 68];
        let token = vlc_decode(r, lens, bits)?;
        (token >> 2, token & 3)
    };
    if total == 0 {
        return Ok(out);
    }
    if total as usize > max_coeff {
        return Err(DecodeError::Invalid("coeff count exceeds block"));
    }
    out.total = total;
    let mut levels = [0_i32; 64];
    // Trailing ones: sign bits, first level from the first bit read.
    for i in 0..trailing {
        let sign_bit = r.read_bit()?;
        levels[i as usize] = if sign_bit == 0 { 1 } else { -1 };
    }
    if trailing < total {
        let first = decode_first_level(r, total, trailing)?;
        levels[trailing as usize] = first;
        let mut suffix_len: u32 = u32::from(total > 10 && trailing < 3);
        // Spec adaptation after the first level: suffix length follows the
        // magnitude rule starting from the table-based value; the reference
        // process starts subsequent adaptation at suffix_length 2 when the
        // first level used the long-prefix path, else derives from the
        // first level magnitude. We use the magnitude rule uniformly with
        // the initial suffix length from Table 9-6 for following levels:
        suffix_len = suffix_len.max(1);
        if first.unsigned_abs() > SUFFIX_LIMITS[suffix_len.min(6) as usize].cast_unsigned() {
            suffix_len = suffix_len.saturating_add(1).min(6);
        }
        for i in (trailing + 1)..total {
            let (level, _prefix) = decode_level(r, suffix_len)?;
            levels[i as usize] = level;
            if level.unsigned_abs() > SUFFIX_LIMITS[suffix_len.min(6) as usize].cast_unsigned() {
                suffix_len = suffix_len.saturating_add(1).min(6);
            }
        }
    }
    // total zeros
    let zeros_left: u32 = if total as usize == max_coeff {
        0
    } else if max_coeff == 4 {
        let row = (total.saturating_sub(1)) as usize;
        let lens = &CAVLC_CHROMA_DC_END_LEN[row * 4..row * 4 + 4];
        let bits = &CAVLC_CHROMA_DC_END_BITS[row * 4..row * 4 + 4];
        vlc_decode(r, lens, bits)?
    } else {
        let row = (total.saturating_sub(1)) as usize;
        let off: usize = CAVLC_END_LEN_ROWS[..row]
            .iter()
            .map(|&v| usize::from(v))
            .sum();
        let row_len = CAVLC_END_LEN_ROWS[row.min(CAVLC_END_LEN_ROWS.len() - 1)] as usize;
        let lens = &CAVLC_END_LEN[off..off + row_len];
        let bits = &CAVLC_END_BITS[off..off + row_len];

        vlc_decode(r, lens, bits)?
    };
    // Place levels from the end of the scan backwards with runs.
    let mut scan_pos = (zeros_left + total).saturating_sub(1) as usize;
    let mut zeros_remaining = zeros_left;
    if scan_pos >= scan.len() {
        return Err(DecodeError::Invalid("coefficient scan overflow"));
    }
    out.levels[usize::from(scan[scan_pos])] = levels[0];
    for &level in &levels[1..total as usize] {
        if zeros_remaining > 0 {
            let run = decode_run(r, zeros_remaining)?;
            if run > zeros_remaining || (run as usize) + 1 > scan_pos {
                return Err(DecodeError::Invalid("coefficient run"));
            }
            zeros_remaining -= run;
            scan_pos -= 1 + run as usize;
        } else {
            scan_pos = scan_pos.saturating_sub(1);
        }
        if scan_pos >= scan.len() {
            return Err(DecodeError::Invalid("coefficient scan overflow"));
        }
        out.levels[usize::from(scan[scan_pos])] = level;
    }
    Ok(out)
}

fn decode_run(r: &mut BitReader<'_>, zeros_left: u32) -> Res<u32> {
    // Rows in the flattened tables follow the source row lengths.
    const RUN_ROWS: [usize; 7] = [2, 3, 4, 5, 6, 7, 15];
    let row = if zeros_left >= 7 {
        6
    } else {
        (zeros_left.saturating_sub(1)) as usize
    };
    let base: usize = RUN_ROWS[..row].iter().sum();
    let lens = &CAVLC_RUN_LEN[base..base + RUN_ROWS[row]];
    let bits = &CAVLC_RUN_BITS[base..base + RUN_ROWS[row]];
    // The 7-table may need the extended unary form for run == 15.
    let peek = r.peek_bits(12);
    if zeros_left >= 7 && peek == 1 {
        // eleven zeros then one (12 bits total, value 1)
        r.skip_bits(12)?;
        return Ok(15);
    }
    vlc_decode(r, lens, bits)
}

/// nC derivation (spec §9.3.3.1.2): unavailable neighbours count as 64;
/// the sum is halved (rounded up below 64) and masked to 5 bits for
/// table selection, matching the reference process.
pub(crate) fn pred_non_zero(a: i32, b: i32) -> i32 {
    let s = a + b;
    if s < 64 { (s + 1) >> 1 } else { s & 31 }
}

/// Non-zero count of a neighbouring 4x4 block; unavailable neighbours
/// count as 64 (spec §9.3.3.1.2).
pub(crate) fn neighbour_nz(st: &MbState, slice_id: u32, gx: i32, gy: i32) -> i32 {
    let Some(mb) = st.mb_index(gx.div_euclid(4), gy.div_euclid(4)) else {
        return 64;
    };
    if st.mb_slice[mb] != slice_id {
        return 64;
    }
    match st.block4_index(gx, gy) {
        Some(idx) => i32::from(st.nz_luma4[idx]),
        None => 64,
    }
}

// ---------------------------------------------------------------------------
// Macroblock layer.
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

/// One inter partition rectangle (4x4 units) within the MB.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Partition {
    pub(crate) bx: i32,
    pub(crate) by: i32,
    pub(crate) bw: i32,
    pub(crate) bh: i32,
    pub(crate) use_l0: bool,
    pub(crate) use_l1: bool,
    pub(crate) direct: bool,
}

pub(crate) struct CavlcSliceState {
    pub skip_run_left: i32,
    /// Running QPY: previous MB's QP in raster order (= left MB's QP, or
    /// carries over at row starts; slice QP for the slice's first MB).
    pub qscale: i32,
}

impl CavlcSliceState {
    pub(crate) fn new(slice_qp: i32) -> Self {
        Self {
            skip_run_left: -1,
            qscale: slice_qp,
        }
    }
}

/// Most-probable intra 4x4 mode from neighbours (spec §8.3.4.4).
/// Neighbour mode: stored mode for intra-4x4 MBs; DC for other coded MBs
/// (always when unconstrained, only for intra MBs when constrained);
/// -1 (unavailable) across slices / out of frame / constrained inter.
pub(crate) fn most_probable_intra_mode(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    constrained_intra_pred: bool,
) -> i32 {
    let get = |gx: i32, gy: i32| -> i32 {
        let Some(idx) = st.block4_index(gx, gy) else {
            return -1;
        };
        let nmb = (gy.div_euclid(4)).cast_unsigned() as usize * st.mb_w
            + (gx.div_euclid(4)).cast_unsigned() as usize;
        if st.mb_slice[nmb] != slice_id {
            return -1;
        }
        if st.mb_intra4x4[nmb] {
            i32::from(st.intra4[idx])
        } else if !constrained_intra_pred || st.mb_is_intra[nmb] {
            2
        } else {
            -1
        }
    };
    let a = get(mb_x * 4 + bx - 1, mb_y * 4 + by);
    let b = get(mb_x * 4 + bx, mb_y * 4 + by - 1);
    let m = a.min(b);
    if m < 0 { 2 } else { m }
}

/// Read a reference index in CAVLC coding (inferred when 1, 1 bit when 2).
fn read_ref_idx(r: &mut BitReader<'_>, count: u32) -> Res<i32> {
    if count <= 1 {
        return Ok(0);
    }
    if count == 2 {
        return i32::try_from(r.read_bit()? ^ 1).map_err(|_| DecodeError::Invalid("ref idx"));
    }
    let v = r.ue()?;
    if v >= count {
        return Err(DecodeError::Invalid("ref idx out of range"));
    }
    i32::try_from(v).map_err(|_| DecodeError::Invalid("ref idx"))
}

fn fill_partition_mv(
    st: &mut MbState,
    part: &Partition,
    col_origin: i32,
    row_origin: i32,
    list: List,
    mv: (i32, i32),
    ref_idx: i32,
) {
    for yy in part.by..part.by + part.bh {
        for xx in part.bx..part.bx + part.bw {
            let idx = st.w4() * (row_origin + yy).cast_unsigned() as usize
                + (col_origin + xx).cast_unsigned() as usize;
            st.coded4[idx] = true;
            match list {
                List::L0 => {
                    st.mv_l0[idx] = mv;
                    st.ref_l0[idx] = i8::try_from(ref_idx).unwrap_or(-1);
                }
                List::L1 => {
                    st.coded4_l1[idx] = true;
                    st.mv_l1[idx] = mv;
                    st.ref_l1[idx] = i8::try_from(ref_idx).unwrap_or(-1);
                }
            }
        }
    }
}

/// Decode one macroblock (CAVLC). `pic` is the picture under reconstruction;
/// `dpb` the reference pictures; `st` neighbour state (updated in place).
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
pub(crate) fn decode_mb_cavlc(
    r: &mut BitReader<'_>,
    pic: &mut Picture,
    dpb: &[Picture],
    st: &mut MbState,
    ctx: &SliceCtx,
    sps: &SeqParams,
    pps: &PicParams,
    scaling: &crate::params::ScalingLists,
    state: &mut CavlcSliceState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    poc_curr: i32,
    skip_run_allowed: bool,
) -> Res<()> {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    st.mb_slice[mb_idx] = slice_id;
    // Non-zero counts are per-picture: uncoded blocks count as 0, so clear
    // any stale values from the previous picture before decoding this MB.
    for by4 in 0..4_i32 {
        for bx4 in 0..4_i32 {
            if let Some(idx) = st.block4_index(mb_x * 4 + bx4, mb_y * 4 + by4) {
                st.nz_luma4[idx] = 0;
                // MV/ref fields are per-picture too: intra MBs never write
                // them, so without this reset a later picture's MVP reads
                // stale refs from a previous picture.
                st.mv_l0[idx] = (0, 0);
                st.ref_l0[idx] = -1;
                st.mv_l1[idx] = (0, 0);
                st.ref_l1[idx] = -1;
                st.mvd_abs_l0[idx] = (0, 0);
                st.mvd_abs_l1[idx] = (0, 0);
            }
        }
    }
    // Per-MB flags read by neighbour context derivations: reset so stale
    // values from a previous picture cannot leak into CABAC contexts.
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
    if skip_run_allowed && ctx.kind != SliceKind::I {
        // mb_skip_run ue is read only when the counter is -1 (slice start or
        // just after a coded MB exhausted a run); after the last skipped MB
        // the counter sits at 0 and the next MB's mb_type follows directly.
        if state.skip_run_left == -1 {
            let run = r.ue()?;
            let remaining = i64::try_from(st.mb_w * st.mb_h).unwrap_or(i64::MAX)
                - i64::try_from(mb_idx).unwrap_or(i64::MAX);
            if i64::from(run) > remaining {
                return Err(DecodeError::Invalid("mb_skip_run"));
            }
            state.skip_run_left =
                i32::try_from(run).map_err(|_| DecodeError::Invalid("mb_skip_run"))?;
        }
        if state.skip_run_left > 0 {
            state.skip_run_left -= 1;
            let qp = state.qscale;
            let qp_chroma_b_skip = crate::mb::chroma_qp(qp, pps.chroma_qp_offset);
            let qp_second_skip = crate::mb::chroma_qp(qp, pps.second_chroma_qp_offset);
            decode_skip_mb(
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
                qp,
                qp_chroma_b_skip,
                qp_second_skip,
            );
            return Ok(());
        }
        // Counter was 0: this MB is coded; FFmpeg post-decrements to -1 so
        // the next MB reads a fresh mb_skip_run ue.
        state.skip_run_left = -1;
    }
    let mb_type = r.ue()?;
    let shape: MbShape;
    let mut partitions: Vec<Partition> = Vec::new();
    let mut intra16_mode: i32 = -1;
    let mut cbp_from_type: u8 = 0;
    let mut is_intra = false;
    match ctx.kind {
        SliceKind::I | SliceKind::Si => {
            let mt = mb_type;
            if mt > 25 {
                return Err(DecodeError::Invalid("mb_type in I slice"));
            }
            if mt == 0 {
                shape = MbShape::IntraNxN;
                is_intra = true;
            } else if mt == 25 {
                shape = MbShape::Pcm;
                is_intra = true;
            } else {
                shape = MbShape::Intra16;
                is_intra = true;
                let v = (mt - 1) as usize;
                intra16_mode = i32::try_from(v % 4).unwrap_or(0);
                cbp_from_type = u8::try_from(
                    [
                        0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 15, 15, 15, 15, 31, 31, 31, 31,
                        47, 47, 47, 47,
                    ][v],
                )
                .unwrap_or(0);
            }
        }
        SliceKind::P | SliceKind::Sp => {
            if mb_type < 5 {
                shape = match mb_type {
                    0 => MbShape::Inter16,
                    1 => MbShape::Inter16x8,
                    2 => MbShape::Inter8x16,
                    _ => MbShape::Inter8x8,
                };
                if mb_type == 0 {
                    partitions.push(Partition {
                        bx: 0,
                        by: 0,
                        bw: 4,
                        bh: 4,
                        use_l0: true,
                        use_l1: false,
                        direct: false,
                    });
                } else if mb_type == 1 {
                    partitions.push(Partition {
                        bx: 0,
                        by: 0,
                        bw: 4,
                        bh: 2,
                        use_l0: true,
                        use_l1: false,
                        direct: false,
                    });
                    partitions.push(Partition {
                        bx: 0,
                        by: 2,
                        bw: 4,
                        bh: 2,
                        use_l0: true,
                        use_l1: false,
                        direct: false,
                    });
                } else if mb_type == 2 {
                    partitions.push(Partition {
                        bx: 0,
                        by: 0,
                        bw: 2,
                        bh: 4,
                        use_l0: true,
                        use_l1: false,
                        direct: false,
                    });
                    partitions.push(Partition {
                        bx: 2,
                        by: 0,
                        bw: 2,
                        bh: 4,
                        use_l0: true,
                        use_l1: false,
                        direct: false,
                    });
                }
            } else {
                let mt = mb_type - 5;
                if mt > 25 {
                    return Err(DecodeError::Invalid("mb_type in P slice"));
                }
                if mt == 0 {
                    shape = MbShape::IntraNxN;
                } else if mt == 25 {
                    shape = MbShape::Pcm;
                } else {
                    shape = MbShape::Intra16;
                    let v = (mt - 1) as usize;
                    intra16_mode = i32::try_from(v % 4).unwrap_or(0);
                    cbp_from_type = u8::try_from(
                        [
                            0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 15, 15, 15, 15, 31, 31, 31,
                            31, 47, 47, 47, 47,
                        ][v],
                    )
                    .unwrap_or(0);
                }
                is_intra = matches!(shape, MbShape::IntraNxN | MbShape::Intra16 | MbShape::Pcm);
            }
        }
        SliceKind::B => {
            if mb_type == 0 {
                shape = MbShape::Direct;
                partitions.push(Partition {
                    bx: 0,
                    by: 0,
                    bw: 4,
                    bh: 4,
                    use_l0: true,
                    use_l1: true,
                    direct: true,
                });
            } else if mb_type < 23 {
                // Use the canonical table from spec Table 7-16 encoded as
                // (partitions each with use_l0/use_l1); rebuilt below.
                let (parts, shp) = b_mb_partitions(mb_type);
                partitions = parts;
                shape = shp;
            } else {
                let mt = mb_type - 23;
                if mt > 25 {
                    return Err(DecodeError::Invalid("mb_type in B slice"));
                }
                if mt == 0 {
                    shape = MbShape::IntraNxN;
                } else if mt == 25 {
                    shape = MbShape::Pcm;
                } else {
                    shape = MbShape::Intra16;
                    let v = (mt - 1) as usize;
                    intra16_mode = i32::try_from(v % 4).unwrap_or(0);
                    cbp_from_type = u8::try_from(
                        [
                            0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 15, 15, 15, 15, 31, 31, 31,
                            31, 47, 47, 47, 47,
                        ][v],
                    )
                    .unwrap_or(0);
                }
                is_intra = matches!(shape, MbShape::IntraNxN | MbShape::Intra16 | MbShape::Pcm);
            }
        }
    }
    st.mb_is_intra[mb_idx] = is_intra;
    st.mb_intra4x4[mb_idx] = shape == MbShape::IntraNxN;
    st.mb_type[mb_idx] = u16::try_from(mb_type).unwrap_or(u16::MAX);
    let _ = (mb_x, mb_y);
    // I_PCM.
    if shape == MbShape::Pcm {
        r.skip_to_byte();
        let oy = (mb_y).cast_unsigned() as usize * 16;
        let ox = (mb_x).cast_unsigned() as usize * 16;
        for y in 0..16_usize {
            for x in 0..16_usize {
                pic.y[(oy + y) * pic.stride + ox + x] = r.read_byte_aligned()?;
            }
        }
        for y in 0..8_usize {
            for x in 0..8_usize {
                pic.u[((mb_y).cast_unsigned() as usize * 8 + y) * pic.stride_c
                    + (mb_x).cast_unsigned() as usize * 8
                    + x] = r.read_byte_aligned()?;
            }
        }
        for y in 0..8_usize {
            for x in 0..8_usize {
                pic.v[((mb_y).cast_unsigned() as usize * 8 + y) * pic.stride_c
                    + (mb_x).cast_unsigned() as usize * 8
                    + x] = r.read_byte_aligned()?;
            }
        }
        st.mb_qp[mb_idx] = 0;
        st.chroma_mode[mb_idx] = 0;
        // NOTE: the running QP predictor is preserved across I_PCM (the
        // zero above is only this MB's deblocking QP); the next MB's
        // mb_qp_delta derives from the pre-PCM running QP.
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
        st.mark_mb_coded(mb_x, mb_y);
        return Ok(());
    }
    // Intra prediction modes.
    let mut transform8_mb = false;
    if shape == MbShape::IntraNxN {
        if pps.transform_8x8 {
            transform8_mb = r.read_bit()? == 1;
        }
        if transform8_mb {
            for qy in 0..2_i32 {
                for qx in 0..2_i32 {
                    let mode = read_intra_mode(
                        r,
                        st,
                        slice_id,
                        mb_x,
                        mb_y,
                        qx * 2,
                        qy * 2,
                        pps.constrained_intra_pred,
                    )?;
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
                let mode = read_intra_mode(
                    r,
                    st,
                    slice_id,
                    mb_x,
                    mb_y,
                    bx,
                    by,
                    pps.constrained_intra_pred,
                )?;
                let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
                st.intra4[idx] = i8::try_from(mode).unwrap_or(-1);
            }
        }
    }
    if shape == MbShape::Intra16 {
        st.intra16[mb_idx] = i8::try_from(intra16_mode).unwrap_or(-1);
    }
    if is_intra {
        let chroma_mode = r.ue()?;
        if chroma_mode > 3 {
            return Err(DecodeError::Invalid("chroma pred mode"));
        }
        st.chroma_mode
            [(mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize] =
            i8::try_from(chroma_mode).unwrap_or(-1);
    }
    // Inter syntax.
    let mut transform8_allowed = pps.transform_8x8;
    if !is_intra && shape != MbShape::Direct {
        // Build partition groups: one group per 8x8 partition for Inter8x8,
        // otherwise one group per partition.
        let mut groups: Vec<Vec<Partition>> = Vec::new();
        if shape == MbShape::Inter8x8 {
            let mut sub_shapes: Vec<MbShape> = Vec::new();
            for i in 0..4_i32 {
                let (px, py) = ((i % 2) * 2, (i / 2) * 2);
                if ctx.kind == SliceKind::B {
                    let stype = r.ue()?;
                    let (parts, shp) = b_sub_partitions(stype, px, py)?;
                    sub_shapes.push(shp);
                    groups.push(parts);
                } else {
                    let stype = r.ue()?;
                    if stype > 3 {
                        return Err(DecodeError::Invalid("P sub_mb_type"));
                    }
                    let shp = [
                        MbShape::Inter16,
                        MbShape::Inter16x8,
                        MbShape::Inter8x16,
                        MbShape::Inter8x8,
                    ][stype as usize];
                    sub_shapes.push(shp);
                    let mut parts: Vec<Partition> = Vec::new();
                    push_sub_partitions(&mut parts, shp, px, py, false);
                    groups.push(parts);
                }
            }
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
            // Direct sub-partitions: derive now (no syntax follows for them).
            for g in &groups {
                for part in g {
                    if part.direct {
                        decode_direct_partition(st, ctx, dpb, slice_id, mb_x, mb_y, part, poc_curr);
                    }
                }
            }
        } else {
            for part in &partitions {
                groups.push(vec![*part]);
            }
        }
        let mb_level_ref = ctx.kind != SliceKind::B && mb_type == 4;
        // Reference indices. P mb_type 4 is P_8x8ref0: every sub-partition
        // uses ref 0 and no ref_idx syntax is coded at all. (B_8x8, mb_type
        // 22, codes refs per sub-partition like every other shape.)
        if mb_level_ref {
            let mb_ref = [0_i32; 2];
            for g in &groups {
                for part in g {
                    if part.use_l0 && !part.direct {
                        set_partition_ref(st, mb_x, mb_y, part, List::L0, mb_ref[0]);
                    }
                    if part.use_l1 && !part.direct {
                        set_partition_ref(st, mb_x, mb_y, part, List::L1, mb_ref[1]);
                    }
                }
            }
        } else {
            for list in [List::L0, List::L1] {
                let count = match list {
                    List::L0 => ctx.num_ref_l0,
                    List::L1 => ctx.num_ref_l1,
                };
                if list == List::L1 && ctx.kind != SliceKind::B {
                    continue;
                }
                for g in &groups {
                    let uses = g.iter().any(|part| {
                        (list == List::L0 && part.use_l0 && !part.direct)
                            || (list == List::L1 && part.use_l1 && !part.direct)
                    });
                    if !uses {
                        continue;
                    }
                    let ridx = read_ref_idx(r, count)?;
                    for part in g {
                        if (list == List::L0 && part.use_l0 && !part.direct)
                            || (list == List::L1 && part.use_l1 && !part.direct)
                        {
                            set_partition_ref(st, mb_x, mb_y, part, list, ridx);
                        }
                    }
                }
            }
        }
        // Motion vector differences.
        for list in [List::L0, List::L1] {
            if list == List::L1 && ctx.kind != SliceKind::B {
                continue;
            }
            for g in &groups {
                // Positional availability for this list's turn (mirrors
                // the CABAC pass): earlier groups count as available,
                // later groups stay unavailable during this pass.
                for part in g {
                    for yy in part.by..part.by + part.bh {
                        for xx in part.bx..part.bx + part.bw {
                            if let Some(idx) = st.block4_index(mb_x * 4 + xx, mb_y * 4 + yy) {
                                match list {
                                    List::L0 => st.coded4[idx] = true,
                                    List::L1 => st.coded4_l1[idx] = true,
                                }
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
                    let (cur_ref, cur_mv) = partition_ref_mv(st, mb_x, mb_y, part, list);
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
                    let _ = cur_mv;
                    let mvd_x = r.se()?;
                    let mvd_y = r.se()?;
                    let mv = (pred.0.saturating_add(mvd_x), pred.1.saturating_add(mvd_y));
                    fill_partition_mv(st, part, mb_x * 4, mb_y * 4, list, mv, cur_ref);
                }
            }
        }
    }
    if shape == MbShape::Direct {
        for by in 0..4_i32 {
            for bx in 0..4_i32 {
                let part = Partition {
                    bx,
                    by,
                    bw: 1,
                    bh: 1,
                    use_l0: true,
                    use_l1: true,
                    direct: true,
                };
                decode_direct_partition(st, ctx, dpb, slice_id, mb_x, mb_y, &part, poc_curr);
                st.mark_partition_coded(mb_x, mb_y, &part);
            }
        }
        transform8_allowed = pps.transform_8x8 && sps.direct_8x8_inference;
    }
    // The parsed IntraNxN transform_size_8x8_flag (read with the modes
    // above) is kept; st_flag_transform8 only reports stale picture state
    // from a previous picture at this index before it is stored below.
    // CBP + QP.
    let (cbp_luma, cbp_chroma) = if shape == MbShape::Intra16 {
        (cbp_from_type & 15, cbp_from_type >> 4)
    } else {
        let cbp_raw = r.ue()?;
        if cbp_raw > 47 {
            return Err(DecodeError::Invalid("cbp"));
        }
        let mapped = if shape == MbShape::IntraNxN {
            GOLOMB_TO_INTRA4X4_CBP[cbp_raw as usize]
        } else {
            GOLOMB_TO_INTER_CBP[cbp_raw as usize]
        };
        (mapped & 15, mapped >> 4)
    };
    st.cbp_luma[mb_idx] = cbp_luma;
    st.cbp_chroma[mb_idx] = cbp_chroma;
    // transform_8x8 flag for inter MBs (after CBP).
    if !is_intra && transform8_allowed && cbp_luma != 0 {
        transform8_mb = r.read_bit()? == 1;
    }
    st.transform8[mb_idx] = transform8_mb;
    let prev_qp = state.qscale;
    let qp = if cbp_luma != 0 || cbp_chroma != 0 || shape == MbShape::Intra16 {
        let dq = r.se()?;
        if !(-26..=25).contains(&dq) {
            return Err(DecodeError::Invalid("mb_qp_delta"));
        }
        prev_qp.saturating_add(dq).rem_euclid(52)
    } else {
        prev_qp
    };
    state.qscale = qp;
    st.mb_qp[mb_idx] = u8::try_from(qp.clamp(0, 51)).unwrap_or(0);
    let qp_chroma_b = crate::mb::chroma_qp(qp, pps.chroma_qp_offset);
    let qp_chroma_r = crate::mb::chroma_qp(qp, pps.second_chroma_qp_offset);
    // Residuals.
    let mut luma_levels: [[i32; 16]; 16] = [[0; 16]; 16];
    let mut luma_8x8_levels: [[i32; 64]; 4] = [[0; 64]; 4];
    let mut luma_dc_levels = [0_i32; 16];
    let mut chroma_dc_u = [0_i32; 4];
    let mut chroma_dc_v = [0_i32; 4];
    let mut chroma_ac_levels: [[i32; 16]; 8] = [[0; 16]; 8];
    if cbp_luma != 0 || cbp_chroma != 0 || shape == MbShape::Intra16 {
        decode_residuals_cavlc(
            r,
            st,
            slice_id,
            mb_x,
            mb_y,
            shape,
            cbp_luma,
            cbp_chroma,
            transform8_mb,
            &mut luma_levels,
            &mut luma_8x8_levels,
            &mut luma_dc_levels,
            &mut chroma_dc_u,
            &mut chroma_dc_v,
            &mut chroma_ac_levels,
        )?;
    }
    // Reconstruction.
    reconstruct_mb_cavlc(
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
        &chroma_ac_levels,
    );
    if is_intra {
        st.mark_mb_coded(mb_x, mb_y);
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
fn read_intra_mode(
    r: &mut BitReader<'_>,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    bx: i32,
    by: i32,
    constrained_intra_pred: bool,
) -> Res<i32> {
    let pred = most_probable_intra_mode(st, slice_id, mb_x, mb_y, bx, by, constrained_intra_pred);
    if r.read_bit()? == 1 {
        Ok(pred)
    } else {
        let rem = r.read_bits(3)?;
        let rem = i32::try_from(rem).map_err(|_| DecodeError::Invalid("intra mode"))?;
        Ok(rem + i32::from(rem >= pred))
    }
}

fn push_sub_partitions(out: &mut Vec<Partition>, shape: MbShape, px: i32, py: i32, is_b: bool) {
    match shape {
        MbShape::Inter16 => out.push(Partition {
            bx: px,
            by: py,
            bw: 2,
            bh: 2,
            use_l0: true,
            use_l1: is_b,
            direct: false,
        }),
        MbShape::Inter16x8 => {
            out.push(Partition {
                bx: px,
                by: py,
                bw: 2,
                bh: 1,
                use_l0: true,
                use_l1: is_b,
                direct: false,
            });
            out.push(Partition {
                bx: px,
                by: py + 1,
                bw: 2,
                bh: 1,
                use_l0: true,
                use_l1: is_b,
                direct: false,
            });
        }
        MbShape::Inter8x16 => {
            out.push(Partition {
                bx: px,
                by: py,
                bw: 1,
                bh: 2,
                use_l0: true,
                use_l1: is_b,
                direct: false,
            });
            out.push(Partition {
                bx: px + 1,
                by: py,
                bw: 1,
                bh: 2,
                use_l0: true,
                use_l1: is_b,
                direct: false,
            });
        }
        MbShape::Inter8x8 => {
            for sy in 0..2 {
                for sx in 0..2 {
                    out.push(Partition {
                        bx: px + sx,
                        by: py + sy,
                        bw: 1,
                        bh: 1,
                        use_l0: true,
                        use_l1: is_b,
                        direct: false,
                    });
                }
            }
        }
        _ => {}
    }
}

/// B-slice `mb_type` → partition list + shape (spec Table 7-16).
fn b_mb_partitions(mb_type: u32) -> (Vec<Partition>, MbShape) {
    // Entries: (partitions as (bx,by,bw,bh,use_l0,use_l1))
    let p = |bx: i32, by: i32, bw: i32, bh: i32, l0: bool, l1: bool| Partition {
        bx,
        by,
        bw,
        bh,
        use_l0: l0,
        use_l1: l1,
        direct: false,
    };
    match mb_type {
        1 => (vec![p(0, 0, 4, 4, true, false)], MbShape::Inter16),
        2 => (vec![p(0, 0, 4, 4, false, true)], MbShape::Inter16),
        3 => (vec![p(0, 0, 4, 4, true, true)], MbShape::Inter16),
        4 => (
            vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, true, false)],
            MbShape::Inter16x8,
        ),
        5 => (
            vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, true, false)],
            MbShape::Inter8x16,
        ),
        6 => (
            vec![p(0, 0, 4, 2, false, true), p(0, 2, 4, 2, false, true)],
            MbShape::Inter16x8,
        ),
        7 => (
            vec![p(0, 0, 2, 4, false, true), p(2, 0, 2, 4, false, true)],
            MbShape::Inter8x16,
        ),
        8 => (
            vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, false, true)],
            MbShape::Inter16x8,
        ),
        9 => (
            vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, false, true)],
            MbShape::Inter8x16,
        ),
        10 => (
            vec![p(0, 0, 4, 2, false, true), p(0, 2, 4, 2, true, false)],
            MbShape::Inter16x8,
        ),
        11 => (
            vec![p(0, 0, 2, 4, false, true), p(2, 0, 2, 4, true, false)],
            MbShape::Inter8x16,
        ),
        12 => (
            vec![p(0, 0, 4, 2, true, false), p(0, 2, 4, 2, true, true)],
            MbShape::Inter16x8,
        ),
        13 => (
            vec![p(0, 0, 2, 4, true, false), p(2, 0, 2, 4, true, true)],
            MbShape::Inter8x16,
        ),
        14 => (
            vec![p(0, 0, 4, 2, false, true), p(0, 2, 4, 2, true, true)],
            MbShape::Inter16x8,
        ),
        15 => (
            vec![p(0, 0, 2, 4, false, true), p(2, 0, 2, 4, true, true)],
            MbShape::Inter8x16,
        ),
        16 => (
            vec![p(0, 0, 4, 2, true, true), p(0, 2, 4, 2, true, false)],
            MbShape::Inter16x8,
        ),
        17 => (
            vec![p(0, 0, 2, 4, true, true), p(2, 0, 2, 4, true, false)],
            MbShape::Inter8x16,
        ),
        18 => (
            vec![p(0, 0, 4, 2, true, true), p(0, 2, 4, 2, false, true)],
            MbShape::Inter16x8,
        ),
        19 => (
            vec![p(0, 0, 2, 4, true, true), p(2, 0, 2, 4, false, true)],
            MbShape::Inter8x16,
        ),
        20 => (
            vec![p(0, 0, 4, 2, true, true), p(0, 2, 4, 2, true, true)],
            MbShape::Inter16x8,
        ),
        21 => (
            vec![p(0, 0, 2, 4, true, true), p(2, 0, 2, 4, true, true)],
            MbShape::Inter8x16,
        ),
        _ => (Vec::new(), MbShape::Inter8x8),
    }
}

/// B `sub_mb_type` \u2192 partitions (spec Table 7-17).
fn b_sub_partitions(stype: u32, px: i32, py: i32) -> Res<(Vec<Partition>, MbShape)> {
    let p = |bx: i32, by: i32, bw: i32, bh: i32, l0: bool, l1: bool, d: bool| Partition {
        bx,
        by,
        bw,
        bh,
        use_l0: l0,
        use_l1: l1,
        direct: d,
    };
    let out = match stype {
        0 => (vec![p(px, py, 2, 2, true, true, true)], MbShape::Direct),
        1 => (vec![p(px, py, 2, 2, true, false, false)], MbShape::Inter16),
        2 => (vec![p(px, py, 2, 2, false, true, false)], MbShape::Inter16),
        3 => (vec![p(px, py, 2, 2, true, true, false)], MbShape::Inter16),
        4 => (
            vec![
                p(px, py, 2, 1, true, false, false),
                p(px, py + 1, 2, 1, true, false, false),
            ],
            MbShape::Inter16x8,
        ),
        5 => (
            vec![
                p(px, py, 1, 2, true, false, false),
                p(px + 1, py, 1, 2, true, false, false),
            ],
            MbShape::Inter8x16,
        ),
        6 => (
            vec![
                p(px, py, 2, 1, false, true, false),
                p(px, py + 1, 2, 1, false, true, false),
            ],
            MbShape::Inter16x8,
        ),
        7 => (
            vec![
                p(px, py, 1, 2, false, true, false),
                p(px + 1, py, 1, 2, false, true, false),
            ],
            MbShape::Inter8x16,
        ),
        8 => (
            vec![
                p(px, py, 2, 1, true, true, false),
                p(px, py + 1, 2, 1, true, true, false),
            ],
            MbShape::Inter16x8,
        ),
        9 => (
            vec![
                p(px, py, 1, 2, true, true, false),
                p(px + 1, py, 1, 2, true, true, false),
            ],
            MbShape::Inter8x16,
        ),
        10 => (
            vec![
                p(px, py, 1, 1, true, false, false),
                p(px + 1, py, 1, 1, true, false, false),
                p(px, py + 1, 1, 1, true, false, false),
                p(px + 1, py + 1, 1, 1, true, false, false),
            ],
            MbShape::Inter8x8,
        ),
        11 => (
            vec![
                p(px, py, 1, 1, false, true, false),
                p(px + 1, py, 1, 1, false, true, false),
                p(px, py + 1, 1, 1, false, true, false),
                p(px + 1, py + 1, 1, 1, false, true, false),
            ],
            MbShape::Inter8x8,
        ),
        12 => (
            vec![
                p(px, py, 1, 1, true, true, false),
                p(px + 1, py, 1, 1, true, true, false),
                p(px, py + 1, 1, 1, true, true, false),
                p(px + 1, py + 1, 1, 1, true, true, false),
            ],
            MbShape::Inter8x8,
        ),
        _ => return Err(DecodeError::Invalid("B sub_mb_type")),
    };
    Ok(out)
}

fn set_partition_ref(
    st: &mut MbState,
    mb_x: i32,
    mb_y: i32,
    part: &Partition,
    list: List,
    ridx: i32,
) {
    for yy in part.by..part.by + part.bh {
        for xx in part.bx..part.bx + part.bw {
            let idx = st.w4() * (mb_y * 4 + yy).cast_unsigned() as usize
                + (mb_x * 4 + xx).cast_unsigned() as usize;
            match list {
                List::L0 => st.ref_l0[idx] = i8::try_from(ridx).unwrap_or(-1),
                List::L1 => st.ref_l1[idx] = i8::try_from(ridx).unwrap_or(-1),
            }
        }
    }
}

fn partition_ref_mv(
    st: &MbState,
    mb_x: i32,
    mb_y: i32,
    part: &Partition,
    list: List,
) -> (i32, (i32, i32)) {
    let idx = st.w4() * (mb_y * 4 + part.by).cast_unsigned() as usize
        + (mb_x * 4 + part.bx).cast_unsigned() as usize;
    match list {
        List::L0 => (i32::from(st.ref_l0[idx].max(0)), st.mv_l0[idx]),
        List::L1 => (i32::from(st.ref_l1[idx].max(0)), st.mv_l1[idx]),
    }
}

/// Temporal/spatial direct derivation for one partition (spec §8.4.1.3).
#[allow(
    clippy::too_many_arguments,
    reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
)]
pub(crate) fn decode_direct_partition(
    st: &mut MbState,
    ctx: &SliceCtx,
    dpb: &[Picture],
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    part: &Partition,
    poc_curr: i32,
) {
    // Spatial direct (spec §8.4.1.2.2): ONE derivation per macroblock from
    // the MB-level neighbours (A/B/C around the MB origin, the standard
    // median predictor at min-ref), then per-block colZeroFlag zeroing.
    let spatial_derived = if ctx.direct_spatial {
        Some(spatial_direct_mb(st, ctx, slice_id, mb_x, mb_y))
    } else {
        None
    };
    for yy in part.by..part.by + part.bh {
        for xx in part.bx..part.bx + part.bw {
            let bx = mb_x * 4 + xx;
            let by = mb_y * 4 + yy;
            let idx = st.w4() * (by).cast_unsigned() as usize + (bx).cast_unsigned() as usize;
            // Positional availability is marked separately at the
            // partition's own turn (per-list group marking in the MV
            // passes; whole-MB direct marks after derivation) so later
            // groups stay unavailable during earlier predictions.
            st.direct4[idx] = true;
            if let Some((mv0_base, ref0, mv1_base, ref1, direct_zero)) = spatial_derived {
                let cz = !direct_zero && col_zero_flag(ctx, dpb, mb_x, mb_y, xx, yy);
                let mv0 = if cz && ref0 == 0 { (0, 0) } else { mv0_base };
                let mv1 = if cz && ref1 == 0 { (0, 0) } else { mv1_base };
                st.mv_l0[idx] = mv0;
                st.ref_l0[idx] = i8::try_from(ref0).unwrap_or(-1);
                st.mv_l1[idx] = mv1;
                st.ref_l1[idx] = i8::try_from(ref1).unwrap_or(-1);
            } else {
                let (cbx, cby) = if ctx.direct_8x8_inference {
                    (mb_x * 4 + ((xx / 2) * 3), mb_y * 4 + ((yy / 2) * 3))
                } else {
                    (bx, by)
                };
                let (mv0, ref0, mv1) = temporal_direct_block(st, ctx, dpb, cbx, cby, poc_curr);
                st.mv_l0[idx] = mv0;
                st.ref_l0[idx] = i8::try_from(ref0).unwrap_or(-1);
                st.mv_l1[idx] = mv1;
                st.ref_l1[idx] = 0;
            }
        }
    }
}

/// Spatial direct derivation (spec §8.4.1.2.2): MB-level neighbours
/// A (left MB's top-right block), B (top MB's top-left), C (top-right MB's
/// top-left, D-substituted when unavailable); per list the minimum ref
/// among available neighbours wins, MV from the standard median predictor.
/// Returns (mv0, ref0, mv1, ref1, `direct_zero`).
fn spatial_direct_mb(
    st: &MbState,
    _ctx: &SliceCtx,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
) -> ((i32, i32), i32, (i32, i32), i32, bool) {
    use crate::mb::{neighbour_mv, pred_motion};
    let mut refs = [-1_i32; 2];
    let mut mvs = [(0_i32, 0_i32); 2];
    for (li, list) in [List::L0, List::L1].into_iter().enumerate() {
        let (a, a_ref) = neighbour_mv(st, slice_id, mb_x, mb_y, mb_x * 4 - 1, mb_y * 4, list);
        let (b, b_ref) = neighbour_mv(st, slice_id, mb_x, mb_y, mb_x * 4, mb_y * 4 - 1, list);
        let (mut c, mut c_ref) =
            neighbour_mv(st, slice_id, mb_x, mb_y, mb_x * 4 + 4, mb_y * 4 - 1, list);
        if !st.block_decoded_in_slice(mb_x * 4 + 4, mb_y * 4 - 1, slice_id, list) {
            let (d, d_ref) =
                neighbour_mv(st, slice_id, mb_x, mb_y, mb_x * 4 - 1, mb_y * 4 - 1, list);
            c = d;
            c_ref = d_ref;
        }
        let _ = (a, b, c);
        let mut best = -1_i32;
        for r in [a_ref, b_ref, c_ref] {
            if r >= 0 && (best < 0 || r < best) {
                best = r;
            }
        }
        refs[li] = best;
        if best >= 0 {
            mvs[li] = pred_motion(
                st,
                slice_id,
                mb_x,
                mb_y,
                mb_x * 4,
                mb_y * 4,
                4,
                4,
                list,
                best,
                0,
            );
        }
    }
    let direct_zero = refs[0] < 0 && refs[1] < 0;
    if direct_zero {
        refs = [0, 0];
        mvs = [(0, 0), (0, 0)];
    }
    (mvs[0], refs[0], mvs[1], refs[1], direct_zero)
}

/// colZeroFlag (spec §8.4.1.2.2): colocated block in `RefPicList1`[0] has
/// refIdx 0 (L0 preferred, else L1) with both MV components within ±1.
/// Under `direct_8x8_inference` the colocated block is the 8x8's MB-corner.
fn col_zero_flag(ctx: &SliceCtx, dpb: &[Picture], mb_x: i32, mb_y: i32, xx: i32, yy: i32) -> bool {
    let Some(col_entry) = ctx.refs1.first() else {
        return false;
    };
    if col_entry.is_long_term {
        return false;
    }
    let Some(col) = dpb.get(col_entry.dpb_index) else {
        return false;
    };
    let (cbx, cby) = if ctx.direct_8x8_inference {
        (mb_x * 4 + (xx / 2) * 3, mb_y * 4 + (yy / 2) * 3)
    } else {
        (mb_x * 4 + xx, mb_y * 4 + yy)
    };
    let w4 = i32::try_from(col.coded_w / 4).unwrap_or(0);
    let blk = (cby * w4 + cbx).cast_unsigned() as usize;
    let (cref, cmv) = if col.ref_l0.get(blk).copied().unwrap_or(-1) >= 0 {
        (
            i32::from(col.ref_l0[blk]),
            col.mv_l0.get(blk).copied().unwrap_or((0, 0)),
        )
    } else if col.ref_l1.get(blk).copied().unwrap_or(-1) >= 0 {
        (
            i32::from(col.ref_l1[blk]),
            col.mv_l1.get(blk).copied().unwrap_or((0, 0)),
        )
    } else {
        return false;
    };
    cref == 0 && cmv.0.abs() <= 1 && cmv.1.abs() <= 1
}

fn temporal_direct_block(
    st: &MbState,
    ctx: &SliceCtx,
    dpb: &[Picture],
    bx: i32,
    by: i32,
    poc_curr: i32,
) -> ((i32, i32), i32, (i32, i32)) {
    let _ = st;
    let Some(col_entry) = ctx.refs1.first() else {
        return ((0, 0), 0, (0, 0));
    };
    let Some(col) = dpb.get(col_entry.dpb_index) else {
        return ((0, 0), 0, (0, 0));
    };
    let w4 = i32::try_from(col.coded_w / 4).unwrap_or(0);
    let blk = (by * w4 + bx).cast_unsigned() as usize;
    let mb_col_idx = (by.div_euclid(4)).cast_unsigned() as usize * (col.coded_w / 16)
        + (bx.div_euclid(4)).cast_unsigned() as usize;
    let col_intra = col.mb_is_intra.get(mb_col_idx).copied().unwrap_or(true);
    if col_intra {
        return ((0, 0), 0, (0, 0));
    }
    let (col_mv, col_pocs, col_refs): ((i32, i32), &[i32], bool) =
        if col.ref_l0.get(blk).copied().unwrap_or(-1) >= 0 {
            (
                col.mv_l0.get(blk).copied().unwrap_or((0, 0)),
                &col.ref_pocs_l0,
                true,
            )
        } else if col.ref_l1.get(blk).copied().unwrap_or(-1) >= 0 {
            (
                col.mv_l1.get(blk).copied().unwrap_or((0, 0)),
                &col.ref_pocs_l1,
                false,
            )
        } else {
            return ((0, 0), 0, (0, 0));
        };
    let old_ref = if col.ref_l0.get(blk).copied().unwrap_or(-1) >= 0 {
        col.ref_l0[blk]
    } else {
        col.ref_l1[blk]
    };
    let _ = col_refs;
    // Per-block POC recorded against the coding slice's own reference
    // list; fall back to the picture-level list only for pictures whose
    // block vectors were never populated (encoder-side stubs).
    let blk_poc = if col.ref_l0.get(blk).copied().unwrap_or(-1) >= 0 {
        col.ref_poc_blk_l0.get(blk).copied()
    } else {
        col.ref_poc_blk_l1.get(blk).copied()
    };
    let old_poc = blk_poc.or_else(|| {
        col_pocs
            .get((old_ref.max(0)).cast_unsigned() as usize)
            .copied()
    });
    let ref0 = old_poc
        .and_then(|p| ctx.refs0.iter().position(|e| e.poc == p))
        .unwrap_or(0);
    let ref0_i = i32::try_from(ref0).unwrap_or(0);
    let poc_ref0 = ctx.refs0.get(ref0).map_or(poc_curr, |e| e.poc);
    let is_long = ctx.refs0.get(ref0).is_some_and(|e| e.is_long_term);
    let scale = direct_scale_factor(poc_curr, col.poc, poc_ref0, is_long);
    let mv0 = (scale_mv_col(scale, col_mv.0), scale_mv_col(scale, col_mv.1));
    (mv0, ref0_i, (mv0.0 - col_mv.0, mv0.1 - col_mv.1))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_skip_mb(
    pic: &mut Picture,
    st: &mut MbState,
    ctx: &SliceCtx,
    dpb: &[Picture],
    pps: &PicParams,
    scaling: &crate::params::ScalingLists,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    poc_curr: i32,
    prev_qp: i32,
    qp_chroma_b: i32,
    qp_chroma_r: i32,
) {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    st.mb_qp[mb_idx] = u8::try_from(prev_qp.clamp(0, 51)).unwrap_or(0);
    st.mb_is_intra[mb_idx] = false;
    st.mb_intra4x4[mb_idx] = false;
    if ctx.kind == SliceKind::B {
        let part = Partition {
            bx: 0,
            by: 0,
            bw: 4,
            bh: 4,
            use_l0: true,
            use_l1: true,
            direct: true,
        };
        decode_direct_partition(st, ctx, dpb, slice_id, mb_x, mb_y, &part, poc_curr);
        st.mark_partition_coded(mb_x, mb_y, &part);
    } else {
        // P_Skip (spec §8.4.1.3): MVP is (0,0) when neighbour A or B is
        // unavailable, or is a ref-0 zero MV; otherwise the median predictor.
        let (px, py) = (mb_x * 4, mb_y * 4);
        let a_avail = st.block_decoded_in_slice(px - 1, py, slice_id, List::L0);
        let b_avail = st.block_decoded_in_slice(px, py - 1, slice_id, List::L0);
        let (a_mv, a_ref) = crate::mb::neighbour_mv(st, slice_id, mb_x, mb_y, px - 1, py, List::L0);
        let (b_mv, b_ref) = crate::mb::neighbour_mv(st, slice_id, mb_x, mb_y, px, py - 1, List::L0);
        let mv = if !a_avail
            || !b_avail
            || (a_ref == 0 && a_mv == (0, 0))
            || (b_ref == 0 && b_mv == (0, 0))
        {
            (0, 0)
        } else {
            pred_motion(st, slice_id, mb_x, mb_y, px, py, 4, 4, List::L0, 0, 0)
        };
        for yy in 0..4_i32 {
            for xx in 0..4_i32 {
                let idx = st.w4() * (mb_y * 4 + yy).cast_unsigned() as usize
                    + (mb_x * 4 + xx).cast_unsigned() as usize;
                st.coded4[idx] = true;
                st.mv_l0[idx] = mv;
                st.ref_l0[idx] = 0;
                st.mv_l1[idx] = (0, 0);
                st.ref_l1[idx] = -1;
            }
        }
    }
    // Reconstruct with zero residual (motion-compensated copy).
    reconstruct_mb_cavlc(
        pic,
        dpb,
        st,
        ctx,
        pps,
        scaling,
        slice_id,
        mb_x,
        mb_y,
        false,
        false,
        prev_qp,
        qp_chroma_b,
        qp_chroma_r,
        &[[0; 16]; 16],
        &[[0; 64]; 4],
        &[0; 16],
        &[0; 4],
        &[0; 4],
        &[[0; 16]; 8],
    );
}

/// Neighbour non-zero count for a 4x4 luma block (spec §9.3.3.1.2).
fn nz_neighbour_luma(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32, bx: i32, by: i32) -> i32 {
    pred_non_zero(
        neighbour_nz(st, slice_id, mb_x * 4 + bx - 1, mb_y * 4 + by),
        neighbour_nz(st, slice_id, mb_x * 4 + bx, mb_y * 4 + by - 1),
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_residuals_cavlc(
    r: &mut BitReader<'_>,
    st: &mut MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    shape: MbShape,
    cbp_luma: u8,
    cbp_chroma: u8,
    transform8_mb: bool,
    luma_levels: &mut [[i32; 16]; 16],
    luma_8x8_levels: &mut [[i32; 64]; 4],
    luma_dc_levels: &mut [i32; 16],
    chroma_dc_u: &mut [i32; 4],
    chroma_dc_v: &mut [i32; 4],
    chroma_ac_levels: &mut [[i32; 16]; 8],
) -> Res<()> {
    let mb_idx = (mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize;
    if shape == MbShape::Intra16 {
        // Luma DC: nC from the neighbouring 4x4 blocks of block (0,0)
        // (spec §9.3.3.1.2), not from neighbouring DC blocks.
        let blk = decode_block(
            r,
            16,
            &ZIGZAG4,
            nz_neighbour_luma(st, slice_id, mb_x, mb_y, 0, 0),
        )?;
        luma_dc_levels.copy_from_slice(&blk.levels[..16]);
        st.nz_luma_dc[mb_idx] = u8::try_from(blk.total).unwrap_or(255);
        if cbp_luma != 0 {
            for &(bx, by) in &crate::mb::BLOCK4_ORDER {
                let i = (by * 4 + bx).cast_unsigned() as usize;
                let n_c = ac_neighbour_count(st, slice_id, mb_x, mb_y, bx, by);
                let blk = decode_block(r, 15, &ZIGZAG4[1..], n_c)?;
                luma_levels[i].copy_from_slice(&blk.levels[..16]);
                let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
                st.nz_luma4[idx] = u8::try_from(blk.total).unwrap_or(255);
                st.nz_luma_ac[mb_idx * 16 + i] = u8::try_from(blk.total).unwrap_or(255);
            }
        }
    } else if transform8_mb {
        for (q, levels8) in luma_8x8_levels.iter_mut().enumerate() {
            if cbp_luma & (1 << q) != 0 {
                let (qx, qy) = (
                    i32::try_from(q % 2).unwrap_or(0),
                    i32::try_from(q / 2).unwrap_or(0),
                );
                for seg in 0..4_usize {
                    // Segment = 16 coeffs of the 8x8 zigzag scan.
                    let scan_seg = &ZIGZAG8_CAVLC[seg * 16..(seg + 1) * 16];
                    // nC from the top-left 4x4 position of the segment.
                    let (sbx, sby) = seg_origin(seg);
                    let n_c =
                        nz_neighbour_luma(st, slice_id, mb_x, mb_y, qx * 2 + sbx, qy * 2 + sby);
                    let blk = decode_block(r, 16, scan_seg, n_c)?;
                    for &pos in scan_seg {
                        levels8[usize::from(pos)] = blk.levels[usize::from(pos)];
                    }
                    let _ = i_unused();
                    let idx4 = st
                        .block4_index(mb_x * 4 + qx * 2 + sbx, mb_y * 4 + qy * 2 + sby)
                        .unwrap_or(0);
                    st.nz_luma4[idx4] = u8::try_from(blk.total).unwrap_or(255);
                }
            }
        }
    } else {
        for (qi, &(bx, by)) in crate::mb::BLOCK4_ORDER.iter().enumerate() {
            if cbp_luma & (1 << (qi / 4)) != 0 {
                let i = (by * 4 + bx).cast_unsigned() as usize;
                let n_c = nz_neighbour_luma(st, slice_id, mb_x, mb_y, bx, by);
                let blk = decode_block(r, 16, &ZIGZAG4, n_c)?;
                luma_levels[i].copy_from_slice(&blk.levels[..16]);
                let idx = st.block4_index(mb_x * 4 + bx, mb_y * 4 + by).unwrap_or(0);
                st.nz_luma4[idx] = u8::try_from(blk.total).unwrap_or(255);
            }
        }
    }
    // Chroma DC.
    if cbp_chroma != 0 {
        let scan_dc: [u8; 4] = [0, 1, 2, 3];
        let bu = decode_block(r, 4, &scan_dc, 0)?;
        chroma_dc_u.copy_from_slice(&bu.levels[..4]);
        st.nz_chroma_dc_u[mb_idx] = u8::try_from(bu.total).unwrap_or(255);
        let bv = decode_block(r, 4, &scan_dc, 0)?;
        chroma_dc_v.copy_from_slice(&bv.levels[..4]);
        st.nz_chroma_dc_v[mb_idx] = u8::try_from(bv.total).unwrap_or(255);
        if cbp_chroma == 2 {
            // AC blocks: comp 0 (Cb) blocks 0..4, comp 1 (Cr) blocks 4..8 in
            // raster (cx, cy) order.
            for comp in 0..2_usize {
                for bi in 0..4_usize {
                    let (cx, cy) = (
                        i32::try_from(bi % 2).unwrap_or(0),
                        i32::try_from(bi / 2).unwrap_or(0),
                    );
                    let n_c = chroma_ac_n_c(st, slice_id, mb_x, mb_y, comp, cx, cy);
                    let blk = decode_block(r, 15, &ZIGZAG4[1..], n_c)?;
                    chroma_ac_levels[comp * 4 + bi].copy_from_slice(&blk.levels[..16]);
                    st.nz_chroma_ac[mb_idx * 8 + comp * 4 + bi] =
                        u8::try_from(blk.total).unwrap_or(255);
                }
            }
        }
    }
    Ok(())
}

const fn i_unused() -> i32 {
    0
}

/// Top-left 4x4 quadrant of each 16-coeff segment of the 8x8 CAVLC scan
/// (segments split the scan into four 4x4 groups in the spec ordering:
/// positions of the first entry of each segment in the 8x8 block).
const fn seg_origin(seg: usize) -> (i32, i32) {
    // Segment first positions (x, y) in the 8x8 block for CAVLC chunks:
    // derived from ZIGZAG8_CAVLC chunk starts (16*i).
    match seg {
        0 => (0, 0),
        1 => (1, 0),
        2 => (0, 1),
        _ => (1, 1),
    }
}

fn ac_neighbour_count(st: &MbState, slice_id: u32, mb_x: i32, mb_y: i32, bx: i32, by: i32) -> i32 {
    pred_non_zero(
        neighbour_nz(st, slice_id, mb_x * 4 + bx - 1, mb_y * 4 + by),
        neighbour_nz(st, slice_id, mb_x * 4 + bx, mb_y * 4 + by - 1),
    )
}

fn chroma_ac_n_c(
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    comp: usize,
    cx: i32,
    cy: i32,
) -> i32 {
    let count = |mx: i32, my: i32, ccx: usize, ccy: usize| -> i32 {
        match st.mb_available(mx, my, slice_id) {
            Some(idx) => i32::from(st.nz_chroma_ac[idx * 8 + comp * 4 + ccy * 2 + ccx]),
            None => 64,
        }
    };
    let left = if cx > 0 {
        count(
            mb_x,
            mb_y,
            (cx - 1).cast_unsigned() as usize,
            (cy).cast_unsigned() as usize,
        )
    } else {
        count(mb_x - 1, mb_y, 1, (cy).cast_unsigned() as usize)
    };
    let top = if cy > 0 {
        count(
            mb_x,
            mb_y,
            (cx).cast_unsigned() as usize,
            (cy - 1).cast_unsigned() as usize,
        )
    } else {
        count(mb_x, mb_y - 1, (cx).cast_unsigned() as usize, 1)
    };
    pred_non_zero(left, top)
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass syntax process kept in spec order; splitting would obscure the mirrored element sequence"
)]
pub(crate) fn reconstruct_mb_cavlc(
    pic: &mut Picture,
    dpb: &[Picture],
    st: &mut MbState,
    ctx: &SliceCtx,
    pps: &PicParams,
    scaling: &crate::params::ScalingLists,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
    intra16: bool,
    transform8_mb_in: bool,
    qp: i32,
    qp_chroma_b: i32,
    qp_chroma_r: i32,
    luma_levels: &[[i32; 16]; 16],
    luma_8x8_levels: &[[i32; 64]; 4],
    luma_dc_levels: &[i32; 16],
    chroma_dc_u: &[i32; 4],
    chroma_dc_v: &[i32; 4],
    chroma_ac_levels: &[[i32; 16]; 8],
) {
    let transform8_mb = transform8_mb_in;
    let _ = pps;
    let is_intra =
        st.mb_is_intra[(mb_y).cast_unsigned() as usize * st.mb_w + (mb_x).cast_unsigned() as usize];
    let x0 = (mb_x).cast_unsigned() as usize * 16;
    let y0 = (mb_y).cast_unsigned() as usize * 16;
    if is_intra && intra16 {
        let mut pred = [0_u8; 256];
        {
            let pic_ref = &*pic;
            predict_intra16_mb(pic_ref, st, slice_id, mb_x, mb_y, &mut pred);
        }
        let had = crate::mb::hadamard4_dc(luma_dc_levels);
        let qmul = (crate::mb::level_scale4(qp, 0) * i32::from(scaling.list4[0][0]))
            << (qp.div_euclid(6) + 2);
        for i in 0..16_usize {
            let (bx, by) = (i % 4, i / 4);
            let mut deq = dequant4(&luma_levels[i], qp, &scaling.list4[0]);
            deq[0] = i32::try_from(
                (((i64::from(had[i]) * i64::from(qmul)) + 128) >> 8)
                    .clamp(-(1_i64 << 27), 1_i64 << 27),
            )
            .unwrap_or(0);
            let mut block_pred = [0_u8; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    block_pred[y * 4 + x] = pred[(by * 4 + y) * 16 + bx * 4 + x];
                }
            }
            add_residual4_to_pic(
                pic,
                x0 + bx * 4,
                y0 + by * 4,
                &mut deq,
                &block_pred,
                0,
                false,
            );
        }
        let (pu, pv) = chroma_preds_intra(pic, st, slice_id, mb_x, mb_y);
        reconstruct_chroma(
            pic,
            scaling,
            mb_x,
            mb_y,
            true,
            qp_chroma_b,
            qp_chroma_r,
            chroma_dc_u,
            chroma_dc_v,
            chroma_ac_levels,
            &pu,
            &pv,
        );
        return;
    }
    if is_intra {
        // Intra NxN: sequential per-block prediction using the picture.
        if transform8_mb {
            for (q, levels8) in luma_8x8_levels.iter().enumerate() {
                let (qx, qy) = (
                    i32::try_from(q % 2).unwrap_or(0),
                    i32::try_from(q / 2).unwrap_or(0),
                );
                let mut pred8 = [0_u8; 64];
                {
                    let pic_ref = &*pic;
                    predict_intra_block8(pic_ref, st, slice_id, mb_x, mb_y, qx, qy, &mut pred8);
                }
                let mut deq = dequant8(levels8, qp, &scaling.list8[0]);
                let mut out8 = [0_i32; 64];
                crate::mb::idct8(&mut deq, &mut out8);
                for y in 0..8_usize {
                    for x in 0..8_usize {
                        let idx = y * 8 + x;
                        let v = i32::from(pred8[idx]) + out8[idx];
                        pic.y[(y0 + (qy).cast_unsigned() as usize * 8 + y) * pic.stride
                            + x0
                            + (qx).cast_unsigned() as usize * 8
                            + x] = crate::mb::clip1(v);
                    }
                }
            }
        } else {
            for &(bx, by) in &crate::mb::BLOCK4_ORDER {
                let i = (by * 4 + bx).cast_unsigned() as usize;
                let mut pred = [0_u8; 16];
                {
                    let pic_ref = &*pic;
                    predict_intra_block4(pic_ref, st, slice_id, mb_x, mb_y, bx, by, &mut pred);
                }
                let mut deq = dequant4(&luma_levels[i], qp, &scaling.list4[0]);
                add_residual4_to_pic(
                    pic,
                    x0 + (bx).cast_unsigned() as usize * 4,
                    y0 + (by).cast_unsigned() as usize * 4,
                    &mut deq,
                    &pred,
                    0,
                    false,
                );
            }
        }
        let (pu, pv) = chroma_preds_intra(pic, st, slice_id, mb_x, mb_y);
        reconstruct_chroma(
            pic,
            scaling,
            mb_x,
            mb_y,
            true,
            qp_chroma_b,
            qp_chroma_r,
            chroma_dc_u,
            chroma_dc_v,
            chroma_ac_levels,
            &pu,
            &pv,
        );
        return;
    }
    // Inter / direct.
    let mut pred = MbPrediction::default();
    predict_inter_mb(st, dpb, ctx, mb_x, mb_y, &mut pred);
    if transform8_mb {
        for (q, levels8) in luma_8x8_levels.iter().enumerate() {
            let (qx, qy) = (q % 2, q / 2);
            let mut deq = dequant8(levels8, qp, &scaling.list8[1]);
            let mut out8 = [0_i32; 64];
            crate::mb::idct8(&mut deq, &mut out8);
            for y in 0..8_usize {
                for x in 0..8_usize {
                    let idx = y * 8 + x;
                    let v = i32::from(pred.luma[(qy * 8 + y) * 16 + qx * 8 + x]) + out8[idx];
                    pic.y[(y0 + qy * 8 + y) * pic.stride + x0 + qx * 8 + x] = crate::mb::clip1(v);
                }
            }
        }
    } else {
        for (i, levels) in luma_levels.iter().enumerate() {
            let (bx, by) = (i % 4, i / 4);
            let mut block_pred = [0_u8; 16];
            for y in 0..4_usize {
                for x in 0..4_usize {
                    block_pred[y * 4 + x] = pred.luma[(by * 4 + y) * 16 + bx * 4 + x];
                }
            }
            let mut deq = dequant4(levels, qp, &scaling.list4[scaling_list4_index(false, 0)]);
            add_residual4_to_pic(
                pic,
                x0 + bx * 4,
                y0 + by * 4,
                &mut deq,
                &block_pred,
                0,
                false,
            );
        }
    }
    reconstruct_chroma(
        pic,
        scaling,
        mb_x,
        mb_y,
        false,
        qp_chroma_b,
        qp_chroma_r,
        chroma_dc_u,
        chroma_dc_v,
        chroma_ac_levels,
        &pred.u,
        &pred.v,
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter coordinates follow spec process notation (x/y/z block positions)"
)]
fn reconstruct_chroma(
    pic: &mut Picture,
    scaling: &crate::params::ScalingLists,
    mb_x: i32,
    mb_y: i32,
    intra: bool,
    qp_chroma_b: i32,
    qp_chroma_r: i32,
    chroma_dc_u: &[i32; 4],
    chroma_dc_v: &[i32; 4],
    chroma_ac_levels: &[[i32; 16]; 8],
    pred_u: &[u8; 64],
    pred_v: &[u8; 64],
) {
    for comp in 0..2_usize {
        let qp_comp = if comp == 0 { qp_chroma_b } else { qp_chroma_r };
        let dc = if comp == 0 { chroma_dc_u } else { chroma_dc_v };
        let list_idx = scaling_list4_index(intra, comp + 1);
        let qmul = (crate::mb::level_scale4(qp_comp, 0) * i32::from(scaling.list4[list_idx][0]))
            << (qp_comp.div_euclid(6) + 2);
        let (a, b, c, d) = (
            i64::from(dc[0]),
            i64::from(dc[1]),
            i64::from(dc[2]),
            i64::from(dc[3]),
        );
        let qmul = i64::from(qmul);
        let e = a - b;
        let aa = a + b;
        let bb = c - d;
        let cc = c + d;
        let clamp_i32 = |v: i64| i32::try_from(v.clamp(-(1_i64 << 27), 1_i64 << 27)).unwrap_or(0);
        let dc_out = [
            clamp_i32(((aa + cc) * qmul) >> 7),
            clamp_i32(((e + bb) * qmul) >> 7),
            clamp_i32(((aa - cc) * qmul) >> 7),
            clamp_i32(((e - bb) * qmul) >> 7),
        ];
        let pred = if comp == 0 { pred_u } else { pred_v };
        for bi in 0..4_usize {
            let (cx, cy) = (bi % 2, bi / 2);
            let mut deq = dequant4(
                &chroma_ac_levels[comp * 4 + bi],
                qp_comp,
                &scaling.list4[list_idx],
            );
            deq[0] = dc_out[bi];
            let mut out = [0_i32; 16];
            crate::mb::idct4(&mut deq, &mut out);
            for y in 0..4_usize {
                for x in 0..4_usize {
                    let idx = y * 4 + x;
                    let v = i32::from(pred[(cy * 4 + y) * 8 + cx * 4 + x]) + out[idx];
                    let py = (mb_y).cast_unsigned() as usize * 8 + cy * 4 + y;
                    let px = (mb_x).cast_unsigned() as usize * 8 + cx * 4 + x;
                    if comp == 0 {
                        pic.u[py * pic.stride_c + px] = crate::mb::clip1(v);
                    } else {
                        pic.v[py * pic.stride_c + px] = crate::mb::clip1(v);
                    }
                }
            }
        }
    }
}

fn chroma_preds_intra(
    pic: &Picture,
    st: &MbState,
    slice_id: u32,
    mb_x: i32,
    mb_y: i32,
) -> ([u8; 64], [u8; 64]) {
    let mut pu = [0_u8; 64];
    let mut pv = [0_u8; 64];
    predict_chroma_mb(pic, st, slice_id, mb_x, mb_y, 1, &mut pu);
    predict_chroma_mb(pic, st, slice_id, mb_x, mb_y, 2, &mut pv);
    (pu, pv)
}
