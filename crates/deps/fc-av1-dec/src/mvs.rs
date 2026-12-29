//! AV1 Section 7.9, 7.10 & 7.11.3.6–7.11.3.8 motion field estimation (MFMV),
//! MV stack construction, global motion shear setup, and least-squares local
//! warp estimation.

use crate::bits::{clip3_i32, floor_log2_u32, round2_i32, round2_signed_i64};
use crate::enums::{
    ALTREF_FRAME, ALTREF2_FRAME, BLOCK_8X8, BLOCK_64X64, BWDREF_FRAME, DIV_LUT_BITS,
    DIV_LUT_PREC_BITS, FrameType, GLOBAL_GLOBALMV, GLOBALMV, IDENTITY, INTRA_FRAME, LAST_FRAME,
    LAST2_FRAME, LEAST_SQUARES_SAMPLES_MAX, LS_MV_MAX, MAX_FRAME_DISTANCE, MAX_OFFSET_HEIGHT,
    MAX_OFFSET_WIDTH, MAX_REF_MV_STACK_SIZE, MFMV_STACK_SIZE, MV_BORDER, NEAR_NEWMV, NEAREST_NEWMV,
    NEW_NEARESTMV, NEW_NEARMV, NEW_NEWMV, NEWMV, NUM_REF_FRAMES, REF_CAT_LEVEL, TRANSLATION,
    WARP_PARAM_REDUCE_BITS, WARPEDMODEL_NONDIAGAFFINE_CLAMP, WARPEDMODEL_PREC_BITS,
    WARPEDMODEL_TRANS_CLAMP, get_block_height, get_block_width,
};
use crate::frame::{MiInfo, MotionVector, RefSlot, get_relative_dist};
use crate::managed::{Error, Result};
use crate::obu::{FrameHeader, SequenceHeader};
use crate::tables_gen::{DIV_LUT, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE};

/// Section 7.9.3 `Div_Mult[32]`.
const DIV_MULT: [i64; 32] = [
    0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170, 1092,
    1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
];

/// Sentinel stored in empty MFMV cells (`-1 << 15`).
pub(crate) const INVALID_MV: MotionVector = MotionVector {
    row: i16::MIN,
    col: i16::MIN,
};

/// Estimated temporal motion field across reference frames `1..=7` at 8x8 granularity.
#[derive(Clone, Debug)]
pub(crate) struct MotionField {
    pub(crate) w8: usize,
    pub(crate) h8: usize,
    data: Vec<MotionVector>,
}

impl MotionField {
    pub(crate) fn empty() -> Self {
        Self {
            w8: 0,
            h8: 0,
            data: Vec::new(),
        }
    }

    pub(crate) fn try_new(w8: usize, h8: usize) -> Result<Self> {
        let len = NUM_REF_FRAMES
            .checked_mul(h8)
            .and_then(|v| v.checked_mul(w8))
            .ok_or_else(|| Error::limit("motion field buffer overflow"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| Error::OutOfMemory)?;
        data.resize(len, INVALID_MV);
        Ok(Self { w8, h8, data })
    }

    pub(crate) fn estimate_bytes(w8: usize, h8: usize) -> Option<u64> {
        let len = NUM_REF_FRAMES.checked_mul(h8)?.checked_mul(w8)?;
        let bytes = len.checked_mul(std::mem::size_of::<MotionVector>())?;
        u64::try_from(bytes).ok()
    }

    pub(crate) fn allocated_bytes(&self) -> u64 {
        u64::try_from(
            self.data
                .capacity()
                .saturating_mul(std::mem::size_of::<MotionVector>()),
        )
        .unwrap_or(u64::MAX)
    }

    #[inline]
    pub(crate) fn get(&self, ref_frame: usize, y8: usize, x8: usize) -> MotionVector {
        if self.w8 == 0 || ref_frame >= NUM_REF_FRAMES || y8 >= self.h8 || x8 >= self.w8 {
            return INVALID_MV;
        }
        self.data[(ref_frame * self.h8 + y8) * self.w8 + x8]
    }

    #[inline]
    fn set(&mut self, ref_frame: usize, y8: usize, x8: usize, mv: MotionVector) {
        self.data[(ref_frame * self.h8 + y8) * self.w8 + x8] = mv;
    }
}

/// Section 7.9.3 `get_mv_projection(mv, numerator, denominator)`.
fn get_mv_projection(mv: MotionVector, numerator: i32, denominator: i32) -> MotionVector {
    let clipped_den = denominator.clamp(1, MAX_FRAME_DISTANCE) as usize;
    let clipped_num = i64::from(clip3_i32(
        numerator,
        -MAX_FRAME_DISTANCE,
        MAX_FRAME_DISTANCE,
    ));
    let scale = |c: i16| -> i16 {
        let prod = i64::from(c) * clipped_num * DIV_MULT[clipped_den];
        let v = round2_signed_i64(prod, 14);
        let lim = (1_i64 << 14) - 1;
        #[allow(clippy::cast_possible_truncation, reason = "clamped to +-16383")]
        let clamped = v.clamp(-lim, lim) as i16;
        clamped
    };
    MotionVector {
        row: scale(mv.row),
        col: scale(mv.col),
    }
}

/// Section 7.9.4 `project(v8, delta, dstSign, max8, maxOff8)`.
const fn project_pos(
    v8: isize,
    delta: i16,
    dst_sign: isize,
    max8: isize,
    max_off8: isize,
) -> Option<usize> {
    let base8 = (v8 >> 3) << 3;
    let d = delta as isize;
    let offset8 = if d >= 0 {
        d >> 6 // 3 + 1 + MI_SIZE_LOG2 (2)
    } else {
        -((-d) >> 6)
    };
    let out = v8 + dst_sign * offset8;
    if out < 0 || out >= max8 || out < base8 - max_off8 || out >= base8 + 8 + max_off8 {
        None
    } else {
        #[allow(clippy::cast_sign_loss, reason = "checked out >= 0")]
        Some(out as usize)
    }
}

/// Section 7.9.2 `projection(src, dstSign)`.
fn project_frame(
    mf: &mut MotionField,
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
    src_ref_frame: usize,
    dst_sign: isize,
) -> bool {
    let src_idx = usize::from(hdr.ref_frame_idx[src_ref_frame - LAST_FRAME]);
    let slot = &refs[src_idx];
    if !slot.valid
        || slot.mi_rows != hdr.mi_rows
        || slot.mi_cols != hdr.mi_cols
        || slot.frame_type == FrameType::IntraOnlyFrame as u8
        || slot.frame_type == FrameType::KeyFrame as u8
        || slot.saved_mvs.len() < slot.mi_rows * slot.mi_cols
    {
        return false;
    }
    let w8 = mf.w8;
    let h8 = mf.h8;
    let cols = hdr.mi_cols;
    let ref_to_cur = get_relative_dist(hdr.order_hints[src_ref_frame], hdr.order_hint, seq);
    for y8 in 0..h8 {
        for x8 in 0..w8 {
            let row = 2 * y8 + 1;
            let col = 2 * x8 + 1;
            let saved = slot.saved_mvs[row * cols + col];
            if saved.ref_frame > INTRA_FRAME as i8 {
                let src_r = saved.ref_frame as usize;
                let ref_offset = get_relative_dist(
                    hdr.order_hints[src_ref_frame],
                    slot.saved_order_hints[src_r],
                    seq,
                );
                if ref_to_cur.abs() <= MAX_FRAME_DISTANCE
                    && ref_offset.abs() <= MAX_FRAME_DISTANCE
                    && ref_offset > 0
                {
                    let proj =
                        get_mv_projection(saved.mv, ref_to_cur * (dst_sign as i32), ref_offset);
                    if let (Some(py8), Some(px8)) = (
                        project_pos(
                            y8 as isize,
                            proj.row,
                            dst_sign,
                            h8 as isize,
                            MAX_OFFSET_HEIGHT,
                        ),
                        project_pos(
                            x8 as isize,
                            proj.col,
                            dst_sign,
                            w8 as isize,
                            MAX_OFFSET_WIDTH,
                        ),
                    ) {
                        for dst in LAST_FRAME..=ALTREF_FRAME {
                            let ref_to_dst =
                                get_relative_dist(hdr.order_hint, hdr.order_hints[dst], seq);
                            let dst_mv = get_mv_projection(saved.mv, ref_to_dst, ref_offset);
                            mf.set(dst, py8, px8, dst_mv);
                        }
                    }
                }
            }
        }
    }
    true
}

/// Section 7.9.1 `motion_field_estimation()`.
pub(crate) fn motion_field_estimation(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    refs: &[RefSlot; NUM_REF_FRAMES],
) -> Result<MotionField> {
    if hdr.is_intra() || !hdr.use_ref_frame_mvs {
        return Ok(MotionField::empty());
    }
    let mut mf = MotionField::try_new(hdr.mi_cols >> 1, hdr.mi_rows >> 1)?;
    let last_idx = usize::from(hdr.ref_frame_idx[0]);
    let cur_gold_oh = hdr.order_hints[4]; // GOLDEN_FRAME
    let last_alt_oh = refs[last_idx].saved_order_hints[ALTREF_FRAME];
    if last_alt_oh != cur_gold_oh {
        let _ = project_frame(&mut mf, seq, hdr, refs, LAST_FRAME, -1);
    }
    let mut ref_stamp = (MFMV_STACK_SIZE as isize) - 2;
    if get_relative_dist(hdr.order_hints[BWDREF_FRAME], hdr.order_hint, seq) > 0
        && project_frame(&mut mf, seq, hdr, refs, BWDREF_FRAME, 1)
    {
        ref_stamp -= 1;
    }
    if get_relative_dist(hdr.order_hints[ALTREF2_FRAME], hdr.order_hint, seq) > 0
        && project_frame(&mut mf, seq, hdr, refs, ALTREF2_FRAME, 1)
    {
        ref_stamp -= 1;
    }
    if get_relative_dist(hdr.order_hints[ALTREF_FRAME], hdr.order_hint, seq) > 0
        && ref_stamp >= 0
        && project_frame(&mut mf, seq, hdr, refs, ALTREF_FRAME, 1)
    {
        ref_stamp -= 1;
    }
    if ref_stamp >= 0 {
        let _ = project_frame(&mut mf, seq, hdr, refs, LAST2_FRAME, -1);
    }
    Ok(mf)
}

/// Section 7.11.3.7 `resolve_divisor(d)`.
#[must_use]
pub(crate) fn resolve_divisor(d: i64) -> (i32, i64) {
    let abs_d = d.unsigned_abs();
    let n = if abs_d == 0 {
        0_i32
    } else {
        (63 - abs_d.leading_zeros()) as i32
    };
    let e = abs_d.saturating_sub(1_u64 << n);
    let f = if n > DIV_LUT_BITS {
        let shift = (n - DIV_LUT_BITS) as u32;
        ((e + (1_u64 << (shift - 1))) >> shift) as usize
    } else {
        (e << (DIV_LUT_BITS - n)) as usize
    };
    let div_shift = n + DIV_LUT_PREC_BITS;
    let lut = i64::from(DIV_LUT[f.min(256)]);
    let div_factor = if d < 0 { -lut } else { lut };
    (div_shift, div_factor)
}

/// Section 7.11.3.6 `setup_shear(warp_params)`.
/// Returns `(invalid, alpha, beta, gamma, delta)`.
#[must_use]
pub(crate) fn setup_shear(warp_params: &[i32; 6]) -> (bool, i16, i16, i16, i16) {
    let alpha0 = clip3_i32(warp_params[2] - (1 << WARPEDMODEL_PREC_BITS), -32768, 32767);
    let beta0 = clip3_i32(warp_params[3], -32768, 32767);
    if warp_params[2] == 0 {
        return (true, 0, 0, 0, 0);
    }
    let (div_shift, div_factor) = resolve_divisor(i64::from(warp_params[2]));
    let shift = div_shift.clamp(0, 62) as u8;
    let v = i64::from(warp_params[4]) << WARPEDMODEL_PREC_BITS;
    let gamma0 = clip3_i32(
        round2_signed_i64(v * div_factor, shift) as i32,
        -32768,
        32767,
    );
    let w = i64::from(warp_params[3]) * i64::from(warp_params[4]);
    let delta0 = clip3_i32(
        warp_params[5]
            - round2_signed_i64(w * div_factor, shift) as i32
            - (1 << WARPEDMODEL_PREC_BITS),
        -32768,
        32767,
    );
    let reduce = |x: i32| -> i32 {
        (round2_signed_i64(i64::from(x), WARP_PARAM_REDUCE_BITS as u8) as i32)
            << WARP_PARAM_REDUCE_BITS
    };
    let alpha = reduce(alpha0);
    let beta = reduce(beta0);
    let gamma = reduce(gamma0);
    let delta = reduce(delta0);
    let invalid = 4 * alpha.abs() + 7 * beta.abs() >= (1 << WARPEDMODEL_PREC_BITS)
        || 4 * gamma.abs() + 4 * delta.abs() >= (1 << WARPEDMODEL_PREC_BITS);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "values are clamped to i16 range"
    )]
    (
        invalid,
        alpha as i16,
        beta as i16,
        gamma as i16,
        delta as i16,
    )
}

/// Section 7.11.3.8 `warp_estimation()` (least-squares local warp fit).
/// `samples` holds `(sy, sx, dy, dx)` in 1/8-pixel units.
#[must_use]
pub(crate) fn find_projection(
    samples: &[(i32, i32, i32, i32)],
    mi_row: usize,
    mi_col: usize,
    bsize: u8,
    mv: MotionVector,
) -> Option<[i32; 6]> {
    let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
    let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
    let mid_y = (mi_row * 4 + h4 * 2 - 1) as i64;
    let mid_x = (mi_col * 4 + w4 * 2 - 1) as i64;
    let suy = mid_y * 8;
    let sux = mid_x * 8;
    let duy = suy + i64::from(mv.row);
    let dux = sux + i64::from(mv.col);
    let mut a00 = 0_i64;
    let mut a01 = 0_i64;
    let mut a11 = 0_i64;
    let mut bx0 = 0_i64;
    let mut bx1 = 0_i64;
    let mut by0 = 0_i64;
    let mut by1 = 0_i64;
    let ls_prod = |a: i64, b: i64| -> i64 { ((a * b) >> 2) + (a + b) };
    for &(sy_abs, sx_abs, dy_abs, dx_abs) in samples {
        let sy = i64::from(sy_abs) - suy;
        let sx = i64::from(sx_abs) - sux;
        let dy = i64::from(dy_abs) - duy;
        let dx = i64::from(dx_abs) - dux;
        if (sx - dx).abs() < i64::from(LS_MV_MAX) && (sy - dy).abs() < i64::from(LS_MV_MAX) {
            a00 += ls_prod(sx, sx) + 8;
            a01 += ls_prod(sx, sy) + 4;
            a11 += ls_prod(sy, sy) + 8;
            bx0 += ls_prod(sx, dx) + 8;
            bx1 += ls_prod(sy, dx) + 4;
            by0 += ls_prod(sx, dy) + 4;
            by1 += ls_prod(sy, dy) + 8;
        }
    }
    let det = a00 * a11 - a01 * a01;
    if det == 0 {
        return None;
    }
    let (mut div_shift, mut div_factor) = resolve_divisor(det);
    div_shift -= WARPEDMODEL_PREC_BITS;
    if div_shift < 0 {
        div_factor <<= -div_shift;
        div_shift = 0;
    }
    let shift = div_shift.clamp(0, 62) as u8;
    let nondiag = |v: i64| -> i32 {
        let r = round2_signed_i64(v * div_factor, shift);
        let lim = i64::from(WARPEDMODEL_NONDIAGAFFINE_CLAMP) - 1;
        r.clamp(-lim, lim) as i32
    };
    let diag = |v: i64| -> i32 {
        let r = round2_signed_i64(v * div_factor, shift);
        let base = 1_i64 << WARPEDMODEL_PREC_BITS;
        let lim = i64::from(WARPEDMODEL_NONDIAGAFFINE_CLAMP) - 1;
        r.clamp(base - lim, base + lim) as i32
    };
    let c2 = diag(a11 * bx0 - a01 * bx1);
    let c3 = nondiag(-a01 * bx0 + a00 * bx1);
    let c4 = nondiag(a11 * by0 - a01 * by1);
    let c5 = diag(-a01 * by0 + a00 * by1);
    let unit = 1_i64 << WARPEDMODEL_PREC_BITS;
    let vx = i64::from(mv.col) * (1_i64 << (WARPEDMODEL_PREC_BITS - 3))
        - (mid_x * (i64::from(c2) - unit) + mid_y * i64::from(c3));
    let vy = i64::from(mv.row) * (1_i64 << (WARPEDMODEL_PREC_BITS - 3))
        - (mid_x * i64::from(c4) + mid_y * (i64::from(c5) - unit));
    let tlim = i64::from(WARPEDMODEL_TRANS_CLAMP);
    let c0 = vx.clamp(-tlim, tlim - 1) as i32;
    let c1 = vy.clamp(-tlim, tlim - 1) as i32;
    Some([c0, c1, c2, c3, c4, c5])
}

/// Clamps an MV coordinate to the valid frame margin (Section 5.11.46).
#[must_use]
pub(crate) fn clamp_mv_row(mvec: i32, mi_row: usize, mi_rows: usize, border: i32) -> i32 {
    let mb_to_top = -((mi_row as i32) * 32) - border;
    let mb_to_bot = ((mi_rows - mi_row) as i32) * 32 + border;
    clip3_i32(mvec, mb_to_top.max(-16384), mb_to_bot.min(16383))
}

#[must_use]
pub(crate) fn clamp_mv_col(mvec: i32, mi_col: usize, mi_cols: usize, border: i32) -> i32 {
    let mb_to_left = -((mi_col as i32) * 32) - border;
    let mb_to_right = ((mi_cols - mi_col) as i32) * 32 + border;
    clip3_i32(mvec, mb_to_left.max(-16384), mb_to_right.min(16383))
}

/// Section 7.10.2.10 `lower_mv_precision(mv)`.
pub(crate) fn lower_mv_precision(mv: &mut MotionVector, allow_hp: bool, force_integer_mv: bool) {
    if allow_hp {
        return;
    }
    let fix = |c: i16| -> i16 {
        if force_integer_mv {
            let a = i32::from(c).abs();
            let a_int = (a + 3) >> 3;
            #[allow(clippy::cast_possible_truncation, reason = "MV magnitude fits i16")]
            if c > 0 {
                (a_int << 3) as i16
            } else {
                -((a_int << 3) as i16)
            }
        } else if (c & 1) != 0 {
            if c > 0 { c - 1 } else { c + 1 }
        } else {
            c
        }
    };
    mv.row = fix(mv.row);
    mv.col = fix(mv.col);
}

/// Section 7.10.2.1 `setup_global_mv(refList)`.
#[must_use]
pub(crate) fn setup_global_mv(
    hdr: &FrameHeader,
    ref_frame: i8,
    mi_row: usize,
    mi_col: usize,
    bsize: u8,
) -> MotionVector {
    let mut mv = MotionVector::ZERO;
    if ref_frame <= INTRA_FRAME as i8 {
        return mv;
    }
    let gm = &hdr.gm_params[ref_frame as usize];
    if gm.gm_type == IDENTITY {
        return mv;
    }
    if gm.gm_type == TRANSLATION {
        mv.row = (gm.params[0] >> (WARPEDMODEL_PREC_BITS - 3)) as i16;
        mv.col = (gm.params[1] >> (WARPEDMODEL_PREC_BITS - 3)) as i16;
    } else {
        let bw = get_block_width(bsize) as i64;
        let bh = get_block_height(bsize) as i64;
        let x = (mi_col * 4) as i64 + bw / 2 - 1;
        let y = (mi_row * 4) as i64 + bh / 2 - 1;
        let unit = 1_i64 << WARPEDMODEL_PREC_BITS;
        let xc = (i64::from(gm.params[2]) - unit) * x
            + i64::from(gm.params[3]) * y
            + i64::from(gm.params[0]);
        let yc = i64::from(gm.params[4]) * x
            + (i64::from(gm.params[5]) - unit) * y
            + i64::from(gm.params[1]);
        if hdr.allow_high_precision_mv {
            mv.row = round2_signed_i64(yc, (WARPEDMODEL_PREC_BITS - 3) as u8).clamp(-16384, 16384)
                as i16;
            mv.col = round2_signed_i64(xc, (WARPEDMODEL_PREC_BITS - 3) as u8).clamp(-16384, 16384)
                as i16;
        } else {
            mv.row = (round2_signed_i64(yc, (WARPEDMODEL_PREC_BITS - 2) as u8) * 2)
                .clamp(-16384, 16384) as i16;
            mv.col = (round2_signed_i64(xc, (WARPEDMODEL_PREC_BITS - 2) as u8) * 2)
                .clamp(-16384, 16384) as i16;
        }
    }
    lower_mv_precision(&mut mv, hdr.allow_high_precision_mv, hdr.force_integer_mv);
    mv
}

const fn has_newmv(mode: u8) -> bool {
    matches!(
        mode,
        NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
    )
}

/// Output of Section 7.10.2 `find_mv_stack(isCompound)`.
#[derive(Clone, Debug)]
pub(crate) struct MvStackState {
    pub(crate) ref_stack_mv: [[MotionVector; 2]; MAX_REF_MV_STACK_SIZE],
    pub(crate) weight_stack: [i32; MAX_REF_MV_STACK_SIZE],
    pub(crate) drl_ctx_stack: [usize; MAX_REF_MV_STACK_SIZE],
    pub(crate) global_mvs: [MotionVector; 2],
    pub(crate) num_mv_found: usize,
    pub(crate) new_mv_ctx: usize,
    pub(crate) zero_mv_ctx: usize,
    pub(crate) ref_mv_ctx: usize,
}

struct MvBuilder<'a> {
    hdr: &'a FrameHeader,
    mi_grid: &'a [MiInfo],
    mi_row_start: usize,
    mi_row_end: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row: usize,
    mi_col: usize,
    bw4: usize,
    bh4: usize,
    ref_frame: [i8; 2],
    is_compound: bool,
    global_mvs: [MotionVector; 2],
    ref_stack_mv: [[MotionVector; 2]; MAX_REF_MV_STACK_SIZE],
    weight_stack: [i32; MAX_REF_MV_STACK_SIZE],
    num_mv_found: usize,
    new_mv_count: usize,
    found_match: bool,
    zero_mv_ctx: usize,
}

impl<'a> MvBuilder<'a> {
    #[inline]
    fn is_inside(&self, r: isize, c: isize) -> bool {
        r >= self.mi_row_start as isize
            && r < self.mi_row_end as isize
            && c >= self.mi_col_start as isize
            && c < self.mi_col_end as isize
    }

    fn search_stack(&mut self, mv_r: usize, mv_c: usize, cand_list: usize, weight: i32) {
        let info = &self.mi_grid[mv_r * self.hdr.mi_cols + mv_c];
        let cand_mode = info.y_mode;
        let cand_sz = info.mi_size;
        let large = get_block_width(cand_sz).min(get_block_height(cand_sz)) >= 8;
        let mut cand_mv = if (cand_mode == GLOBALMV || cand_mode == GLOBAL_GLOBALMV)
            && self.hdr.gm_params[self.ref_frame[0] as usize].gm_type > TRANSLATION
            && large
        {
            self.global_mvs[0]
        } else {
            info.mv[cand_list]
        };
        lower_mv_precision(
            &mut cand_mv,
            self.hdr.allow_high_precision_mv,
            self.hdr.force_integer_mv,
        );
        if has_newmv(cand_mode) {
            self.new_mv_count += 1;
        }
        self.found_match = true;
        for idx in 0..self.num_mv_found {
            if self.ref_stack_mv[idx][0] == cand_mv {
                self.weight_stack[idx] += weight;
                return;
            }
        }
        if self.num_mv_found < MAX_REF_MV_STACK_SIZE {
            self.ref_stack_mv[self.num_mv_found][0] = cand_mv;
            self.weight_stack[self.num_mv_found] = weight;
            self.num_mv_found += 1;
        }
    }

    fn comp_search_stack(&mut self, mv_r: usize, mv_c: usize, weight: i32) {
        let info = &self.mi_grid[mv_r * self.hdr.mi_cols + mv_c];
        let mut cand_mvs = info.mv;
        let cand_mode = info.y_mode;
        if cand_mode == GLOBAL_GLOBALMV {
            for rl in 0..2 {
                if self.hdr.gm_params[self.ref_frame[rl] as usize].gm_type > TRANSLATION {
                    cand_mvs[rl] = self.global_mvs[rl];
                }
            }
        }
        for cm in &mut cand_mvs {
            lower_mv_precision(
                cm,
                self.hdr.allow_high_precision_mv,
                self.hdr.force_integer_mv,
            );
        }
        self.found_match = true;
        let mut matched = false;
        for idx in 0..self.num_mv_found {
            if self.ref_stack_mv[idx][0] == cand_mvs[0] && self.ref_stack_mv[idx][1] == cand_mvs[1]
            {
                self.weight_stack[idx] += weight;
                matched = true;
                break;
            }
        }
        if !matched && self.num_mv_found < MAX_REF_MV_STACK_SIZE {
            self.ref_stack_mv[self.num_mv_found] = cand_mvs;
            self.weight_stack[self.num_mv_found] = weight;
            self.num_mv_found += 1;
        }
        if has_newmv(cand_mode) {
            self.new_mv_count += 1;
        }
    }

    fn add_ref_mv_cand(&mut self, mv_r: usize, mv_c: usize, weight: i32) {
        let info = &self.mi_grid[mv_r * self.hdr.mi_cols + mv_c];
        if !info.is_inter {
            return;
        }
        if self.is_compound {
            if info.ref_frame[0] == self.ref_frame[0] && info.ref_frame[1] == self.ref_frame[1] {
                self.comp_search_stack(mv_r, mv_c, weight);
            }
        } else {
            let ref_pair = info.ref_frame;
            for (cl, &rf) in ref_pair.iter().enumerate() {
                if rf == self.ref_frame[0] {
                    self.search_stack(mv_r, mv_c, cl, weight);
                }
            }
        }
    }

    fn scan_row(&mut self, mut delta_row: isize) {
        let end4 = self
            .bw4
            .min(self.hdr.mi_cols.saturating_sub(self.mi_col))
            .min(16);
        let mut delta_col = 0_isize;
        let use_step16 = self.bw4 >= 16;
        if delta_row.abs() > 1 {
            delta_row += (self.mi_row & 1) as isize;
            delta_col = 1 - (self.mi_col & 1) as isize;
        }
        let mut i = 0_usize;
        while i < end4 {
            let mr = self.mi_row as isize + delta_row;
            let mc = self.mi_col as isize + delta_col + i as isize;
            if !self.is_inside(mr, mc) {
                break;
            }
            let mr_u = mr as usize;
            let mc_u = mc as usize;
            let sz = self.mi_grid[mr_u * self.hdr.mi_cols + mc_u].mi_size;
            let mut len = self.bw4.min(usize::from(NUM_4X4_BLOCKS_WIDE[sz as usize]));
            if delta_row.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_ref_mv_cand(mr_u, mc_u, (len * 2) as i32);
            i += len;
        }
    }

    fn scan_col(&mut self, mut delta_col: isize) {
        let end4 = self
            .bh4
            .min(self.hdr.mi_rows.saturating_sub(self.mi_row))
            .min(16);
        let mut delta_row = 0_isize;
        let use_step16 = self.bh4 >= 16;
        if delta_col.abs() > 1 {
            delta_row = 1 - (self.mi_row & 1) as isize;
            delta_col += (self.mi_col & 1) as isize;
        }
        let mut i = 0_usize;
        while i < end4 {
            let mr = self.mi_row as isize + delta_row + i as isize;
            let mc = self.mi_col as isize + delta_col;
            if !self.is_inside(mr, mc) {
                break;
            }
            let mr_u = mr as usize;
            let mc_u = mc as usize;
            let sz = self.mi_grid[mr_u * self.hdr.mi_cols + mc_u].mi_size;
            let mut len = self.bh4.min(usize::from(NUM_4X4_BLOCKS_HIGH[sz as usize]));
            if delta_col.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_ref_mv_cand(mr_u, mc_u, (len * 2) as i32);
            i += len;
        }
    }

    fn scan_point(&mut self, dr: isize, dc: isize) {
        let mr = self.mi_row as isize + dr;
        let mc = self.mi_col as isize + dc;
        if self.is_inside(mr, mc) {
            let mr_u = mr as usize;
            let mc_u = mc as usize;
            if self.mi_grid[mr_u * self.hdr.mi_cols + mc_u].decoded {
                self.add_ref_mv_cand(mr_u, mc_u, 4);
            }
        }
    }

    fn add_tpl(&mut self, mfmvs: &MotionField, dr: isize, dc: isize) {
        let mr = (self.mi_row as isize + dr) | 1;
        let mc = (self.mi_col as isize + dc) | 1;
        if !self.is_inside(mr, mc) {
            return;
        }
        let x8 = (mc as usize) >> 1;
        let y8 = (mr as usize) >> 1;
        if dr == 0 && dc == 0 {
            self.zero_mv_ctx = 1;
        }
        if !self.is_compound {
            let mut cand = mfmvs.get(self.ref_frame[0] as usize, y8, x8);
            if cand == INVALID_MV {
                return;
            }
            lower_mv_precision(
                &mut cand,
                self.hdr.allow_high_precision_mv,
                self.hdr.force_integer_mv,
            );
            if dr == 0 && dc == 0 {
                self.zero_mv_ctx = usize::from(
                    (i32::from(cand.row) - i32::from(self.global_mvs[0].row)).abs() >= 16
                        || (i32::from(cand.col) - i32::from(self.global_mvs[0].col)).abs() >= 16,
                );
            }
            for idx in 0..self.num_mv_found {
                if self.ref_stack_mv[idx][0] == cand {
                    self.weight_stack[idx] += 2;
                    return;
                }
            }
            if self.num_mv_found < MAX_REF_MV_STACK_SIZE {
                self.ref_stack_mv[self.num_mv_found][0] = cand;
                self.weight_stack[self.num_mv_found] = 2;
                self.num_mv_found += 1;
            }
        } else {
            let mut c0 = mfmvs.get(self.ref_frame[0] as usize, y8, x8);
            if c0 == INVALID_MV {
                return;
            }
            let mut c1 = mfmvs.get(self.ref_frame[1] as usize, y8, x8);
            if c1 == INVALID_MV {
                return;
            }
            lower_mv_precision(
                &mut c0,
                self.hdr.allow_high_precision_mv,
                self.hdr.force_integer_mv,
            );
            lower_mv_precision(
                &mut c1,
                self.hdr.allow_high_precision_mv,
                self.hdr.force_integer_mv,
            );
            if dr == 0 && dc == 0 {
                self.zero_mv_ctx = usize::from(
                    (i32::from(c0.row) - i32::from(self.global_mvs[0].row)).abs() >= 16
                        || (i32::from(c0.col) - i32::from(self.global_mvs[0].col)).abs() >= 16
                        || (i32::from(c1.row) - i32::from(self.global_mvs[1].row)).abs() >= 16
                        || (i32::from(c1.col) - i32::from(self.global_mvs[1].col)).abs() >= 16,
                );
            }
            for idx in 0..self.num_mv_found {
                if self.ref_stack_mv[idx][0] == c0 && self.ref_stack_mv[idx][1] == c1 {
                    self.weight_stack[idx] += 2;
                    return;
                }
            }
            if self.num_mv_found < MAX_REF_MV_STACK_SIZE {
                self.ref_stack_mv[self.num_mv_found] = [c0, c1];
                self.weight_stack[self.num_mv_found] = 2;
                self.num_mv_found += 1;
            }
        }
    }

    fn sort_range(&mut self, start: usize, mut end: usize) {
        while end > start {
            let mut new_end = start;
            for idx in (start + 1)..end {
                if self.weight_stack[idx - 1] < self.weight_stack[idx] {
                    self.weight_stack.swap(idx - 1, idx);
                    self.ref_stack_mv.swap(idx - 1, idx);
                    new_end = idx;
                }
            }
            end = new_end;
        }
    }
}

/// Section 7.10.2 `find_mv_stack(isCompound)`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "AV1 Section 7.10.2 MV stack grammar"
)]
pub(crate) fn find_mv_stack(
    hdr: &FrameHeader,
    mi_grid: &[MiInfo],
    mfmvs: &MotionField,
    mi_row_start: usize,
    mi_row_end: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row: usize,
    mi_col: usize,
    bsize: u8,
    ref_frame: [i8; 2],
    is_compound: bool,
) -> MvStackState {
    let cols = hdr.mi_cols;
    let bw4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
    let bh4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
    let global_mvs = [
        setup_global_mv(hdr, ref_frame[0], mi_row, mi_col, bsize),
        if is_compound {
            setup_global_mv(hdr, ref_frame[1], mi_row, mi_col, bsize)
        } else {
            MotionVector::ZERO
        },
    ];
    let mut b = MvBuilder {
        hdr,
        mi_grid,
        mi_row_start,
        mi_row_end,
        mi_col_start,
        mi_col_end,
        mi_row,
        mi_col,
        bw4,
        bh4,
        ref_frame,
        is_compound,
        global_mvs,
        ref_stack_mv: [[MotionVector::ZERO; 2]; MAX_REF_MV_STACK_SIZE],
        weight_stack: [0_i32; MAX_REF_MV_STACK_SIZE],
        num_mv_found: 0,
        new_mv_count: 0,
        found_match: false,
        zero_mv_ctx: 0,
    };

    b.scan_row(-1);
    let mut found_above_match = b.found_match;
    b.found_match = false;
    b.scan_col(-1);
    let mut found_left_match = b.found_match;
    b.found_match = false;
    if bw4.max(bh4) <= 16 {
        b.scan_point(-1, bw4 as isize);
    }
    if b.found_match {
        found_above_match = true;
    }
    let close_matches = usize::from(found_above_match) + usize::from(found_left_match);
    let num_nearest = b.num_mv_found;
    let num_new = b.new_mv_count;
    for w in &mut b.weight_stack[..num_nearest] {
        *w += REF_CAT_LEVEL;
    }

    // Temporal MFMV scan (Section 7.10.2.5 / 7.10.2.6)
    if hdr.use_ref_frame_mvs {
        let step_w4 = if bw4 >= 16 { 4 } else { 2 };
        let step_h4 = if bh4 >= 16 { 4 } else { 2 };
        let mut dr = 0_usize;
        while dr < bh4.min(16) {
            let mut dc = 0_usize;
            while dc < bw4.min(16) {
                b.add_tpl(mfmvs, dr as isize, dc as isize);
                dc += step_w4;
            }
            dr += step_h4;
        }
        let allow_ext = bh4 >= usize::from(NUM_4X4_BLOCKS_HIGH[BLOCK_8X8 as usize])
            && bh4 < usize::from(NUM_4X4_BLOCKS_HIGH[BLOCK_64X64 as usize])
            && bw4 >= usize::from(NUM_4X4_BLOCKS_WIDE[BLOCK_8X8 as usize])
            && bw4 < usize::from(NUM_4X4_BLOCKS_WIDE[BLOCK_64X64 as usize]);
        if allow_ext {
            let ext = [
                (bh4 as isize, -2_isize),
                (bh4 as isize, bw4 as isize),
                (bh4 as isize - 2, bw4 as isize),
            ];
            for (edr, edc) in ext {
                let rr = (mi_row & 15) as isize + edr;
                let cc = (mi_col & 15) as isize + edc;
                if (0..16).contains(&rr) && (0..16).contains(&cc) {
                    b.add_tpl(mfmvs, edr, edc);
                }
            }
        }
    }

    b.found_match = false;
    b.scan_point(-1, -1);
    if b.found_match {
        found_above_match = true;
    }
    b.found_match = false;
    b.scan_row(-3);
    if b.found_match {
        found_above_match = true;
    }
    b.found_match = false;
    b.scan_col(-3);
    if b.found_match {
        found_left_match = true;
    }
    b.found_match = false;
    if bh4 > 1 {
        b.scan_row(-5);
        if b.found_match {
            found_above_match = true;
        }
        b.found_match = false;
    }
    if bw4 > 1 {
        b.scan_col(-5);
        if b.found_match {
            found_left_match = true;
        }
    }
    let total_matches = usize::from(found_above_match) + usize::from(found_left_match);

    b.sort_range(0, num_nearest);
    b.sort_range(num_nearest, b.num_mv_found);

    // Section 7.10.2.12 extra search
    if b.num_mv_found < 2 {
        let mut ref_id_mvs = [[MotionVector::ZERO; 2]; 2];
        let mut ref_id_count = [0_usize; 2];
        let mut ref_diff_mvs = [[MotionVector::ZERO; 2]; 2];
        let mut ref_diff_count = [0_usize; 2];
        let w4_c = bw4.min(16).min(hdr.mi_cols.saturating_sub(mi_col));
        let h4_c = bh4.min(16).min(hdr.mi_rows.saturating_sub(mi_row));
        let num_4x4 = w4_c.min(h4_c);
        for pass in 0..2 {
            let mut idx = 0_usize;
            while idx < num_4x4 && b.num_mv_found < 2 {
                let (mr, mc) = if pass == 0 {
                    (mi_row as isize - 1, mi_col as isize + idx as isize)
                } else {
                    (mi_row as isize + idx as isize, mi_col as isize - 1)
                };
                if !b.is_inside(mr, mc) {
                    break;
                }
                let info = &mi_grid[mr as usize * cols + mc as usize];
                if is_compound {
                    for cl in 0..2 {
                        let cand_ref = info.ref_frame[cl];
                        if cand_ref > INTRA_FRAME as i8 {
                            for list in 0..2 {
                                let mut cm = info.mv[cl];
                                if cand_ref == ref_frame[list] && ref_id_count[list] < 2 {
                                    ref_id_mvs[list][ref_id_count[list]] = cm;
                                    ref_id_count[list] += 1;
                                } else if ref_diff_count[list] < 2 {
                                    if hdr.ref_frame_sign_bias[cand_ref as usize]
                                        != hdr.ref_frame_sign_bias[ref_frame[list] as usize]
                                    {
                                        cm.row = cm.row.saturating_neg();
                                        cm.col = cm.col.saturating_neg();
                                    }
                                    ref_diff_mvs[list][ref_diff_count[list]] = cm;
                                    ref_diff_count[list] += 1;
                                }
                            }
                        }
                    }
                } else {
                    for cl in 0..2 {
                        let cand_ref = info.ref_frame[cl];
                        if cand_ref > INTRA_FRAME as i8 {
                            let mut cm = info.mv[cl];
                            if hdr.ref_frame_sign_bias[cand_ref as usize]
                                != hdr.ref_frame_sign_bias[ref_frame[0] as usize]
                            {
                                cm.row = cm.row.saturating_neg();
                                cm.col = cm.col.saturating_neg();
                            }
                            let exists =
                                b.ref_stack_mv[..b.num_mv_found].iter().any(|e| e[0] == cm);
                            if !exists && b.num_mv_found < MAX_REF_MV_STACK_SIZE {
                                b.ref_stack_mv[b.num_mv_found][0] = cm;
                                b.weight_stack[b.num_mv_found] = 2;
                                b.num_mv_found += 1;
                            }
                        }
                    }
                }
                if pass == 0 {
                    idx += usize::from(NUM_4X4_BLOCKS_WIDE[info.mi_size as usize]);
                } else {
                    idx += usize::from(NUM_4X4_BLOCKS_HIGH[info.mi_size as usize]);
                }
            }
        }
        if is_compound {
            let mut combined = [[MotionVector::ZERO; 2]; 2];
            for list in 0..2 {
                let mut cnt = 0_usize;
                for i in 0..ref_id_count[list] {
                    if cnt < 2 {
                        combined[cnt][list] = ref_id_mvs[list][i];
                        cnt += 1;
                    }
                }
                for i in 0..ref_diff_count[list] {
                    if cnt < 2 {
                        combined[cnt][list] = ref_diff_mvs[list][i];
                        cnt += 1;
                    }
                }
                while cnt < 2 {
                    combined[cnt][list] = global_mvs[list];
                    cnt += 1;
                }
            }
            if b.num_mv_found == 1 {
                let pick = usize::from(
                    combined[0][0] == b.ref_stack_mv[0][0]
                        && combined[0][1] == b.ref_stack_mv[0][1],
                );
                b.ref_stack_mv[1] = combined[pick];
                b.weight_stack[1] = 2;
                b.num_mv_found = 2;
            } else {
                b.ref_stack_mv[0] = combined[0];
                b.weight_stack[0] = 2;
                b.ref_stack_mv[1] = combined[1];
                b.weight_stack[1] = 2;
                b.num_mv_found = 2;
            }
        } else if b.num_mv_found < 2 {
            for slot in &mut b.ref_stack_mv[b.num_mv_found..2] {
                slot[0] = global_mvs[0];
            }
        }
    }

    // Section 7.10.2.14 context and clamping
    let mut drl_ctx_stack = [0_usize; MAX_REF_MV_STACK_SIZE];
    for idx in 0..b.num_mv_found {
        let mut z = 0_usize;
        if idx + 1 < b.num_mv_found {
            let w0 = b.weight_stack[idx];
            let w1 = b.weight_stack[idx + 1];
            if w0 >= REF_CAT_LEVEL {
                if w1 < REF_CAT_LEVEL {
                    z = 1;
                }
            } else {
                z = 2;
            }
        }
        drl_ctx_stack[idx] = z;
    }
    let bw = get_block_width(bsize) as i32;
    let bh = get_block_height(bsize) as i32;
    let num_lists = if is_compound { 2 } else { 1 };
    for list in 0..num_lists {
        for entry in &mut b.ref_stack_mv[..b.num_mv_found] {
            let r = clamp_mv_row(
                i32::from(entry[list].row),
                mi_row,
                hdr.mi_rows,
                MV_BORDER + bh * 8,
            );
            let c = clamp_mv_col(
                i32::from(entry[list].col),
                mi_col,
                hdr.mi_cols,
                MV_BORDER + bw * 8,
            );
            entry[list] = MotionVector {
                row: r as i16,
                col: c as i16,
            };
        }
    }
    let (new_mv_ctx, ref_mv_ctx) = if close_matches == 0 {
        (total_matches.min(1), total_matches)
    } else if close_matches == 1 {
        (3 - num_new.min(1), 2 + total_matches)
    } else {
        (5 - num_new.min(1), 5)
    };
    let _ = floor_log2_u32(1);
    let _ = round2_i32(0, 0);

    MvStackState {
        ref_stack_mv: b.ref_stack_mv,
        weight_stack: b.weight_stack,
        drl_ctx_stack,
        global_mvs,
        num_mv_found: b.num_mv_found,
        new_mv_ctx,
        zero_mv_ctx: b.zero_mv_ctx,
        ref_mv_ctx,
    }
}

/// Section 7.10.3 `has_overlappable_candidates()`.
#[allow(clippy::too_many_arguments, reason = "explicit tile grid context")]
pub(crate) fn has_overlappable_candidates(
    mi_grid: &[MiInfo],
    cols: usize,
    mi_row_start: usize,
    mi_row_end: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row: usize,
    mi_col: usize,
    bsize: u8,
) -> bool {
    if mi_row > mi_row_start {
        let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
        let mut x4 = mi_col;
        let end = mi_col_end.min(mi_col + w4);
        while x4 < end {
            if mi_grid[(mi_row - 1) * cols + (x4 | 1)].ref_frame[0] > INTRA_FRAME as i8 {
                return true;
            }
            x4 += 2;
        }
    }
    if mi_col > mi_col_start {
        let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
        let mut y4 = mi_row;
        let end = mi_row_end.min(mi_row + h4);
        while y4 < end {
            if mi_grid[(y4 | 1) * cols + (mi_col - 1)].ref_frame[0] > INTRA_FRAME as i8 {
                return true;
            }
            y4 += 2;
        }
    }
    false
}

/// Section 7.10.4 `find_warp_samples()`. Returns `(num_samples, cand_list)`.
#[allow(clippy::too_many_arguments, reason = "explicit tile grid context")]
pub(crate) fn find_warp_samples(
    mi_grid: &[MiInfo],
    cols: usize,
    mi_row_start: usize,
    mi_row_end: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row: usize,
    mi_col: usize,
    bsize: u8,
    ref_frame_0: i8,
    mv_0: MotionVector,
) -> (usize, [(i32, i32, i32, i32); LEAST_SQUARES_SAMPLES_MAX]) {
    let w4 = usize::from(NUM_4X4_BLOCKS_WIDE[bsize as usize]);
    let h4 = usize::from(NUM_4X4_BLOCKS_HIGH[bsize as usize]);
    let mut num_samples = 0_usize;
    let mut num_scanned = 0_usize;
    let mut cands = [(0_i32, 0_i32, 0_i32, 0_i32); LEAST_SQUARES_SAMPLES_MAX];
    let threshold = clip3_i32(
        get_block_width(bsize).max(get_block_height(bsize)) as i32,
        16,
        112,
    );

    let mut add_sample = |dr: isize, dc: isize| {
        if num_scanned >= LEAST_SQUARES_SAMPLES_MAX {
            return;
        }
        let mr = mi_row as isize + dr;
        let mc = mi_col as isize + dc;
        if mr < mi_row_start as isize
            || mr >= mi_row_end as isize
            || mc < mi_col_start as isize
            || mc >= mi_col_end as isize
        {
            return;
        }
        let info = &mi_grid[mr as usize * cols + mc as usize];
        if !info.decoded || info.ref_frame[0] != ref_frame_0 || info.ref_frame[1] != -1 {
            return;
        }
        let cand_sz = info.mi_size;
        let cw4 = usize::from(NUM_4X4_BLOCKS_WIDE[cand_sz as usize]);
        let ch4 = usize::from(NUM_4X4_BLOCKS_HIGH[cand_sz as usize]);
        let cand_r = (mr as usize) & !(ch4 - 1);
        let cand_c = (mc as usize) & !(cw4 - 1);
        let mid_y = (cand_r * 4 + ch4 * 2 - 1) as i32;
        let mid_x = (cand_c * 4 + cw4 * 2 - 1) as i32;
        let cmv = mi_grid[cand_r * cols + cand_c].mv[0];
        let diff_r = (i32::from(cmv.row) - i32::from(mv_0.row)).abs();
        let diff_c = (i32::from(cmv.col) - i32::from(mv_0.col)).abs();
        let valid = (diff_r + diff_c) <= threshold;
        let cand = (
            mid_y * 8,
            mid_x * 8,
            mid_y * 8 + i32::from(cmv.row),
            mid_x * 8 + i32::from(cmv.col),
        );
        num_scanned += 1;
        if !valid && num_scanned > 1 {
            return;
        }
        if num_samples < LEAST_SQUARES_SAMPLES_MAX {
            cands[num_samples] = cand;
        }
        if valid {
            num_samples += 1;
        }
    };

    let mut do_tl = true;
    let mut do_tr = true;
    if mi_row > mi_row_start {
        let src_sz = mi_grid[(mi_row - 1) * cols + mi_col].mi_size;
        let src_w = usize::from(NUM_4X4_BLOCKS_WIDE[src_sz as usize]);
        if w4 <= src_w {
            let col_off = -((mi_col & (src_w - 1)) as isize);
            if col_off < 0 {
                do_tl = false;
            }
            if col_off + src_w as isize > w4 as isize {
                do_tr = false;
            }
            add_sample(-1, 0);
        } else {
            let mut i = 0_usize;
            let limit = w4.min(mi_col_end.saturating_sub(mi_col));
            while i < limit {
                let s = mi_grid[(mi_row - 1) * cols + mi_col + i].mi_size;
                let sw = usize::from(NUM_4X4_BLOCKS_WIDE[s as usize]);
                let step = w4.min(sw).max(1);
                add_sample(-1, i as isize);
                i += step;
            }
        }
    }
    if mi_col > mi_col_start {
        let src_sz = mi_grid[mi_row * cols + (mi_col - 1)].mi_size;
        let src_h = usize::from(NUM_4X4_BLOCKS_HIGH[src_sz as usize]);
        if h4 <= src_h {
            let row_off = -((mi_row & (src_h - 1)) as isize);
            if row_off < 0 {
                do_tl = false;
            }
            add_sample(0, -1);
        } else {
            let mut i = 0_usize;
            let limit = h4.min(mi_row_end.saturating_sub(mi_row));
            while i < limit {
                let s = mi_grid[(mi_row + i) * cols + (mi_col - 1)].mi_size;
                let sh = usize::from(NUM_4X4_BLOCKS_HIGH[s as usize]);
                let step = h4.min(sh).max(1);
                add_sample(i as isize, -1);
                i += step;
            }
        }
    }
    if do_tl {
        add_sample(-1, -1);
    }
    if do_tr && w4.max(h4) <= 16 {
        add_sample(-1, w4 as isize);
    }
    if num_samples == 0 && num_scanned > 0 {
        num_samples = 1;
    }
    (num_samples, cands)
}
