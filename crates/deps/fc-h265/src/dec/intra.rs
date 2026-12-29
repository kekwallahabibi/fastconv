//! HEVC intra prediction (ITU-T H.265 §8.4.2, §8.4.3, §8.4.4.2): MPM luma
//! mode derivation, chroma mode derivation, reference sample availability &
//! substitution, reference smoothing (including 32×32 strong intra smoothing),
//! and sample generation for Planar (0), DC (1), and Angular (2..=34) modes.

use crate::dec::dpb::{BlockPredMode, DBF_DECODED, DBF_MODE_VALID, Picture};
use crate::dec::tables::{INTRA_PRED_ANGLE, INV_ANGLE};

/// `INTRA_PLANAR` mode index.
pub const MODE_PLANAR: u8 = 0;
/// `INTRA_DC` mode index.
pub const MODE_DC: u8 = 1;

/// Maximum reference array length covering `[-1, 0..=2*nTbS-1]` for 32×32 TBs.
const MAX_REF_LEN: usize = 65;
/// Maximum angular reference projection buffer covering `[-nTbS..=2*nTbS]` for 32×32 TBs.
const MAX_ANG_REF: usize = 97;

/// Derives the three luma Most Probable Modes `candModeList[0..3]` (§8.4.2).
///
/// Neighbor blocks outside the picture, belonging to another slice/tile,
/// not yet decoded, or coded in inter mode default to `MODE_DC`. Top-row CTB
/// boundaries force the above neighbor `candB` to `MODE_DC` so only the
/// current CTB row's intra modes are consulted.
#[must_use]
pub fn derive_luma_mpm_list(
    pic: &Picture,
    x_pb: usize,
    y_pb: usize,
    ctb_size: usize,
    slice_id: u32,
    tile_id: u32,
) -> [u8; 3] {
    let cand_a = if x_pb > 0 {
        neighbor_intra_mode(pic, x_pb - 1, y_pb, slice_id, tile_id)
    } else {
        MODE_DC
    };
    let cand_b = if y_pb > 0 && !y_pb.is_multiple_of(ctb_size) {
        neighbor_intra_mode(pic, x_pb, y_pb - 1, slice_id, tile_id)
    } else {
        MODE_DC
    };
    if cand_a == cand_b {
        if cand_a < 2 {
            [MODE_PLANAR, MODE_DC, 26]
        } else {
            [
                cand_a,
                2 + ((cand_a + 29) % 32),
                2 + ((cand_a + 32 - 1) % 32),
            ]
        }
    } else {
        let third = if cand_a != MODE_PLANAR && cand_b != MODE_PLANAR {
            MODE_PLANAR
        } else if cand_a + cand_b < 2 {
            26
        } else {
            MODE_DC
        };
        [cand_a, cand_b, third]
    }
}

/// Resolves `IntraPredModeY` from `prev_intra_luma_pred_flag`, `mpm_idx`, or
/// `rem_intra_luma_pred_mode` against `mpm_list` (§8.4.2).
#[must_use]
pub fn resolve_luma_intra_mode(
    mpm_list: [u8; 3],
    prev_flag: bool,
    mpm_idx: u8,
    rem_mode: u8,
) -> u8 {
    if prev_flag {
        return mpm_list[usize::from(mpm_idx.min(2))];
    }
    let mut sorted = mpm_list;
    sorted.sort_unstable();
    let mut mode = rem_mode;
    for cand in sorted {
        if mode >= cand {
            mode += 1;
        }
    }
    mode.min(34)
}

/// Derives `IntraPredModeC` from `intra_chroma_pred_mode` (`0..=4`) and the
/// co-located luma prediction mode (§8.4.3, Table 8-2).
#[must_use]
pub const fn derive_chroma_intra_mode(chroma_syntax: u8, luma_mode: u8) -> u8 {
    let base = match chroma_syntax {
        0 => 0,
        1 => 26,
        2 => 10,
        3 => 1,
        _ => return luma_mode,
    };
    if base == luma_mode { 34 } else { base }
}

fn neighbor_intra_mode(pic: &Picture, x: usize, y: usize, slice_id: u32, tile_id: u32) -> u8 {
    let Some(idx) = pic.grid4_idx(x, y) else {
        return MODE_DC;
    };
    let dbf = pic.deblock[idx];
    if !dbf.has(DBF_MODE_VALID)
        || dbf.slice_addr != slice_id
        || dbf.tile_id != tile_id
        || pic.pred_mode[idx] != BlockPredMode::Intra
    {
        return MODE_DC;
    }
    pic.intra_mode_y[idx]
}

/// Contextual parameters needed to gather reference samples for one TB.
#[derive(Debug, Clone, Copy)]
pub struct IntraRefCtx {
    pub x0: usize,
    pub y0: usize,
    pub n_tbs: usize,
    pub c_idx: usize,
    pub bit_depth: u8,
    pub slice_id: u32,
    pub tile_id: u32,
    pub constrained_intra_pred: bool,
    pub strong_intra_smoothing: bool,
    pub intra_smoothing_disabled: bool,
}

/// Predicts an `n_tbs × n_tbs` block (`n_tbs` in `{4, 8, 16, 32}`) for `mode`
/// (`0..=34`) into `out[0..n_tbs * n_tbs]` (row-major).
pub fn predict_intra_block(pic: &Picture, ctx: IntraRefCtx, mode: u8, out: &mut [u16]) {
    let n = ctx.n_tbs;
    let mut top = [0_i32; MAX_REF_LEN];
    let mut left = [0_i32; MAX_REF_LEN];
    gather_and_substitute_refs(pic, ctx, &mut top, &mut left);
    filter_refs(ctx, mode, &mut top, &mut left);

    let max_val = (1_i32 << ctx.bit_depth) - 1;
    match mode {
        MODE_PLANAR => pred_planar(n, &top, &left, out),
        MODE_DC => pred_dc(n, ctx.c_idx, &top, &left, out),
        _ => pred_angular(n, ctx.c_idx, mode, max_val, &top, &left, out),
    }
}

fn is_ref_sample_available(pic: &Picture, ctx: IntraRefCtx, sx: isize, sy: isize) -> bool {
    let sub = if ctx.c_idx == 0 { 1_usize } else { 2_usize };
    let plane = &pic.planes[ctx.c_idx];
    let pw = isize::try_from(plane.width).unwrap_or(0);
    let ph = isize::try_from(plane.height).unwrap_or(0);
    if sx < 0 || sy < 0 || sx >= pw || sy >= ph {
        return false;
    }
    let lx = usize::try_from(sx).unwrap_or(0).saturating_mul(sub);
    let ly = usize::try_from(sy).unwrap_or(0).saturating_mul(sub);
    let Some(idx) = pic.grid4_idx(lx, ly) else {
        return false;
    };
    let dbf = pic.deblock[idx];
    if !dbf.has(DBF_DECODED) || dbf.slice_addr != ctx.slice_id || dbf.tile_id != ctx.tile_id {
        return false;
    }
    if ctx.constrained_intra_pred && pic.pred_mode[idx] != BlockPredMode::Intra {
        return false;
    }
    true
}

/// Populates `top[0..=2*n]` (`top[0]` = `p[-1,-1]`, `top[1+x]` = `p[x,-1]`) and
/// `left[0..=2*n]` (`left[0]` = `p[-1,-1]`, `left[1+y]` = `p[-1,y]`) using the
/// exact §8.4.4.2.2 substitution scan order.
fn gather_and_substitute_refs(
    pic: &Picture,
    ctx: IntraRefCtx,
    top: &mut [i32; MAX_REF_LEN],
    left: &mut [i32; MAX_REF_LEN],
) {
    let n = ctx.n_tbs;
    let total = 2 * n;
    let plane = &pic.planes[ctx.c_idx];
    let x0 = isize::try_from(ctx.x0).unwrap_or(0);
    let y0 = isize::try_from(ctx.y0).unwrap_or(0);

    let mut avail_top = [false; MAX_REF_LEN];
    let mut avail_left = [false; MAX_REF_LEN];
    let mut any_avail = false;

    // Combined array order: left[2*n] down to left[1], corner (0), top[1]..=top[2*n].
    if is_ref_sample_available(pic, ctx, x0 - 1, y0 - 1) {
        let v = i32::from(plane.sample_clamped(x0 - 1, y0 - 1));
        top[0] = v;
        left[0] = v;
        avail_top[0] = true;
        avail_left[0] = true;
        any_avail = true;
    }
    for i in 0..total {
        let tx = x0 + isize::try_from(i).unwrap_or(0);
        if is_ref_sample_available(pic, ctx, tx, y0 - 1) {
            top[1 + i] = i32::from(plane.sample_clamped(tx, y0 - 1));
            avail_top[1 + i] = true;
            any_avail = true;
        }
        let ly = y0 + isize::try_from(i).unwrap_or(0);
        if is_ref_sample_available(pic, ctx, x0 - 1, ly) {
            left[1 + i] = i32::from(plane.sample_clamped(x0 - 1, ly));
            avail_left[1 + i] = true;
            any_avail = true;
        }
    }

    if !any_avail {
        let mid = 1_i32 << (ctx.bit_depth - 1);
        for v in &mut top[..=total] {
            *v = mid;
        }
        for v in &mut left[..=total] {
            *v = mid;
        }
        return;
    }

    // Substitute bottom-left seed if missing: search upward then rightward.
    if !avail_left[total] {
        let mut seed = None;
        for y in (0..total).rev() {
            if avail_left[y] {
                seed = Some(left[y]);
                break;
            }
        }
        if seed.is_none() {
            for x in 1..=total {
                if avail_top[x] {
                    seed = Some(top[x]);
                    break;
                }
            }
        }
        left[total] = seed.unwrap_or(1_i32 << (ctx.bit_depth - 1));
        avail_left[total] = true;
    }
    for y in (0..total).rev() {
        if !avail_left[y] {
            left[y] = left[y + 1];
            avail_left[y] = true;
        }
    }
    top[0] = left[0];
    avail_top[0] = true;
    for x in 1..=total {
        if !avail_top[x] {
            top[x] = top[x - 1];
            avail_top[x] = true;
        }
    }
}

fn filter_refs(
    ctx: IntraRefCtx,
    mode: u8,
    top: &mut [i32; MAX_REF_LEN],
    left: &mut [i32; MAX_REF_LEN],
) {
    let n = ctx.n_tbs;
    if ctx.c_idx != 0 || n == 4 || mode == MODE_DC || ctx.intra_smoothing_disabled {
        return;
    }
    let min_dist = (i32::from(mode) - 26)
        .abs()
        .min((i32::from(mode) - 10).abs());
    let thres = match n {
        8 => 7,
        16 => 1,
        _ => 0,
    };
    if min_dist <= thres {
        return;
    }

    let total = 2 * n;
    let bi_int_ok = n == 32 && ctx.strong_intra_smoothing;
    if bi_int_ok {
        let thresh = 1_i32 << (ctx.bit_depth - 5);
        let top_lin = (top[0] + top[64] - 2 * top[32]).abs() < thresh;
        let left_lin = (left[0] + left[64] - 2 * left[32]).abs() < thresh;
        if top_lin && left_lin {
            let corner = top[0];
            let top_end = top[64];
            let left_end = left[64];
            for i in 1..64 {
                let iw = i32::try_from(i).unwrap_or(0);
                top[i] = ((64 - iw) * corner + iw * top_end + 32) >> 6;
                left[i] = ((64 - iw) * corner + iw * left_end + 32) >> 6;
            }
            return;
        }
    }

    let mut ft = [0_i32; MAX_REF_LEN];
    let mut fl = [0_i32; MAX_REF_LEN];
    ft[0] = (left[1] + 2 * top[0] + top[1] + 2) >> 2;
    fl[0] = ft[0];
    ft[total] = top[total];
    fl[total] = left[total];
    for i in 1..total {
        ft[i] = (top[i - 1] + 2 * top[i] + top[i + 1] + 2) >> 2;
        fl[i] = (left[i - 1] + 2 * left[i] + left[i + 1] + 2) >> 2;
    }
    top[..=total].copy_from_slice(&ft[..=total]);
    left[..=total].copy_from_slice(&fl[..=total]);
}

fn pred_planar(n: usize, top: &[i32; MAX_REF_LEN], left: &[i32; MAX_REF_LEN], out: &mut [u16]) {
    let shift = n.trailing_zeros() + 1;
    let n_i = i32::try_from(n).unwrap_or(0);
    let top_right = top[1 + n];
    let bottom_left = left[1 + n];
    for y in 0..n {
        let yi = i32::try_from(y).unwrap_or(0);
        let ly = left[1 + y];
        let row_base = y * n;
        for x in 0..n {
            let xi = i32::try_from(x).unwrap_or(0);
            let tx = top[1 + x];
            let val = ((n_i - 1 - xi) * ly
                + (xi + 1) * top_right
                + (n_i - 1 - yi) * tx
                + (yi + 1) * bottom_left
                + n_i)
                >> shift;
            out[row_base + x] = u16::try_from(val.max(0)).unwrap_or(0);
        }
    }
}

fn pred_dc(
    n: usize,
    c_idx: usize,
    top: &[i32; MAX_REF_LEN],
    left: &[i32; MAX_REF_LEN],
    out: &mut [u16],
) {
    let shift = n.trailing_zeros() + 1;
    let n_i = i32::try_from(n).unwrap_or(0);
    let sum: i32 = top[1..=n].iter().chain(&left[1..=n]).sum();
    let dc = (sum + n_i) >> shift;
    let dc_u16 = u16::try_from(dc.max(0)).unwrap_or(0);
    out[..n * n].fill(dc_u16);
    if c_idx == 0 && n < 32 {
        let c00 = (left[1] + 2 * dc + top[1] + 2) >> 2;
        out[0] = u16::try_from(c00.max(0)).unwrap_or(0);
        for x in 1..n {
            let v = (top[1 + x] + 3 * dc + 2) >> 2;
            out[x] = u16::try_from(v.max(0)).unwrap_or(0);
        }
        for y in 1..n {
            let v = (left[1 + y] + 3 * dc + 2) >> 2;
            out[y * n] = u16::try_from(v.max(0)).unwrap_or(0);
        }
    }
}

fn pred_angular(
    n: usize,
    c_idx: usize,
    mode: u8,
    max_val: i32,
    top: &[i32; MAX_REF_LEN],
    left: &[i32; MAX_REF_LEN],
    out: &mut [u16],
) {
    let is_ver = mode >= 18;
    let angle = i32::from(INTRA_PRED_ANGLE[usize::from(mode)]);
    let inv_angle = i32::from(INV_ANGLE[usize::from(mode)]);
    let (main_src, side_src) = if is_ver { (top, left) } else { (left, top) };
    let origin = n; // ref_buf[origin + k] == ref[k] for k in -n..=2*n
    let mut ref_buf = [0_i32; MAX_ANG_REF];
    ref_buf[origin..=origin + n].copy_from_slice(&main_src[..=n]);
    if angle < 0 {
        let limit = (i32::try_from(n).unwrap_or(0) * angle) >> 5;
        let mut x = -1_i32;
        while x >= limit {
            let side_idx = -1 + ((x * inv_angle + 128) >> 8);
            let clamped = side_idx.clamp(-1, i32::try_from(2 * n - 1).unwrap_or(0));
            let src_pos = usize::try_from(clamped + 1).unwrap_or(0);
            let dst_pos = usize::try_from(i32::try_from(origin).unwrap_or(0) + x).unwrap_or(0);
            ref_buf[dst_pos] = side_src[src_pos];
            x -= 1;
        }
    } else {
        ref_buf[origin + n + 1..=origin + 2 * n].copy_from_slice(&main_src[n + 1..=2 * n]);
    }

    let origin_i = i32::try_from(origin).unwrap_or(0);
    for y in 0..n {
        let yi = i32::try_from(y).unwrap_or(0);
        let i_idx = ((yi + 1) * angle) >> 5;
        let i_fact = ((yi + 1) * angle) & 31;
        let base_idx = origin_i + i_idx + 1;
        for x in 0..n {
            let xi = i32::try_from(x).unwrap_or(0);
            let idx = usize::try_from((base_idx + xi).clamp(0, 95)).unwrap_or(0);
            let val = if i_fact == 0 {
                ref_buf[idx]
            } else {
                ((32 - i_fact) * ref_buf[idx] + i_fact * ref_buf[idx + 1] + 16) >> 5
            };
            let dst = if is_ver { y * n + x } else { x * n + y };
            out[dst] = u16::try_from(val.clamp(0, max_val)).unwrap_or(0);
        }
    }

    // Mode 10 / 26 boundary smoothing for luma blocks smaller than 32×32 (§8.4.4.2.6).
    if c_idx == 0 && n < 32 {
        if mode == 26 {
            let corner = left[0];
            let p0 = top[1];
            for y in 0..n {
                let v = (p0 + ((left[1 + y] - corner) >> 1)).clamp(0, max_val);
                out[y * n] = u16::try_from(v).unwrap_or(0);
            }
        } else if mode == 10 {
            let corner = top[0];
            let p0 = left[1];
            for x in 0..n {
                let v = (p0 + ((top[1 + x] - corner) >> 1)).clamp(0, max_val);
                out[x] = u16::try_from(v).unwrap_or(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MODE_DC, MODE_PLANAR, derive_chroma_intra_mode, derive_luma_mpm_list,
        resolve_luma_intra_mode,
    };
    use crate::dec::dpb::{BlockPredMode, DBF_MODE_VALID, Picture};

    #[test]
    fn mpm_and_chroma_derivation_follow_spec() -> crate::dec::DecodeResult<()> {
        let mut pic = Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 0, None)?;
        // Unavailable neighbors -> both DC -> [Planar, DC, 26].
        assert_eq!(
            derive_luma_mpm_list(&pic, 0, 0, 16, 0, 0),
            [MODE_PLANAR, MODE_DC, 26]
        );
        // Set left neighbor to mode 10, above to mode 26.
        let left_idx = pic.grid4_idx(0, 4).unwrap_or(0);
        let top_idx = pic.grid4_idx(4, 0).unwrap_or(0);
        pic.deblock[left_idx].set(DBF_MODE_VALID);
        pic.deblock[top_idx].set(DBF_MODE_VALID);
        pic.pred_mode[left_idx] = BlockPredMode::Intra;
        pic.pred_mode[top_idx] = BlockPredMode::Intra;
        pic.intra_mode_y[left_idx] = 10;
        pic.intra_mode_y[top_idx] = 26;
        let mpm = derive_luma_mpm_list(&pic, 4, 4, 16, 0, 0);
        assert_eq!(mpm, [10, 26, MODE_PLANAR]);
        // Non-MPM rem_mode 0 maps to 1 (skips 0 in sorted [0, 10, 26]).
        assert_eq!(resolve_luma_intra_mode(mpm, false, 0, 0), 1);
        assert_eq!(resolve_luma_intra_mode(mpm, true, 1, 0), 26);
        // Chroma DM and duplicate override to 34.
        assert_eq!(derive_chroma_intra_mode(4, 15), 15);
        assert_eq!(derive_chroma_intra_mode(0, 0), 34);
        assert_eq!(derive_chroma_intra_mode(1, 26), 34);
        assert_eq!(derive_chroma_intra_mode(2, 10), 34);
        assert_eq!(derive_chroma_intra_mode(3, 1), 34);
        Ok(())
    }

    #[test]
    fn intra_smoothing_disabled_skips_three_tap_filter() {
        let mut top = [100_i32; super::MAX_REF_LEN];
        let mut left = [100_i32; super::MAX_REF_LEN];
        top[0] = 0;
        left[0] = 0;
        top[2] = 200;
        let expected_top = top;
        let expected_left = left;
        let ctx = super::IntraRefCtx {
            x0: 8,
            y0: 8,
            n_tbs: 8,
            c_idx: 0,
            bit_depth: 8,
            slice_id: 0,
            tile_id: 0,
            constrained_intra_pred: false,
            strong_intra_smoothing: true,
            intra_smoothing_disabled: true,
        };
        super::filter_refs(ctx, MODE_PLANAR, &mut top, &mut left);
        assert_eq!(top, expected_top);
        assert_eq!(left, expected_left);
    }
}
