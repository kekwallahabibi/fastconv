//! HEVC CABAC residual syntax decoding (`residual_coding()`, §7.3.8.11,
//! §9.3.4.2.3–§9.3.4.2.10), including `transform_skip_flag`, scan selection,
//! last significant position, coded sub-block flags, significance maps,
//! `greater1`/`greater2` flags, sign data hiding, and Golomb-Rice / Exp-Golomb
//! coefficient remainders.

use crate::dec::cabac::{CabacContexts, CabacDecoder};
use crate::dec::tables::{
    CTX_IDX_MAP_4X4, SCAN_DIAG_2X2, SCAN_DIAG_4X4, SCAN_DIAG_8X8, SCAN_HORIZ_4X4, SCAN_HORIZ_8X8,
    SCAN_VERT_4X4, SCAN_VERT_8X8, ctx,
};
use crate::dec::{DecodeError, DecodeResult};
use crate::ps::{Pps, Sps};

/// Maximum Exp-Golomb suffix length accepted for `coeff_abs_level_remaining`.
const MAX_RICE_EXP_K: u32 = 24;

/// Context for decoding one transform block's quantized coefficient matrix.
#[derive(Debug, Clone, Copy)]
pub struct ResidualCtx {
    pub log2_n: u8,
    pub c_idx: usize,
    pub is_intra: bool,
    pub intra_mode: u8,
    pub transquant_bypass: bool,
}

/// Decodes `residual_coding()` into row-major `coeffs[0..(1<<log2_n)^2]` and
/// returns `true` if `transform_skip_flag` was set for this TB.
///
/// # Errors
///
/// Propagates [`DecodeError::Truncated`] or [`DecodeError::Invalid`] on
/// malformed CABAC payloads.
#[allow(
    clippy::too_many_lines,
    reason = "single §7.3.8.11 sub-block loop matching spec syntax order"
)]
pub fn decode_residual_coding(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    pps: &Pps,
    rc: ResidualCtx,
    coeffs: &mut [i32],
) -> DecodeResult<bool> {
    let n = 1_usize << rc.log2_n;
    coeffs[..n * n].fill(0);

    let transform_skip = if pps.transform_skip_enabled
        && !rc.transquant_bypass
        && rc.log2_n <= pps.log2_max_transform_skip_block_size
    {
        let off = usize::from(rc.c_idx != 0);
        cabac.decode_bin(&mut ctxs.models[ctx::TRANSFORM_SKIP_FLAG + off])? != 0
    } else {
        false
    };

    let scan_idx = derive_scan_idx(rc.log2_n, rc.c_idx, rc.is_intra, rc.intra_mode);
    let mut last_x = decode_last_sig_prefix(
        cabac,
        ctxs,
        rc.log2_n,
        rc.c_idx,
        ctx::LAST_SIG_COEFF_X_PREFIX,
    )?;
    let mut last_y = decode_last_sig_prefix(
        cabac,
        ctxs,
        rc.log2_n,
        rc.c_idx,
        ctx::LAST_SIG_COEFF_Y_PREFIX,
    )?;
    if last_x > 3 {
        let count = (last_x >> 1) - 1;
        let suffix = cabac.decode_bypass_bins(count)?;
        last_x = ((2 + (last_x & 1)) << count) + suffix;
    }
    if last_y > 3 {
        let count = (last_y >> 1) - 1;
        let suffix = cabac.decode_bypass_bins(count)?;
        last_y = ((2 + (last_y & 1)) << count) + suffix;
    }
    if scan_idx == 2 {
        std::mem::swap(&mut last_x, &mut last_y);
    }
    let last_col = usize::try_from(last_x).unwrap_or(0);
    let last_row = usize::try_from(last_y).unwrap_or(0);
    if last_col >= n || last_row >= n {
        return Err(DecodeError::Invalid(
            "last_sig_coeff outside transform block",
        ));
    }

    let last_sb_col = last_col >> 2;
    let last_sb_row = last_row >> 2;
    let sb_log2 = rc.log2_n.saturating_sub(2);
    let sb_side = 1_usize << sb_log2;
    let last_sb_idx = find_subblock_index(scan_idx, sb_log2, last_sb_col, last_sb_row);
    let last_scan_pos = find_coeff_index_in_4x4(scan_idx, last_col & 3, last_row & 3);

    let mut coded_sb = [false; 64]; // max 8×8 sub-blocks for 32×32 TU
    let mut last_gt1_ctx = 1_u8;
    let mut prev_sub_block_seen = false;
    // §9.3.4.2.10 eq. (9-38): sbType selects normal vs bypass and luma vs chroma.
    let rice_idx =
        usize::from(transform_skip || rc.transquant_bypass) * 2 + usize::from(rc.c_idx != 0);
    let use_persistent_rice = sps.rext.persistent_rice_adaptation;

    for i in (0..=last_sb_idx).rev() {
        let mut init_rice_updated = false;
        let mut rice_param = if use_persistent_rice {
            (ctxs.stat_coeff[rice_idx] / 4).min(15)
        } else {
            0_u8
        };
        let (xs, ys) = subblock_coords(scan_idx, sb_log2, i);
        let csbf_right = if xs + 1 < sb_side {
            coded_sb[ys * sb_side + xs + 1]
        } else {
            false
        };
        let csbf_below = if ys + 1 < sb_side {
            coded_sb[(ys + 1) * sb_side + xs]
        } else {
            false
        };
        let mut infer_dc_sig = false;
        let sb_coded = if i < last_sb_idx && i > 0 {
            let csbf_ctx = usize::from(csbf_right || csbf_below);
            let comp_off = if rc.c_idx == 0 { 0 } else { 2 };
            let flag = cabac
                .decode_bin(&mut ctxs.models[ctx::CODED_SUB_BLOCK_FLAG + comp_off + csbf_ctx])?
                != 0;
            infer_dc_sig = true;
            flag
        } else {
            true
        };
        coded_sb[ys * sb_side + xs] = sb_coded;
        if !sb_coded {
            continue;
        }

        let start_n = if i == last_sb_idx { last_scan_pos } else { 15 };
        let mut sig_positions = [0_usize; 16];
        let mut num_sig = 0_usize;
        if i == last_sb_idx {
            sig_positions[0] = last_scan_pos;
            num_sig = 1;
        }
        let scan_start = if i == last_sb_idx {
            start_n.checked_sub(1)
        } else {
            Some(15)
        };
        if let Some(top_n) = scan_start {
            for pos in (0..=top_n).rev() {
                let (xp, yp) = coeff_coords_in_4x4(scan_idx, pos);
                let xc = (xs << 2) + xp;
                let yc = (ys << 2) + yp;
                let sig = if pos == 0 && infer_dc_sig {
                    1_u8
                } else {
                    let sig_ctx = derive_sig_ctx(
                        rc.log2_n, rc.c_idx, scan_idx, csbf_right, csbf_below, xs, ys, xp, yp, xc,
                        yc,
                    );
                    cabac.decode_bin(&mut ctxs.models[ctx::SIG_COEFF_FLAG + sig_ctx])?
                };
                if sig != 0 {
                    infer_dc_sig = false;
                    sig_positions[num_sig] = pos;
                    num_sig += 1;
                }
            }
        }
        if num_sig == 0 {
            continue;
        }

        // Sub-block ctxSet derivation (§9.3.4.2.6).
        let mut ctx_set = if i == 0 || rc.c_idx > 0 { 0_usize } else { 2 };
        if prev_sub_block_seen && last_gt1_ctx == 0 {
            ctx_set += 1;
        }
        prev_sub_block_seen = true;
        let mut gt1_ctx = 1_u8;
        let gt1_base = ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + if rc.c_idx > 0 { 16 } else { 0 };
        let gt2_base = ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + if rc.c_idx > 0 { 4 } else { 0 };

        let mut gt1_flags = [0_u8; 16];
        let mut gt1_coded = [false; 16];
        let mut first_gt1_idx: Option<usize> = None;
        for idx in 0..num_sig.min(8) {
            let inc = ctx_set * 4 + usize::from(gt1_ctx);
            let f = cabac.decode_bin(&mut ctxs.models[gt1_base + inc])?;
            gt1_flags[idx] = f;
            gt1_coded[idx] = true;
            if f != 0 {
                gt1_ctx = 0;
                if first_gt1_idx.is_none() {
                    first_gt1_idx = Some(idx);
                }
            } else if gt1_ctx > 0 && gt1_ctx < 3 {
                gt1_ctx += 1;
            }
        }
        last_gt1_ctx = gt1_ctx;

        let gt2_flag = if first_gt1_idx.is_some() {
            cabac.decode_bin(&mut ctxs.models[gt2_base + ctx_set])?
        } else {
            0
        };

        // Sign data hiding check (§7.3.8.11): sig_positions is in reverse scan order.
        let last_sig_scan = sig_positions[0];
        let first_sig_scan = sig_positions[num_sig - 1];
        let sign_hidden = pps.sign_data_hiding_enabled
            && !rc.transquant_bypass
            && last_sig_scan.saturating_sub(first_sig_scan) > 3;
        let coded_signs = num_sig - usize::from(sign_hidden);
        let mut signs = [0_u8; 16];
        for sign in &mut signs[..coded_signs] {
            *sign = cabac.decode_bypass()?;
        }

        let mut levels = [0_i32; 16];
        let mut sum_abs = 0_i32;
        for idx in 0..num_sig {
            let mut base_level = 1_i32;
            let needs_remaining = if !gt1_coded[idx] {
                true
            } else if gt1_flags[idx] == 0 {
                false
            } else if first_gt1_idx == Some(idx) {
                base_level = 2 + i32::from(gt2_flag);
                gt2_flag != 0
            } else {
                base_level = 2;
                true
            };
            let abs_level = if needs_remaining {
                let rem = decode_abs_level_remaining(cabac, rice_param)?;
                let abs_level = base_level
                    .checked_add(rem)
                    .ok_or(DecodeError::Overflow("coefficient level overflow"))?;
                if !init_rice_updated && use_persistent_rice {
                    let cur = ctxs.stat_coeff[rice_idx];
                    let init_rice = u32::from(cur / 4).min(15);
                    let rem_i64 = i64::from(rem);
                    if rem_i64 >= 3_i64 << init_rice {
                        ctxs.stat_coeff[rice_idx] = cur.saturating_add(1).min(60);
                    } else if rem_i64 * 2 < 1_i64 << init_rice && cur > 0 {
                        ctxs.stat_coeff[rice_idx] = cur - 1;
                    }
                    init_rice_updated = true;
                }
                let r_shift = u32::from(rice_param).min(15);
                if i64::from(abs_level) > 3_i64 << r_shift {
                    rice_param = if use_persistent_rice {
                        (rice_param + 1).min(15)
                    } else {
                        (rice_param + 1).min(4)
                    };
                }
                abs_level
            } else {
                base_level
            };
            levels[idx] = abs_level;
            sum_abs = sum_abs.wrapping_add(abs_level);
        }

        for idx in 0..num_sig {
            let pos = sig_positions[idx];
            let (xp, yp) = coeff_coords_in_4x4(scan_idx, pos);
            let xc = (xs << 2) + xp;
            let yc = (ys << 2) + yp;
            let is_neg = if sign_hidden && idx == num_sig - 1 {
                (sum_abs & 1) != 0
            } else {
                signs[idx] != 0
            };
            let signed = if is_neg { -levels[idx] } else { levels[idx] };
            coeffs[yc * n + xc] = signed.clamp(-32768, 32767);
        }
    }

    Ok(transform_skip)
}

/// Derives `scanIdx` (`0 = diag`, `1 = horiz`, `2 = vert`) per §7.4.9.11.
#[must_use]
pub const fn derive_scan_idx(log2_n: u8, c_idx: usize, is_intra: bool, intra_mode: u8) -> u8 {
    if is_intra && (log2_n == 2 || (log2_n == 3 && c_idx == 0)) {
        if intra_mode >= 6 && intra_mode <= 14 {
            2
        } else if intra_mode >= 22 && intra_mode <= 30 {
            1
        } else {
            0
        }
    } else {
        0
    }
}

fn decode_last_sig_prefix(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    log2_n: u8,
    c_idx: usize,
    base: usize,
) -> DecodeResult<u32> {
    let c_max = (u32::from(log2_n) << 1) - 1;
    let ctx_offset = if c_idx == 0 {
        usize::from(3 * (log2_n - 2) + ((log2_n - 1) >> 2))
    } else {
        15
    };
    let ctx_shift = if c_idx == 0 {
        (log2_n + 1) >> 2
    } else {
        log2_n - 2
    };
    let mut bin_idx = 0_u32;
    while bin_idx < c_max {
        let inc = usize::try_from(bin_idx >> ctx_shift).unwrap_or(0);
        if cabac.decode_bin(&mut ctxs.models[base + ctx_offset + inc])? == 0 {
            break;
        }
        bin_idx += 1;
    }
    Ok(bin_idx)
}

fn decode_abs_level_remaining(cabac: &mut CabacDecoder<'_>, rice_param: u8) -> DecodeResult<i32> {
    let r = u32::from(rice_param);
    let mut prefix = 0_u32;
    while prefix < 3 && cabac.decode_bypass()? != 0 {
        prefix += 1;
    }
    if prefix < 3 {
        let suffix = cabac.decode_bypass_bins(r)?;
        i32::try_from((prefix << r) + suffix)
            .map_err(|_| DecodeError::Overflow("coeff remaining overflow"))
    } else {
        let mut k = 0_u32;
        while cabac.decode_bypass()? != 0 {
            k += 1;
            if k > MAX_RICE_EXP_K {
                return Err(DecodeError::Invalid("coeff_abs_level_remaining too large"));
            }
        }
        let suffix_bits = k
            .checked_add(r)
            .ok_or(DecodeError::Overflow("coeff remaining suffix bits"))?;
        let suffix = cabac.decode_bypass_bins(suffix_bits)?;
        let base = ((1_u64 << k) + 2)
            .checked_shl(r)
            .ok_or(DecodeError::Overflow("coeff remaining shift overflow"))?;
        let total = base
            .checked_add(u64::from(suffix))
            .ok_or(DecodeError::Overflow("coeff remaining add overflow"))?;
        i32::try_from(total).map_err(|_| DecodeError::Overflow("coeff remaining overflow"))
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_sig_ctx(
    log2_n: u8,
    c_idx: usize,
    scan_idx: u8,
    csbf_right: bool,
    csbf_below: bool,
    xs: usize,
    ys: usize,
    xp: usize,
    yp: usize,
    xc: usize,
    yc: usize,
) -> usize {
    let base = if c_idx == 0 { 0 } else { 27 };
    if log2_n == 2 {
        return base + usize::from(CTX_IDX_MAP_4X4[(yc << 2) | xc]);
    }
    if xc == 0 && yc == 0 {
        return base;
    }
    let prev_csbf = usize::from(csbf_right) + (usize::from(csbf_below) << 1);
    let mut sig_ctx = match prev_csbf {
        0 => {
            if xp + yp == 0 {
                2
            } else {
                usize::from(xp + yp < 3)
            }
        }
        1 => {
            if yp == 0 {
                2
            } else {
                usize::from(yp == 1)
            }
        }
        2 => {
            if xp == 0 {
                2
            } else {
                usize::from(xp == 1)
            }
        }
        _ => 2,
    };
    if c_idx == 0 {
        if xs + ys > 0 {
            sig_ctx += 3;
        }
        if log2_n == 3 {
            sig_ctx += if scan_idx == 0 { 9 } else { 15 };
        } else {
            sig_ctx += 21;
        }
    } else if log2_n == 3 {
        sig_ctx += 9;
    } else {
        sig_ctx += 12;
    }
    base + sig_ctx
}

fn coeff_coords_in_4x4(scan_idx: u8, pos: usize) -> (usize, usize) {
    let (x, y) = match scan_idx {
        1 => SCAN_HORIZ_4X4[pos],
        2 => SCAN_VERT_4X4[pos],
        _ => SCAN_DIAG_4X4[pos],
    };
    (usize::from(x), usize::from(y))
}

fn find_coeff_index_in_4x4(scan_idx: u8, x: usize, y: usize) -> usize {
    let scan = match scan_idx {
        1 => &SCAN_HORIZ_4X4,
        2 => &SCAN_VERT_4X4,
        _ => &SCAN_DIAG_4X4,
    };
    scan.iter()
        .position(|&(sx, sy)| usize::from(sx) == x && usize::from(sy) == y)
        .unwrap_or(0)
}

fn subblock_coords(scan_idx: u8, sb_log2: u8, idx: usize) -> (usize, usize) {
    let (x, y) = match sb_log2 {
        0 => (0, 0),
        1 => {
            let (sx, sy) = SCAN_DIAG_2X2[idx];
            match scan_idx {
                1 => (sy, sx), // horizontal 2x2: (0,0),(1,0),(0,1),(1,1)
                _ => (sx, sy),
            }
        }
        2 => match scan_idx {
            1 => SCAN_HORIZ_4X4[idx],
            2 => SCAN_VERT_4X4[idx],
            _ => SCAN_DIAG_4X4[idx],
        },
        _ => match scan_idx {
            1 => SCAN_HORIZ_8X8[idx],
            2 => SCAN_VERT_8X8[idx],
            _ => SCAN_DIAG_8X8[idx],
        },
    };
    (usize::from(x), usize::from(y))
}

fn find_subblock_index(scan_idx: u8, sb_log2: u8, xs: usize, ys: usize) -> usize {
    let count = 1_usize << (sb_log2 * 2);
    for idx in 0..count {
        if subblock_coords(scan_idx, sb_log2, idx) == (xs, ys) {
            return idx;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::derive_scan_idx;

    #[test]
    fn scan_idx_matches_spec_intra_angles() {
        assert_eq!(derive_scan_idx(2, 0, true, 10), 2); // hor mode -> vert scan
        assert_eq!(derive_scan_idx(2, 0, true, 26), 1); // ver mode -> hor scan
        assert_eq!(derive_scan_idx(2, 0, true, 0), 0); // planar -> diag
        assert_eq!(derive_scan_idx(3, 1, true, 10), 0); // 8x8 chroma -> diag
        assert_eq!(derive_scan_idx(4, 0, true, 26), 0); // 16x16 luma -> diag
        assert_eq!(derive_scan_idx(2, 0, false, 10), 0); // inter -> diag
    }

    #[test]
    fn abs_level_remaining_rejects_large_rice_base_without_wrapping() -> crate::dec::DecodeResult<()>
    {
        // Backward-encode 27 bypass `1` bins (prefix=3, k=24), 1 `0` bin, and 32 `0`
        // suffix bins starting at range=510.
        let mut bins = vec![1_u8; 27];
        bins.push(0);
        bins.extend(std::iter::repeat_n(0_u8, 32));
        let mut target_off = 0_u32;
        let mut raw_bits = vec![0_u8; bins.len()];
        for (i, &bin) in bins.iter().enumerate().rev() {
            let total = target_off + if bin != 0 { 510 } else { 0 };
            raw_bits[i] = u8::try_from(total & 1).unwrap_or(0);
            target_off = total >> 1;
        }
        let mut all_bits = Vec::with_capacity(9 + raw_bits.len());
        for shift in (0..9).rev() {
            all_bits.push(u8::try_from((target_off >> shift) & 1).unwrap_or(0));
        }
        all_bits.extend_from_slice(&raw_bits);
        let mut data = vec![0_u8; all_bits.len().div_ceil(8)];
        for (i, &bit) in all_bits.iter().enumerate() {
            data[i / 8] |= bit << (7 - (i % 8));
        }
        let mut cabac = crate::dec::cabac::CabacDecoder::new(&data)?;
        let err = super::decode_abs_level_remaining(&mut cabac, 8);
        assert!(matches!(err, Err(crate::dec::DecodeError::Overflow(_))));
        Ok(())
    }
}
