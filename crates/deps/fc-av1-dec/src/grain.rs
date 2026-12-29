//! AV1 Section 7.18 film grain synthesis (luma + chroma AR generation,
//! piecewise scaling LUT with `scale_lut` interpolation, horizontal & vertical
//! overlap blending, and exact spec PRNG).

use crate::bits::{clip1, clip3_i32, round2_i32};
use crate::enums::MAX_FRAME_BUFFER_BYTES;
use crate::managed::{Error, Result};
use crate::obu::FilmGrainParams;
use crate::tables_gen::GAUSSIAN_SEQUENCE;

fn alloc_i32_zeroed(len: usize) -> Result<Vec<i32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    v.resize(len, 0);
    Ok(v)
}

/// Section 7.18.3.1 `get_random_number(bits, state)`.
fn get_random_number(bits: u32, state: &mut u16) -> u16 {
    let r = *state;
    let bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
    *state = (r >> 1) | (bit << 15);
    let mask = (1_u16 << bits) - 1;
    (*state >> (16 - bits)) & mask
}

fn generate_scaling(points_v: &[u8], points_s: &[u8]) -> [u8; 256] {
    let mut lut = [0_u8; 256];
    let n = points_v.len();
    if n == 0 {
        return lut;
    }
    for slot in &mut lut[..usize::from(points_v[0])] {
        *slot = points_s[0];
    }
    for i in 0..n - 1 {
        let dx = i32::from(points_v[i + 1]) - i32::from(points_v[i]);
        let dy = i32::from(points_s[i + 1]) - i32::from(points_s[i]);
        if dx <= 0 {
            continue;
        }
        let delta = dy * ((65536 + (dx >> 1)) / dx);
        for x in 0..dx {
            let v = i32::from(points_s[i]) + ((x * delta + 32768) >> 16);
            lut[usize::from(points_v[i]) + x as usize] = v.clamp(0, 255) as u8;
        }
    }
    let last_v = usize::from(points_v[n - 1]);
    lut[last_v..256].fill(points_s[n - 1]);
    lut
}

#[inline]
fn scale_lut(lut: &[u8; 256], index: i32, bit_depth: u8) -> i32 {
    let shift = bit_depth - 8;
    let x = (index >> shift).clamp(0, 255) as usize;
    if shift == 0 || x == 255 {
        return i32::from(lut[x]);
    }
    let rem = index - ((x as i32) << shift);
    let start = i32::from(lut[x]);
    let end = i32::from(lut[x + 1]);
    start + round2_i32((end - start) * rem, shift)
}

/// Exact heap bytes allocated by [`apply_film_grain`] (templates, stripe
/// buffers, and full-frame noise image).
pub(crate) fn working_bytes(w: usize, h: usize, sub_x: u8, sub_y: u8, mono: bool) -> Result<u64> {
    let templates_i32 = if mono {
        73_usize * 82
    } else {
        3 * 73_usize * 82
    };
    let w_uv = if mono {
        0
    } else {
        w.div_ceil(1_usize << sub_x)
    };
    let h_uv = if mono {
        0
    } else {
        h.div_ceil(1_usize << sub_y)
    };
    let y_stripe = w
        .checked_add(36)
        .and_then(|s| s.checked_mul(34))
        .ok_or_else(|| Error::limit("film grain luma stripe overflow"))?;
    let uv_stripe = if mono {
        0
    } else {
        w_uv.checked_add(36)
            .and_then(|s| s.checked_mul(34_usize >> sub_y))
            .ok_or_else(|| Error::limit("film grain chroma stripe overflow"))?
    };
    let y_img = h
        .checked_mul(w)
        .ok_or_else(|| Error::limit("film grain luma buffer overflow"))?;
    let uv_img = if mono {
        0
    } else {
        h_uv.checked_mul(w_uv)
            .ok_or_else(|| Error::limit("film grain chroma buffer overflow"))?
    };
    let total_i32 = templates_i32
        .checked_add(y_img)
        .and_then(|s| s.checked_add(uv_img.checked_mul(2)?))
        .and_then(|s| s.checked_add(y_stripe.checked_mul(2)?))
        .and_then(|s| s.checked_add(uv_stripe.checked_mul(4)?))
        .ok_or_else(|| Error::limit("film grain byte budget overflow"))?;
    let bytes = total_i32
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| Error::limit("film grain byte budget overflow"))?;
    u64::try_from(bytes).map_err(|_| Error::limit("film grain byte budget overflow"))
}

/// Applies film grain synthesis in-place to the output display planes (Section 7.18).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "AV1 Section 7.18 film grain synthesis"
)]
pub(crate) fn apply_film_grain(
    planes: &mut [Vec<u16>; 3],
    strides: [usize; 3],
    w: usize,
    h: usize,
    num_planes: usize,
    sub_x: u8,
    sub_y: u8,
    bit_depth: u8,
    is_identity_mc: bool,
    fg: &FilmGrainParams,
) -> Result<()> {
    if !fg.apply_grain {
        return Ok(());
    }
    let shift = 12 - bit_depth + fg.grain_scale_shift;
    let grain_min = -(1_i32 << (bit_depth - 1));
    let grain_max = (1_i32 << (bit_depth - 1)) - 1;
    let ar_lag = usize::from(fg.ar_coeff_lag);
    let ar_shift = fg.ar_coeff_shift_minus_6 + 6;
    let mono = num_planes == 1;
    let grain_bytes = working_bytes(w, h, sub_x, sub_y, mono)?;
    if grain_bytes > MAX_FRAME_BUFFER_BYTES {
        return Err(Error::limit("film grain scratch exceeds 1 GiB cap"));
    }

    // Luma grain (82 x 73)
    let mut seed = fg.grain_seed;
    let mut luma_grain = alloc_i32_zeroed(73 * 82)?;
    if fg.num_y_points > 0 {
        for slot in &mut luma_grain {
            let r = get_random_number(11, &mut seed);
            *slot = round2_i32(i32::from(GAUSSIAN_SEQUENCE[usize::from(r)]), shift);
        }
        for y in 3..73_usize {
            for x in 3..79_usize {
                let mut s = 0_i32;
                let mut pos = 0_usize;
                'outer_y: for dy in (-(ar_lag as isize))..=0 {
                    for dx in (-(ar_lag as isize))..=(ar_lag as isize) {
                        if dy == 0 && dx == 0 {
                            break 'outer_y;
                        }
                        let c = i32::from(fg.ar_coeffs_y_plus_128[pos]) - 128;
                        let sy = (y as isize + dy) as usize;
                        let sx = (x as isize + dx) as usize;
                        s += luma_grain[sy * 82 + sx] * c;
                        pos += 1;
                    }
                }
                luma_grain[y * 82 + x] = clip3_i32(
                    luma_grain[y * 82 + x] + round2_i32(s, ar_shift),
                    grain_min,
                    grain_max,
                );
            }
        }
    }

    // Chroma grain (chromaW x chromaH)
    let cw = if sub_x != 0 { 44_usize } else { 82_usize };
    let ch = if sub_y != 0 { 38_usize } else { 73_usize };
    let mut cb_grain = if mono {
        Vec::new()
    } else {
        alloc_i32_zeroed(73 * 82)?
    };
    let mut cr_grain = if mono {
        Vec::new()
    } else {
        alloc_i32_zeroed(73 * 82)?
    };
    let do_cb = !mono && (fg.num_cb_points > 0 || fg.chroma_scaling_from_luma);
    let do_cr = !mono && (fg.num_cr_points > 0 || fg.chroma_scaling_from_luma);
    if !mono {
        let mut cb_seed = fg.grain_seed ^ 0xB524;
        for y in 0..ch {
            for x in 0..cw {
                if do_cb {
                    let r = get_random_number(11, &mut cb_seed);
                    cb_grain[y * cw + x] =
                        round2_i32(i32::from(GAUSSIAN_SEQUENCE[usize::from(r)]), shift);
                }
            }
        }
        let mut cr_seed = fg.grain_seed ^ 0x49D8;
        for y in 0..ch {
            for x in 0..cw {
                if do_cr {
                    let r = get_random_number(11, &mut cr_seed);
                    cr_grain[y * cw + x] =
                        round2_i32(i32::from(GAUSSIAN_SEQUENCE[usize::from(r)]), shift);
                }
            }
        }
        for y in 3..ch {
            for x in 3..(cw - 3) {
                let mut s0 = 0_i32;
                let mut s1 = 0_i32;
                let mut pos = 0_usize;
                'outer_c: for dy in (-(ar_lag as isize))..=0 {
                    for dx in (-(ar_lag as isize))..=(ar_lag as isize) {
                        let c0 = i32::from(fg.ar_coeffs_cb_plus_128[pos]) - 128;
                        let c1 = i32::from(fg.ar_coeffs_cr_plus_128[pos]) - 128;
                        if dy == 0 && dx == 0 {
                            if fg.num_y_points > 0 {
                                let lx = ((x - 3) << sub_x) + 3;
                                let ly = ((y - 3) << sub_y) + 3;
                                let mut luma = 0_i32;
                                for iy in 0..=usize::from(sub_y) {
                                    for ix in 0..=usize::from(sub_x) {
                                        luma += luma_grain[(ly + iy) * 82 + lx + ix];
                                    }
                                }
                                luma = round2_i32(luma, sub_x + sub_y);
                                s0 += luma * c0;
                                s1 += luma * c1;
                            }
                            break 'outer_c;
                        }
                        let sy = (y as isize + dy) as usize;
                        let sx = (x as isize + dx) as usize;
                        s0 += cb_grain[sy * cw + sx] * c0;
                        s1 += cr_grain[sy * cw + sx] * c1;
                        pos += 1;
                    }
                }
                cb_grain[y * cw + x] = clip3_i32(
                    cb_grain[y * cw + x] + round2_i32(s0, ar_shift),
                    grain_min,
                    grain_max,
                );
                cr_grain[y * cw + x] = clip3_i32(
                    cr_grain[y * cw + x] + round2_i32(s1, ar_shift),
                    grain_min,
                    grain_max,
                );
            }
        }
    }

    // Scaling LUTs
    let lut_y = generate_scaling(
        &fg.point_y_value[..fg.num_y_points],
        &fg.point_y_scaling[..fg.num_y_points],
    );
    let lut_cb = if fg.chroma_scaling_from_luma {
        lut_y
    } else {
        generate_scaling(
            &fg.point_cb_value[..fg.num_cb_points],
            &fg.point_cb_scaling[..fg.num_cb_points],
        )
    };
    let lut_cr = if fg.chroma_scaling_from_luma {
        lut_y
    } else {
        generate_scaling(
            &fg.point_cr_value[..fg.num_cr_points],
            &fg.point_cr_scaling[..fg.num_cr_points],
        )
    };

    // Build noise stripes with horizontal + vertical overlap blending (Section 7.18.3.5)
    let w_uv = if mono {
        0
    } else {
        w.div_ceil(1_usize << sub_x)
    };
    let h_uv = if mono {
        0
    } else {
        h.div_ceil(1_usize << sub_y)
    };
    let pw_arr = [w, w_uv, w_uv];
    let ph_arr = [h, h_uv, h_uv];
    let y_stripe_len = w
        .checked_add(36)
        .and_then(|s| s.checked_mul(34))
        .ok_or_else(|| Error::limit("film grain luma stripe overflow"))?;
    let uv_stripe_len = if mono {
        0
    } else {
        w_uv.checked_add(36)
            .and_then(|s| s.checked_mul(34_usize >> sub_y))
            .ok_or_else(|| Error::limit("film grain chroma stripe overflow"))?
    };
    let y_img_len = h
        .checked_mul(w)
        .ok_or_else(|| Error::limit("film grain luma buffer overflow"))?;
    let uv_img_len = if mono {
        0
    } else {
        h_uv.checked_mul(w_uv)
            .ok_or_else(|| Error::limit("film grain chroma buffer overflow"))?
    };
    let mut noise_stripe_prev: [Vec<i32>; 3] = [
        alloc_i32_zeroed(y_stripe_len)?,
        alloc_i32_zeroed(uv_stripe_len)?,
        alloc_i32_zeroed(uv_stripe_len)?,
    ];
    let mut noise_stripe_cur: [Vec<i32>; 3] = [
        alloc_i32_zeroed(y_stripe_len)?,
        alloc_i32_zeroed(uv_stripe_len)?,
        alloc_i32_zeroed(uv_stripe_len)?,
    ];
    let mut noise_img: [Vec<i32>; 3] = [
        alloc_i32_zeroed(y_img_len)?,
        alloc_i32_zeroed(uv_img_len)?,
        alloc_i32_zeroed(uv_img_len)?,
    ];
    let ns_stride = [w + 36, w_uv + 36, w_uv + 36];

    let mut luma_num = 0_usize;
    let mut y2 = 0_usize;
    while y2 < h.div_ceil(2) {
        let mut reg = fg.grain_seed;
        reg ^= (((luma_num * 37 + 178) & 255) as u16) << 8;
        reg ^= ((luma_num * 173 + 105) & 255) as u16;
        let mut x2 = 0_usize;
        while x2 < w.div_ceil(2) {
            let rand = get_random_number(8, &mut reg);
            let off_x = (rand >> 4) as usize;
            let off_y = (rand & 15) as usize;
            for plane in 0..num_planes {
                let psx = if plane > 0 { sub_x } else { 0 };
                let psy = if plane > 0 { sub_y } else { 0 };
                let pox = if psx != 0 { 6 + off_x } else { 9 + off_x * 2 };
                let poy = if psy != 0 { 6 + off_y } else { 9 + off_y * 2 };
                let (g_src, g_w) = match plane {
                    0 => (&luma_grain[..], 82_usize),
                    1 => (&cb_grain[..], cw),
                    _ => (&cr_grain[..], cw),
                };
                let bh = 34 >> psy;
                let bw = 34 >> psx;
                let dst_x0 = if psx == 0 { x2 * 2 } else { x2 };
                let st = ns_stride[plane];
                for i in 0..bh {
                    for j in 0..bw {
                        let mut g = g_src[(poy + i) * g_w + pox + j];
                        if fg.overlap_flag && x2 > 0 {
                            if psx == 0 && j < 2 {
                                let old = noise_stripe_cur[plane][i * st + dst_x0 + j];
                                g = if j == 0 {
                                    old * 27 + g * 17
                                } else {
                                    old * 17 + g * 27
                                };
                                g = clip3_i32(round2_i32(g, 5), grain_min, grain_max);
                            } else if psx != 0 && j == 0 {
                                let old = noise_stripe_cur[plane][i * st + dst_x0];
                                g = clip3_i32(
                                    round2_i32(old * 23 + g * 22, 5),
                                    grain_min,
                                    grain_max,
                                );
                            }
                        }
                        noise_stripe_cur[plane][i * st + dst_x0 + j] = g;
                    }
                }
            }
            x2 += 16;
        }
        // Commit stripe into noise_img with vertical overlap
        for plane in 0..num_planes {
            let psy = if plane > 0 { sub_y } else { 0 };
            let stripe_h = 32 >> psy;
            let y_start = luma_num * stripe_h;
            let y_end = (y_start + stripe_h).min(ph_arr[plane]);
            let st = ns_stride[plane];
            let pw = pw_arr[plane];
            for y in y_start..y_end {
                let i = y - y_start;
                for x in 0..pw {
                    let mut g = noise_stripe_cur[plane][i * st + x];
                    if fg.overlap_flag && luma_num > 0 {
                        if psy == 0 && i < 2 {
                            let old = noise_stripe_prev[plane][(i + 32) * st + x];
                            g = if i == 0 {
                                old * 27 + g * 17
                            } else {
                                old * 17 + g * 27
                            };
                            g = clip3_i32(round2_i32(g, 5), grain_min, grain_max);
                        } else if psy != 0 && i == 0 {
                            let old = noise_stripe_prev[plane][16 * st + x];
                            g = clip3_i32(round2_i32(old * 23 + g * 22, 5), grain_min, grain_max);
                        }
                    }
                    noise_img[plane][y * pw + x] = g;
                }
            }
        }
        std::mem::swap(&mut noise_stripe_prev, &mut noise_stripe_cur);
        luma_num += 1;
        y2 += 16;
    }

    let (min_val, max_luma, max_chroma) = if fg.clip_to_restricted_range {
        let min_v = 16 << (bit_depth - 8);
        let max_l = 235 << (bit_depth - 8);
        let max_c = if is_identity_mc {
            max_l
        } else {
            240 << (bit_depth - 8)
        };
        (min_v, max_l, max_c)
    } else {
        (
            0,
            (256 << (bit_depth - 8)) - 1,
            (256 << (bit_depth - 8)) - 1,
        )
    };
    let scale_shift = fg.grain_scaling_minus_8 + 8;

    // Apply chroma before modifying luma (spec Section 7.18.3.5)
    if !mono && (do_cb || do_cr) {
        for y in 0..h_uv {
            for x in 0..w_uv {
                let lx = x << sub_x;
                let ly = y << sub_y;
                let lx_next = (lx + 1).min(w.saturating_sub(1));
                let avg_luma = if sub_x != 0 {
                    round2_i32(
                        i32::from(planes[0][ly * strides[0] + lx])
                            + i32::from(planes[0][ly * strides[0] + lx_next]),
                        1,
                    )
                } else {
                    i32::from(planes[0][ly * strides[0] + lx])
                };
                if do_cb {
                    let orig = i32::from(planes[1][y * strides[1] + x]);
                    let merged = if fg.chroma_scaling_from_luma {
                        avg_luma
                    } else {
                        let combined = avg_luma * (i32::from(fg.cb_luma_mult) - 128)
                            + orig * (i32::from(fg.cb_mult) - 128);
                        i32::from(clip1(
                            (combined >> 6) + ((i32::from(fg.cb_offset) - 256) << (bit_depth - 8)),
                            bit_depth,
                        ))
                    };
                    let n = round2_i32(
                        scale_lut(&lut_cb, merged, bit_depth) * noise_img[1][y * w_uv + x],
                        scale_shift,
                    );
                    planes[1][y * strides[1] + x] = clip3_i32(orig + n, min_val, max_chroma) as u16;
                }
                if do_cr {
                    let orig = i32::from(planes[2][y * strides[2] + x]);
                    let merged = if fg.chroma_scaling_from_luma {
                        avg_luma
                    } else {
                        let combined = avg_luma * (i32::from(fg.cr_luma_mult) - 128)
                            + orig * (i32::from(fg.cr_mult) - 128);
                        i32::from(clip1(
                            (combined >> 6) + ((i32::from(fg.cr_offset) - 256) << (bit_depth - 8)),
                            bit_depth,
                        ))
                    };
                    let n = round2_i32(
                        scale_lut(&lut_cr, merged, bit_depth) * noise_img[2][y * w_uv + x],
                        scale_shift,
                    );
                    planes[2][y * strides[2] + x] = clip3_i32(orig + n, min_val, max_chroma) as u16;
                }
            }
        }
    }

    if fg.num_y_points > 0 {
        for y in 0..h {
            for x in 0..w {
                let idx = y * strides[0] + x;
                let orig = i32::from(planes[0][idx]);
                let n = round2_i32(
                    scale_lut(&lut_y, orig, bit_depth) * noise_img[0][y * w + x],
                    scale_shift,
                );
                planes[0][idx] = clip3_i32(orig + n, min_val, max_luma) as u16;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_fg() -> FilmGrainParams {
        let mut fg = FilmGrainParams {
            apply_grain: true,
            num_y_points: 2,
            ..FilmGrainParams::default()
        };
        fg.point_y_value[0] = 0;
        fg.point_y_value[1] = 255;
        fg.point_y_scaling[0] = 64;
        fg.point_y_scaling[1] = 64;
        fg
    }

    #[test]
    fn monochrome_grain_matches_budget_and_runs_without_chroma_alloc() -> Result<()> {
        let color_i32 =
            3 * 73 * 82 + 64 * 64 + 2 * (32 * 32) + 2 * (64 + 36) * 34 + 4 * (32 + 36) * 17;
        assert_eq!(
            working_bytes(64, 64, 1, 1, false)?,
            u64::try_from(color_i32 * std::mem::size_of::<i32>()).unwrap_or(0)
        );
        let mono_i32 = 73 * 82 + 64 * 64 + 2 * (64 + 36) * 34;
        assert_eq!(
            working_bytes(64, 64, 1, 1, true)?,
            u64::try_from(mono_i32 * std::mem::size_of::<i32>()).unwrap_or(0)
        );
        let mut planes = [vec![128_u16; 64 * 64], Vec::new(), Vec::new()];
        apply_film_grain(
            &mut planes,
            [64, 0, 0],
            64,
            64,
            1,
            1,
            1,
            8,
            false,
            &sample_fg(),
        )?;
        assert_eq!(planes[0].len(), 64 * 64);
        assert!(planes[1].is_empty() && planes[2].is_empty());
        Ok(())
    }

    #[test]
    fn apply_film_grain_rejects_over_budget_before_allocating() -> Result<()> {
        // 16384 * 16384 * 4 = 1 GiB for luma noise_img alone; templates + stripes push over cap.
        assert!(working_bytes(16_384, 16_384, 1, 1, true)? > MAX_FRAME_BUFFER_BYTES);
        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        let res = apply_film_grain(
            &mut planes,
            [0, 0, 0],
            16_384,
            16_384,
            1,
            1,
            1,
            8,
            false,
            &sample_fg(),
        );
        assert!(matches!(res, Err(Error::ResourceLimit(_))));
        Ok(())
    }
}
