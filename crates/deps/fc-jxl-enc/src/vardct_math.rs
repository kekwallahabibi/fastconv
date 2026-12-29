//! `VarDCT` mathematical building blocks: 8x8 forward DCT-II, library `DCT8x8`
//! dequantization table, natural zigzag order, adaptive quantization map,
//! chroma-from-luma (`cfL`) regression, and spec context tables
//! (ISO/IEC 18181-1 Annexes B, F, G).

use crate::error::Result;

/// Spec frequency context offsets (pre-multiplied by 2) for 8x8 HF AC coefficients.
pub const COEFF_FREQ_CONTEXT: [usize; 64] = [
    0xBAD, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 30, 32, 32, 34, 34, 36, 36,
    38, 38, 40, 40, 42, 42, 44, 44, 46, 46, 46, 46, 48, 48, 48, 48, 50, 50, 50, 50, 52, 52, 52, 52,
    54, 54, 54, 54, 56, 56, 56, 56, 58, 58, 58, 58, 60, 60, 60, 60,
];

/// Spec remaining-nonzero context offsets for 8x8 HF AC coefficients.
pub const COEFF_NUM_NONZERO_CONTEXT: [usize; 64] = [
    0xBAD, 0, 62, 124, 124, 186, 186, 186, 186, 246, 246, 246, 246, 304, 304, 304, 304, 304, 304,
    304, 304, 360, 360, 360, 360, 360, 360, 360, 360, 360, 360, 360, 360, 412, 412, 412, 412, 412,
    412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412,
    412, 412, 412, 412, 412, 412, 412,
];

/// Number of nonzero-count contexts per block context.
pub const NON_ZERO_BUCKETS: usize = 37;

/// Number of zero-density contexts per block context.
pub const ZERO_DENSITY_CONTEXT_COUNT: usize = 458;

/// Denominator for `QuantizerParams::global_scale`.
pub const GLOBAL_SCALE_DENOM: f32 = 65_536.0;

/// Spec default LF quantization factors `[X, Y, B]`.
pub const DEFAULT_LF_QUANT_FACTORS: [f32; 3] = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0];

/// Spec default colour-correlation base constants.
pub const DEFAULT_COLOR_FACTOR: u32 = 84;
pub const DEFAULT_BASE_CORRELATION_X: f32 = 0.0;
pub const DEFAULT_BASE_CORRELATION_B: f32 = 1.0;

/// Spec default `x_qm_scale` and `b_qm_scale` frame header fields.
pub const DEFAULT_X_QM_SCALE: u32 = 3;
pub const DEFAULT_B_QM_SCALE: u32 = 2;

/// Number of block shape orders (`0..13`).
pub const NUM_ORDERS: usize = 13;

/// Computes the natural coefficient order for an 8x8 block (zigzag order
/// matching `fc-jxl-dec`'s `natural_coeff_order(0)`).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "indices are bounded in 0..64"
)]
pub fn natural_coeff_order_8x8() -> [usize; 64] {
    let mut out = [0usize; 64];
    let mut cur = 1usize;
    for i in 0..8usize {
        for j in 0..=i {
            let (mut x, mut y) = (j, i - j);
            if !i.is_multiple_of(2) {
                core::mem::swap(&mut x, &mut y);
            }
            let val = if x == 0 && y == 0 {
                0
            } else {
                let idx = cur;
                cur += 1;
                idx
            };
            out[val] = y * 8 + x;
        }
    }
    for ir in 1..8usize {
        let i = 7 - ir;
        for j in 0..=i {
            let (mut x, mut y) = (7 - (i - j), 7 - j);
            if !i.is_multiple_of(2) {
                core::mem::swap(&mut x, &mut y);
            }
            out[cur] = y * 8 + x;
            cur += 1;
        }
    }
    out
}

/// Forward 1-D DCT-II of length 8 matching the exact orthonormal scaling of
/// ISO/IEC 18181-1 (`DC = mean(samples)`, inverse `out[x] = sum_k a_k d_k cos(...)`).
fn dct1d_8(input: &[f32; 8]) -> [f32; 8] {
    // Cosine basis C[k][x] = cos((2x + 1) * k * pi / 16).
    let mut out = [0.0f32; 8];
    for (k, slot) in out.iter_mut().enumerate() {
        let scale = if k == 0 {
            1.0 / 8.0
        } else {
            core::f32::consts::SQRT_2 / 8.0
        };
        let mut sum = 0.0f32;
        for (x, &val) in input.iter().enumerate() {
            #[allow(
                clippy::cast_precision_loss,
                reason = "x and k are bounded in 0..8, exact in f32"
            )]
            let angle = ((2 * x + 1) as f32) * (k as f32) * core::f32::consts::PI / 16.0;
            sum += val * angle.cos();
        }
        *slot = sum * scale;
    }
    out
}

/// Forward separable 8x8 DCT-II in row-major order (`out[0] = block mean`).
#[must_use]
pub fn forward_dct8x8(block: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for row in 0..8 {
        let mut line = [0.0f32; 8];
        line.copy_from_slice(&block[row * 8..(row + 1) * 8]);
        let transformed = dct1d_8(&line);
        tmp[row * 8..(row + 1) * 8].copy_from_slice(&transformed);
    }
    let mut out = [0.0f32; 64];
    for col in 0..8 {
        let mut line = [0.0f32; 8];
        for row in 0..8 {
            line[row] = tmp[row * 8 + col];
        }
        let transformed = dct1d_8(&line);
        for row in 0..8 {
            out[row * 8 + col] = transformed[row];
        }
    }
    out
}

fn quant_mult(v: f32) -> f32 {
    if v > 0.0 { 1.0 + v } else { 1.0 / (1.0 - v) }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "scaled_pos is bounded within the 6-band array"
)]
fn interpolate_band(scaled_pos: f32, bands: &[f32; 6]) -> f32 {
    let idxf = scaled_pos.floor();
    let frac = scaled_pos - idxf;
    let idx = (idxf as usize).min(4);
    let a = bands[idx];
    let b = bands[idx + 1];
    (b / a).powf(frac) * a
}

/// Returns the ISO/IEC 18181-1 library dequantization matrix for `DCT8x8`
/// (`[X, Y, B]`, each 64 entries = `1 / weight`).
#[must_use]
pub fn library_dct8_dequant_matrix() -> [[f32; 64]; 3] {
    const PARAMS: [[f32; 6]; 3] = [
        [3150.0, 0.0, -0.4, -0.4, -0.4, -2.0],
        [560.0, 0.0, -0.3, -0.3, -0.3, -0.3],
        [512.0, -2.0, -1.0, 0.0, -1.0, -2.0],
    ];
    let scale = 5.0_f32 / (core::f32::consts::SQRT_2 + 1e-6);
    let rcp = scale / 7.0_f32;
    let mut out = [[0.0f32; 64]; 3];
    for c in 0..3 {
        let mut bands = [0.0f32; 6];
        bands[0] = PARAMS[c][0];
        for i in 1..6 {
            bands[i] = bands[i - 1] * quant_mult(PARAMS[c][i]);
        }
        for y in 0..8 {
            #[allow(clippy::cast_precision_loss, reason = "y in 0..8 is exact in f32")]
            let dy = y as f32 * rcp;
            for x in 0..8 {
                #[allow(clippy::cast_precision_loss, reason = "x in 0..8 is exact in f32")]
                let dx = x as f32 * rcp;
                let dist = dx.hypot(dy);
                let weight = interpolate_band(dist, &bands);
                out[c][y * 8 + x] = 1.0 / weight;
            }
        }
    }
    out
}

/// Computes `x_dm_multiplier` and `b_dm_multiplier` from header `x_qm_scale`/`b_qm_scale`.
#[must_use]
#[allow(clippy::cast_precision_loss, reason = "qm_scale is bounded in 0..=7")]
pub fn qm_multipliers(x_qm_scale: u32, b_qm_scale: u32) -> (f32, f32) {
    let base = 1.0_f32 / 1.25;
    (
        base.powf(x_qm_scale as f32 - 2.0),
        base.powf(b_qm_scale as f32 - 2.0),
    )
}

/// Maps a target Butteraugli distance to `(global_scale, quant_lf)`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "values are clamped strictly within QuantizerParams wire ranges"
)]
pub fn quant_params_from_distance(distance: f32, force_global_scale: Option<u32>) -> (u32, u32) {
    let base_raw_quant = 16.0_f32;
    let d = distance.clamp(0.05, 25.0);
    let global_scale = if let Some(gs) = force_global_scale {
        gs.clamp(1, 73_728)
    } else {
        // Calibrated against cjxl v0.13.0 on gradient + textured 320x240 at d=1.0/1.9/4.0.
        let target_scale_y = 1.15 * d;
        let gs = (GLOBAL_SCALE_DENOM / (target_scale_y * base_raw_quant)).round();
        (gs as u32).clamp(1, 73_728)
    };
    // Keep DC quantization substantially finer than AC so smooth gradients do not band
    // as distance increases (matching libjxl's DC/AC quant ratio).
    #[allow(
        clippy::cast_precision_loss,
        reason = "global_scale is clamped to 1..=73728, exact in f32"
    )]
    let inv_global_scale = GLOBAL_SCALE_DENOM / global_scale as f32;
    let target_inv_quant_lf = (0.45 * d.powf(0.30)).clamp(0.15, 1.5);
    let quant_lf = ((inv_global_scale / target_inv_quant_lf).round() as u32).clamp(16, 256);
    (global_scale, quant_lf)
}

/// Computes the `nonzero_context` index for `VarDCT` AC encoding.
#[must_use]
pub const fn nonzero_context(
    nonzeros: usize,
    block_context: usize,
    num_block_contexts: usize,
) -> usize {
    let bucket = if nonzeros < 8 {
        nonzeros
    } else if nonzeros < 64 {
        4 + nonzeros / 2
    } else {
        36
    };
    bucket * num_block_contexts + block_context
}

/// Computes the zero-density context base offset for a given `block_context`.
#[must_use]
pub const fn zero_density_context_offset(block_context: usize, num_block_contexts: usize) -> usize {
    num_block_contexts * NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT * block_context
}

/// Quantizes a float AC coefficient using dead-zone rounding aligned with
/// libjxl perceptual thresholding.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "coefficients are clamped safely inside i32 range before cast"
)]
pub fn quantize_coeff(value: f32, step: f32, dead_zone: f32) -> i32 {
    if step <= 0.0 || !value.is_finite() {
        return 0;
    }
    let scaled = value / step;
    if scaled.abs() < dead_zone {
        return 0;
    }
    let q = scaled.round().clamp(-32_768.0, 32_767.0);
    q as i32
}

/// Computes a per-block adaptive quantization field (`raw_quant` in `1..=255`)
/// from the Y-channel pixel gradient energy. Smooth blocks get finer quant
/// (higher `raw_quant`), textured blocks get slightly coarser quant (lower `raw_quant`).
///
/// # Errors
/// Returns [`crate::EncodeError`] on overflow or allocation failure.
pub fn compute_raw_quant_map(
    y_plane: &[f32],
    blocks_w: usize,
    blocks_h: usize,
    adaptive: bool,
) -> Result<Vec<u8>> {
    let num_blocks = blocks_w
        .checked_mul(blocks_h)
        .ok_or(crate::EncodeError::SizeOverflow)?;
    let stride = blocks_w
        .checked_mul(8)
        .ok_or(crate::EncodeError::SizeOverflow)?;
    if adaptive {
        let padded_h = blocks_h
            .checked_mul(8)
            .ok_or(crate::EncodeError::SizeOverflow)?;
        let expected = stride
            .checked_mul(padded_h)
            .ok_or(crate::EncodeError::SizeOverflow)?;
        if y_plane.len() < expected {
            return Err(crate::EncodeError::InvalidBufferLength {
                expected,
                actual: y_plane.len(),
            });
        }
    }
    let mut out = crate::error::try_vec_filled(num_blocks, 16u8, "raw_quant map")?;
    if !adaptive {
        return Ok(out);
    }
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let ox = bx * 8;
            let oy = by * 8;
            let mut grad_sum = 0.0f32;
            for dy in 0..8 {
                let row = (oy + dy) * stride + ox;
                for dx in 0..7 {
                    grad_sum += (y_plane[row + dx + 1] - y_plane[row + dx]).abs();
                }
            }
            for dy in 0..7 {
                let row0 = (oy + dy) * stride + ox;
                let row1 = (oy + dy + 1) * stride + ox;
                for dx in 0..8 {
                    grad_sum += (y_plane[row1 + dx] - y_plane[row0 + dx]).abs();
                }
            }
            let activity = grad_sum / 112.0;
            // Smooth blocks: slightly finer quant; busy blocks: more compression.
            let raw_q = if activity < 0.008 {
                19u8
            } else if activity < 0.025 {
                17u8
            } else if activity < 0.06 {
                15u8
            } else {
                12u8
            };
            out[by * blocks_w + bx] = raw_q;
        }
    }
    Ok(out)
}

/// Computes an EPF sharpness map (`0..=7`) from block gradient activity.
///
/// # Errors
/// Returns [`crate::EncodeError`] on overflow or allocation failure.
pub fn compute_epf_map(raw_quant: &[u8], enabled: bool) -> Result<Vec<u8>> {
    let mut out = crate::error::try_vec_filled(raw_quant.len(), 0u8, "epf map")?;
    if !enabled {
        return Ok(out);
    }
    for (slot, &rq) in out.iter_mut().zip(raw_quant.iter()) {
        *slot = if rq >= 20 {
            5
        } else if rq >= 16 {
            4
        } else {
            2
        };
    }
    Ok(out)
}

/// Estimates per-tile (`8x8`-block tile = `64x64` px) chroma-from-luma offsets
/// (`ytox`, `ytob` in `-128..=127`) via least-squares AC correlation regression.
///
/// # Errors
/// Returns [`crate::EncodeError`] on overflow or allocation failure.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "clamped strictly into -128..=127 for i8 wire encoding"
)]
pub fn compute_cfl_maps(
    dct_blocks: &[[[f32; 64]; 3]],
    blocks_w: usize,
    blocks_h: usize,
    enabled: bool,
) -> Result<(Vec<i8>, Vec<i8>)> {
    let cmap_w = blocks_w.div_ceil(8);
    let cmap_h = blocks_h.div_ceil(8);
    let cmap_len = cmap_w
        .checked_mul(cmap_h)
        .ok_or(crate::EncodeError::SizeOverflow)?;
    let num_blocks = blocks_w
        .checked_mul(blocks_h)
        .ok_or(crate::EncodeError::SizeOverflow)?;
    if enabled && dct_blocks.len() < num_blocks {
        return Err(crate::EncodeError::InvalidBufferLength {
            expected: num_blocks,
            actual: dct_blocks.len(),
        });
    }
    let mut cfl_x = crate::error::try_vec_filled(cmap_len, 0i8, "ytox map")?;
    let mut cfl_b = crate::error::try_vec_filled(cmap_len, 0i8, "ytob map")?;
    if !enabled {
        return Ok((cfl_x, cfl_b));
    }
    let factor = DEFAULT_COLOR_FACTOR as f32;
    for ty in 0..cmap_h {
        for tx in 0..cmap_w {
            let mut acc_luma_sq = 0.0f64;
            let mut acc_luma_x = 0.0f64;
            let mut acc_luma_b = 0.0f64;
            let row_end = ((ty + 1) * 8).min(blocks_h);
            let col_end = ((tx + 1) * 8).min(blocks_w);
            for by in (ty * 8)..row_end {
                for bx in (tx * 8)..col_end {
                    let b = &dct_blocks[by * blocks_w + bx];
                    for k in 1..64 {
                        let yv = f64::from(b[1][k]);
                        acc_luma_sq += yv * yv;
                        acc_luma_x += yv * f64::from(b[0][k]);
                        acc_luma_b += yv * f64::from(b[2][k]);
                    }
                }
            }
            if acc_luma_sq > 1e-6 {
                let slope_x = (acc_luma_x / acc_luma_sq) as f32;
                let slope_b = (acc_luma_b / acc_luma_sq) as f32;
                let fx = ((slope_x - DEFAULT_BASE_CORRELATION_X) * factor)
                    .round()
                    .clamp(-128.0, 127.0) as i8;
                let fb = ((slope_b - DEFAULT_BASE_CORRELATION_B) * factor)
                    .round()
                    .clamp(-128.0, 127.0) as i8;
                cfl_x[ty * cmap_w + tx] = fx;
                cfl_b[ty * cmap_w + tx] = fb;
            }
        }
    }
    Ok((cfl_x, cfl_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct8x8_roundtrips_with_decoder_scaling() {
        let mut block = [0.0f32; 64];
        for (i, slot) in block.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss, reason = "i in 0..64 exact in f32")]
            {
                *slot = ((i * 19 + 7) % 64) as f32 / 63.0 - 0.5;
            }
        }
        let coeff = forward_dct8x8(&block);
        // Inverse matching fc-jxl-dec::idct1d scaling.
        let idct1d = |data: &mut [f32; 8]| {
            let mut out = [0.0f32; 8];
            let s0 = (2.0_f32 / 8.0_f32).sqrt();
            for (x, slot) in out.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for (k, &d) in data.iter().enumerate() {
                    let c = if k == 0 {
                        s0 / core::f32::consts::SQRT_2
                    } else {
                        s0
                    };
                    #[allow(clippy::cast_precision_loss, reason = "x,k in 0..8")]
                    let ang = ((2 * x + 1) as f32) * (k as f32) * core::f32::consts::PI / 16.0;
                    sum += c * d * ang.cos();
                }
                *slot = sum * 8.0_f32.sqrt();
            }
            *data = out;
        };
        let mut rec = coeff;
        for row in 0..8 {
            let mut line = [0.0f32; 8];
            line.copy_from_slice(&rec[row * 8..(row + 1) * 8]);
            idct1d(&mut line);
            rec[row * 8..(row + 1) * 8].copy_from_slice(&line);
        }
        for col in 0..8 {
            let mut line = [0.0f32; 8];
            for row in 0..8 {
                line[row] = rec[row * 8 + col];
            }
            idct1d(&mut line);
            for row in 0..8 {
                rec[row * 8 + col] = line[row];
            }
        }
        for (i, (&got, &want)) in rec.iter().zip(block.iter()).enumerate() {
            assert!((got - want).abs() < 1e-4, "idx={i}: got={got} want={want}");
        }
    }

    #[test]
    fn natural_order_is_complete_permutation() {
        let ord = natural_coeff_order_8x8();
        assert_eq!(ord[0], 0);
        let mut seen = [false; 64];
        for idx in ord {
            assert!(idx < 64);
            assert!(!seen[idx]);
            seen[idx] = true;
        }
    }

    #[test]
    fn library_dequant_matrix_is_positive_and_finite() {
        let mat = library_dct8_dequant_matrix();
        for ch in mat {
            for v in ch {
                assert!(v.is_finite() && v > 0.0);
            }
        }
    }
}
