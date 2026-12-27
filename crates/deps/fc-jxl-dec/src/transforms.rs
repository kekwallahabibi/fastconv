//! Inverse tile transforms for `VarDCT` high-frequency blocks.
//!
//! The large DCTs are separable orthonormal DCT-III transforms with DC
//! reinterpretation: the per-block DC values from the LF image are
//! forward-transformed (DCT-II) over their sub-block grid and placed in
//! the lowest-frequency coefficients of the full tile. The small
//! transforms (2x2 pyramid, 4x4, 4x8, 8x4, identity/Hornuss and AFV)
//! follow the coefficient de-interleaving layouts of the spec.

use crate::tables::AFV4X4_BASIS;

/// HF transform kinds (transform map values 0..=26).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HfTransformType {
    Dct = 0,
    Identity = 1,
    Dct2x2 = 2,
    Dct4x4 = 3,
    Dct16x16 = 4,
    Dct32x32 = 5,
    Dct16x8 = 6,
    Dct8x16 = 7,
    Dct32x8 = 8,
    Dct8x32 = 9,
    Dct32x16 = 10,
    Dct16x32 = 11,
    Dct4x8 = 12,
    Dct8x4 = 13,
    Afv0 = 14,
    Afv1 = 15,
    Afv2 = 16,
    Afv3 = 17,
    Dct64x64 = 18,
    Dct64x32 = 19,
    Dct32x64 = 20,
    Dct128x128 = 21,
    Dct128x64 = 22,
    Dct64x128 = 23,
    Dct256x256 = 24,
    Dct256x128 = 25,
    Dct128x256 = 26,
}

pub(crate) const TRANSFORM_LUT: [HfTransformType; 27] = [
    HfTransformType::Dct,
    HfTransformType::Identity,
    HfTransformType::Dct2x2,
    HfTransformType::Dct4x4,
    HfTransformType::Dct16x16,
    HfTransformType::Dct32x32,
    HfTransformType::Dct16x8,
    HfTransformType::Dct8x16,
    HfTransformType::Dct32x8,
    HfTransformType::Dct8x32,
    HfTransformType::Dct32x16,
    HfTransformType::Dct16x32,
    HfTransformType::Dct4x8,
    HfTransformType::Dct8x4,
    HfTransformType::Afv0,
    HfTransformType::Afv1,
    HfTransformType::Afv2,
    HfTransformType::Afv3,
    HfTransformType::Dct64x64,
    HfTransformType::Dct64x32,
    HfTransformType::Dct32x64,
    HfTransformType::Dct128x128,
    HfTransformType::Dct128x64,
    HfTransformType::Dct64x128,
    HfTransformType::Dct256x256,
    HfTransformType::Dct256x128,
    HfTransformType::Dct128x256,
];

/// Representative transform per shape id (0..13), with `covered_blocks_x >= y`.
pub(crate) const TRANSFORM_TYPE_LUT: [HfTransformType; 13] = [
    HfTransformType::Dct,
    HfTransformType::Identity,
    HfTransformType::Dct16x16,
    HfTransformType::Dct32x32,
    HfTransformType::Dct8x16,
    HfTransformType::Dct8x32,
    HfTransformType::Dct16x32,
    HfTransformType::Dct64x64,
    HfTransformType::Dct32x64,
    HfTransformType::Dct128x128,
    HfTransformType::Dct64x128,
    HfTransformType::Dct256x256,
    HfTransformType::Dct128x256,
];

pub(crate) const NUM_ORDERS: usize = 13;

pub(crate) fn covered_blocks_x(t: HfTransformType) -> u32 {
    const LUT: [u32; 27] = [
        1, 1, 1, 1, 2, 4, 1, 2, 1, 4, 2, 4, 1, 1, 1, 1, 1, 1, 8, 4, 8, 16, 8, 16, 32, 16, 32,
    ];
    LUT[t as usize]
}

pub(crate) fn covered_blocks_y(t: HfTransformType) -> u32 {
    const LUT: [u32; 27] = [
        1, 1, 1, 1, 2, 4, 2, 1, 4, 1, 4, 2, 1, 1, 1, 1, 1, 1, 8, 8, 4, 16, 16, 8, 32, 32, 16,
    ];
    LUT[t as usize]
}

pub(crate) fn block_shape_id(t: HfTransformType) -> u32 {
    const LUT: [u32; 27] = [
        0, 1, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 7, 8, 8, 9, 10, 10, 11, 12, 12,
    ];
    LUT[t as usize]
}

/// In-place 1-D orthonormal inverse DCT (DCT-III) of length `n`.
#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
fn idct1d(data: &mut [f32], n: usize) {
    if n == 1 {
        return;
    }
    let mut out = vec![0.0f32; n];
    let scale0 = (2.0f32 / n as f32).sqrt();
    for (x, out_x) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (k, &d) in data[..n].iter().enumerate() {
            let c = if k == 0 {
                scale0 / core::f32::consts::SQRT_2
            } else {
                scale0
            };
            sum += c
                * d
                * (((2 * x + 1) as f32 * k as f32 * core::f32::consts::PI) / (2.0 * n as f32))
                    .cos();
        }
        *out_x = sum * (n as f32).sqrt();
    }
    data[..n].copy_from_slice(&out);
}

/// In-place separable IDCT on a row-major `w` x `h` buffer.
fn idct2d(data: &mut [f32], w: usize, h: usize) {
    // Rows (length w, stride w).
    let mut row = vec![0.0f32; w.max(h)];
    for y in 0..h {
        row[..w].copy_from_slice(&data[y * w..y * w + w]);
        idct1d(&mut row, w);
        data[y * w..y * w + w].copy_from_slice(&row[..w]);
    }
    // Columns (length h, stride w).
    for x in 0..w {
        for y in 0..h {
            row[y] = data[y * w + x];
        }
        idct1d(&mut row, h);
        for y in 0..h {
            data[y * w + x] = row[y];
        }
    }
}

fn idct2_top_block(s: usize, block_in: &[f32], block_out: &mut [f32]) {
    let num = s / 2;
    for y in 0..num {
        for x in 0..num {
            let c00 = block_in[y * 8 + x];
            let c01 = block_in[y * 8 + num + x];
            let c10 = block_in[(y + num) * 8 + x];
            let c11 = block_in[(y + num) * 8 + num + x];
            block_out[y * 2 * 8 + x * 2] = c00 + c01 + c10 + c11;
            block_out[y * 2 * 8 + x * 2 + 1] = c00 + c01 - c10 - c11;
            block_out[(y * 2 + 1) * 8 + x * 2] = c00 - c01 + c10 - c11;
            block_out[(y * 2 + 1) * 8 + x * 2 + 1] = c00 - c01 - c10 + c11;
        }
    }
}

/// Applies the inverse transform to dequantized coefficients in place.
/// `lf` holds the per-sub-block DC values (length cx*cy in row-major
/// sub-block order); `coeffs` is the tile (length cx*cy*64).
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
pub(crate) fn transform_to_pixels(transform_type: HfTransformType, lf: &[f32], coeffs: &mut [f32]) {
    let cx = covered_blocks_x(transform_type) as usize;
    let cy = covered_blocks_y(transform_type) as usize;
    let w = cx * 8;
    match transform_type {
        HfTransformType::Dct2x2 => {
            coeffs[0] = lf[0];
            let mut tmp = coeffs.to_vec();
            idct2_top_block(2, &tmp, coeffs);
            tmp.copy_from_slice(&coeffs[..64.min(coeffs.len())]);
            idct2_top_block(4, &tmp, coeffs);
            tmp.copy_from_slice(&coeffs[..64.min(coeffs.len())]);
            idct2_top_block(8, &tmp, coeffs);
        }
        HfTransformType::Identity => {
            coeffs[0] = lf[0];
            identity_to_pixels(coeffs);
        }
        HfTransformType::Dct4x4 => {
            coeffs[0] = lf[0];
            let coefficients: Vec<f32> = coeffs.to_vec();
            let dcs = quadrant_dcs(&coefficients);
            for y in 0..2 {
                for x in 0..2 {
                    let mut block = [0.0f32; 16];
                    block[0] = dcs[y * 2 + x];
                    for iy in 0..4 {
                        for ix in 0..4 {
                            if ix == 0 && iy == 0 {
                                continue;
                            }
                            block[iy * 4 + ix] = coefficients[(y + iy * 2) * 8 + x + ix * 2];
                        }
                    }
                    idct2d(&mut block, 4, 4);
                    // 4x4 IDCT operates on transposed coefficient storage.
                    transpose4x4(&mut block);
                    for iy in 0..4 {
                        for ix in 0..4 {
                            coeffs[(y * 4 + iy) * 8 + x * 4 + ix] = block[iy * 4 + ix];
                        }
                    }
                }
            }
        }
        HfTransformType::Dct4x8 => {
            coeffs[0] = lf[0];
            let coefficients: Vec<f32> = coeffs.to_vec();
            let dcs = [
                coefficients[0] + coefficients[8],
                coefficients[0] - coefficients[8],
            ];
            for y in 0..2 {
                let mut block = [0.0f32; 32];
                for iy in 0..4 {
                    for ix in 0..8 {
                        block[iy * 8 + ix] = if ix == 0 && iy == 0 {
                            dcs[y]
                        } else {
                            coefficients[(y + iy * 2) * 8 + ix]
                        };
                    }
                }
                idct2d(&mut block, 8, 4);
                for iy in 0..4 {
                    for ix in 0..8 {
                        coeffs[(y * 4 + iy) * 8 + ix] = block[iy * 8 + ix];
                    }
                }
            }
        }
        HfTransformType::Dct8x4 => {
            coeffs[0] = lf[0];
            let coefficients: Vec<f32> = coeffs.to_vec();
            let dcs = [
                coefficients[0] + coefficients[8],
                coefficients[0] - coefficients[8],
            ];
            for x in 0..2 {
                let mut block = [0.0f32; 32];
                for iy in 0..4 {
                    for ix in 0..8 {
                        // Gather transposed: the 4x8 coefficient block is
                        // stored as 8 rows x 4 cols for the IDCT.
                        block[ix * 4 + iy] = if ix == 0 && iy == 0 {
                            dcs[x]
                        } else {
                            coefficients[(x + iy * 2) * 8 + ix]
                        };
                    }
                }
                idct2d(&mut block, 4, 8);
                for iy in 0..8 {
                    for ix in 0..4 {
                        coeffs[iy * 8 + x * 4 + ix] = block[iy * 4 + ix];
                    }
                }
            }
        }
        HfTransformType::Afv0
        | HfTransformType::Afv1
        | HfTransformType::Afv2
        | HfTransformType::Afv3 => {
            coeffs[0] = lf[0];
            let kind = match transform_type {
                HfTransformType::Afv0 => 0,
                HfTransformType::Afv1 => 1,
                HfTransformType::Afv2 => 2,
                _ => 3,
            };
            let coefficients: Vec<f32> = coeffs.to_vec();
            afv_to_pixels(kind, &coefficients, coeffs);
        }
        _ => {
            // Large rectangular DCTs with DC reinterpretation. The
            // coefficient buffer uses transposed storage: B[X*h+Y]
            // holds raster coefficient (x=X, y=Y). DCs are written at
            // raster-style indices y*w+x into B, the separable IDCT
            // runs on B with dimensions (h, w), and B is then read
            // back as the raster pixel tile.
            let h = cy * 8;
            let grid = reinterpret_forward(lf, cx, cy);
            match cx.cmp(&cy) {
                core::cmp::Ordering::Equal => {
                    let mut transposed = vec![0.0f32; w * h];
                    for y in 0..h {
                        for x in 0..w {
                            transposed[x * h + y] = coeffs[y * w + x];
                        }
                    }
                    for gy in 0..cy {
                        for gx in 0..cx {
                            transposed[gy * w + gx] = grid[gy * cx + gx];
                        }
                    }
                    idct2d(&mut transposed, h, w);
                    coeffs[..w * h].copy_from_slice(&transposed[..w * h]);
                }
                core::cmp::Ordering::Less => {
                    // Coefficient buffer is in representative (transposed)
                    // layout: rep raster is (cy*8) wide. Transpose to the
                    // actual raster, place DCs, inverse-transform.
                    let rep_w = h;
                    let rep_h = w;
                    let mut raster = vec![0.0f32; w * h];
                    for ry in 0..rep_h {
                        for rx in 0..rep_w {
                            raster[rx * w + ry] = coeffs[ry * rep_w + rx];
                        }
                    }
                    for gy in 0..cy {
                        for gx in 0..cx {
                            raster[gy * w + gx] = grid[gy * cx + gx];
                        }
                    }
                    idct2d(&mut raster, w, h);
                    coeffs[..w * h].copy_from_slice(&raster[..w * h]);
                }
                core::cmp::Ordering::Greater => {
                    for gy in 0..cy {
                        for gx in 0..cx {
                            coeffs[gy * w + gx] = grid[gy * cx + gx];
                        }
                    }
                    idct2d(coeffs, w, h);
                }
            }
        }
    }
}

/// Forward DC-reinterpretation matrices: for sub-block count `n` along a
/// dimension, F = inverse of the quadrant-average matrix of the IDCT
/// basis restricted to the lowest `n` frequencies. This reproduces the
/// spec's reinterpreting DCT butterflies (e.g. n=2:
/// [[0.5, 0.5], [0.554469, -0.554469]]).
#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
fn reinterpret_matrix(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    let big_n = n * 8;
    let mut avg = vec![0.0f64; n * n];
    for q in 0..n {
        for k in 0..n {
            let gain = if k == 0 {
                1.0
            } else {
                core::f64::consts::SQRT_2
            };
            let mut sum = 0.0f64;
            for p in (q * 8)..(q * 8 + 8) {
                sum += gain
                    * ((core::f64::consts::PI * (2 * p + 1) as f64 * k as f64)
                        / (2.0 * big_n as f64))
                        .cos();
            }
            avg[q * n + k] = sum / 8.0;
        }
    }
    invert_matrix(&avg, n)
}

fn invert_matrix(m: &[f64], n: usize) -> Vec<f64> {
    // Gauss-Jordan with partial pivoting (small n).
    let mut a: Vec<f64> = Vec::with_capacity(n * 2 * n);
    for i in 0..n {
        for j in 0..n {
            a.push(m[i * n + j]);
        }
        for j in 0..n {
            a.push(if i == j { 1.0 } else { 0.0 });
        }
    }
    for col in 0..n {
        // Pivot.
        let mut pivot = col;
        let mut best = a[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * 2 * n + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if pivot != col {
            for j in 0..2 * n {
                a.swap(col * 2 * n + j, pivot * 2 * n + j);
            }
        }
        let div = a[col * 2 * n + col];
        for j in 0..2 * n {
            a[col * 2 * n + j] /= div;
        }
        for r in 0..n {
            if r != col {
                let factor = a[r * 2 * n + col];
                if factor != 0.0 {
                    for j in 0..2 * n {
                        let v = a[col * 2 * n + j] * factor;
                        a[r * 2 * n + j] -= v;
                    }
                }
            }
        }
    }
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = a[i * 2 * n + n + j];
        }
    }
    out
}

/// Applies the reinterpretation forward transforms to the LF DC grid
/// (row-major cy x cx), returning the coefficient values to place at
/// raster indices y*w+x for y<cy, x<cx.
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn reinterpret_forward(lf: &[f32], cx: usize, cy: usize) -> Vec<f32> {
    let mut grid: Vec<f64> = lf[..cx * cy].iter().map(|&v| f64::from(v)).collect();
    if cx > 1 {
        let f = reinterpret_matrix(cx);
        let mut out = vec![0.0f64; cx * cy];
        for y in 0..cy {
            for i in 0..cx {
                let mut sum = 0.0;
                for j in 0..cx {
                    sum += f[i * cx + j] * grid[y * cx + j];
                }
                out[y * cx + i] = sum;
            }
        }
        grid = out;
    }
    if cy > 1 {
        let f = reinterpret_matrix(cy);
        let mut out = vec![0.0f64; cx * cy];
        for x in 0..cx {
            for i in 0..cy {
                let mut sum = 0.0;
                for j in 0..cy {
                    sum += f[i * cy + j] * grid[j * cx + x];
                }
                out[i * cx + x] = sum;
            }
        }
        grid = out;
    }
    grid.iter().map(|&v| v as f32).collect()
}

fn quadrant_dcs(c: &[f32]) -> [f32; 4] {
    let b00 = c[0];
    let b01 = c[1];
    let b10 = c[8];
    let b11 = c[9];
    [
        b00 + b01 + b10 + b11,
        b00 + b01 - b10 - b11,
        b00 - b01 + b10 - b11,
        b00 - b01 - b10 + b11,
    ]
}

fn identity_to_pixels(coeffs: &mut [f32]) {
    let coefficients: Vec<f32> = coeffs.to_vec();
    let dcs = quadrant_dcs(&coefficients);
    for y in 0..2 {
        for x in 0..2 {
            let block_dc = dcs[y * 2 + x];
            let mut residual_sum = 0.0f32;
            for iy in 0..4 {
                for ix in 0..4 {
                    if ix == 0 && iy == 0 {
                        continue;
                    }
                    residual_sum += coefficients[(y + iy * 2) * 8 + x + ix * 2];
                }
            }
            let center = block_dc - residual_sum * (1.0 / 16.0);
            coeffs[(4 * y + 1) * 8 + 4 * x + 1] = center;
            for iy in 0..4 {
                for ix in 0..4 {
                    if ix == 1 && iy == 1 {
                        continue;
                    }
                    coeffs[(y * 4 + iy) * 8 + x * 4 + ix] =
                        coefficients[(y + iy * 2) * 8 + x + ix * 2] + center;
                }
            }
            coeffs[y * 4 * 8 + x * 4] = coefficients[(y + 2) * 8 + x + 2] + center;
        }
    }
}

fn afv_to_pixels(kind: usize, coefficients: &[f32], pixels: &mut [f32]) {
    let afv_x = kind & 1;
    let afv_y = kind / 2;
    let b00 = coefficients[0];
    let b01 = coefficients[1];
    let b10 = coefficients[8];
    let dcs = [(b00 + b10 + b01) * 4.0, b00 + b10 - b01, b00 - b10];
    // (even, even) quadrant via the AFV basis matrix.
    let mut coeff = [0.0f32; 16];
    for iy in 0..4 {
        for ix in 0..4 {
            coeff[iy * 4 + ix] = if ix == 0 && iy == 0 {
                dcs[0]
            } else {
                coefficients[iy * 2 * 8 + ix * 2]
            };
        }
    }
    let mut block = [0.0f32; 32];
    avf_idct4x4(&coeff, &mut block);
    for iy in 0..4 {
        let block_y = if afv_y == 1 { 3 - iy } else { iy };
        for ix in 0..4 {
            let block_x = if afv_x == 1 { 3 - ix } else { ix };
            pixels[(iy + afv_y * 4) * 8 + afv_x * 4 + ix] = block[block_y * 4 + block_x];
        }
    }
    // IDCT4x4 in (odd, even) positions.
    {
        let mut b = [0.0f32; 16];
        for iy in 0..4 {
            for ix in 0..4 {
                b[iy * 4 + ix] = if ix == 0 && iy == 0 {
                    dcs[1]
                } else {
                    coefficients[iy * 2 * 8 + ix * 2 + 1]
                };
            }
        }
        idct2d(&mut b, 4, 4);
        transpose4x4(&mut b);
        for iy in 0..4 {
            for ix in 0..4 {
                pixels[(iy + afv_y * 4) * 8 + (1 - afv_x) * 4 + ix] = b[iy * 4 + ix];
            }
        }
    }
    // IDCT4x8 (top or bottom half).
    {
        let mut b = [0.0f32; 32];
        for iy in 0..4 {
            for ix in 0..8 {
                b[iy * 8 + ix] = if ix == 0 && iy == 0 {
                    dcs[2]
                } else {
                    coefficients[(1 + iy * 2) * 8 + ix]
                };
            }
        }
        idct2d(&mut b, 8, 4);
        for iy in 0..4 {
            for ix in 0..8 {
                pixels[(iy + (1 - afv_y) * 4) * 8 + ix] = b[iy * 8 + ix];
            }
        }
    }
}

/// Transposes a 4x4 block in place (row-major).
fn transpose4x4(block: &mut [f32; 16]) {
    for y in 0..4 {
        for x in (y + 1)..4 {
            block.swap(y * 4 + x, x * 4 + y);
        }
    }
}

fn avf_idct4x4(coeffs: &[f32], pixels: &mut [f32]) {
    for i in 0..16 {
        let mut pixel = 0.0f32;
        for j in 0..16 {
            pixel += coeffs[j] * AFV4X4_BASIS[j * 16 + i];
        }
        pixels[i] = pixel;
    }
}

/// Natural coefficient order for a shape id (zigzag variant from the spec).
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn natural_coeff_order(shape_id: usize) -> Vec<u32> {
    let t = TRANSFORM_TYPE_LUT[shape_id];
    let cx = covered_blocks_x(t) as usize;
    let cy = covered_blocks_y(t) as usize;
    let xsize = cx * 8;
    let xs = cx / cy.max(1);
    let xsm = xs - 1;
    let xss = {
        let mut e = 0usize;
        while (1usize << e) < xs {
            e += 1;
        }
        e
    };
    let mut out = vec![0u32; cx * cy * 64];
    let mut cur = cx * cy;
    for i in 0..xsize {
        for j in 0..=i {
            let (mut x, mut y) = (j, i - j);
            if !i.is_multiple_of(2) {
                core::mem::swap(&mut x, &mut y);
            }
            if (y & xsm) != 0 {
                continue;
            }
            y >>= xss;
            let val = if x < cx && y < cy {
                y * cx + x
            } else {
                let v = cur;
                cur += 1;
                v
            };
            out[val] = (y * xsize + x) as u32;
        }
    }
    for ir in 1..xsize {
        let ip = xsize - ir;
        let i = ip - 1;
        for j in 0..=i {
            let (mut x, mut y) = (xsize - 1 - (i - j), xsize - 1 - j);
            if !i.is_multiple_of(2) {
                core::mem::swap(&mut x, &mut y);
            }
            if (y & xsm) != 0 {
                continue;
            }
            y >>= xss;
            let val = cur;
            cur += 1;
            out[val] = (y * xsize + x) as u32;
        }
    }
    out
}
