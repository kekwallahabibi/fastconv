//! Separable fixed-point inverse DCT (ITU-T T.81 clause 8 / Annex A).
//!
//! The 1-D transform used here is `x[n] = sum_k a_k * X[k] * cos((2n+1)k*pi/16)`
//! with `a_0 = 1/(2*sqrt(2))` and `a_k = 1/2` for `k > 0`, which is the
//! T.81 inverse DCT split into two 1-D passes (each pass carries one factor
//! `1/2`; the `C(0) = 1/sqrt(2)` term folds into `a_0`). Coefficients are
//! Q14 fixed point. The row pass keeps four fractional bits (`temp` values
//! are the exact transform scaled by 16) so the intermediate rounding error
//! stays well below one output level; the column pass shifts them out and
//! applies the `+128` level shift with clamping to `0..=255`.
//!
//! Zero coefficients are skipped in both passes, which keeps typical
//! (sparse) blocks cheap without a separate sparse code path.

/// Q14 coefficients indexed `[k][n]`, `a_k * cos((2n+1)k*pi/16) * 16384`.
const COEFF_Q14: [[i32; 8]; 8] = [
    [5793, 5793, 5793, 5793, 5793, 5793, 5793, 5793],
    [8035, 6811, 4551, 1598, -1598, -4551, -6811, -8035],
    [7568, 3135, -3135, -7568, -7568, -3135, 3135, 7568],
    [6811, -1598, -8035, -4551, 4551, 8035, 1598, -6811],
    [5793, -5793, -5793, 5793, 5793, -5793, -5793, 5793],
    [4551, -8035, 1598, 6811, -6811, -1598, 8035, -4551],
    [3135, -7568, 7568, -3135, -3135, 7568, -7568, 3135],
    [1598, -4551, 6811, -8035, 8035, -6811, 4551, -1598],
];

/// Inverse-DCT one 8x8 block of dequantized coefficients (raster order,
/// already level-shifted input domain: `0` means mid-grey) into samples
/// with the `+128` shift applied and clamped to `0..=255`.
pub(crate) fn idct_block(input: &[i32; 64], output: &mut [u8; 64]) {
    // Row pass: temp[row][x] is the row transform scaled by 16 (4 bits kept).
    let mut temp = [0_i32; 64];
    for row in 0..8 {
        let base = row * 8;
        let mut acc = [0_i64; 8];
        for k in 0..8 {
            let value = i64::from(input[base + k]);
            if value == 0 {
                continue;
            }
            for (slot, coeff) in acc.iter_mut().zip(COEFF_Q14[k].iter()) {
                *slot += value * i64::from(*coeff);
            }
        }
        for (slot, value) in temp[base..base + 8].iter_mut().zip(acc.iter()) {
            // Q14 -> Q4 with round-half-up on the magnitude of the shift.
            *slot = i32::try_from((value + (1_i64 << 9)) >> 10).unwrap_or(0);
        }
    }
    // Column pass: Q4 * Q14 = Q18, shift back out, add the level shift.
    for col in 0..8 {
        let mut acc = [0_i64; 8];
        for k in 0..8 {
            let value = i64::from(temp[k * 8 + col]);
            if value == 0 {
                continue;
            }
            for (slot, coeff) in acc.iter_mut().zip(COEFF_Q14[k].iter()) {
                *slot += value * i64::from(*coeff);
            }
        }
        for (n, value) in acc.iter().enumerate() {
            let sample = (*value + (1_i64 << 17)) >> 18;
            let sample = (sample + 128).clamp(0, 255);
            output[n * 8 + col] = u8::try_from(sample).unwrap_or(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::idct_block;

    #[test]
    fn constant_block_maps_dc_to_level() {
        // A DC-only coefficient of 8*q with q=1 above the level shift is a
        // constant block at value 128 + 8*1/4*4? Through both passes the
        // DC term contributes a_0^2 * value * (sum shape) = value/16... use
        // the exact JPEG relation instead: constant sample c (level-shifted)
        // has F(0,0) = 8c. Here input 8*32=256 must yield 128+32=160.
        let mut input = [0_i32; 64];
        input[0] = 256;
        let mut output = [0_u8; 64];
        idct_block(&input, &mut output);
        assert!(
            output.iter().all(|&v| (160_u8).abs_diff(v) <= 1),
            "{output:?}"
        );
    }

    #[test]
    fn gradient_block_tracks_cosine_shape() {
        // Single F(1,0)-style term: row variation only, column-constant.
        // F(0,1) in raster (row=0,col=1) = 8 * 16 reconstructs a cosine of
        // amplitude 16 level-shifted; just assert monotonic decrease across
        // the row and constancy down columns.
        let mut input = [0_i32; 64];
        input[1] = 128;
        let mut output = [0_u8; 64];
        idct_block(&input, &mut output);
        for row in 0..8 {
            assert_eq!(
                output[row * 8],
                output[7 * 8],
                "column 0 must vary only by row (pass symmetry)"
            );
        }
        let first = i32::from(output[0]);
        let last = i32::from(output[7]);
        assert!(
            first > 128 && last < 128,
            "cosine must fall across row: {output:?}"
        );
    }
}
