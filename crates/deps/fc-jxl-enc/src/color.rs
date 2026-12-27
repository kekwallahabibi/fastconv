//! sRGB transfer functions and default XYB (opsin absorbance) colour transforms
//! matching ISO/IEC 18181-1 §6.3 / Annex B.

/// Default XYB inverse matrix from ISO/IEC 18181-1.
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated ISO/IEC 18181-1 matrix entries transcribed verbatim"
)]
pub const DEFAULT_OPSIN_INVERSE_MATRIX: [f64; 9] = [
    11.031_566_901_960_783,
    -9.866_943_921_568_629,
    -0.164_622_996_470_588_26,
    -3.254_147_380_392_157,
    4.418_770_392_156_863,
    -0.164_622_996_470_588_26,
    -3.658_851_286_274_509_7,
    2.712_923_047_058_823_5,
    1.945_928_239_215_686_3,
];

/// Default opsin bias shared across L, M, and S channels (`-0.003793073255...`).
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated ISO/IEC 18181-1 opsin bias constant"
)]
pub const DEFAULT_OPSIN_BIAS: f32 = 0.003_793_073_255_275_449_3;

/// Cube root of [`DEFAULT_OPSIN_BIAS`] subtracted during forward XYB conversion.
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constant derived from DEFAULT_OPSIN_BIAS"
)]
pub const DEFAULT_OPSIN_BIAS_CBRT: f32 = 0.155_954_200_549_248_63;

/// Forward linear-sRGB to LMS opsin absorbance matrix (exact inverse of
/// [`DEFAULT_OPSIN_INVERSE_MATRIX`], verified in unit tests).
#[allow(
    clippy::excessive_precision,
    reason = "inverse of ISO/IEC 18181-1 opsin inverse matrix"
)]
pub const DEFAULT_OPSIN_FORWARD_MATRIX: [f32; 9] = [
    0.300_000_011_920_928_96,
    0.622_000_000_000_000_1,
    0.078_000_000_000_000_01,
    0.230_000_000_000_000_04,
    0.691_999_999_999_999_8,
    0.078_000_000_000_000_01,
    0.243_422_689_245_478_17,
    0.204_767_444_244_968_2,
    0.551_809_866_509_553_6,
];

/// Converts an sRGB-encoded channel value to linear light.
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a linear-light channel value to sRGB.
#[must_use]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Builds a 256-entry lookup table mapping 8-bit sRGB codes to linear light.
#[must_use]
pub fn srgb_u8_to_linear_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "i is bounded in 0..256, exactly representable in f32"
        )]
        let s = i as f32 / 255.0;
        lut[i] = srgb_to_linear(s);
        i += 1;
    }
    lut
}

/// Converts one linear-sRGB triplet to JPEG XL XYB coordinates.
///
/// Matches the normative inverse in `fc-jxl-dec`:
/// `l_in = y + x - bias_cbrt`, `m_in = y - x - bias_cbrt`, `s_in = b - bias_cbrt`,
/// with `opsin_biases = [-DEFAULT_OPSIN_BIAS; 3]` so forward adds `DEFAULT_OPSIN_BIAS`.
#[must_use]
pub fn linear_rgb_to_xyb(red: f32, green: f32, blue: f32) -> [f32; 3] {
    let mat = &DEFAULT_OPSIN_FORWARD_MATRIX;
    let long_cone = (mat[0] * red + mat[1] * green + mat[2] * blue + DEFAULT_OPSIN_BIAS).max(0.0);
    let med_cone = (mat[3] * red + mat[4] * green + mat[5] * blue + DEFAULT_OPSIN_BIAS).max(0.0);
    let short_cone = (mat[6] * red + mat[7] * green + mat[8] * blue + DEFAULT_OPSIN_BIAS).max(0.0);
    let gamma_l = long_cone.cbrt() - DEFAULT_OPSIN_BIAS_CBRT;
    let gamma_m = med_cone.cbrt() - DEFAULT_OPSIN_BIAS_CBRT;
    let gamma_s = short_cone.cbrt() - DEFAULT_OPSIN_BIAS_CBRT;
    let x_out = 0.5 * (gamma_l - gamma_m);
    let y_out = f32::midpoint(gamma_l, gamma_m);
    let b_out = gamma_s;
    [x_out, y_out, b_out]
}

/// Converts one XYB triplet back to linear sRGB (used by roundtrip tests).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "inverse matrix coefficients and channel outputs are finite f32-range scalars"
)]
pub fn xyb_to_linear_rgb(x_ch: f32, y_ch: f32, b_ch: f32) -> [f32; 3] {
    let l_in = y_ch + x_ch + DEFAULT_OPSIN_BIAS_CBRT;
    let m_in = y_ch - x_ch + DEFAULT_OPSIN_BIAS_CBRT;
    let s_in = b_ch + DEFAULT_OPSIN_BIAS_CBRT;
    let long_cone = l_in * l_in * l_in - DEFAULT_OPSIN_BIAS;
    let med_cone = m_in * m_in * m_in - DEFAULT_OPSIN_BIAS;
    let short_cone = s_in * s_in * s_in - DEFAULT_OPSIN_BIAS;
    let inv = &DEFAULT_OPSIN_INVERSE_MATRIX;
    [
        (inv[0] * f64::from(long_cone)
            + inv[1] * f64::from(med_cone)
            + inv[2] * f64::from(short_cone)) as f32,
        (inv[3] * f64::from(long_cone)
            + inv[4] * f64::from(med_cone)
            + inv[5] * f64::from(short_cone)) as f32,
        (inv[6] * f64::from(long_cone)
            + inv[7] * f64::from(med_cone)
            + inv[8] * f64::from(short_cone)) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opsin_matrices_are_inverses() {
        let fwd = DEFAULT_OPSIN_FORWARD_MATRIX;
        let inv = DEFAULT_OPSIN_INVERSE_MATRIX;
        for row in 0..3 {
            for col in 0..3 {
                let mut sum = 0.0f64;
                for k in 0..3 {
                    sum += inv[row * 3 + k] * f64::from(fwd[k * 3 + col]);
                }
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!(
                    (sum - expected).abs() < 1e-4,
                    "product[{row},{col}] = {sum}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn xyb_roundtrips_srgb_cube() {
        let lut = srgb_u8_to_linear_lut();
        assert!((DEFAULT_OPSIN_BIAS.cbrt() - DEFAULT_OPSIN_BIAS_CBRT).abs() < 1e-6);
        for &r8 in &[0u8, 1, 16, 64, 128, 192, 254, 255] {
            for &g8 in &[0u8, 64, 128, 255] {
                for &b8 in &[0u8, 32, 160, 255] {
                    let xyb = linear_rgb_to_xyb(
                        lut[usize::from(r8)],
                        lut[usize::from(g8)],
                        lut[usize::from(b8)],
                    );
                    let rgb = xyb_to_linear_rgb(xyb[0], xyb[1], xyb[2]);
                    for (got, want) in rgb.into_iter().zip([
                        lut[usize::from(r8)],
                        lut[usize::from(g8)],
                        lut[usize::from(b8)],
                    ]) {
                        assert!(
                            (got - want).abs() < 1e-3,
                            "({r8},{g8},{b8}): got {got}, want {want}"
                        );
                    }
                }
            }
        }
    }
}
