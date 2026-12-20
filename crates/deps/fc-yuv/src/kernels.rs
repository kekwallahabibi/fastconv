//! Per-matrix explicit integer kernels (axis B).
//!
//! Each `(matrix, range)` pair gets its own kernel type whose `luma` /
//! `chroma` (forward) and `rgb` (inverse) methods are written in the style of
//! the pipeline's scalar helpers: explicit `>>16` fixed-point coefficients
//! derived from the `Kr`/`Kb` formulas
//! (`Y = Kr*R + Kg*G + Kb*B`, `U = 128 + 0.5*(B-Y)/(1-Kb)`,
//! `V = 128 + 0.5*(R-Y)/(1-Kr)`, and the exact inverse), scaled by
//! `219/255` / `224/255` for limited range. For BT.601 full range the
//! coefficients are exactly the ones already used by the AVIF scalar path
//! (`19595 / 38470 / 7471`, chroma `-11058 / -21710 / 32768`,
//! `32768 / -27439 / -5329`), so output matches that oracle bit-for-bit there
//! and stays within one step of the `>>8` limited-range scalar helper
//! elsewhere. The fused conversion loops are generic over these kernel
//! types, so the compiler monomorphises one specialised loop per kernel —
//! no runtime coefficient table and no indirect call in the hot loop.

/// Explicitly clamped to `0..=255`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to 0..=255 immediately above the cast"
)]
#[inline]
pub(crate) const fn clamp_u8(value: i32) -> u8 {
    if value < 0 {
        0
    } else if value > 255 {
        255
    } else {
        value as u8
    }
}

/// Forward RGB -> YUV kernel for one `(matrix, range)` pair.
pub(crate) trait ForwardKernel {
    /// Luma of one pixel.
    #[allow(
        clippy::many_single_char_names,
        reason = "red/green/blue are canonical color-component names"
    )]
    fn luma(red: i32, green: i32, blue: i32) -> u8;
    /// Centred chroma `(U, V)` of one pixel, already offset to `0..=255`.
    #[allow(
        clippy::many_single_char_names,
        reason = "red/green/blue are canonical color-component names"
    )]
    fn chroma(red: i32, green: i32, blue: i32) -> (u8, u8);
    /// Fused luma + chroma of one pixel.
    #[inline]
    #[allow(
        clippy::many_single_char_names,
        reason = "red/green/blue are canonical color-component names"
    )]
    fn pixel(red: i32, green: i32, blue: i32) -> (u8, u8, u8) {
        let (chroma_u, chroma_v) = Self::chroma(red, green, blue);
        (Self::luma(red, green, blue), chroma_u, chroma_v)
    }
}

/// Inverse YUV -> RGB kernel for one `(matrix, range)` pair.
pub(crate) trait InverseKernel {
    /// `(R, G, B)` of one sample triple.
    #[allow(
        clippy::many_single_char_names,
        reason = "luma/chroma names are canonical color-component names"
    )]
    fn rgb(luma: i32, chroma_u: i32, chroma_v: i32) -> (u8, u8, u8);
}

// ---------------------------------------------------------------------------
// Forward kernels. Full range: `Y` coefficients sum to 65536, chroma is
// centred on 128 (`8_388_608` = 128 << 16) with a `+32_768` rounding term.
// Limited range: luma sits on 16 (`1_048_576` = 16 << 16) and every
// coefficient carries the 219/255 (luma) or 224/255 (chroma) range scale.
// ---------------------------------------------------------------------------

macro_rules! forward_kernel {
    ($name:ident, $yr:expr, $yg:expr, $yb:expr, $y_off:expr, $ur:expr, $ug:expr, $ub:expr, $vr:expr, $vg:expr, $vb:expr) => {
        pub(crate) struct $name;
        impl $name {
            pub(crate) const Y_COEFFS: [i32; 3] = [$yr, $yg, $yb];
            pub(crate) const Y_OFFSET: i32 = $y_off;
            pub(crate) const U_COEFFS: [i32; 3] = [$ur, $ug, $ub];
            pub(crate) const V_COEFFS: [i32; 3] = [$vr, $vg, $vb];
        }
        impl ForwardKernel for $name {
            #[inline]
            fn luma(red: i32, green: i32, blue: i32) -> u8 {
                clamp_u8(
                    (Self::Y_COEFFS[0] * red
                        + Self::Y_COEFFS[1] * green
                        + Self::Y_COEFFS[2] * blue
                        + Self::Y_OFFSET
                        + 32_768)
                        >> 16,
                )
            }
            #[inline]
            fn chroma(red: i32, green: i32, blue: i32) -> (u8, u8) {
                (
                    clamp_u8(
                        (Self::U_COEFFS[0] * red
                            + Self::U_COEFFS[1] * green
                            + Self::U_COEFFS[2] * blue
                            + 8_388_608
                            + 32_768)
                            >> 16,
                    ),
                    clamp_u8(
                        (Self::V_COEFFS[0] * red
                            + Self::V_COEFFS[1] * green
                            + Self::V_COEFFS[2] * blue
                            + 8_388_608
                            + 32_768)
                            >> 16,
                    ),
                )
            }
        }
    };
}

forward_kernel!(
    Bt601FullFwd,
    19_595,
    38_470,
    7_471,
    0,
    -11_058,
    -21_710,
    32_768,
    32_768,
    -27_439,
    -5_329
);
forward_kernel!(
    Bt601LimitedFwd,
    16_829,
    33_039,
    6_416,
    1_048_576,
    -9_714,
    -19_071,
    28_784,
    28_784,
    -24_103,
    -4_681
);
forward_kernel!(
    Bt709FullFwd,
    13_933,
    46_871,
    4_732,
    0,
    -7_509,
    -25_259,
    32_768,
    32_768,
    -29_763,
    -3_005
);
forward_kernel!(
    Bt709LimitedFwd,
    11_966,
    40_254,
    4_064,
    1_048_576,
    -6_596,
    -22_189,
    28_784,
    28_784,
    -26_145,
    -2_639
);
forward_kernel!(
    Bt2020FullFwd,
    17_216,
    44_433,
    3_886,
    0,
    -9_151,
    -23_617,
    32_768,
    32_768,
    -30_133,
    -2_635
);
forward_kernel!(
    Bt2020LimitedFwd,
    14_786,
    38_160,
    3_338,
    1_048_576,
    -8_038,
    -20_746,
    28_784,
    28_784,
    -26_469,
    -2_315
);
forward_kernel!(
    Smpte240FullFwd,
    13_894,
    45_941,
    5_702,
    0,
    -7_609,
    -25_159,
    32_768,
    32_768,
    -29_150,
    -3_618
);
forward_kernel!(
    Smpte240LimitedFwd,
    11_932,
    39_455,
    4_897,
    1_048_576,
    -6_684,
    -22_101,
    28_784,
    28_784,
    -25_606,
    -3_178
);
forward_kernel!(
    FccFullFwd, 19_661, 38_666, 7_209, 0, -11_045, -21_723, 32_768, 32_768, -27_619, -5_149
);
forward_kernel!(
    FccLimitedFwd,
    16_885,
    33_207,
    6_191,
    1_048_576,
    -9_703,
    -19_082,
    28_784,
    28_784,
    -24_261,
    -4_523
);

// ---------------------------------------------------------------------------
// Inverse kernels. Coefficients are written against the raw `(Y, U, V)`
// bytes (not centred deltas): the constant term folds the `-128` chroma
// recentring (and the `-16` luma recentring plus the 255/219, 255/224
// expansion for limited range), e.g. BT.601 full `R = Y + 1.402*(V-128)`
// becomes `(65536*Y + 91881*V - 11_760_828 + 32_768) >> 16`.
// ---------------------------------------------------------------------------

macro_rules! inverse_kernel {
    ($name:ident, $rr:expr, $ru:expr, $rv:expr, $ro:expr, $gr:expr, $gu:expr, $gv:expr, $go:expr, $br:expr, $bu:expr, $bv:expr, $bo:expr) => {
        pub(crate) struct $name;
        impl $name {
            pub(crate) const RGB_COEFFS: [[i32; 3]; 3] =
                [[$rr, $ru, $rv], [$gr, $gu, $gv], [$br, $bu, $bv]];
            pub(crate) const OFFSETS: [i32; 3] = [$ro, $go, $bo];
        }
        impl InverseKernel for $name {
            #[inline]
            fn rgb(luma: i32, chroma_u: i32, chroma_v: i32) -> (u8, u8, u8) {
                (
                    clamp_u8(
                        (Self::RGB_COEFFS[0][0] * luma
                            + Self::RGB_COEFFS[0][1] * chroma_u
                            + Self::RGB_COEFFS[0][2] * chroma_v
                            + Self::OFFSETS[0]
                            + 32_768)
                            >> 16,
                    ),
                    clamp_u8(
                        (Self::RGB_COEFFS[1][0] * luma
                            + Self::RGB_COEFFS[1][1] * chroma_u
                            + Self::RGB_COEFFS[1][2] * chroma_v
                            + Self::OFFSETS[1]
                            + 32_768)
                            >> 16,
                    ),
                    clamp_u8(
                        (Self::RGB_COEFFS[2][0] * luma
                            + Self::RGB_COEFFS[2][1] * chroma_u
                            + Self::RGB_COEFFS[2][2] * chroma_v
                            + Self::OFFSETS[2]
                            + 32_768)
                            >> 16,
                    ),
                )
            }
        }
    };
}

inverse_kernel!(
    Bt601FullInv,
    65_536,
    0,
    91_881,
    -11_760_768,
    65_536,
    -22_553,
    -46_802,
    8_877_440,
    65_536,
    116_130,
    0,
    -14_864_640
);
inverse_kernel!(
    Bt601LimitedInv,
    76_309,
    0,
    104_597,
    -14_609_360,
    76_309,
    -25_675,
    -53_279,
    8_885_168,
    76_309,
    132_201,
    0,
    -18_142_672
);
inverse_kernel!(
    Bt709FullInv,
    65_536,
    0,
    103_206,
    -13_210_368,
    65_536,
    -12_276,
    -30_679,
    5_498_240,
    65_536,
    121_609,
    0,
    -15_565_952
);
inverse_kernel!(
    Bt709LimitedInv,
    76_309,
    0,
    117_489,
    -16_259_536,
    76_309,
    -13_975,
    -34_925,
    5_038_256,
    76_309,
    138_438,
    0,
    -18_941_008
);
inverse_kernel!(
    Bt2020FullInv,
    65_536,
    0,
    96_639,
    -12_369_792,
    65_536,
    -10_784,
    -37_444,
    6_173_184,
    65_536,
    123_299,
    0,
    -15_782_272
);
inverse_kernel!(
    Bt2020LimitedInv,
    76_309,
    0,
    110_014,
    -15_302_736,
    76_309,
    -12_277,
    -42_626,
    5_806_640,
    76_309,
    140_363,
    0,
    -19_187_408
);
inverse_kernel!(
    Smpte240FullInv,
    65_536,
    0,
    103_285,
    -13_220_480,
    65_536,
    -14_852,
    -31_236,
    5_899_264,
    65_536,
    119_669,
    0,
    -15_317_632
);
inverse_kernel!(
    Smpte240LimitedInv,
    76_309,
    0,
    117_579,
    -16_271_056,
    76_309,
    -16_907,
    -35_559,
    5_494_704,
    76_309,
    136_230,
    0,
    -18_658_384
);
inverse_kernel!(
    FccFullInv,
    65_536,
    0,
    91_750,
    -11_744_000,
    65_536,
    -21_749,
    -46_653,
    8_755_456,
    65_536,
    116_654,
    0,
    -14_931_712
);
inverse_kernel!(
    FccLimitedInv,
    76_309,
    0,
    104_448,
    -14_590_288,
    76_309,
    -24_759,
    -53_109,
    8_746_160,
    76_309,
    132_798,
    0,
    -18_219_088
);

// ---------------------------------------------------------------------------
// Derivation guard: every literal above must equal the value obtained by
// evaluating the Kr/Kb formulas in >>16 fixed point (the generic-table
// derivation), so a future literal edit cannot silently drift.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::YuvStandardMatrix;

    /// Fixed-point scale: coefficients are values multiplied by 2^16.
    const COEFF_SHIFT: u32 = 16;

    /// (Kr numerator, Kb numerator, common denominator) per matrix.
    const fn kr_kb(matrix: YuvStandardMatrix) -> (i64, i64, i64) {
        match matrix {
            YuvStandardMatrix::Bt601 => (299, 114, 1000),
            YuvStandardMatrix::Bt709 => (2126, 722, 10_000),
            YuvStandardMatrix::Bt2020 => (2627, 593, 10_000),
            YuvStandardMatrix::Smpte240 => (212, 87, 1000),
            YuvStandardMatrix::Fcc => (300, 110, 1000),
        }
    }

    /// Round `numerator / denominator` (denominator > 0) to nearest, ties
    /// away from zero, in plain integer units.
    const fn div_round(numerator: i64, denominator: i64) -> i64 {
        if numerator >= 0 {
            (numerator + denominator / 2) / denominator
        } else {
            -((-numerator + denominator / 2) / denominator)
        }
    }

    /// Narrow a table value to the fixed-point storage type. Every table
    /// entry is a coefficient of magnitude well below 4 (or an offset below
    /// 256 units), so the clamped result is exact, never saturated.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is range-clamped immediately above the cast"
    )]
    const fn narrow(value: i64) -> i32 {
        let clamped = if value > i32::MAX as i64 {
            i32::MAX as i64
        } else if value < i32::MIN as i64 {
            i32::MIN as i64
        } else {
            value
        };
        clamped as i32
    }

    /// `numerator / denominator` as a 16-bit fixed-point coefficient.
    const fn fixed16(numerator: i64, denominator: i64) -> i32 {
        narrow(div_round(numerator << COEFF_SHIFT, denominator))
    }

    struct ExpectedForward {
        y: [i32; 3],
        u: [i32; 3],
        v: [i32; 3],
        y_offset: i32,
    }

    const fn build_forward(matrix: YuvStandardMatrix, limited: bool) -> ExpectedForward {
        let (red_weight_num, blue_weight_num, den) = kr_kb(matrix);
        let green_weight_num = den - red_weight_num - blue_weight_num;
        // Luma range scale and chroma scale (0.5 full, 112/255 limited).
        let (luma_num, luma_den) = if limited { (219, 255) } else { (1, 1) };
        let (chroma_num, chroma_den) = if limited { (112, 255) } else { (1, 2) };
        ExpectedForward {
            y: [
                fixed16(luma_num * red_weight_num, luma_den * den),
                fixed16(luma_num * green_weight_num, luma_den * den),
                fixed16(luma_num * blue_weight_num, luma_den * den),
            ],
            u: [
                fixed16(
                    -chroma_num * red_weight_num,
                    chroma_den * (den - blue_weight_num),
                ),
                fixed16(
                    -chroma_num * green_weight_num,
                    chroma_den * (den - blue_weight_num),
                ),
                fixed16(chroma_num, chroma_den),
            ],
            v: [
                fixed16(chroma_num, chroma_den),
                fixed16(
                    -chroma_num * green_weight_num,
                    chroma_den * (den - red_weight_num),
                ),
                fixed16(
                    -chroma_num * blue_weight_num,
                    chroma_den * (den - red_weight_num),
                ),
            ],
            y_offset: if limited { 16 << COEFF_SHIFT } else { 0 },
        }
    }

    struct ExpectedInverse {
        rgb: [[i32; 3]; 3],
        offsets: [i32; 3],
    }

    const fn build_inverse(matrix: YuvStandardMatrix, limited: bool) -> ExpectedInverse {
        let (red_weight_num, blue_weight_num, den) = kr_kb(matrix);
        let green_weight_num = den - red_weight_num - blue_weight_num;
        // Range undo: luma by 255/219 from black 16 (limited only), chroma
        // by 255/224 from centre 128; identity for full range.
        let (luma_num, luma_den, black) = if limited { (255, 219, 16) } else { (1, 1, 0) };
        let (chroma_num, chroma_den) = if limited { (255, 224) } else { (1, 1) };
        let luma_fixed = fixed16(luma_num, luma_den);
        let red_chroma = fixed16(2 * (den - red_weight_num) * chroma_num, den * chroma_den);
        let blue_chroma = fixed16(2 * (den - blue_weight_num) * chroma_num, den * chroma_den);
        let green_chroma_u = fixed16(
            -2 * blue_weight_num * (den - blue_weight_num) * chroma_num,
            den * chroma_den * green_weight_num,
        );
        let green_chroma_v = fixed16(
            -2 * red_weight_num * (den - red_weight_num) * chroma_num,
            den * chroma_den * green_weight_num,
        );
        let rgb = [
            [luma_fixed, 0, red_chroma],
            [luma_fixed, green_chroma_u, green_chroma_v],
            [luma_fixed, blue_chroma, 0],
        ];
        // Offset (in fixed units) that removes black and the chroma centre
        // under the *rounded* coefficients above, keeping the inverse exact
        // with respect to its own table: -(cY*black + cU*128 + cV*128).
        let mut offsets = [0_i32; 3];
        let mut channel = 0_usize;
        while channel < 3 {
            let coeff = rgb[channel];
            offsets[channel] = narrow(
                -((coeff[0] as i64) * black + (coeff[1] as i64) * 128 + (coeff[2] as i64) * 128),
            );
            channel += 1;
        }
        ExpectedInverse { rgb, offsets }
    }

    #[test]
    fn literal_kernels_match_kr_kb_derivation() {
        macro_rules! check_forward {
            ($kernel:ty, $matrix:expr, $limited:expr) => {{
                let expected = build_forward($matrix, $limited);
                assert_eq!(<$kernel>::Y_COEFFS, expected.y);
                assert_eq!(<$kernel>::Y_OFFSET, expected.y_offset);
                assert_eq!(<$kernel>::U_COEFFS, expected.u);
                assert_eq!(<$kernel>::V_COEFFS, expected.v);
            }};
        }
        macro_rules! check_inverse {
            ($kernel:ty, $matrix:expr, $limited:expr) => {{
                let expected = build_inverse($matrix, $limited);
                assert_eq!(<$kernel>::RGB_COEFFS, expected.rgb);
                assert_eq!(<$kernel>::OFFSETS, expected.offsets);
            }};
        }
        check_forward!(Bt601FullFwd, YuvStandardMatrix::Bt601, false);
        check_forward!(Bt601LimitedFwd, YuvStandardMatrix::Bt601, true);
        check_forward!(Bt709FullFwd, YuvStandardMatrix::Bt709, false);
        check_forward!(Bt709LimitedFwd, YuvStandardMatrix::Bt709, true);
        check_forward!(Bt2020FullFwd, YuvStandardMatrix::Bt2020, false);
        check_forward!(Bt2020LimitedFwd, YuvStandardMatrix::Bt2020, true);
        check_forward!(Smpte240FullFwd, YuvStandardMatrix::Smpte240, false);
        check_forward!(Smpte240LimitedFwd, YuvStandardMatrix::Smpte240, true);
        check_forward!(FccFullFwd, YuvStandardMatrix::Fcc, false);
        check_forward!(FccLimitedFwd, YuvStandardMatrix::Fcc, true);
        check_inverse!(Bt601FullInv, YuvStandardMatrix::Bt601, false);
        check_inverse!(Bt601LimitedInv, YuvStandardMatrix::Bt601, true);
        check_inverse!(Bt709FullInv, YuvStandardMatrix::Bt709, false);
        check_inverse!(Bt709LimitedInv, YuvStandardMatrix::Bt709, true);
        check_inverse!(Bt2020FullInv, YuvStandardMatrix::Bt2020, false);
        check_inverse!(Bt2020LimitedInv, YuvStandardMatrix::Bt2020, true);
        check_inverse!(Smpte240FullInv, YuvStandardMatrix::Smpte240, false);
        check_inverse!(Smpte240LimitedInv, YuvStandardMatrix::Smpte240, true);
        check_inverse!(FccFullInv, YuvStandardMatrix::Fcc, false);
        check_inverse!(FccLimitedInv, YuvStandardMatrix::Fcc, true);
    }
}
