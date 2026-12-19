//! Baseline `JPEG` encoder (ITU T.81, `SOF0`, 8-bit) with zero external
//! dependencies, implemented from the format specification.
//!
//! Colour conversion is `BT.601` full-range fixed point. The forward DCT is
//! an integer Loeffler-style factorization: butterflies plus fixed-point
//! rotations, with the `1/4 * Cu * Cv` scale of the specification folded
//! into the quantization division, so no floating point is used anywhere.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Interleaved input colour type for [`Encoder::encode`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorType {
    /// One luma sample per pixel.
    Luma,
    /// Red/green/blue samples; converted to `YCbCr` with a `JFIF` `APP0`.
    Rgb,
    /// Red/green/blue/alpha samples; alpha is ignored, colour as `Rgb`.
    Rgba,
    /// Cyan/magenta/yellow/black samples, stored inverted (`Adobe`
    /// transform 0), the convention decoders expect for `CMYK` JPEG.
    Cmyk,
    /// `CMYK` samples; `CMY` is treated as `RGB` and converted to `YCbCr`,
    /// `K` is inverted (`Adobe` transform 2, `YCCK`).
    CmykAsYcck,
}

/// Planar colour type reported by an [`ImageBuffer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JpegColorType {
    /// One luma plane.
    Luma,
    /// `Y`, `Cb`, `Cr` planes at full resolution.
    Ycbcr,
    /// `C`, `M`, `Y`, `K` planes at full resolution, already in the Adobe
    /// storage convention (samples inverted).
    Cmyk,
    /// `Y`, `Cb`, `Cr`, `K` planes at full resolution; `YCbCr` computed from
    /// conventional `CMY` and `K` already inverted.
    Ycck,
}

/// Chroma sampling factors. `F_1_1` is `4:4:4`, `F_2_1` is `4:2:2`,
/// `F_2_2` is `4:2:0`; the `R_*` names mirror the other common spelling.
#[allow(
    non_camel_case_types,
    reason = "pinned upstream-compatible variant names"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplingFactor {
    /// Luma `1x1`, chroma `1x1` (`4:4:4`).
    F_1_1,
    /// Luma `2x1`, chroma `1x1` (`4:2:2`).
    F_2_1,
    /// Luma `1x2`, chroma `1x1`.
    F_1_2,
    /// Luma `2x2`, chroma `1x1` (`4:2:0`).
    F_2_2,
    /// Luma `1x1`, chroma `1x1` (`4:4:4`).
    R_4_4_4,
    /// Luma `2x1`, chroma `1x1` (`4:2:2`).
    R_4_2_2,
    /// Luma `2x2`, chroma `1x1` (`4:2:0`).
    R_4_2_0,
    /// Luma `4x1`, chroma `1x1` (`4:1:1`).
    R_4_1_1,
}

impl SamplingFactor {
    const fn luma_sampling(self) -> (u8, u8) {
        match self {
            SamplingFactor::F_1_1 | SamplingFactor::R_4_4_4 => (1, 1),
            SamplingFactor::F_2_1 | SamplingFactor::R_4_2_2 => (2, 1),
            SamplingFactor::F_1_2 => (1, 2),
            SamplingFactor::F_2_2 | SamplingFactor::R_4_2_0 => (2, 2),
            SamplingFactor::R_4_1_1 => (4, 1),
        }
    }
}

/// How chroma downsampling picks a sample from the source area.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChromaSubsamplingMethod {
    /// Sample at the first (top-left) covered position.
    Nearest,
    /// Box-average the covered source samples, rounded.
    Average,
}

/// Planar row source for [`Encoder::encode_image`].
///
/// The encoder clears `buffers` and calls [`fill_buffers`](ImageBuffer::fill_buffers)
/// once per row `y = 0..height`; implementations append that row's samples
/// at full resolution (the encoder subsamples chroma itself).
///
/// Samples are written unchanged, so a `CMYK` source must already be in the
/// Adobe storage convention (inverted) and a `YCCK` source must already hold
/// `YCbCr` from conventional `CMY` plus an inverted `K` plane, exactly as a
/// decoder expects them.
pub trait ImageBuffer {
    /// Planar colour type of the buffers.
    fn get_jpeg_color_type(&self) -> JpegColorType;
    /// Image width in pixels.
    fn width(&self) -> u16;
    /// Image height in pixels.
    fn height(&self) -> u16;
    /// Append row `y` to `buffers[0..4]` (component order as reported).
    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]);
}

/// Encoding failure.
#[derive(Debug)]
pub enum Error {
    /// Underlying writer failed.
    Io(io::Error),
    /// Width or height was zero.
    InvalidDimensions,
    /// Input slice or planar rows did not match the declared dimensions.
    InvalidBufferLength,
    /// A colour/sample combination cannot be represented.
    UnsupportedColorType,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(err) => write!(f, "JPEG encode I/O error: {err}"),
            Error::InvalidDimensions => write!(f, "JPEG dimensions must be non-zero"),
            Error::InvalidBufferLength => {
                write!(f, "JPEG input buffer length does not match dimensions")
            }
            Error::UnsupportedColorType => write!(f, "unsupported JPEG colour type"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(err) => Some(err),
            Error::InvalidDimensions | Error::InvalidBufferLength | Error::UnsupportedColorType => {
                None
            }
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Error {
        Error::Io(err)
    }
}

/// Maps a failed fallible allocation onto the pinned error enum.
fn allocation_failure() -> Error {
    Error::Io(io::Error::other("JPEG encoder allocation failed"))
}

const FIX_SHIFT: u32 = 14;
const FIX_ROUND: i64 = 1 << (FIX_SHIFT - 1);
const FIX_INV_SQRT2: i64 = 11_585;
const COS_PI_8: i64 = 15_137;
const SIN_PI_8: i64 = 6_270;
const COS_PI_16: i64 = 16_069;
const SIN_PI_16: i64 = 3_196;
const COS_3PI_16: i64 = 13_623;
const SIN_3PI_16: i64 = 9_102;
/// Scale carried through both DCT passes (first pass pre-scales by this).
const PASS_SCALE: i64 = 128;
/// Quantization: `q = round(S * f14 / (16384 * PASS_SCALE * Q))` where the
/// `f14` values approximate `Cu*Cv/4` times `16384`; the `16384 * PASS_SCALE`
/// denominator is applied in [`quantize_block`] as a `2^21` shift.
const QUANT_FACTOR_DC: i64 = 2_048;
const QUANT_FACTOR_EDGE: i64 = 2_896;
const QUANT_FACTOR_AC: i64 = 4_096;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const QUANT_LUMA_BASE: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const QUANT_CHROMA_BASE: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_SYMBOLS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_SYMBOLS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_SYMBOLS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_SYMBOLS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

fn clamp_u8(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or_default()
}

fn usize_to_u8(value: usize) -> u8 {
    u8::try_from(value).unwrap_or(u8::MAX)
}

/// Clamps a quantized coefficient to the baseline 11-bit range: DC is
/// `-1024..=1023`, AC is `-1023..=1023`, so every value has a Huffman category.
fn clamp_coeff(value: i64, index: usize) -> i16 {
    let (low, high) = if index == 0 {
        (-1024, 1023)
    } else {
        (-1023, 1023)
    };
    i16::try_from(value.clamp(low, high)).unwrap_or_default()
}

const fn div_ceil(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor)
}

/// `ceil(2^32 / q)` for every quantizer value `q` in `1..=255` (index 0 is
/// unused). Replaces the per-coefficient `i64` division: after the `2^21`
/// denom shift the quotient numerator is below `2^15`, so
/// `(t * QUANT_RECIP[q]) >> 32 == t / q` exactly (the standard
/// Granlund-Montgomery condition holds with a wide margin).
static QUANT_RECIP: [u64; 256] = {
    let mut table = [0_u64; 256];
    let mut q = 1_usize;
    while q < 256 {
        let divisor = q as u64;
        table[q] = (1_u64 << 32).div_ceil(divisor);
        q += 1;
    }
    table
};

fn category(value: i32) -> u8 {
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return 0;
    }
    u8::try_from(magnitude.bit_width()).unwrap_or(u8::MAX)
}

fn value_bits(value: i32, size: u8) -> u32 {
    let bits = if value >= 0 {
        i64::from(value)
    } else {
        i64::from(value) + (1_i64 << size) - 1
    };
    u32::try_from(bits).unwrap_or_default()
}

const fn shr14_round(value: i64) -> i64 {
    if value >= 0 {
        (value + FIX_ROUND) >> FIX_SHIFT
    } else {
        -(((-value) + FIX_ROUND) >> FIX_SHIFT)
    }
}

const fn rot2(a: i64, ca: i64, b: i64, cb: i64) -> i64 {
    shr14_round(a * ca + b * cb)
}

const fn mul_fixed(value: i64, coeff: i64) -> i64 {
    shr14_round(value * coeff)
}

/// One-dimensional integer FDCT (unnormalized DCT-II). Inputs and outputs
/// share the same fixed scale; callers pre-scale the first pass.
///
/// Even frequencies come from the symmetric sums `s` (butterflies, a
/// `pi/4` scaling for `F4`, and one `pi/8` rotation for `F2`/`F6`); odd
/// frequencies are a 4-point DCT-IV of the differences `d`, done with two
/// pair rotations (`pi/16`, `3pi/16`) and a cross stage whose `F3`/`F5`
/// outputs carry an extra `1/sqrt(2)`.
const fn fdct_1d(x: [i64; 8]) -> [i64; 8] {
    let s0 = x[0] + x[7];
    let s1 = x[1] + x[6];
    let s2 = x[2] + x[5];
    let s3 = x[3] + x[4];
    let d0 = x[0] - x[7];
    let d1 = x[1] - x[6];
    let d2 = x[2] - x[5];
    let d3 = x[3] - x[4];

    let p0 = s0 + s3;
    let p1 = s1 + s2;
    let q0 = s0 - s3;
    let q1 = s1 - s2;
    let f0 = p0 + p1;
    let f2 = rot2(q0, COS_PI_8, q1, SIN_PI_8);
    let f4 = mul_fixed(p0 - p1, FIX_INV_SQRT2);
    let f6 = rot2(q0, SIN_PI_8, q1, -COS_PI_8);

    let a0 = rot2(d0, COS_PI_16, d3, SIN_PI_16);
    let a1 = rot2(d0, SIN_PI_16, d3, -COS_PI_16);
    let b0 = rot2(d1, COS_3PI_16, d2, SIN_3PI_16);
    let b1 = rot2(d1, SIN_3PI_16, d2, -COS_3PI_16);
    let f1 = a0 + b0;
    let f3 = mul_fixed(a0 + a1 - b0 + b1, FIX_INV_SQRT2);
    let f5 = mul_fixed(a0 - a1 - b0 - b1, FIX_INV_SQRT2);
    let f7 = a1 - b1;

    [f0, f1, f2, f3, f4, f5, f6, f7]
}

fn quantize_block(
    plane: &[u8],
    plane_w: usize,
    plane_h: usize,
    block_x: usize,
    block_y: usize,
    quant: &[u8; 64],
) -> [i16; 64] {
    let x0 = block_x * 8;
    let y0 = block_y * 8;
    // Every block except the right/bottom edge is fully inside the plane:
    // then no per-sample coordinate clamp is needed.
    let interior = x0 + 8 <= plane_w && y0 + 8 <= plane_h;
    let mut temp = [0_i64; 64];
    for row in 0..8_usize {
        let sy = if interior {
            y0 + row
        } else {
            (y0 + row).min(plane_h - 1)
        };
        let base = sy * plane_w;
        let mut input = [0_i64; 8];
        if interior {
            for (col, slot) in input.iter_mut().enumerate() {
                *slot = (i64::from(plane[base + x0 + col]) - 128) * PASS_SCALE;
            }
        } else {
            for (col, slot) in input.iter_mut().enumerate() {
                let sx = (x0 + col).min(plane_w - 1);
                *slot = (i64::from(plane[base + sx]) - 128) * PASS_SCALE;
            }
        }
        let out = fdct_1d(input);
        for (freq, value) in out.into_iter().enumerate() {
            temp[row * 8 + freq] = value;
        }
    }
    let mut raster = [0_i16; 64];
    for col in 0..8_usize {
        let mut input = [0_i64; 8];
        for row in 0..8_usize {
            input[row] = temp[row * 8 + col];
        }
        let out = fdct_1d(input);
        for (v_freq, value) in out.into_iter().enumerate() {
            let factor = match (col == 0, v_freq == 0) {
                (true, true) => QUANT_FACTOR_DC,
                (true, false) | (false, true) => QUANT_FACTOR_EDGE,
                (false, false) => QUANT_FACTOR_AC,
            };
            let idx = v_freq * 8 + col;
            // `round(n / (2^21 * q))` for sign-symmetric rounding:
            // `sign(n) * floor((|n| + 2^20 q) / (2^21 q))`, evaluated as a
            // shift plus an exact reciprocal multiply (see `QUANT_RECIP`).
            let q = quant[idx];
            let numerator = value * factor;
            let magnitude = numerator.unsigned_abs();
            let half = u64::from(q) << 20;
            let shifted = (magnitude + half) >> 21;
            let quotient = (shifted * QUANT_RECIP[usize::from(q)]) >> 32;
            let rounded = i64::try_from(quotient).unwrap_or_default();
            let rounded = if numerator < 0 { -rounded } else { rounded };
            raster[idx] = clamp_coeff(rounded, idx);
        }
    }
    let mut zigzag = [0_i16; 64];
    for (pos, &src) in ZIGZAG.iter().enumerate() {
        zigzag[pos] = raster[src];
    }
    zigzag
}

fn scaled_quant_table(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = u32::from(quality);
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut table = [0_u8; 64];
    for (slot, &entry) in table.iter_mut().zip(base.iter()) {
        let scaled = (u32::from(entry) * scale + 50) / 100;
        *slot = u8::try_from(scaled.clamp(1, 255)).unwrap_or(255);
    }
    table
}

fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    let y = clamp_u8((19_595 * r + 38_470 * g + 7_471 * b + 32_768) >> 16);
    let cb = clamp_u8((-11_058 * r - 21_710 * g + 32_768 * b + (128 << 16) + 32_768) >> 16);
    let cr = clamp_u8((32_768 * r - 27_439 * g - 5_329 * b + (128 << 16) + 32_768) >> 16);
    (y, cb, cr)
}

fn subsample(
    plane: Vec<u8>,
    width: usize,
    height: usize,
    step_x: usize,
    step_y: usize,
    method: ChromaSubsamplingMethod,
) -> Result<Vec<u8>, Error> {
    if step_x == 1 && step_y == 1 {
        return Ok(plane);
    }
    let out_w = div_ceil(width, step_x);
    let out_h = div_ceil(height, step_y);
    let mut out = Vec::new();
    out.try_reserve_exact(out_w * out_h)
        .map_err(|_| allocation_failure())?;
    out.resize(out_w * out_h, 0_u8);
    for sy in 0..out_h {
        for sx in 0..out_w {
            let value = match method {
                ChromaSubsamplingMethod::Nearest => {
                    let src_x = (sx * step_x).min(width - 1);
                    let src_y = (sy * step_y).min(height - 1);
                    plane[src_y * width + src_x]
                }
                ChromaSubsamplingMethod::Average => {
                    let mut sum = 0_usize;
                    for dy in 0..step_y {
                        let src_y = (sy * step_y + dy).min(height - 1);
                        for dx in 0..step_x {
                            let src_x = (sx * step_x + dx).min(width - 1);
                            sum += usize::from(plane[src_y * width + src_x]);
                        }
                    }
                    let count = step_x * step_y;
                    usize_to_u8((sum + count / 2) / count)
                }
            };
            out[sy * out_w + sx] = value;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScanKind {
    Luma,
    Ycbcr,
    Cmyk,
    Ycck,
}

impl ScanKind {
    const fn components(self) -> usize {
        match self {
            ScanKind::Luma => 1,
            ScanKind::Ycbcr => 3,
            ScanKind::Cmyk | ScanKind::Ycck => 4,
        }
    }
}

struct Component {
    id: u8,
    h: u8,
    v: u8,
    quant_table: usize,
    dc_table: usize,
    ac_table: usize,
}

struct Prepared {
    width16: u16,
    height16: u16,
    kind: ScanKind,
    components: Vec<Component>,
    planes: Vec<Vec<u8>>,
    plane_dims: Vec<(usize, usize)>,
    quant_tables: [[u8; 64]; 2],
    mcus_x: usize,
    mcus_y: usize,
    blocks_per_mcu: usize,
    total_mcus: usize,
}

#[derive(Clone)]
struct BlockRec {
    comp: usize,
    coeffs: [i16; 64],
}

impl Prepared {
    fn block_rec(
        &self,
        mcu_x: usize,
        mcu_y: usize,
        comp_idx: usize,
        bh: usize,
        bv: usize,
    ) -> BlockRec {
        let comp = &self.components[comp_idx];
        let block_x = mcu_x * usize::from(comp.h) + bh;
        let block_y = mcu_y * usize::from(comp.v) + bv;
        let (plane_w, plane_h) = self.plane_dims[comp_idx];
        let coeffs = quantize_block(
            &self.planes[comp_idx],
            plane_w,
            plane_h,
            block_x,
            block_y,
            &self.quant_tables[comp.quant_table],
        );
        BlockRec {
            comp: comp_idx,
            coeffs,
        }
    }

    fn collect_blocks(&self) -> Result<Vec<BlockRec>, Error> {
        let capacity = self.total_mcus.saturating_mul(self.blocks_per_mcu);
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(capacity)
            .map_err(|_| allocation_failure())?;
        for mcu_y in 0..self.mcus_y {
            for mcu_x in 0..self.mcus_x {
                for (comp_idx, comp) in self.components.iter().enumerate() {
                    for bv in 0..usize::from(comp.v) {
                        for bh in 0..usize::from(comp.h) {
                            blocks.push(self.block_rec(mcu_x, mcu_y, comp_idx, bh, bv));
                        }
                    }
                }
            }
        }
        Ok(blocks)
    }
}

#[derive(Clone)]
struct HuffTable {
    bits: [u8; 16],
    symbols: Vec<u8>,
    codes: [u32; 256],
    lens: [u8; 256],
}

fn build_table(bits: &[u8; 16], symbols: &[u8]) -> HuffTable {
    let mut table = HuffTable {
        bits: *bits,
        symbols: symbols.to_vec(),
        codes: [0; 256],
        lens: [0; 256],
    };
    let mut code: u32 = 0;
    let mut idx = 0_usize;
    for len in 1..=16_u8 {
        for _ in 0..bits[usize::from(len - 1)] {
            if let Some(&symbol) = symbols.get(idx) {
                table.codes[usize::from(symbol)] = code;
                table.lens[usize::from(symbol)] = len;
            }
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    table
}

fn table_from_lengths(lengths: &[u8; 256]) -> HuffTable {
    let mut bits = [0_u8; 16];
    let mut sized: Vec<(u8, u8)> = Vec::new();
    for (symbol, &len) in lengths.iter().enumerate() {
        if len > 0 && len <= 16 {
            bits[usize::from(len - 1)] += 1;
            sized.push((len, usize_to_u8(symbol)));
        }
    }
    sized.sort_unstable();
    let symbols: Vec<u8> = sized.into_iter().map(|(_, symbol)| symbol).collect();
    build_table(&bits, &symbols)
}

#[derive(Clone)]
struct Tables {
    dc: [HuffTable; 2],
    ac: [HuffTable; 2],
}

fn standard_tables() -> Tables {
    Tables {
        dc: [
            build_table(&DC_LUMA_BITS, &DC_LUMA_SYMBOLS),
            build_table(&DC_CHROMA_BITS, &DC_CHROMA_SYMBOLS),
        ],
        ac: [
            build_table(&AC_LUMA_BITS, &AC_LUMA_SYMBOLS),
            build_table(&AC_CHROMA_BITS, &AC_CHROMA_SYMBOLS),
        ],
    }
}

struct HuffNode {
    freq: u64,
    symbol: u8,
    leaf: bool,
    left: usize,
    right: usize,
    order: u32,
}

fn pick_min(active: &[usize], nodes: &[HuffNode]) -> usize {
    let mut best = 0_usize;
    for pos in 1..active.len() {
        let cand = &nodes[active[pos]];
        let cur = &nodes[active[best]];
        if (cand.freq, cand.order) < (cur.freq, cur.order) {
            best = pos;
        }
    }
    best
}

fn huffman_lengths(freq: &[u64; 256]) -> [u8; 256] {
    let mut nodes: Vec<HuffNode> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    for (symbol, &count) in freq.iter().enumerate() {
        if count > 0 {
            active.push(nodes.len());
            nodes.push(HuffNode {
                freq: count,
                symbol: usize_to_u8(symbol),
                leaf: true,
                left: 0,
                right: 0,
                order: u32::try_from(symbol).unwrap_or(u32::MAX),
            });
        }
    }
    let mut lengths = [0_u8; 256];
    if active.len() < 2 {
        return lengths;
    }
    while active.len() > 1 {
        let left_pos = pick_min(&active, &nodes);
        let left = active.remove(left_pos);
        let right_pos = pick_min(&active, &nodes);
        let right = active.remove(right_pos);
        let freq = nodes[left].freq.saturating_add(nodes[right].freq);
        let order = 1000 + u32::try_from(nodes.len()).unwrap_or(u32::MAX);
        active.push(nodes.len());
        nodes.push(HuffNode {
            freq,
            symbol: 0,
            leaf: false,
            left,
            right,
            order,
        });
    }
    let root = active[0];
    let mut stack: Vec<(usize, u8)> = vec![(root, 0)];
    while let Some((idx, depth)) = stack.pop() {
        if nodes[idx].leaf {
            lengths[usize::from(nodes[idx].symbol)] = depth;
        } else {
            stack.push((nodes[idx].left, depth + 1));
            stack.push((nodes[idx].right, depth + 1));
        }
    }
    lengths
}

fn optimized_table(freq: &[u64; 256], fallback: &HuffTable) -> HuffTable {
    let mut owned = *freq;
    let present = owned.iter().filter(|&&count| count > 0).count();
    if present == 0 {
        return fallback.clone();
    }
    if present == 1 {
        // Keep at least two codes so every table is a full prefix code.
        for slot in &mut owned {
            if *slot == 0 {
                *slot = 1;
                break;
            }
        }
    }
    let mut lengths = huffman_lengths(&owned);
    if lengths.iter().any(|&len| len > 16) || !avoid_all_ones_code(&mut lengths, &owned) {
        return fallback.clone();
    }
    table_from_lengths(&lengths)
}

/// No canonical code may be all ones in its length group (decoders reject
/// the derived table otherwise). Lengthen the least frequent symbol of an
/// offending length by one and repeat; the code stays canonical, merely
/// incomplete. Returns `false` if the fix would need length 17.
fn avoid_all_ones_code(lengths: &mut [u8; 256], freq: &[u64; 256]) -> bool {
    for _ in 0..512 {
        let mut counts = [0_u32; 17];
        for &len in lengths.iter() {
            if len > 0 && len <= 16 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut code: u32 = 0;
        let mut offending = 0_u8;
        for len in 1..=16_u8 {
            let count = counts[usize::from(len)];
            if count > 0 && code + count - 1 == (1_u32 << len) - 1 {
                offending = len;
                break;
            }
            code = (code + count) << 1;
        }
        if offending == 0 {
            return true;
        }
        if offending >= 16 {
            return false;
        }
        let mut best: Option<usize> = None;
        for (symbol, &len) in lengths.iter().enumerate() {
            if len == offending {
                let better = match best {
                    None => true,
                    Some(cur) => (freq[symbol], symbol) < (freq[cur], cur),
                };
                if better {
                    best = Some(symbol);
                }
            }
        }
        let Some(symbol) = best else {
            return false;
        };
        lengths[symbol] += 1;
    }
    false
}

struct FreqTables {
    dc: [[u64; 256]; 2],
    ac: [[u64; 256]; 2],
}

impl Default for FreqTables {
    fn default() -> FreqTables {
        FreqTables {
            dc: [[0; 256]; 2],
            ac: [[0; 256]; 2],
        }
    }
}

fn ac_symbols<F: FnMut(u8)>(coeffs: &[i16; 64], mut emit: F) {
    let mut run = 0_usize;
    for &coeff in &coeffs[1..] {
        if coeff == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            emit(0xf0);
            run -= 16;
        }
        let symbol = usize_to_u8((run << 4) | usize::from(category(i32::from(coeff))));
        emit(symbol);
        run = 0;
    }
    if run > 0 {
        emit(0x00);
    }
}

fn count_frequencies(blocks: &[BlockRec], prep: &Prepared, restart: u16) -> FreqTables {
    let mut freqs = FreqTables::default();
    let mut preds = [0_i32; 4];
    let restart_usize = usize::from(restart);
    for (mcu_idx, chunk) in blocks.chunks(prep.blocks_per_mcu).enumerate() {
        if mcu_idx > 0 && restart_usize > 0 && mcu_idx % restart_usize == 0 {
            preds = [0; 4];
        }
        for rec in chunk {
            let comp = &prep.components[rec.comp];
            let dc_coeff = i32::from(rec.coeffs[0]);
            let diff = dc_coeff - preds[rec.comp];
            preds[rec.comp] = dc_coeff;
            let dc_cat = usize::from(category(diff));
            freqs.dc[comp.dc_table][dc_cat] += 1;
            let ac_table = comp.ac_table;
            ac_symbols(&rec.coeffs, |symbol| {
                freqs.ac[ac_table][usize::from(symbol)] += 1;
            });
        }
    }
    freqs
}

struct BitWriter<'w, W: Write> {
    writer: &'w mut W,
    acc: u32,
    nbits: u32,
    buf: [u8; 4096],
    buf_len: usize,
}

impl<W: Write> BitWriter<'_, W> {
    fn new(writer: &mut W) -> BitWriter<'_, W> {
        BitWriter {
            writer,
            acc: 0,
            nbits: 0,
            buf: [0; 4096],
            buf_len: 0,
        }
    }

    fn flush_buf(&mut self) -> Result<(), Error> {
        if self.buf_len > 0 {
            self.writer.write_all(&self.buf[..self.buf_len])?;
            self.buf_len = 0;
        }
        Ok(())
    }

    fn put_byte(&mut self, byte: u8) -> Result<(), Error> {
        if self.buf_len == self.buf.len() {
            self.flush_buf()?;
        }
        self.buf[self.buf_len] = byte;
        self.buf_len += 1;
        if byte == 0xff {
            if self.buf_len == self.buf.len() {
                self.flush_buf()?;
            }
            self.buf[self.buf_len] = 0;
            self.buf_len += 1;
        }
        Ok(())
    }

    fn put_bits(&mut self, code: u32, len: u8) -> Result<(), Error> {
        self.acc = (self.acc << len) | code;
        self.nbits += u32::from(len);
        while self.nbits >= 8 {
            self.nbits -= 8;
            let shifted = self.acc >> self.nbits;
            let byte = u8::try_from(shifted & 0xff).unwrap_or_default();
            self.put_byte(byte)?;
            self.acc &= (1_u32 << self.nbits) - 1;
        }
        Ok(())
    }

    fn put_table(&mut self, table: &HuffTable, symbol: u8) -> Result<(), Error> {
        let idx = usize::from(symbol);
        let len = table.lens[idx];
        if len == 0 {
            return Err(Error::UnsupportedColorType);
        }
        self.put_bits(table.codes[idx], len)
    }

    fn flush_pad(&mut self) -> Result<(), Error> {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            let ones = (1_u32 << pad) - 1;
            let pad_len = u8::try_from(pad).unwrap_or_default();
            self.put_bits(ones, pad_len)?;
        }
        Ok(())
    }

    fn write_restart(&mut self, n: u8) -> Result<(), Error> {
        self.flush_buf()?;
        self.writer.write_all(&[0xff, 0xd0 | (n & 7)])?;
        Ok(())
    }
}

fn restart_due(mcu_idx: usize, total_mcus: usize, restart: u16) -> bool {
    restart > 0 && mcu_idx + 1 < total_mcus && (mcu_idx + 1).is_multiple_of(usize::from(restart))
}

fn encode_block<W: Write>(
    bw: &mut BitWriter<'_, W>,
    rec: &BlockRec,
    prep: &Prepared,
    tables: &Tables,
    preds: &mut [i32; 4],
) -> Result<(), Error> {
    let comp = &prep.components[rec.comp];
    let dc_table = &tables.dc[comp.dc_table];
    let ac_table = &tables.ac[comp.ac_table];
    let dc_coeff = i32::from(rec.coeffs[0]);
    let diff = dc_coeff - preds[rec.comp];
    preds[rec.comp] = dc_coeff;
    let cat = category(diff);
    bw.put_table(dc_table, cat)?;
    if cat > 0 {
        bw.put_bits(value_bits(diff, cat), cat)?;
    }

    let mut run = 0_usize;
    for &coeff in &rec.coeffs[1..] {
        if coeff == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            bw.put_table(ac_table, 0xf0)?;
            run -= 16;
        }
        let size = category(i32::from(coeff));
        let symbol = usize_to_u8((run << 4) | usize::from(size));
        bw.put_table(ac_table, symbol)?;
        bw.put_bits(value_bits(i32::from(coeff), size), size)?;
        run = 0;
    }
    if run > 0 {
        bw.put_table(ac_table, 0x00)?;
    }
    Ok(())
}

fn encode_scan_recs<W: Write>(
    bw: &mut BitWriter<'_, W>,
    blocks: &[BlockRec],
    prep: &Prepared,
    tables: &Tables,
    restart: u16,
) -> Result<(), Error> {
    let mut preds = [0_i32; 4];
    let mut rst_n = 0_u8;
    for (mcu_idx, chunk) in blocks.chunks(prep.blocks_per_mcu).enumerate() {
        for rec in chunk {
            encode_block(bw, rec, prep, tables, &mut preds)?;
        }
        if restart_due(mcu_idx, prep.total_mcus, restart) {
            bw.flush_pad()?;
            bw.write_restart(rst_n)?;
            rst_n = (rst_n + 1) & 7;
            preds = [0; 4];
        }
    }
    Ok(())
}

fn encode_scan_streaming<W: Write>(
    bw: &mut BitWriter<'_, W>,
    prep: &Prepared,
    tables: &Tables,
    restart: u16,
) -> Result<(), Error> {
    let mut preds = [0_i32; 4];
    let mut rst_n = 0_u8;
    for mcu_y in 0..prep.mcus_y {
        for mcu_x in 0..prep.mcus_x {
            let mcu_idx = mcu_y * prep.mcus_x + mcu_x;
            for (comp_idx, comp) in prep.components.iter().enumerate() {
                for bv in 0..usize::from(comp.v) {
                    for bh in 0..usize::from(comp.h) {
                        let rec = prep.block_rec(mcu_x, mcu_y, comp_idx, bh, bv);
                        encode_block(bw, &rec, prep, tables, &mut preds)?;
                    }
                }
            }
            if restart_due(mcu_idx, prep.total_mcus, restart) {
                bw.flush_pad()?;
                bw.write_restart(rst_n)?;
                rst_n = (rst_n + 1) & 7;
                preds = [0; 4];
            }
        }
    }
    Ok(())
}

fn write_segment<W: Write>(out: &mut W, marker: u8, payload: &[u8]) -> Result<(), Error> {
    out.write_all(&[0xff, marker])?;
    let len = u16::try_from(payload.len() + 2).unwrap_or(u16::MAX);
    out.write_all(&len.to_be_bytes())?;
    out.write_all(payload)?;
    Ok(())
}

fn write_headers<W: Write>(
    out: &mut W,
    prep: &Prepared,
    tables: &Tables,
    restart: u16,
) -> Result<(), Error> {
    out.write_all(&[0xff, 0xd8])?;
    match prep.kind {
        ScanKind::Ycbcr => {
            let mut app0 = Vec::with_capacity(14);
            app0.extend_from_slice(b"JFIF\0");
            app0.extend_from_slice(&[1, 1, 0, 0, 1, 0, 1, 0, 0]);
            write_segment(out, 0xe0, &app0)?;
        }
        ScanKind::Cmyk => write_adobe(out, 0)?,
        ScanKind::Ycck => write_adobe(out, 2)?,
        ScanKind::Luma => {}
    }
    for table_id in 0..prep.quant_tables.len() {
        if prep.kind == ScanKind::Luma && table_id > 0 {
            continue;
        }
        let mut payload = Vec::with_capacity(65);
        payload.push(usize_to_u8(table_id));
        for &src in &ZIGZAG {
            payload.push(prep.quant_tables[table_id][src]);
        }
        write_segment(out, 0xdb, &payload)?;
    }
    let mut sof = Vec::with_capacity(6 + 3 * prep.components.len());
    sof.push(8);
    sof.extend_from_slice(&prep.height16.to_be_bytes());
    sof.extend_from_slice(&prep.width16.to_be_bytes());
    sof.push(usize_to_u8(prep.components.len()));
    for comp in &prep.components {
        sof.push(comp.id);
        sof.push((comp.h << 4) | comp.v);
        sof.push(usize_to_u8(comp.quant_table));
    }
    write_segment(out, 0xc0, &sof)?;
    write_dht(out, 0, 0, &tables.dc[0])?;
    write_dht(out, 1, 0, &tables.ac[0])?;
    if prep.kind != ScanKind::Luma {
        write_dht(out, 0, 1, &tables.dc[1])?;
        write_dht(out, 1, 1, &tables.ac[1])?;
    }
    if restart > 0 {
        write_segment(out, 0xdd, &restart.to_be_bytes())?;
    }
    let mut sos = Vec::with_capacity(4 + 2 * prep.components.len());
    sos.push(usize_to_u8(prep.components.len()));
    for comp in &prep.components {
        sos.push(comp.id);
        sos.push(usize_to_u8((comp.dc_table << 4) | comp.ac_table));
    }
    sos.extend_from_slice(&[0, 63, 0]);
    write_segment(out, 0xda, &sos)
}

fn write_adobe<W: Write>(out: &mut W, transform: u8) -> Result<(), Error> {
    let mut payload = Vec::with_capacity(12);
    payload.extend_from_slice(b"Adobe");
    payload.extend_from_slice(&[0, 100, 0, 0, 0, 0, transform]);
    write_segment(out, 0xee, &payload)
}

fn write_dht<W: Write>(out: &mut W, class: u8, id: usize, table: &HuffTable) -> Result<(), Error> {
    let mut payload = Vec::with_capacity(17 + table.symbols.len());
    payload.push((class << 4) | usize_to_u8(id));
    payload.extend_from_slice(&table.bits);
    payload.extend_from_slice(&table.symbols);
    write_segment(out, 0xc4, &payload)
}

/// Baseline `JPEG` encoder writing to `W`.
pub struct Encoder<W: Write> {
    writer: RefCell<W>,
    quality: u8,
    sampling_factor: Option<SamplingFactor>,
    chroma_method: ChromaSubsamplingMethod,
    optimized_huffman: bool,
    restart_interval: u16,
}

impl Encoder<BufWriter<File>> {
    /// Create an encoder writing to a newly created buffered file.
    ///
    /// # Errors
    /// Returns [`Error::Io`] if the file cannot be created.
    pub fn new_file(path: &Path, quality: u8) -> Result<Encoder<BufWriter<File>>, Error> {
        let file = File::create(path)?;
        Ok(Encoder::new(BufWriter::new(file), quality))
    }
}

impl<W: Write> Encoder<W> {
    /// Create an encoder for `writer` at `quality` (clamped to `1..=100`).
    #[must_use]
    pub fn new(writer: W, quality: u8) -> Encoder<W> {
        Encoder {
            writer: RefCell::new(writer),
            quality: quality.clamp(1, 100),
            sampling_factor: None,
            chroma_method: ChromaSubsamplingMethod::Nearest,
            optimized_huffman: false,
            restart_interval: 0,
        }
    }

    /// Set the chroma sampling factor (default: `4:2:0` below quality 90,
    /// `4:4:4` at quality 90 and above). Luma and `CMYK` stay `1x1`; `YCCK`
    /// applies it to `Y` and `K` with chroma at `1x1`.
    pub fn set_sampling_factor(&mut self, factor: SamplingFactor) {
        self.sampling_factor = Some(factor);
    }

    /// Set the chroma downsampling method (default `Nearest`).
    pub fn set_chroma_subsampling_method(&mut self, method: ChromaSubsamplingMethod) {
        self.chroma_method = method;
    }

    /// Enable optimized (frequency-counted) Huffman tables (default off).
    pub fn set_optimized_huffman_tables(&mut self, on: bool) {
        self.optimized_huffman = on;
    }

    /// Set the restart interval in `MCUs` (default `0` = no restarts).
    pub fn set_restart_interval(&mut self, mcus: u16) {
        self.restart_interval = mcus;
    }

    /// Encode interleaved `data` (`width * height * bytes_per_pixel` bytes).
    ///
    /// # Errors
    /// Returns [`Error::InvalidDimensions`] for zero dimensions and
    /// [`Error::InvalidBufferLength`] if `data` does not match exactly.
    pub fn encode(
        &self,
        data: &[u8],
        width: u16,
        height: u16,
        color: ColorType,
    ) -> Result<(), Error> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions);
        }
        let bpp = match color {
            ColorType::Luma => 1_usize,
            ColorType::Rgb => 3,
            ColorType::Rgba | ColorType::Cmyk | ColorType::CmykAsYcck => 4,
        };
        let expected = usize::from(width)
            .checked_mul(usize::from(height))
            .and_then(|pixels| pixels.checked_mul(bpp));
        let Some(expected) = expected else {
            return Err(Error::InvalidBufferLength);
        };
        if data.len() != expected {
            return Err(Error::InvalidBufferLength);
        }
        let (planes, kind) = planes_from_interleaved(data, width, height, color)?;
        let prepared = self.prepare(planes, width, height, kind)?;
        self.encode_prepared(&prepared)
    }

    /// Encode a planar source row by row via [`ImageBuffer`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidDimensions`] for zero dimensions and
    /// [`Error::InvalidBufferLength`] if a row supplies too few samples.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "pinned API takes the buffer by value (callers may pass &Adapter)"
    )]
    pub fn encode_image<B: ImageBuffer>(&self, buffer: B) -> Result<(), Error> {
        let width = buffer.width();
        let height = buffer.height();
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions);
        }
        let kind = match buffer.get_jpeg_color_type() {
            JpegColorType::Luma => ScanKind::Luma,
            JpegColorType::Ycbcr => ScanKind::Ycbcr,
            JpegColorType::Cmyk => ScanKind::Cmyk,
            JpegColorType::Ycck => ScanKind::Ycck,
        };
        let ncomp = kind.components();
        let pixels = usize::from(width)
            .checked_mul(usize::from(height))
            .ok_or(Error::InvalidDimensions)?;
        pixels.checked_mul(ncomp).ok_or(Error::InvalidDimensions)?;
        let mut planes: Vec<Vec<u8>> = Vec::new();
        planes
            .try_reserve_exact(ncomp)
            .map_err(|_| allocation_failure())?;
        for _ in 0..ncomp {
            planes.push(Vec::new());
        }
        let mut buffers: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let row_len = usize::from(width);
        for y in 0..height {
            for slot in &mut buffers {
                slot.clear();
            }
            buffer.fill_buffers(y, &mut buffers);
            for (idx, plane) in planes.iter_mut().enumerate() {
                let row = &buffers[idx];
                if row.len() < row_len {
                    return Err(Error::InvalidBufferLength);
                }
                // Reserve per delivered row, not from the declared size: a
                // buffer that lies about its dimensions cannot force a
                // multi-gigabyte reservation before the first row arrives.
                plane
                    .try_reserve(row_len)
                    .map_err(|_| allocation_failure())?;
                plane.extend_from_slice(&row[..row_len]);
            }
        }
        let prepared = self.prepare(planes, width, height, kind)?;
        self.encode_prepared(&prepared)
    }

    fn prepare(
        &self,
        planes_full: Vec<Vec<u8>>,
        width: u16,
        height: u16,
        kind: ScanKind,
    ) -> Result<Prepared, Error> {
        let width_usize = usize::from(width);
        let height_usize = usize::from(height);
        let factor = self.sampling_factor.unwrap_or(if self.quality < 90 {
            SamplingFactor::F_2_2
        } else {
            SamplingFactor::F_1_1
        });
        let mut samplings: Vec<(u8, u8)> = Vec::new();
        match kind {
            ScanKind::Luma => samplings.push((1, 1)),
            ScanKind::Ycbcr => {
                samplings.push(factor.luma_sampling());
                samplings.push((1, 1));
                samplings.push((1, 1));
            }
            // CMYK writes `K` at 1x1 (the sampling override does not apply),
            // while YCCK follows the pinned encoder: the factor on `Y` and
            // `K`, chroma always 1x1.
            ScanKind::Cmyk => {
                for _ in 0..4 {
                    samplings.push((1, 1));
                }
            }
            ScanKind::Ycck => {
                samplings.push(factor.luma_sampling());
                samplings.push((1, 1));
                samplings.push((1, 1));
                samplings.push(factor.luma_sampling());
            }
        }
        let h_max = samplings
            .iter()
            .map(|&(h, _)| usize::from(h))
            .max()
            .unwrap_or(1);
        let v_max = samplings
            .iter()
            .map(|&(_, v)| usize::from(v))
            .max()
            .unwrap_or(1);
        let mut components = Vec::with_capacity(samplings.len());
        let mut planes = Vec::with_capacity(samplings.len());
        let mut plane_dims = Vec::with_capacity(samplings.len());
        for (idx, (&(h, v), plane)) in samplings.iter().zip(planes_full).enumerate() {
            let (quant_table, dc_table, ac_table) = component_tables(kind, idx);
            components.push(Component {
                id: usize_to_u8(idx + 1),
                h,
                v,
                quant_table,
                dc_table,
                ac_table,
            });
            let step_x = h_max / usize::from(h);
            let step_y = v_max / usize::from(v);
            plane_dims.push((
                div_ceil(width_usize, step_x),
                div_ceil(height_usize, step_y),
            ));
            planes.push(subsample(
                plane,
                width_usize,
                height_usize,
                step_x,
                step_y,
                self.chroma_method,
            )?);
        }
        let mcus_x = div_ceil(width_usize, h_max * 8);
        let mcus_y = div_ceil(height_usize, v_max * 8);
        let blocks_per_mcu: usize = components
            .iter()
            .map(|c| usize::from(c.h) * usize::from(c.v))
            .sum();
        Ok(Prepared {
            width16: width,
            height16: height,
            kind,
            components,
            planes,
            plane_dims,
            quant_tables: [
                scaled_quant_table(&QUANT_LUMA_BASE, self.quality),
                scaled_quant_table(&QUANT_CHROMA_BASE, self.quality),
            ],
            mcus_x,
            mcus_y,
            blocks_per_mcu,
            total_mcus: mcus_x * mcus_y,
        })
    }

    fn encode_prepared(&self, prep: &Prepared) -> Result<(), Error> {
        let standard = standard_tables();
        let mut writer = self.writer.borrow_mut();
        let (tables, blocks) = if self.optimized_huffman {
            let blocks = prep.collect_blocks()?;
            let freqs = count_frequencies(&blocks, prep, self.restart_interval);
            let tables = Tables {
                dc: [
                    optimized_table(&freqs.dc[0], &standard.dc[0]),
                    optimized_table(&freqs.dc[1], &standard.dc[1]),
                ],
                ac: [
                    optimized_table(&freqs.ac[0], &standard.ac[0]),
                    optimized_table(&freqs.ac[1], &standard.ac[1]),
                ],
            };
            (tables, Some(blocks))
        } else {
            (standard, None)
        };
        write_headers(&mut *writer, prep, &tables, self.restart_interval)?;
        {
            let mut bw = BitWriter::new(&mut *writer);
            match &blocks {
                Some(blocks) => {
                    encode_scan_recs(&mut bw, blocks, prep, &tables, self.restart_interval)?;
                }
                None => {
                    encode_scan_streaming(&mut bw, prep, &tables, self.restart_interval)?;
                }
            }
            bw.flush_pad()?;
            bw.flush_buf()?;
        }
        writer.write_all(&[0xff, 0xd9])?;
        writer.flush()?;
        Ok(())
    }
}

const fn component_tables(kind: ScanKind, idx: usize) -> (usize, usize, usize) {
    match kind {
        ScanKind::Luma => (0, 0, 0),
        ScanKind::Ycbcr => {
            if idx == 0 {
                (0, 0, 0)
            } else {
                (1, 1, 1)
            }
        }
        ScanKind::Cmyk => {
            if idx == 3 {
                (0, 0, 0)
            } else {
                (1, 1, 1)
            }
        }
        ScanKind::Ycck => {
            if idx == 0 || idx == 3 {
                (0, 0, 0)
            } else {
                (1, 1, 1)
            }
        }
    }
}

fn zeroed_plane(len: usize) -> Result<Vec<u8>, Error> {
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(len)
        .map_err(|_| allocation_failure())?;
    plane.resize(len, 0_u8);
    Ok(plane)
}

fn planes_from_interleaved(
    data: &[u8],
    width: u16,
    height: u16,
    color: ColorType,
) -> Result<(Vec<Vec<u8>>, ScanKind), Error> {
    let pixels = usize::from(width) * usize::from(height);
    let planes = match color {
        ColorType::Luma => {
            let mut plane = Vec::new();
            plane
                .try_reserve_exact(data.len())
                .map_err(|_| allocation_failure())?;
            plane.extend_from_slice(data);
            (vec![plane], ScanKind::Luma)
        }
        ColorType::Rgb | ColorType::Rgba => {
            let bpp = if matches!(color, ColorType::Rgb) {
                3
            } else {
                4
            };
            let mut planes = vec![
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
            ];
            for (idx, px) in data.chunks_exact(bpp).enumerate() {
                let (y, cb, cr) = rgb_to_ycbcr(px[0], px[1], px[2]);
                planes[0][idx] = y;
                planes[1][idx] = cb;
                planes[2][idx] = cr;
            }
            (planes, ScanKind::Ycbcr)
        }
        ColorType::Cmyk => {
            let mut planes = vec![
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
            ];
            for (idx, px) in data.as_chunks::<4>().0.iter().enumerate() {
                for (plane, &value) in planes.iter_mut().zip(px.iter()) {
                    plane[idx] = 255 - value;
                }
            }
            (planes, ScanKind::Cmyk)
        }
        ColorType::CmykAsYcck => {
            let mut planes = vec![
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
                zeroed_plane(pixels)?,
            ];
            for (idx, px) in data.as_chunks::<4>().0.iter().enumerate() {
                let (y, cb, cr) = rgb_to_ycbcr(px[0], px[1], px[2]);
                planes[0][idx] = y;
                planes[1][idx] = cb;
                planes[2][idx] = cr;
                planes[3][idx] = 255 - px[3];
            }
            (planes, ScanKind::Ycck)
        }
    };
    Ok(planes)
}

#[cfg(test)]
mod tests {
    use super::{
        AC_CHROMA_SYMBOLS, AC_LUMA_SYMBOLS, ColorType, Encoder, Error, ImageBuffer, JpegColorType,
        PASS_SCALE, QUANT_LUMA_BASE, SamplingFactor, category, fdct_1d, quantize_block,
        scaled_quant_table,
    };

    fn encode_rgb(
        pixels: &[u8],
        width: u16,
        height: u16,
        quality: u8,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut out = Vec::new();
        Encoder::new(&mut out, quality).encode(pixels, width, height, ColorType::Rgb)?;
        Ok(out)
    }

    fn gradient(width: usize, height: usize, bpp: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(width * height * bpp);
        for i in 0..width * height {
            let v = u8::try_from((i * 37 + 11) % 256).unwrap_or(0);
            data.push(v);
            if bpp >= 2 {
                data.push(u8::try_from((i * 91 + 7) % 256).unwrap_or(0));
            }
            if bpp >= 3 {
                data.push(u8::try_from((i * 53 + 200) % 256).unwrap_or(0));
            }
            if bpp == 4 {
                data.push(255);
            }
        }
        data
    }

    #[test]
    fn marker_structure_and_dimensions() -> Result<(), Box<dyn std::error::Error>> {
        let pixels = gradient(17, 9, 3);
        let out = encode_rgb(&pixels, 17, 9, 90)?;
        assert_eq!(&out[..2], &[0xff, 0xd8]);
        assert_eq!(&out[out.len() - 2..], &[0xff, 0xd9]);
        assert!(out.windows(2).any(|w| w == [0xff, 0xdb]), "missing DQT");
        assert!(out.windows(2).any(|w| w == [0xff, 0xc4]), "missing DHT");
        assert!(out.windows(2).any(|w| w == [0xff, 0xda]), "missing SOS");
        let sof = out
            .windows(2)
            .position(|w| w == [0xff, 0xc0])
            .ok_or("missing SOF0")?;
        // SOF0 payload: len(2) precision(1) height(2) width(2) components(1)
        assert_eq!(out[sof + 4], 8);
        assert_eq!(u16::from_be_bytes([out[sof + 5], out[sof + 6]]), 9);
        assert_eq!(u16::from_be_bytes([out[sof + 7], out[sof + 8]]), 17);
        Ok(())
    }

    #[test]
    fn fdct_1d_matches_float_dct() {
        let mut input = [0_i64; 8];
        for (n, slot) in input.iter_mut().enumerate() {
            *slot = i64::from(u8::try_from((n * 37 + 19) % 256).unwrap_or(0)) * PASS_SCALE
                - 128 * PASS_SCALE;
        }
        let got = fdct_1d(input);
        let scale = f64::from(i32::try_from(PASS_SCALE).unwrap_or_default());
        for (k, &value) in got.iter().enumerate() {
            let mut expect = 0_f64;
            let k_f64 = f64::from(u32::try_from(k).unwrap_or_default());
            for (n, &x) in input.iter().enumerate() {
                let n_f64 = f64::from(u32::try_from(n).unwrap_or_default());
                let angle = std::f64::consts::PI * (2.0 * n_f64 + 1.0) * k_f64 / 16.0;
                let x_f64 = f64::from(i32::try_from(x).unwrap_or_default());
                expect += (x_f64 / scale) * angle.cos();
            }
            let value_f64 = f64::from(i32::try_from(value).unwrap_or_default());
            let err = ((value_f64 / scale) - expect).abs();
            assert!(err < 0.5, "k={k} err={err}");
        }
    }

    #[test]
    fn q100_solid_block_dc_is_exact() {
        let plane = vec![200_u8; 64];
        let quant = scaled_quant_table(&QUANT_LUMA_BASE, 100);
        let coeffs = quantize_block(&plane, 8, 8, 0, 0, &quant);
        assert_eq!(coeffs[0], 576);
        assert!(
            coeffs[1..].iter().all(|&c| c == 0),
            "AC must vanish: {coeffs:?}"
        );
    }

    #[test]
    fn truncation_and_empty_inputs_error() {
        let mut out = Vec::new();
        let enc = Encoder::new(&mut out, 85);
        let empty = enc.encode(&[], 8, 8, ColorType::Rgb);
        assert!(
            matches!(empty, Err(Error::InvalidBufferLength)),
            "empty: {empty:?}"
        );
        let short = enc.encode(&[1, 2, 3], 8, 8, ColorType::Rgb);
        assert!(
            matches!(short, Err(Error::InvalidBufferLength)),
            "short: {short:?}"
        );
        let zero = enc.encode(&[], 0, 8, ColorType::Rgb);
        assert!(
            matches!(zero, Err(Error::InvalidDimensions)),
            "zero: {zero:?}"
        );
        assert_eq!(category(0), 0);
        assert_eq!(category(1), 1);
        assert_eq!(category(-1), 1);
        assert_eq!(category(255), 8);
        assert_eq!(category(-256), 9);
    }

    #[test]
    fn standard_ac_tables_cover_every_symbol_once() {
        for symbols in [AC_LUMA_SYMBOLS, AC_CHROMA_SYMBOLS] {
            let mut sorted = symbols.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 162);
            assert!(sorted.contains(&0x00), "EOB missing");
            assert!(sorted.contains(&0xf0), "ZRL missing");
            for run in 0_u8..=15 {
                for size in 1_u8..=10 {
                    assert!(
                        sorted.contains(&(run << 4 | size)),
                        "missing {run:x}{size:x}"
                    );
                }
            }
        }
    }

    struct Planar {
        width: u16,
        height: u16,
        planes: [Vec<u8>; 3],
    }

    impl ImageBuffer for &Planar {
        fn get_jpeg_color_type(&self) -> JpegColorType {
            JpegColorType::Ycbcr
        }
        fn width(&self) -> u16 {
            self.width
        }
        fn height(&self) -> u16 {
            self.height
        }
        fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
            let w = usize::from(self.width);
            let row = usize::from(y);
            for (idx, plane) in self.planes.iter().enumerate() {
                buffers[idx].extend_from_slice(&plane[row * w..row * w + w]);
            }
        }
    }

    #[test]
    fn encode_image_planar_and_all_sampling_factors() -> Result<(), Box<dyn std::error::Error>> {
        let (w, h) = (23_u16, 11_u16);
        let npix = usize::from(w) * usize::from(h);
        let bpp_pixels = gradient(usize::from(w), usize::from(h), 3);
        let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (idx, px) in bpp_pixels.as_chunks::<3>().0.iter().enumerate() {
            let _ = idx;
            planes[0].push(px[0]);
            planes[1].push(px[1]);
            planes[2].push(px[2]);
        }
        let src = Planar {
            width: w,
            height: h,
            planes,
        };
        let mut out = Vec::new();
        let enc = Encoder::new(&mut out, 85);
        enc.encode_image(&src)?;
        assert_eq!(&out[..2], &[0xff, 0xd8]);
        assert_eq!(npix, usize::from(w) * usize::from(h));

        let pixels = gradient(16, 16, 3);
        for factor in [
            SamplingFactor::F_1_1,
            SamplingFactor::F_2_1,
            SamplingFactor::F_1_2,
            SamplingFactor::F_2_2,
            SamplingFactor::R_4_4_4,
            SamplingFactor::R_4_2_2,
            SamplingFactor::R_4_2_0,
            SamplingFactor::R_4_1_1,
        ] {
            let mut buf = Vec::new();
            let mut e = Encoder::new(&mut buf, 80);
            e.set_sampling_factor(factor);
            e.encode(&pixels, 16, 16, ColorType::Rgb)?;
            assert_eq!(&buf[buf.len() - 2..], &[0xff, 0xd9], "{factor:?}");
        }
        Ok(())
    }

    #[test]
    fn optimized_huffman_restart_and_adobe_markers() -> Result<(), Box<dyn std::error::Error>> {
        let pixels = gradient(32, 24, 3);
        let mut out = Vec::new();
        {
            let mut enc = Encoder::new(&mut out, 85);
            enc.set_sampling_factor(SamplingFactor::F_2_2);
            enc.set_optimized_huffman_tables(true);
            enc.set_restart_interval(2);
            enc.encode(&pixels, 32, 24, ColorType::Rgb)?;
        }
        assert!(out.windows(2).any(|w| w == [0xff, 0xdd]), "missing DRI");
        let sos = out
            .windows(2)
            .position(|w| w == [0xff, 0xda])
            .ok_or("missing SOS")?;
        assert!(
            out[sos..]
                .windows(2)
                .any(|w| w == [0xff, 0xd0] || w == [0xff, 0xd1]),
            "missing RST in scan"
        );

        let cmyk = gradient(16, 16, 4);
        let mut cout = Vec::new();
        Encoder::new(&mut cout, 90).encode(&cmyk, 16, 16, ColorType::CmykAsYcck)?;
        let app14 = cout
            .windows(2)
            .position(|w| w == [0xff, 0xee])
            .ok_or("missing APP14")?;
        assert_eq!(&cout[app14 + 4..app14 + 9], b"Adobe");
        assert_eq!(cout[app14 + 15], 2);
        Ok(())
    }

    #[test]
    fn optimized_table_avoids_all_ones_code() {
        let mut freq = [0_u64; 256];
        freq[0] = 100;
        let standard = super::standard_tables();
        let table = super::optimized_table(&freq, &standard.ac[0]);
        // EOB keeps the 1-bit code 0; the dummy symbol must not take the
        // all-ones 1-bit code 1, so it is lengthened to 2 bits (code 10).
        assert_eq!(table.lens[0], 1);
        assert_eq!(table.codes[0], 0);
        assert_eq!(table.lens[1], 2);
        assert_eq!(table.codes[1], 0b10);
    }

    #[test]
    fn ycck_sampling_override_reaches_sof0() -> Result<(), Box<dyn std::error::Error>> {
        let pixels = gradient(16, 16, 4);
        let mut out = Vec::new();
        let mut enc = Encoder::new(&mut out, 80);
        enc.set_sampling_factor(SamplingFactor::F_2_2);
        enc.encode(&pixels, 16, 16, ColorType::CmykAsYcck)?;
        let sof = out
            .windows(2)
            .position(|w| w == [0xff, 0xc0])
            .ok_or("missing SOF0")?;
        assert_eq!(out[sof + 9], 4);
        let sampling = |i: usize| out[sof + 11 + i * 3];
        assert_eq!(sampling(0), 0x22, "Y follows the override");
        assert_eq!(sampling(1), 0x11, "Cb stays 1x1");
        assert_eq!(sampling(2), 0x11, "Cr stays 1x1");
        assert_eq!(sampling(3), 0x22, "K follows the override");

        let mut cmyk = Vec::new();
        let mut enc = Encoder::new(&mut cmyk, 80);
        enc.set_sampling_factor(SamplingFactor::F_2_2);
        enc.encode(&pixels, 16, 16, ColorType::Cmyk)?;
        let sof = cmyk
            .windows(2)
            .position(|w| w == [0xff, 0xc0])
            .ok_or("missing SOF0")?;
        for i in 0..4 {
            assert_eq!(cmyk[sof + 11 + i * 3], 0x11, "CMYK stays 1x1");
        }
        Ok(())
    }

    #[test]
    fn cmyk_and_ycck_use_the_adobe_sample_convention() -> Result<(), super::Error> {
        let px = [11_u8, 7, 200, 30];
        let (planes, kind) = super::planes_from_interleaved(&px, 1, 1, ColorType::Cmyk)?;
        assert_eq!(kind, super::ScanKind::Cmyk);
        for (plane, &value) in planes.iter().zip(px.iter()) {
            assert_eq!(plane, &[255 - value]);
        }
        let (planes, kind) = super::planes_from_interleaved(&px, 1, 1, ColorType::CmykAsYcck)?;
        assert_eq!(kind, super::ScanKind::Ycck);
        let (y, cb, cr) = super::rgb_to_ycbcr(px[0], px[1], px[2]);
        assert_eq!(&planes[0], &[y]);
        assert_eq!(&planes[1], &[cb]);
        assert_eq!(&planes[2], &[cr]);
        assert_eq!(&planes[3], &[255 - px[3]]);
        Ok(())
    }

    #[test]
    fn luma_and_rgba_encode() -> Result<(), Box<dyn std::error::Error>> {
        let luma = gradient(19, 13, 1);
        let mut buf = Vec::new();
        Encoder::new(&mut buf, 75).encode(&luma, 19, 13, ColorType::Luma)?;
        assert_eq!(&buf[..2], &[0xff, 0xd8]);
        let rgba = gradient(9, 9, 4);
        let mut buf2 = Vec::new();
        Encoder::new(&mut buf2, 75).encode(&rgba, 9, 9, ColorType::Rgba)?;
        assert_eq!(&buf2[buf2.len() - 2..], &[0xff, 0xd9]);
        Ok(())
    }
}
