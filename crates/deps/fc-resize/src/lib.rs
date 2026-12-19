//! In-tree image resizing, written from scratch on standard separable
//! resampling theory.
//!
//! [`Resizer`] performs nearest-neighbour or convolution resizing between
//! tight packed buffers described by [`images::ImageRef`] and [`images::Image`].
//! Convolution is separable: a vertical pass followed by a horizontal pass,
//! with per-axis coefficient tables quantized to `i32` fixed point (scale
//! `1 << 20`, weights summing to exactly `1048576`). Inner loops accumulate in
//! integers only (`i32` for 8-bit samples, `i64` for 16-bit) and clamp after
//! each pass, and a single generic pass implementation serves every pixel
//! type through a private sample trait dispatched with a const-generic
//! channel count.
//!
//! The resizer retains exactly two scratch buffers (`alpha_buffer` and
//! `convolution_buffer`), grown with plain amortized `Vec::resize` and
//! released by [`Resizer::reset_internal_buffers`]. No `unsafe` anywhere.

#![forbid(unsafe_code)]

use std::fmt;

/// Fractional bits of the fixed-point convolution weights.
///
/// 20 bits keeps a weight for a 1-in-1M downscale representable (131072 equal
/// taps still get an exact weight of 8), while the largest possible `i32`
/// accumulator for 8-bit samples stays far below `i32::MAX`.
const QUANT_SHIFT: u32 = 20;

/// Fixed-point scale for quantized convolution weights.
const QUANT: i64 = 1 << QUANT_SHIFT;

/// A packed pixel layout in a tight byte buffer.
///
/// `U16` samples are stored little-endian in the byte buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelType {
    /// One 8-bit channel.
    U8,
    /// Two 8-bit channels (last is alpha).
    U8x2,
    /// Three 8-bit channels.
    U8x3,
    /// Four 8-bit channels (last is alpha).
    U8x4,
    /// One 16-bit little-endian channel.
    U16,
    /// Two 16-bit little-endian channels (last is alpha).
    U16x2,
    /// Three 16-bit little-endian channels.
    U16x3,
    /// Four 16-bit little-endian channels (last is alpha).
    U16x4,
}

impl PixelType {
    /// Bytes occupied by one pixel.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U8x2 | Self::U16 => 2,
            Self::U8x3 => 3,
            Self::U8x4 | Self::U16x2 => 4,
            Self::U16x3 => 6,
            Self::U16x4 => 8,
        }
    }
}

/// A convolution kernel used by [`ResizeAlg::Convolution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    /// Nearest neighbour (handled without convolution tables).
    Nearest,
    /// Box filter (support 0.5).
    Box,
    /// Bilinear / triangle filter (support 1).
    Bilinear,
    /// Hamming windowed sinc (support 1).
    Hamming,
    /// Catmull-Rom bicubic, B=0, C=0.5 (support 2).
    CatmullRom,
    /// Mitchell bicubic, B=1/3, C=1/3 (support 2).
    Mitchell,
    /// Lanczos with three lobes (support 3).
    Lanczos3,
}

impl FilterType {
    /// Kernel radius in kernel units.
    const fn support(self) -> f64 {
        match self {
            Self::Nearest | Self::Box => 0.5,
            Self::Bilinear | Self::Hamming => 1.0,
            Self::CatmullRom | Self::Mitchell => 2.0,
            Self::Lanczos3 => 3.0,
        }
    }
}

/// The resize algorithm selected in [`ResizeOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeAlg {
    /// Nearest neighbour.
    Nearest,
    /// Separable convolution with the given kernel.
    Convolution(FilterType),
}

/// Options for one [`Resizer::resize`] call.
///
/// The default is `Convolution(Lanczos3)` with `use_alpha = false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizeOptions {
    alg: ResizeAlg,
    use_alpha: bool,
}

impl Default for ResizeOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ResizeOptions {
    /// Creates options with the default algorithm and alpha handling.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            alg: ResizeAlg::Convolution(FilterType::Lanczos3),
            use_alpha: false,
        }
    }

    /// Selects the resize algorithm (consuming builder).
    #[must_use]
    pub const fn resize_alg(self, alg: ResizeAlg) -> Self {
        Self {
            alg,
            use_alpha: self.use_alpha,
        }
    }

    /// Selects premultiplied-alpha convolution (consuming builder).
    #[must_use]
    pub const fn use_alpha(self, use_alpha: bool) -> Self {
        Self {
            alg: self.alg,
            use_alpha,
        }
    }

    /// Returns the selected resize algorithm.
    #[must_use]
    pub const fn alg(&self) -> ResizeAlg {
        self.alg
    }

    /// Returns whether premultiplied-alpha convolution was requested.
    #[must_use]
    pub const fn uses_alpha(&self) -> bool {
        self.use_alpha
    }
}

/// Failures raised while validating or executing a resize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeError {
    /// A width or height was zero.
    ZeroDimension {
        /// The offending width.
        width: u32,
        /// The offending height.
        height: u32,
    },
    /// A buffer was shorter than its declared geometry requires.
    BufferTooSmall {
        /// Minimum required bytes.
        expected: usize,
        /// Bytes actually supplied.
        actual: usize,
    },
    /// Source and destination pixel types differ.
    PixelTypeMismatch {
        /// Source pixel type.
        source: PixelType,
        /// Destination pixel type.
        destination: PixelType,
    },
    /// A declared geometry overflows `usize`.
    DimensionOverflow {
        /// The offending width.
        width: u32,
        /// The offending height.
        height: u32,
    },
}

impl fmt::Display for ResizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { width, height } => {
                write!(
                    f,
                    "resize dimensions must be non-zero, got {width}x{height}"
                )
            }
            Self::BufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "buffer is too small: expected at least {expected} bytes, got {actual}"
                )
            }
            Self::PixelTypeMismatch {
                source,
                destination,
            } => write!(
                f,
                "source and destination pixel types differ: {source:?} vs {destination:?}"
            ),
            Self::DimensionOverflow { width, height } => {
                write!(f, "resize dimensions {width}x{height} overflow usize")
            }
        }
    }
}

impl std::error::Error for ResizeError {}

/// Computes `width * height * pixel_type.size()` with zero/overflow checks.
fn checked_image_bytes(
    width: u32,
    height: u32,
    pixel_type: PixelType,
) -> Result<usize, ResizeError> {
    if width == 0 || height == 0 {
        return Err(ResizeError::ZeroDimension { width, height });
    }
    let overflow = || ResizeError::DimensionOverflow { width, height };
    let w = usize::try_from(width).map_err(|_| overflow())?;
    let h = usize::try_from(height).map_err(|_| overflow())?;
    w.checked_mul(h)
        .and_then(|pixels| pixels.checked_mul(pixel_type.size()))
        .ok_or_else(overflow)
}

/// Tight-buffer image views validated once at construction.
pub mod images {
    use super::{PixelType, ResizeError, checked_image_bytes};

    /// A read-only tight packed image.
    #[derive(Debug, Clone, Copy)]
    pub struct ImageRef<'a> {
        width: u32,
        height: u32,
        buffer: &'a [u8],
        pixel_type: PixelType,
    }

    impl<'a> ImageRef<'a> {
        /// Creates a view whose buffer must cover `width * height` pixels.
        ///
        /// # Errors
        ///
        /// Returns [`ResizeError::ZeroDimension`] for a zero axis,
        /// [`ResizeError::DimensionOverflow`] when the byte count overflows
        /// `usize`, or [`ResizeError::BufferTooSmall`] when the buffer is
        /// shorter than the declared geometry requires.
        pub fn new(
            width: u32,
            height: u32,
            buffer: &'a [u8],
            pixel_type: PixelType,
        ) -> Result<Self, ResizeError> {
            let expected = checked_image_bytes(width, height, pixel_type)?;
            if buffer.len() < expected {
                return Err(ResizeError::BufferTooSmall {
                    expected,
                    actual: buffer.len(),
                });
            }
            Ok(Self {
                width,
                height,
                buffer,
                pixel_type,
            })
        }

        /// Image width in pixels.
        #[must_use]
        pub const fn width(&self) -> u32 {
            self.width
        }

        /// Image height in pixels.
        #[must_use]
        pub const fn height(&self) -> u32 {
            self.height
        }

        /// Packed pixel layout.
        #[must_use]
        pub const fn pixel_type(&self) -> PixelType {
            self.pixel_type
        }

        /// The underlying tight buffer (at least the declared geometry).
        #[must_use]
        pub const fn buffer(&self) -> &'a [u8] {
            self.buffer
        }
    }

    /// A writable tight packed image.
    #[derive(Debug)]
    pub struct Image<'a> {
        width: u32,
        height: u32,
        buffer: &'a mut [u8],
        pixel_type: PixelType,
    }

    impl<'a> Image<'a> {
        /// Creates a view whose buffer must cover `width * height` pixels.
        ///
        /// # Errors
        ///
        /// Returns the same errors as [`ImageRef::new`].
        pub fn from_slice_u8(
            width: u32,
            height: u32,
            buffer: &'a mut [u8],
            pixel_type: PixelType,
        ) -> Result<Self, ResizeError> {
            let expected = checked_image_bytes(width, height, pixel_type)?;
            if buffer.len() < expected {
                return Err(ResizeError::BufferTooSmall {
                    expected,
                    actual: buffer.len(),
                });
            }
            Ok(Self {
                width,
                height,
                buffer,
                pixel_type,
            })
        }

        /// Image width in pixels.
        #[must_use]
        pub const fn width(&self) -> u32 {
            self.width
        }

        /// Image height in pixels.
        #[must_use]
        pub const fn height(&self) -> u32 {
            self.height
        }

        /// Packed pixel layout.
        #[must_use]
        pub const fn pixel_type(&self) -> PixelType {
            self.pixel_type
        }

        /// The underlying tight buffer (at least the declared geometry).
        #[must_use]
        pub const fn buffer(&self) -> &[u8] {
            self.buffer
        }

        /// Mutable access to the underlying tight buffer.
        #[must_use]
        pub const fn buffer_mut(&mut self) -> &mut [u8] {
            self.buffer
        }
    }
}

/// One axis' flat coefficient table. For output `i` the taps are the
/// contiguous source indices starting at `source_starts[i]`, `count` of them
/// where `count = starts[i + 1] - starts[i]`, with matching quantized
/// `weights[starts[i]..starts[i + 1]]`. `starts` carries a trailing sentinel
/// equal to `weights.len()`.
#[derive(Debug)]
struct CoefficientTable {
    starts: Vec<u32>,
    source_starts: Vec<u32>,
    weights: Vec<i32>,
}

impl CoefficientTable {
    /// `(source start, weights start, weights end)` for one output index.
    fn range(&self, output: usize) -> (usize, usize, usize) {
        let source_start = usize::try_from(self.source_starts[output]).unwrap_or(usize::MAX);
        let weight_start = usize::try_from(self.starts[output]).unwrap_or(usize::MAX);
        let weight_end = usize::try_from(self.starts[output + 1]).unwrap_or(usize::MAX);
        (source_start, weight_start, weight_end)
    }
}

/// `sinc(x) = sin(pi x) / (pi x)`, with `sinc(0) = 1`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
    }
}

/// Mitchell-Netravali bicubic with shape parameters `b` and `c`.
///
/// `(b, c) = (0, 0.5)` is Catmull-Rom and `(1/3, 1/3)` is Mitchell. Both
/// pieces use the same `(b, c)` pair: using the Keys single-parameter form in
/// only one of them breaks partition of unity and flips the outer lobe.
fn bicubic(x: f64, b: f64, c: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (((12.0 - 9.0 * b - 6.0 * c) * ax + (-18.0 + 12.0 * b + 6.0 * c)) * ax * ax
            + (6.0 - 2.0 * b))
            / 6.0
    } else if ax < 2.0 {
        ((((-b - 6.0 * c) * ax + (6.0 * b + 30.0 * c)) * ax + (-12.0 * b - 48.0 * c)) * ax
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

/// Evaluates one kernel at `x` (in kernel units).
fn kernel(filter: FilterType, x: f64) -> f64 {
    match filter {
        FilterType::Nearest | FilterType::Box => {
            // Half-open window like the crate this replaces: the right
            // endpoint belongs to the window, the left one does not, so a
            // sample on a shared boundary is counted exactly once.
            if x > -0.5 && x <= 0.5 { 1.0 } else { 0.0 }
        }
        FilterType::Bilinear => (1.0 - x.abs()).max(0.0),
        FilterType::Hamming => {
            if x.abs() < 1.0 {
                sinc(x) * (0.54 + 0.46 * (std::f64::consts::PI * x).cos())
            } else {
                0.0
            }
        }
        FilterType::CatmullRom => bicubic(x, 0.0, 0.5),
        FilterType::Mitchell => bicubic(x, 1.0 / 3.0, 1.0 / 3.0),
        FilterType::Lanczos3 => {
            if x.abs() < 3.0 {
                sinc(x) * sinc(x / 3.0)
            } else {
                0.0
            }
        }
    }
}

/// Converts a float index/weight to an integer. Callers clamp float indices
/// to the axis range before converting, and Rust float-to-int casts saturate
/// for out-of-range values, so no truncation can occur on the paths taken.
#[allow(
    clippy::cast_possible_truncation,
    reason = "float indices are clamped to the u32 axis range and float casts saturate"
)]
fn f64_to_i64(value: f64) -> i64 {
    value as i64
}

/// Converts a normalized float weight to its `i32` fixed-point form; the
/// saturating float cast keeps pathological windows defined.
#[allow(
    clippy::cast_possible_truncation,
    reason = "normalized weights are bounded by construction and float casts saturate"
)]
fn f64_to_i32(value: f64) -> i32 {
    value as i32
}

/// Exact box membership for one source sample in one output window.
///
/// The offset `x` is inside when `-0.5 < x <= 0.5`. Comparing that in
/// `f64` is not reliable on shared window boundaries: rounding can make
/// both neighbouring windows accept the same sample. The comparison is
/// done in integers instead, with
/// `x = ((2*source + 1) * out - (2*output + 1) * in) / (2 * max(in, out))`.
fn box_weight(source: u32, output: u32, in_size: u32, out_size: u32) -> f64 {
    let numerator = i128::from(2 * u64::from(source) + 1) * i128::from(out_size)
        - i128::from(2 * u64::from(output) + 1) * i128::from(in_size);
    let span = i128::from(in_size.max(out_size));
    if numerator + span > 0 && numerator <= span {
        1.0
    } else {
        0.0
    }
}

/// Identity table: one full-weight tap per output.
fn identity_table(in_size: u32) -> CoefficientTable {
    let len = usize::try_from(in_size).unwrap_or(0);
    CoefficientTable {
        starts: (0..=in_size).collect(),
        source_starts: (0..in_size).collect(),
        weights: vec![i32::try_from(QUANT).unwrap_or(i32::MAX); len],
    }
}

/// Quantizes normalized taps to `i32` fixed point summing to exactly
/// [`QUANT`].
///
/// Rounding residuals are diffused into the next tap so per-tap error does
/// not accumulate on huge tap counts; the final residual is absorbed by the
/// largest-|weight| tap.
fn quantize_taps(taps: &[f64], sum: f64, weights: &mut Vec<i32>) {
    let weights_start = weights.len();
    let mut quantized_sum: i64 = 0;
    let mut largest: usize = 0;
    let mut largest_abs = -1.0_f64;
    let mut carried = 0.0_f64;
    for (position, weight) in taps.iter().enumerate() {
        let exact = (weight / sum).mul_add(f64::from(1_u32 << QUANT_SHIFT), carried);
        let rounded = exact.round();
        carried = exact - rounded;
        let quantized = f64_to_i32(rounded);
        weights.push(quantized);
        quantized_sum += i64::from(quantized);
        if weight.abs() > largest_abs {
            largest_abs = weight.abs();
            largest = position;
        }
    }
    let correction = QUANT - quantized_sum;
    if correction != 0 {
        let index = weights_start + largest;
        let fixed = i64::from(weights[index]) + correction;
        weights[index] = i32::try_from(fixed).unwrap_or(i32::MAX);
    }
}

/// Builds the flat fixed-point table for one axis.
///
/// Weights are computed in `f64` into one reused transient scratch vector
/// (dropped when this function returns, before any pass runs), zero edge
/// taps are trimmed, the remaining taps are normalized to sum 1, quantized
/// with scale `1 << 20`, and the largest-|weight| tap absorbs the rounding
/// residual so the quantized weights sum to exactly `QUANT`.
fn build_coefficient_table(
    in_size: u32,
    out_size: u32,
    filter: FilterType,
) -> Result<CoefficientTable, ResizeError> {
    let overflow = || ResizeError::DimensionOverflow {
        width: in_size,
        height: out_size,
    };
    let out_len = usize::try_from(out_size).unwrap_or(0);
    let mut starts: Vec<u32> = Vec::with_capacity(out_len.saturating_add(1));
    let mut source_starts: Vec<u32> = Vec::with_capacity(out_len);
    let mut weights: Vec<i32> = Vec::new();
    if in_size == out_size {
        return Ok(identity_table(in_size));
    }
    let in_f = f64::from(in_size);
    let out_f = f64::from(out_size);
    let scale = in_f / out_f;
    let stretch = scale.max(1.0);
    let radius = filter.support() * stretch;
    let in_i64 = i64::from(in_size);
    let is_box = matches!(filter, FilterType::Box);
    let mut scratch: Vec<f64> = Vec::new();
    for output in 0..out_size {
        let center = (f64::from(output) + 0.5) * scale - 0.5;
        let mut first = f64_to_i64((center + 0.5 - radius).floor());
        let mut last = f64_to_i64((center + 0.5 + radius).ceil());
        first = first.clamp(0, in_i64);
        last = last.clamp(0, in_i64);
        if is_box {
            // Widen by one on each side so exact integer membership never
            // loses a tap to `f64` rounding; zero taps are trimmed below.
            first = (first - 1).max(0);
            last = (last + 1).min(in_i64);
        }
        if first >= last {
            let nearest = f64_to_i64(center.round().clamp(0.0, in_f - 1.0));
            first = nearest;
            last = nearest + 1;
        }
        scratch.clear();
        for source in first..last {
            let source_u32 = u32::try_from(source).unwrap_or(0);
            let weight = if is_box {
                box_weight(source_u32, output, in_size, out_size)
            } else {
                kernel(filter, (f64::from(source_u32) - center) / stretch)
            };
            scratch.push(weight);
        }
        // Trim zero-weight edge taps; interior zeros stay inside the
        // contiguous tap range at (quantized) weight zero.
        let first_nonzero = scratch.iter().position(|w| *w != 0.0);
        let last_nonzero = scratch.iter().rposition(|w| *w != 0.0);
        let (tap_start, taps): (i64, &[f64]) = match (first_nonzero, last_nonzero) {
            (Some(lo), Some(hi)) => (first + i64::try_from(lo).unwrap_or(0), &scratch[lo..=hi]),
            _ => (first, &[]),
        };
        let sum: f64 = taps.iter().sum();
        let start_u32 = u32::try_from(tap_start).map_err(|_| overflow())?;
        let weights_offset = u32::try_from(weights.len()).map_err(|_| overflow())?;
        starts.push(weights_offset);
        source_starts.push(start_u32);
        if taps.is_empty() || sum.abs() < 1e-12 {
            // Degenerate window (weights cancel or vanish): fall back to the
            // single nearest source sample at full weight.
            let nearest = f64_to_i64(center.round().clamp(0.0, in_f - 1.0));
            let nearest_u32 = u32::try_from(nearest).map_err(|_| overflow())?;
            if let Some(slot) = source_starts.last_mut() {
                *slot = nearest_u32;
            }
            weights.push(i32::try_from(QUANT).unwrap_or(i32::MAX));
            continue;
        }
        quantize_taps(taps, sum, &mut weights);
    }
    let total = u32::try_from(weights.len()).map_err(|_| overflow())?;
    starts.push(total);
    Ok(CoefficientTable {
        starts,
        source_starts,
        weights,
    })
}

/// Private sample trait behind the single generic pass implementation:
/// `U8Sample` accumulates in `i32`, `U16Sample` in `i64`, both rounding by
/// `+1 << (QUANT_SHIFT - 1)` before the `>> QUANT_SHIFT` shift and clamping
/// to the sample range.
trait Sample: Copy {
    /// Bytes per sample in the tight buffer.
    const BYTES: usize;
    /// Maximum sample value (255 or 65535).
    const MAX: i64;
    /// The sample type stored in the buffer.
    type Value: Copy;
    /// The integer accumulator type.
    type Acc: Copy;
    /// Loads one little-endian sample at a byte offset.
    fn load(buffer: &[u8], offset: usize) -> Self::Value;
    /// Stores one little-endian sample at a byte offset.
    fn store(buffer: &mut [u8], offset: usize, value: Self::Value);
    /// Widens a sample to `i64` for alpha arithmetic.
    fn value_to_i64(value: Self::Value) -> i64;
    /// Converts a clamped `i64` back to a sample.
    fn value_from_i64(value: i64) -> Self::Value;
    /// Zero accumulator.
    fn zero_acc() -> Self::Acc;
    /// Adds `value * weight` (fixed point, scale `1 << 20`) to `acc`.
    fn add_weighted(acc: Self::Acc, value: Self::Value, weight: i32) -> Self::Acc;
    /// Rounds (`+1 << (QUANT_SHIFT - 1)`), shifts (`>> QUANT_SHIFT`), and
    /// clamps an accumulator.
    fn finish(acc: Self::Acc) -> Self::Value;
}

/// 8-bit sample behaviour (`i32` accumulator).
#[derive(Debug, Clone, Copy)]
struct U8Sample;

impl Sample for U8Sample {
    const BYTES: usize = 1;
    const MAX: i64 = 255;
    type Value = u8;
    type Acc = i32;

    fn load(buffer: &[u8], offset: usize) -> u8 {
        buffer[offset]
    }

    fn store(buffer: &mut [u8], offset: usize, value: u8) {
        buffer[offset] = value;
    }

    fn value_to_i64(value: u8) -> i64 {
        i64::from(value)
    }

    fn value_from_i64(value: i64) -> u8 {
        u8::try_from(value.clamp(0, Self::MAX)).unwrap_or(0)
    }

    fn zero_acc() -> i32 {
        0
    }

    fn add_weighted(acc: i32, value: u8, weight: i32) -> i32 {
        acc + i32::from(value) * weight
    }

    fn finish(acc: i32) -> u8 {
        let shifted = (acc + (1 << (QUANT_SHIFT - 1))) >> QUANT_SHIFT;
        Self::value_from_i64(i64::from(shifted))
    }
}

/// 16-bit sample behaviour (`i64` accumulator, little-endian storage).
#[derive(Debug, Clone, Copy)]
struct U16Sample;

impl Sample for U16Sample {
    const BYTES: usize = 2;
    const MAX: i64 = 65535;
    type Value = u16;
    type Acc = i64;

    fn load(buffer: &[u8], offset: usize) -> u16 {
        u16::from_le_bytes([buffer[offset], buffer[offset + 1]])
    }

    fn store(buffer: &mut [u8], offset: usize, value: u16) {
        buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn value_to_i64(value: u16) -> i64 {
        i64::from(value)
    }

    fn value_from_i64(value: i64) -> u16 {
        u16::try_from(value.clamp(0, Self::MAX)).unwrap_or(u16::MAX)
    }

    fn zero_acc() -> i64 {
        0
    }

    fn add_weighted(acc: i64, value: u16, weight: i32) -> i64 {
        acc + i64::from(value) * i64::from(weight)
    }

    fn finish(acc: i64) -> u16 {
        let shifted = (acc + (1 << (QUANT_SHIFT - 1))) >> QUANT_SHIFT;
        Self::value_from_i64(shifted)
    }
}

/// Premultiplies colour channels by the last (alpha) channel:
/// `(c * a + max / 2) / max`, all integer.
fn premultiply<S: Sample, const CHANNELS: usize>(src: &[u8], dst: &mut [u8]) {
    let stride = CHANNELS * S::BYTES;
    let alpha_offset = (CHANNELS - 1) * S::BYTES;
    for (src_pixel, dst_pixel) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(stride)) {
        let alpha = S::value_to_i64(S::load(src_pixel, alpha_offset));
        for channel in 0..CHANNELS - 1 {
            let offset = channel * S::BYTES;
            let colour = S::value_to_i64(S::load(src_pixel, offset));
            let premultiplied = (colour * alpha + S::MAX / 2) / S::MAX;
            S::store(dst_pixel, offset, S::value_from_i64(premultiplied));
        }
        S::store(dst_pixel, alpha_offset, S::value_from_i64(alpha));
    }
}

/// Undoes [`premultiply`] in place: alpha 0 zeroes the colour, otherwise
/// `(p * max + a / 2) / a` clamped to the sample range.
fn unpremultiply<S: Sample, const CHANNELS: usize>(buffer: &mut [u8]) {
    let stride = CHANNELS * S::BYTES;
    let alpha_offset = (CHANNELS - 1) * S::BYTES;
    for pixel in buffer.chunks_exact_mut(stride) {
        let alpha = S::value_to_i64(S::load(pixel, alpha_offset));
        for channel in 0..CHANNELS - 1 {
            let offset = channel * S::BYTES;
            let restored = if alpha == 0 {
                0
            } else {
                let premultiplied = S::value_to_i64(S::load(pixel, offset));
                (premultiplied * S::MAX + alpha / 2) / alpha
            };
            S::store(pixel, offset, S::value_from_i64(restored));
        }
    }
}

/// Generic vertical convolution pass (`src_width` is unchanged by the pass).
fn pass_vertical<S: Sample, const CHANNELS: usize>(
    src: &[u8],
    src_width: usize,
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    table: &CoefficientTable,
) {
    let stride = CHANNELS * S::BYTES;
    for dst_y in 0..dst_height {
        let (source_start, weights_start, weights_end) = table.range(dst_y);
        for x in 0..src_width {
            let mut acc = [S::zero_acc(); CHANNELS];
            for (tap_offset, weight_ref) in
                table.weights[weights_start..weights_end].iter().enumerate()
            {
                let tap = source_start + tap_offset;
                let src_offset = (tap * src_width + x) * stride;
                let weight = *weight_ref;
                for (channel, slot) in acc.iter_mut().enumerate() {
                    let sample = S::load(src, src_offset + channel * S::BYTES);
                    *slot = S::add_weighted(*slot, sample, weight);
                }
            }
            let dst_offset = (dst_y * dst_width + x) * stride;
            for (channel, value) in acc.iter().enumerate() {
                S::store(dst, dst_offset + channel * S::BYTES, S::finish(*value));
            }
        }
    }
}

/// Generic horizontal convolution pass (`src_height` rows are unchanged).
fn pass_horizontal<S: Sample, const CHANNELS: usize>(
    src: &[u8],
    src_width: usize,
    src_height: usize,
    dst: &mut [u8],
    dst_width: usize,
    table: &CoefficientTable,
) {
    let stride = CHANNELS * S::BYTES;
    for y in 0..src_height {
        for dst_x in 0..dst_width {
            let (source_start, weights_start, weights_end) = table.range(dst_x);
            let mut acc = [S::zero_acc(); CHANNELS];
            for (tap_offset, weight_ref) in
                table.weights[weights_start..weights_end].iter().enumerate()
            {
                let tap = source_start + tap_offset;
                let src_offset = (y * src_width + tap) * stride;
                let weight = *weight_ref;
                for (channel, slot) in acc.iter_mut().enumerate() {
                    let sample = S::load(src, src_offset + channel * S::BYTES);
                    *slot = S::add_weighted(*slot, sample, weight);
                }
            }
            let dst_offset = (y * dst_width + dst_x) * stride;
            for (channel, value) in acc.iter().enumerate() {
                S::store(dst, dst_offset + channel * S::BYTES, S::finish(*value));
            }
        }
    }
}

/// Source and destination geometry for one convolution resize.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

/// Generic convolution driver: premultiplies alpha when requested, runs the
/// vertical pass first (through `convolution_buffer` only when both axes
/// change), then the horizontal pass, then unpremultiplies in place.
fn run_convolution<S: Sample, const CHANNELS: usize>(
    alpha_buffer: &mut Vec<u8>,
    convolution_buffer: &mut Vec<u8>,
    src: &[u8],
    dst: &mut [u8],
    geometry: Geometry,
    filter: FilterType,
    use_alpha: bool,
) -> Result<(), ResizeError> {
    let overflow = || ResizeError::DimensionOverflow {
        width: geometry.src_width,
        height: geometry.src_height,
    };
    let to_usize = |value: u32| usize::try_from(value).map_err(|_| overflow());
    let (sw, sh, dw, dh) = (
        to_usize(geometry.src_width)?,
        to_usize(geometry.src_height)?,
        to_usize(geometry.dst_width)?,
        to_usize(geometry.dst_height)?,
    );
    let stride = CHANNELS * S::BYTES;
    let src_bytes = sw
        .checked_mul(sh)
        .and_then(|pixels| pixels.checked_mul(stride))
        .ok_or_else(overflow)?;
    let dst_bytes = dw
        .checked_mul(dh)
        .and_then(|pixels| pixels.checked_mul(stride))
        .ok_or_else(overflow)?;
    let premultiply_alpha = use_alpha && (CHANNELS == 2 || CHANNELS == 4);
    let need_vertical = geometry.src_height != geometry.dst_height;
    let need_horizontal = geometry.src_width != geometry.dst_width;
    // Build the tables before growing the retained alpha buffer: a table
    // error must not leave capacity that the caller's budget never sees.
    let vertical_table = if need_vertical {
        Some(build_coefficient_table(
            geometry.src_height,
            geometry.dst_height,
            filter,
        )?)
    } else {
        None
    };
    let horizontal_table = if need_horizontal {
        Some(build_coefficient_table(
            geometry.src_width,
            geometry.dst_width,
            filter,
        )?)
    } else {
        None
    };
    if premultiply_alpha {
        alpha_buffer.resize(src_bytes, 0);
        premultiply::<S, CHANNELS>(&src[..src_bytes], &mut alpha_buffer[..src_bytes]);
    }
    let effective_src: &[u8] = if premultiply_alpha {
        &alpha_buffer[..src_bytes]
    } else {
        src
    };
    match (&vertical_table, &horizontal_table) {
        (Some(vertical), Some(horizontal)) => {
            let temp_bytes = sw
                .checked_mul(dh)
                .and_then(|pixels| pixels.checked_mul(stride))
                .ok_or_else(overflow)?;
            convolution_buffer.resize(temp_bytes, 0);
            pass_vertical::<S, CHANNELS>(effective_src, sw, convolution_buffer, sw, dh, vertical);
            pass_horizontal::<S, CHANNELS>(
                &convolution_buffer[..temp_bytes],
                sw,
                dh,
                dst,
                dw,
                horizontal,
            );
        }
        (Some(vertical), None) => {
            pass_vertical::<S, CHANNELS>(effective_src, sw, dst, dw, dh, vertical);
        }
        (None, Some(horizontal)) => {
            pass_horizontal::<S, CHANNELS>(effective_src, sw, sh, dst, dw, horizontal);
        }
        (None, None) => {
            dst[..dst_bytes].copy_from_slice(&effective_src[..dst_bytes]);
        }
    }
    if premultiply_alpha {
        unpremultiply::<S, CHANNELS>(&mut dst[..dst_bytes]);
    }
    Ok(())
}

/// Nearest-neighbour source index for one destination index:
/// `min(in - 1, ((2 * dst + 1) * in) / (2 * out))`, computed in `u128`.
fn nearest_index(dst: u32, in_size: u32, out_size: u32) -> usize {
    let index = ((2 * u128::from(dst) + 1) * u128::from(in_size)) / (2 * u128::from(out_size));
    let clamped = index.min(u128::from(in_size - 1));
    usize::try_from(clamped).unwrap_or(usize::MAX)
}

/// Copies whole pixels by nearest-neighbour indices on both axes.
fn nearest_copy(src: &[u8], dst: &mut [u8], geometry: Geometry, stride: usize) {
    let sw = usize::try_from(geometry.src_width).unwrap_or(0);
    let dw = usize::try_from(geometry.dst_width).unwrap_or(0);
    for dst_y in 0..geometry.dst_height {
        let src_y = nearest_index(dst_y, geometry.src_height, geometry.dst_height);
        for dst_x in 0..geometry.dst_width {
            let src_x = nearest_index(dst_x, geometry.src_width, geometry.dst_width);
            let src_offset = (src_y * sw + src_x) * stride;
            let dst_offset = (usize::try_from(dst_y).unwrap_or(0) * dw
                + usize::try_from(dst_x).unwrap_or(0))
                * stride;
            dst[dst_offset..dst_offset + stride]
                .copy_from_slice(&src[src_offset..src_offset + stride]);
        }
    }
}

/// A reusable resizer retaining exactly two scratch buffers.
///
/// `alpha_buffer` holds the premultiplied source when alpha-aware
/// convolution runs; `convolution_buffer` holds the intermediate image
/// between the vertical and horizontal passes when both axes change. Both
/// grow with plain amortized `Vec::resize` and stay retained across calls
/// until [`Resizer::reset_internal_buffers`] releases them.
#[derive(Debug, Default)]
pub struct Resizer {
    alpha_buffer: Vec<u8>,
    convolution_buffer: Vec<u8>,
}

impl Resizer {
    /// Creates an empty resizer with no retained scratch capacity.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Releases all retained scratch capacity (clear + shrink to fit).
    pub fn reset_internal_buffers(&mut self) {
        self.alpha_buffer.clear();
        self.alpha_buffer.shrink_to_fit();
        self.convolution_buffer.clear();
        self.convolution_buffer.shrink_to_fit();
    }

    /// Resizes `src` into `dst`.
    ///
    /// Identity resizes are a plain copy and touch no scratch buffer.
    /// `None` options mean `Convolution(Lanczos3)` without alpha handling.
    ///
    /// # Errors
    ///
    /// Returns [`ResizeError::PixelTypeMismatch`] when the pixel types
    /// differ, or a geometry error for impossible dimensions.
    pub fn resize(
        &mut self,
        src: &images::ImageRef<'_>,
        dst: &mut images::Image<'_>,
        options: Option<&ResizeOptions>,
    ) -> Result<(), ResizeError> {
        if src.pixel_type() != dst.pixel_type() {
            return Err(ResizeError::PixelTypeMismatch {
                source: src.pixel_type(),
                destination: dst.pixel_type(),
            });
        }
        let options = options.copied().unwrap_or_default();
        let geometry = Geometry {
            src_width: src.width(),
            src_height: src.height(),
            dst_width: dst.width(),
            dst_height: dst.height(),
        };
        if geometry.src_width == geometry.dst_width && geometry.src_height == geometry.dst_height {
            let bytes =
                checked_image_bytes(geometry.src_width, geometry.src_height, src.pixel_type())?;
            dst.buffer_mut()[..bytes].copy_from_slice(&src.buffer()[..bytes]);
            return Ok(());
        }
        match options.alg() {
            ResizeAlg::Nearest | ResizeAlg::Convolution(FilterType::Nearest) => {
                nearest_copy(
                    src.buffer(),
                    dst.buffer_mut(),
                    geometry,
                    src.pixel_type().size(),
                );
                Ok(())
            }
            ResizeAlg::Convolution(filter) => {
                self.resize_convolution(src, dst, geometry, filter, options.uses_alpha())
            }
        }
    }

    /// Dispatches on pixel type to the generic convolution driver.
    fn resize_convolution(
        &mut self,
        src: &images::ImageRef<'_>,
        dst: &mut images::Image<'_>,
        geometry: Geometry,
        filter: FilterType,
        use_alpha: bool,
    ) -> Result<(), ResizeError> {
        match src.pixel_type() {
            PixelType::U8 => run_convolution::<U8Sample, 1>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U8x2 => run_convolution::<U8Sample, 2>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U8x3 => run_convolution::<U8Sample, 3>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U8x4 => run_convolution::<U8Sample, 4>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U16 => run_convolution::<U16Sample, 1>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U16x2 => run_convolution::<U16Sample, 2>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U16x3 => run_convolution::<U16Sample, 3>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
            PixelType::U16x4 => run_convolution::<U16Sample, 4>(
                &mut self.alpha_buffer,
                &mut self.convolution_buffer,
                src.buffer(),
                dst.buffer_mut(),
                geometry,
                filter,
                use_alpha,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::images::{Image, ImageRef};
    use super::{FilterType, PixelType, ResizeAlg, ResizeError, ResizeOptions, Resizer, kernel};

    fn assert_send<T: Send>() {}

    /// Resizes `src` with a fresh resizer and returns the destination bytes.
    fn resize_bytes(
        src: &[u8],
        src_width: u32,
        src_height: u32,
        pixel_type: PixelType,
        dst_width: u32,
        dst_height: u32,
        options: ResizeOptions,
    ) -> Result<Vec<u8>, ResizeError> {
        let src_image = ImageRef::new(src_width, src_height, src, pixel_type)?;
        let dst_len = usize::try_from(dst_width).unwrap_or(0)
            * usize::try_from(dst_height).unwrap_or(0)
            * pixel_type.size();
        let mut dst = vec![0_u8; dst_len];
        let mut dst_image = Image::from_slice_u8(dst_width, dst_height, &mut dst, pixel_type)?;
        Resizer::new().resize(&src_image, &mut dst_image, Some(&options))?;
        Ok(dst)
    }

    fn convolution(filter: FilterType) -> ResizeAlg {
        ResizeAlg::Convolution(filter)
    }

    #[test]
    fn resizer_is_send() {
        assert_send::<Resizer>();
    }

    #[test]
    fn constant_image_stays_exact_under_every_filter() -> Result<(), ResizeError> {
        let pixel = [10_u8, 128, 250];
        let src: Vec<u8> = pixel.repeat(16);
        for alg in [
            convolution(FilterType::Box),
            convolution(FilterType::Bilinear),
            convolution(FilterType::Hamming),
            convolution(FilterType::CatmullRom),
            convolution(FilterType::Mitchell),
            convolution(FilterType::Lanczos3),
            convolution(FilterType::Nearest),
            ResizeAlg::Nearest,
        ] {
            let down = resize_bytes(
                &src,
                4,
                4,
                PixelType::U8x3,
                2,
                2,
                ResizeOptions::new().resize_alg(alg).use_alpha(false),
            )?;
            assert_eq!(down, pixel.repeat(4), "down {alg:?}");
            let up_src: Vec<u8> = pixel.repeat(4);
            let up = resize_bytes(
                &up_src,
                2,
                2,
                PixelType::U8x3,
                4,
                4,
                ResizeOptions::new().resize_alg(alg).use_alpha(false),
            )?;
            assert_eq!(up, pixel.repeat(16), "up {alg:?}");
        }
        Ok(())
    }

    #[test]
    fn identity_resize_is_a_copy() -> Result<(), ResizeError> {
        let src = vec![3_u8, 200, 55, 99, 0, 255];
        let dst = resize_bytes(
            &src,
            2,
            1,
            PixelType::U8x3,
            2,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Lanczos3))
                .use_alpha(false),
        )?;
        assert_eq!(dst, src);
        Ok(())
    }

    #[test]
    fn nearest_picks_hand_computed_indices() -> Result<(), ResizeError> {
        // 4 -> 2: ((2d+1)*4)/4 = 1, 3.
        let down = resize_bytes(
            &[10, 20, 30, 40],
            4,
            1,
            PixelType::U8,
            2,
            1,
            ResizeOptions::new()
                .resize_alg(ResizeAlg::Nearest)
                .use_alpha(false),
        )?;
        assert_eq!(down, [20, 40]);
        // 2 -> 4: ((2d+1)*2)/8 = 0, 0, 1, 1.
        let up = resize_bytes(
            &[10, 20],
            2,
            1,
            PixelType::U8,
            4,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Nearest))
                .use_alpha(false),
        )?;
        assert_eq!(up, [10, 10, 20, 20]);
        Ok(())
    }

    #[test]
    fn catmull_rom_and_mitchell_match_reference_kernels() {
        // Hand-computed Mitchell-Netravali values: Catmull-Rom is Keys a=-0.5,
        // Mitchell is (B, C) = (1/3, 1/3). Both pieces must use the same pair.
        let cases = [
            (0.0_f64, 1.0_f64, 8.0 / 9.0),
            (0.5, 0.5625, 0.534_722_222_222_222_2),
            (1.0, 0.0, 1.0 / 18.0),
            (1.5, -0.0625, -0.034_722_222_222_222_22),
        ];
        for (x, catmull, mitchell) in cases {
            assert!(
                (kernel(FilterType::CatmullRom, x) - catmull).abs() < 1e-12,
                "CatmullRom at {x}"
            );
            assert!(
                (kernel(FilterType::Mitchell, x) - mitchell).abs() < 1e-12,
                "Mitchell at {x}"
            );
        }
    }

    #[test]
    fn bicubic_filters_reproduce_a_linear_ramp() -> Result<(), ResizeError> {
        let src: Vec<u8> = (0..16_u8).collect();
        for filter in [FilterType::CatmullRom, FilterType::Mitchell] {
            let dst = resize_bytes(
                &src,
                16,
                1,
                PixelType::U8,
                8,
                1,
                ResizeOptions::new()
                    .resize_alg(convolution(filter))
                    .use_alpha(false),
            )?;
            // Scale 2: interior output x samples the ramp at center = 2x + 0.5.
            for (x, value) in dst.iter().enumerate().skip(1).take(6) {
                let center = 2.0 * f64::from(u32::try_from(x).unwrap_or(0)) + 0.5;
                assert!(
                    (f64::from(*value) - center).abs() <= 1.0,
                    "{filter:?} x={x}: got {value}, want {center}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn large_box_window_averages_both_phases() -> Result<(), ResizeError> {
        // 131072 -> 1: every exact tap is 1/131072. At 20-bit fixed point
        // each weight is exactly 8, so an even-white and an odd-white line
        // both average to 128 instead of collapsing onto one phase.
        let even: Vec<u8> = (0..131_072_u32)
            .map(|i| if i % 2 == 0 { 255 } else { 0 })
            .collect();
        let odd: Vec<u8> = (0..131_072_u32)
            .map(|i| if i % 2 == 0 { 0 } else { 255 })
            .collect();
        for src in [&even, &odd] {
            let dst = resize_bytes(
                src,
                131_072,
                1,
                PixelType::U8,
                1,
                1,
                ResizeOptions::new()
                    .resize_alg(convolution(FilterType::Box))
                    .use_alpha(false),
            )?;
            assert_eq!(dst, [128]);
        }
        Ok(())
    }

    #[test]
    fn box_downscale_counts_shared_boundary_samples_once() -> Result<(), ResizeError> {
        // 3 -> 2: source 1 sits exactly on the boundary shared by both
        // windows. With a half-open window (right endpoint inclusive) it must
        // keep its weight in exactly one output instead of being dropped by
        // both.
        let dst = resize_bytes(
            &[0, 255, 0],
            3,
            1,
            PixelType::U8,
            2,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Box))
                .use_alpha(false),
        )?;
        assert_eq!(dst, [128, 0]);
        Ok(())
    }

    #[test]
    fn box_shared_boundary_uses_exact_integer_membership() -> Result<(), ResizeError> {
        // 15 -> 14: source 7 sits on a window boundary whose f64 offset
        // rounds to just inside both windows. Exact integer membership must
        // give it to exactly one output (the right-inclusive left window).
        let mut src = [0_u8; 15];
        src[7] = 255;
        let dst = resize_bytes(
            &src,
            15,
            1,
            PixelType::U8,
            14,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Box))
                .use_alpha(false),
        )?;
        assert_eq!(dst[6], 128);
        assert_eq!(dst[7], 0);
        Ok(())
    }

    #[test]
    fn box_averages_pairs() -> Result<(), ResizeError> {
        let dst = resize_bytes(
            &[0, 100, 200, 255],
            4,
            1,
            PixelType::U8,
            2,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Box))
                .use_alpha(false),
        )?;
        assert_eq!(dst, [50, 228]);
        Ok(())
    }

    #[test]
    fn bilinear_midpoints() -> Result<(), ResizeError> {
        let dst = resize_bytes(
            &[0, 200],
            2,
            1,
            PixelType::U8,
            4,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Bilinear))
                .use_alpha(false),
        )?;
        assert_eq!(dst, [0, 50, 150, 200]);
        Ok(())
    }

    #[test]
    fn step_edge_filters_stay_sane() -> Result<(), ResizeError> {
        let src = [0_u8, 0, 0, 0, 255, 255, 255, 255];
        for filter in [
            FilterType::Lanczos3,
            FilterType::CatmullRom,
            FilterType::Mitchell,
            FilterType::Hamming,
        ] {
            let dst = resize_bytes(
                &src,
                8,
                1,
                PixelType::U8,
                16,
                1,
                ResizeOptions::new()
                    .resize_alg(convolution(filter))
                    .use_alpha(false),
            )?;
            assert_eq!(dst[0], 0, "{filter:?} left endpoint");
            assert_eq!(dst[15], 255, "{filter:?} right endpoint");
            assert_eq!(dst[2], 0, "{filter:?} left plateau");
            assert_eq!(dst[13], 255, "{filter:?} right plateau");
            assert!(
                dst[7] < dst[8],
                "{filter:?} crossing {} !< {}",
                dst[7],
                dst[8]
            );
            assert!(
                dst[7] <= 210 && dst[8] >= 45,
                "{filter:?} sane middle {} {}",
                dst[7],
                dst[8]
            );
        }
        Ok(())
    }

    #[test]
    fn alpha_constant_colour_survives_premultiplication() -> Result<(), ResizeError> {
        // Constant (200, 0, 0, 128) must not darken or fringe after resize.
        let src: Vec<u8> = [200_u8, 0, 0, 128].repeat(16);
        let dst = resize_bytes(
            &src,
            4,
            4,
            PixelType::U8x4,
            3,
            3,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Lanczos3))
                .use_alpha(true),
        )?;
        for pixel in dst.as_chunks::<4>().0 {
            assert!(pixel[0].abs_diff(200) <= 1, "red drifted: {pixel:?}");
            assert_eq!(pixel[1], 0);
            assert_eq!(pixel[2], 0);
            assert_eq!(pixel[3], 128);
        }
        Ok(())
    }

    #[test]
    fn transparent_pixels_contribute_no_colour() -> Result<(), ResizeError> {
        // Box 2 -> 1: transparent red averages with opaque blue.
        let src = [255_u8, 0, 0, 0, 0, 0, 255, 255];
        let dst = resize_bytes(
            &src,
            2,
            1,
            PixelType::U8x4,
            1,
            1,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Box))
                .use_alpha(true),
        )?;
        assert_eq!(dst[0], 0, "transparent red leaked: {dst:?}");
        assert!(dst[2] >= 254, "blue lost: {dst:?}");
        assert!(dst[3].abs_diff(128) <= 1, "alpha averaged wrong: {dst:?}");
        Ok(())
    }

    #[test]
    fn u16x3_constant_roundtrip_is_exact() -> Result<(), ResizeError> {
        let pixel = [1000_u16, 40000, 65535];
        let mut src = Vec::new();
        for _ in 0..16 {
            for sample in pixel {
                src.extend_from_slice(&sample.to_le_bytes());
            }
        }
        let dst = resize_bytes(
            &src,
            4,
            4,
            PixelType::U16x3,
            2,
            2,
            ResizeOptions::new()
                .resize_alg(convolution(FilterType::Lanczos3))
                .use_alpha(false),
        )?;
        let mut expected = Vec::new();
        for _ in 0..4 {
            for sample in pixel {
                expected.extend_from_slice(&sample.to_le_bytes());
            }
        }
        assert_eq!(dst, expected);
        Ok(())
    }

    #[test]
    fn validation_errors_are_typed() {
        assert!(matches!(
            ImageRef::new(0, 4, &[0_u8; 16], PixelType::U8),
            Err(ResizeError::ZeroDimension { .. })
        ));
        assert!(matches!(
            ImageRef::new(4, 4, &[0_u8; 10], PixelType::U8),
            Err(ResizeError::BufferTooSmall {
                expected: 16,
                actual: 10
            })
        ));
        let mut dst_buffer = vec![0_u8; 8];
        assert!(matches!(
            Image::from_slice_u8(4, 4, &mut dst_buffer, PixelType::U8),
            Err(ResizeError::BufferTooSmall { .. })
        ));
        let src = ImageRef::new(2, 2, &[0_u8; 4], PixelType::U8);
        let mismatch = src.and_then(|src_image| {
            let mut buffer = vec![0_u8; 12];
            let mut dst_image = Image::from_slice_u8(2, 2, &mut buffer, PixelType::U8x3)?;
            Resizer::new().resize(&src_image, &mut dst_image, None)
        });
        assert_eq!(
            mismatch,
            Err(ResizeError::PixelTypeMismatch {
                source: PixelType::U8,
                destination: PixelType::U8x3,
            })
        );
    }

    #[test]
    fn reset_internal_buffers_releases_retained_capacity() -> Result<(), ResizeError> {
        let mut resizer = Resizer::new();
        // Both-axes RGBA resize with alpha fills both retained buffers.
        let src: Vec<u8> = (0..64_u16)
            .map(|i| u8::try_from(i % 251).unwrap_or(0))
            .collect();
        let src_image = ImageRef::new(4, 4, &src, PixelType::U8x4)?;
        let mut dst = vec![0_u8; 2 * 2 * 4];
        let mut dst_image = Image::from_slice_u8(2, 2, &mut dst, PixelType::U8x4)?;
        let options = ResizeOptions::new().use_alpha(true);
        resizer.resize(&src_image, &mut dst_image, Some(&options))?;
        assert!(resizer.alpha_buffer.capacity() > 0);
        assert!(resizer.convolution_buffer.capacity() > 0);
        resizer.reset_internal_buffers();
        assert_eq!(resizer.alpha_buffer.len(), 0);
        assert_eq!(resizer.alpha_buffer.capacity(), 0);
        assert_eq!(resizer.convolution_buffer.len(), 0);
        assert_eq!(resizer.convolution_buffer.capacity(), 0);
        Ok(())
    }

    #[test]
    fn pixel_type_sizes_match_contract() {
        assert_eq!(PixelType::U8.size(), 1);
        assert_eq!(PixelType::U8x2.size(), 2);
        assert_eq!(PixelType::U8x3.size(), 3);
        assert_eq!(PixelType::U8x4.size(), 4);
        assert_eq!(PixelType::U16.size(), 2);
        assert_eq!(PixelType::U16x2.size(), 4);
        assert_eq!(PixelType::U16x3.size(), 6);
        assert_eq!(PixelType::U16x4.size(), 8);
    }
}
