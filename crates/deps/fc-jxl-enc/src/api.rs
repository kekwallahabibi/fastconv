//! Public configuration, pixel-layout, quality-curve, and input-validation types.

use crate::error::{EncodeError, Result};

/// Maximum dimension accepted by `fc-jxl-enc`'s own encoder API (stricter than
/// the decoder's `2^28` ceiling, keeping frame math cleanly within `u32`).
pub const MAX_DIMENSION: usize = 1 << 24;

/// Default hard cap for encoded output bytes (512 MiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 512 * 1024 * 1024;

/// Default hard cap for encoder working memory (1 GiB).
pub const DEFAULT_MAX_WORKING_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum Butteraugli distance permitted in `EncodeConfig`.
pub const MAX_DISTANCE: f32 = 25.0;

/// Effort / speed preset matching fastconv's compression levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Speed {
    /// Fastest encoding with minimal search.
    Fastest,
    /// Balanced speed and compression ratio.
    #[default]
    Medium,
    /// Slower encoding prioritising smaller output / higher fidelity.
    Slow,
}

/// Supported 8-bit packed pixel layouts for still-image encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Single-channel 8-bit grayscale.
    Gray8,
    /// 8-bit grayscale followed by straight 8-bit alpha.
    GrayAlpha8,
    /// Interleaved 8-bit sRGB.
    Rgb8,
    /// Interleaved 8-bit sRGB followed by straight 8-bit alpha.
    Rgba8,
}

impl PixelFormat {
    /// Number of 8-bit samples per pixel.
    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::GrayAlpha8 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    /// Whether the pixel layout includes an alpha channel.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::GrayAlpha8 | Self::Rgba8)
    }

    /// Whether the colour channels are grayscale.
    #[must_use]
    pub const fn is_gray(self) -> bool {
        matches!(self, Self::Gray8 | Self::GrayAlpha8)
    }
}

/// Configuration for encoding a JPEG XL image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncodeConfig {
    /// Butteraugli target distance (`0.0` = mathematically lossless when `lossless` is set).
    pub distance: f32,
    /// When `true`, encodes mathematically lossless Modular output.
    pub lossless: bool,
    /// Speed / effort tradeoff.
    pub speed: Speed,
    /// Upper bound on worker threads used for parallel group encoding (`>= 1`).
    pub num_threads: usize,
    /// Hard cap on the emitted codestream size in bytes (zero rejects non-empty output).
    pub max_output_bytes: usize,
    /// Hard cap on retained working memory in bytes (zero rejects non-empty inputs).
    pub max_working_bytes: usize,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            distance: 1.0,
            lossless: false,
            speed: Speed::Medium,
            num_threads: 1,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_working_bytes: DEFAULT_MAX_WORKING_BYTES,
        }
    }
}

/// Maps a libjxl-style quality value (`0.0..=100.0`) to Butteraugli distance.
///
/// Mirrors the standard piecewise curve used across fastconv (`q = 100 -> 0.0`,
/// `q = 80 -> 1.9`, clamped at `25.0`).
#[must_use]
pub fn distance_from_quality(quality: f32) -> f32 {
    if !quality.is_finite() {
        return 1.0;
    }
    let q = quality.clamp(0.0, 100.0);
    if q >= 100.0 {
        return 0.0;
    }
    let distance = if q >= 99.0 {
        0.05 * 2.0_f32.powf(100.0 - q)
    } else if q >= 90.0 {
        10.0_f32.powf((99.0 - q) / 9.0 - 1.0)
    } else if q >= 30.0 {
        0.1 + (100.0 - q) * 0.09
    } else {
        6.24 + 2.5_f32.powf((30.0 - q) / 5.0) / 6.25
    };
    distance.min(MAX_DISTANCE)
}

/// Validates image dimensions, pixel buffer length, and encoder configuration
/// before allocating any working buffers.
///
/// # Errors
/// Returns [`EncodeError`] on zero/oversized dimensions, buffer-length mismatch,
/// invalid distance/limits, or arithmetic overflow.
pub fn validate_image_input(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
) -> Result<()> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::InvalidDimensions { width, height });
    }
    if u32::try_from(width).is_err() || u32::try_from(height).is_err() {
        return Err(EncodeError::InvalidDimensions { width, height });
    }
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(format.channels()))
        .ok_or(EncodeError::SizeOverflow)?;
    if pixels.len() != expected {
        return Err(EncodeError::InvalidBufferLength {
            expected,
            actual: pixels.len(),
        });
    }
    if config.num_threads == 0 {
        return Err(EncodeError::InvalidConfig("num_threads must be >= 1"));
    }
    if !config.distance.is_finite() || config.distance < 0.0 || config.distance > MAX_DISTANCE {
        return Err(EncodeError::InvalidConfig(
            "distance must be finite and in 0.0..=25.0",
        ));
    }
    if config.max_output_bytes == 0 {
        return Err(EncodeError::LimitExceeded("max_output_bytes is zero"));
    }
    if expected > config.max_working_bytes {
        return Err(EncodeError::LimitExceeded(
            "input image exceeds max_working_bytes",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_curve_matches_anchor_points() {
        assert_eq!(distance_from_quality(100.0), 0.0);
        assert!((distance_from_quality(90.0) - 1.0).abs() < 1e-4);
        assert!((distance_from_quality(80.0) - 1.9).abs() < 1e-4);
        assert!((distance_from_quality(0.0) - 25.0).abs() < 1e-4);
        assert_eq!(distance_from_quality(f32::NAN), 1.0);
        assert_eq!(distance_from_quality(150.0), 0.0);
        assert!((distance_from_quality(-10.0) - 25.0).abs() < 1e-4);
    }

    #[test]
    fn validate_rejects_bad_inputs_and_zero_limits() {
        let cfg = EncodeConfig::default();
        assert!(matches!(
            validate_image_input(&[], 0, 1, PixelFormat::Rgb8, &cfg),
            Err(EncodeError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            validate_image_input(&[0; 2], 1, 1, PixelFormat::Rgb8, &cfg),
            Err(EncodeError::InvalidBufferLength {
                expected: 3,
                actual: 2
            })
        ));
        let mut zero_out = cfg;
        zero_out.max_output_bytes = 0;
        assert!(matches!(
            validate_image_input(&[0; 3], 1, 1, PixelFormat::Rgb8, &zero_out),
            Err(EncodeError::LimitExceeded(_))
        ));
        let mut zero_work = cfg;
        zero_work.max_working_bytes = 0;
        assert!(matches!(
            validate_image_input(&[0; 3], 1, 1, PixelFormat::Rgb8, &zero_work),
            Err(EncodeError::LimitExceeded(_))
        ));
        let mut bad_dist = cfg;
        bad_dist.distance = f32::NAN;
        assert!(matches!(
            validate_image_input(&[0; 3], 1, 1, PixelFormat::Rgb8, &bad_dist),
            Err(EncodeError::InvalidConfig(_))
        ));
        let mut zero_threads = cfg;
        zero_threads.num_threads = 0;
        assert!(matches!(
            validate_image_input(&[0; 3], 1, 1, PixelFormat::Rgb8, &zero_threads),
            Err(EncodeError::InvalidConfig(_))
        ));
    }
}
