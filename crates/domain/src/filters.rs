//! Pure domain models for optional image/video/audio filters.
//!
//! Every value here is validated at construction, so a filter chain can never
//! hold a NaN speed, an unaligned exact scale, or a FPS of zero. Parsing of
//! external CLI text happens in `fastconv-probe`; the `parse` helpers in this
//! module are the single canonical implementation those parsers delegate to.

use std::fmt;
use std::num::NonZeroU32;

use crate::ImageDimensions;

#[cfg(feature = "serde")]
use serde::Serialize;

/// Validation failure for a filter value or a plan/filter combination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterError {
    /// A scale specification could not be parsed.
    InvalidScale { raw: String, reason: String },
    /// Source dimensions or alignment make a scale impossible to resolve.
    InvalidResolution { reason: String },
    /// An explicit size did not respect the requested pixel alignment.
    UnalignedExact {
        width: u32,
        height: u32,
        alignment: u32,
    },
    /// Resolved dimensions exceeded the configured maximum axis.
    DimensionLimit {
        width: u32,
        height: u32,
        max_dim: u32,
    },
    /// Unknown resize algorithm name.
    InvalidResizeAlgorithm { raw: String },
    /// A speed factor was non-finite or outside `0.0625..=64.0`.
    InvalidSpeed { raw: String },
    /// A target FPS was non-finite or outside `1e-6..=1000.0`.
    InvalidFps { raw: String },
    /// A rational FPS had a malformed numerator/denominator.
    InvalidFpsRatio { raw: String },
    /// Unknown FPS mode name.
    InvalidFpsMode { raw: String },
    /// Unknown audio speed mode name.
    InvalidAudioSpeedMode { raw: String },
    /// An explicit speed was combined with `FpsMode::Conform`.
    ConflictingSpeedAndConform,
    /// `FpsMode::Conform` was selected without a target FPS.
    ConformRequiresFps,
    /// A source FPS was non-finite or not strictly positive.
    InvalidSourceFps { raw: String },
    /// An audio speed mode was selected without a speed factor to apply to.
    AudioSpeedModeRequiresSpeed,
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScale { raw, reason } => {
                write!(f, "invalid scale '{raw}': {reason}")
            }
            Self::InvalidResolution { reason } => write!(f, "cannot resolve scale: {reason}"),
            Self::UnalignedExact {
                width,
                height,
                alignment,
            } => write!(
                f,
                "exact scale {width}x{height} is not aligned to {alignment} pixels"
            ),
            Self::DimensionLimit {
                width,
                height,
                max_dim,
            } => write!(f, "scaled dimensions {width}x{height} exceed max {max_dim}"),
            Self::InvalidResizeAlgorithm { raw } => write!(
                f,
                "invalid resize algorithm '{raw}' (expected bilinear, bicubic, or lanczos3)"
            ),
            Self::InvalidSpeed { raw } => write!(
                f,
                "invalid speed '{raw}' (expected a finite factor in 0.0625..=64.0, optionally suffixed x)"
            ),
            Self::InvalidFps { raw } => write!(
                f,
                "invalid fps '{raw}' (expected a finite value in 1e-6..=1000.0, optionally num/den)"
            ),
            Self::InvalidFpsRatio { raw } => {
                write!(f, "invalid fps ratio '{raw}' (expected num/den)")
            }
            Self::InvalidFpsMode { raw } => {
                write!(f, "invalid fps mode '{raw}' (expected resample or conform)")
            }
            Self::InvalidAudioSpeedMode { raw } => write!(
                f,
                "invalid audio speed mode '{raw}' (expected preserve-pitch or resample)"
            ),
            Self::ConflictingSpeedAndConform => f.write_str(
                "--speed cannot be combined with --fps-mode conform; use resample or drop --speed",
            ),
            Self::ConformRequiresFps => {
                f.write_str("--fps-mode conform requires an explicit target --fps")
            }
            Self::InvalidSourceFps { raw } => {
                write!(f, "source fps must be finite and positive, got {raw}")
            }
            Self::AudioSpeedModeRequiresSpeed => f.write_str(
                "an audio speed mode requires a speed factor; use preserve-pitch or set --speed",
            ),
        }
    }
}

impl std::error::Error for FilterError {}

// A diagnostic bridge for CLIs whose error channel is a plain `String`.
impl From<FilterError> for String {
    fn from(err: FilterError) -> Self {
        err.to_string()
    }
}

/// How a source image is resized before encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum ScaleSpec {
    /// Exact target dimensions; must already satisfy the alignment constraint.
    Exact {
        width: NonZeroU32,
        height: NonZeroU32,
    },
    /// Fit to an explicit width, deriving a proportional height.
    FitWidth { width: NonZeroU32 },
    /// Fit to an explicit height, deriving a proportional width.
    FitHeight { height: NonZeroU32 },
    /// Fit inside a bounding box, preserving aspect ratio.
    FitBox {
        max_width: NonZeroU32,
        max_height: NonZeroU32,
    },
}

fn parse_nonzero(raw: &str, original: &str) -> Result<NonZeroU32, FilterError> {
    if raw.is_empty() {
        return Err(FilterError::InvalidScale {
            raw: original.to_owned(),
            reason: "dimension must not be empty".to_owned(),
        });
    }
    let value = raw
        .parse::<u32>()
        .map_err(|err| FilterError::InvalidScale {
            raw: original.to_owned(),
            reason: format!("invalid dimension '{raw}': {err}"),
        })?;
    NonZeroU32::new(value).ok_or_else(|| FilterError::InvalidScale {
        raw: original.to_owned(),
        reason: "dimensions must be greater than zero".to_owned(),
    })
}

impl ScaleSpec {
    /// Parses `WxH`, `Wx?`, `?xH` or `fit:WxH` (case-insensitive separator).
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidScale`] for a malformed, zero, negative,
    /// overflowing, or otherwise junk specification.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let trimmed = raw.trim();
        let (fit, body) = if trimmed.len() >= 4
            && trimmed
                .get(..4)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("fit:"))
        {
            (true, trimmed[4..].trim())
        } else {
            (false, trimmed)
        };

        let parts: Vec<&str> = body.split(['x', 'X']).collect();
        if parts.len() != 2 {
            return Err(FilterError::InvalidScale {
                raw: raw.to_owned(),
                reason: "expected WxH, Wx?, ?xH, or fit:WxH".to_owned(),
            });
        }
        let width = parts[0].trim();
        let height = parts[1].trim();

        if fit {
            return Ok(Self::FitBox {
                max_width: parse_nonzero(width, raw)?,
                max_height: parse_nonzero(height, raw)?,
            });
        }

        match (width, height) {
            ("?", "?") => Err(FilterError::InvalidScale {
                raw: raw.to_owned(),
                reason: "at least one axis must be an explicit number".to_owned(),
            }),
            ("?", _) => Ok(Self::FitHeight {
                height: parse_nonzero(height, raw)?,
            }),
            (_, "?") => Ok(Self::FitWidth {
                width: parse_nonzero(width, raw)?,
            }),
            _ => Ok(Self::Exact {
                width: parse_nonzero(width, raw)?,
                height: parse_nonzero(height, raw)?,
            }),
        }
    }

    /// Resolves this scale against source dimensions, alignment, and a maximum axis.
    ///
    /// Aspect-derived axes are rounded to the nearest aligned value inside
    /// `alignment..=max_dim`; an explicit [`Self::Exact`] size is rejected when
    /// unaligned instead of being silently changed.
    ///
    /// # Errors
    ///
    /// Returns a [`FilterError`] for invalid source/alignment inputs, an
    /// unaligned exact size, or dimensions that exceed `max_dim`.
    pub fn resolve(
        self,
        src_w: u32,
        src_h: u32,
        alignment: u32,
        max_dim: u32,
    ) -> Result<ImageDimensions, FilterError> {
        if src_w == 0 || src_h == 0 {
            return Err(FilterError::InvalidResolution {
                reason: format!("source dimensions must be non-zero, got {src_w}x{src_h}"),
            });
        }
        if alignment == 0 {
            return Err(FilterError::InvalidResolution {
                reason: "alignment must be greater than zero".to_owned(),
            });
        }
        if max_dim < alignment {
            return Err(FilterError::InvalidResolution {
                reason: format!("max dimension {max_dim} must be at least alignment {alignment}"),
            });
        }

        let align = u128::from(alignment);
        let max = u128::from(max_dim);
        let (width, height) = match self {
            Self::Exact { width, height } => {
                let width = u128::from(width.get());
                let height = u128::from(height.get());
                if width % align != 0 || height % align != 0 {
                    return Err(FilterError::UnalignedExact {
                        width: u32::try_from(width).unwrap_or(u32::MAX),
                        height: u32::try_from(height).unwrap_or(u32::MAX),
                        alignment,
                    });
                }
                (width, height)
            }
            Self::FitWidth { width } => {
                let requested = width.get();
                let width = u128::from(requested);
                if width > max {
                    return Err(FilterError::DimensionLimit {
                        width: requested,
                        height: 0,
                        max_dim,
                    });
                }
                let width = aligned_within(width, align, max);
                let height =
                    mul_div_round_aligned(u128::from(src_h), width, u128::from(src_w), align);
                (width, clamp_aligned(height, align, max))
            }
            Self::FitHeight { height } => {
                let requested = height.get();
                let height = u128::from(requested);
                if height > max {
                    return Err(FilterError::DimensionLimit {
                        width: 0,
                        height: requested,
                        max_dim,
                    });
                }
                let height = aligned_within(height, align, max);
                let width =
                    mul_div_round_aligned(u128::from(src_w), height, u128::from(src_h), align);
                (clamp_aligned(width, align, max), height)
            }
            Self::FitBox {
                max_width,
                max_height,
            } => resolve_fit_box(
                u128::from(src_w),
                u128::from(src_h),
                max_width,
                max_height,
                alignment,
                max_dim,
            )?,
        };

        if width > max || height > max {
            return Err(FilterError::DimensionLimit {
                width: u32::try_from(width).unwrap_or(u32::MAX),
                height: u32::try_from(height).unwrap_or(u32::MAX),
                max_dim,
            });
        }
        let width = u32::try_from(width).map_err(|_| FilterError::DimensionLimit {
            width: u32::MAX,
            height: u32::MAX,
            max_dim,
        })?;
        let height = u32::try_from(height).map_err(|_| FilterError::DimensionLimit {
            width,
            height: u32::MAX,
            max_dim,
        })?;
        ImageDimensions::new(width, height).map_err(|_| FilterError::InvalidResolution {
            reason: format!("resolved dimensions must be non-zero, got {width}x{height}"),
        })
    }
}

/// Resolves a fit-box scale inside already-aligned bounds so neither axis can
/// escape the box or `max_dim` after alignment.
fn resolve_fit_box(
    src_w: u128,
    src_h: u128,
    max_width: NonZeroU32,
    max_height: NonZeroU32,
    alignment: u32,
    max_dim: u32,
) -> Result<(u128, u128), FilterError> {
    if max_width.get() < alignment || max_height.get() < alignment {
        return Err(FilterError::InvalidResolution {
            reason: format!(
                "fit box {}x{} is smaller than alignment {alignment}",
                max_width.get(),
                max_height.get()
            ),
        });
    }
    let align = u128::from(alignment);
    let max = u128::from(max_dim);
    let box_w = u128::from(max_width.get());
    let box_h = u128::from(max_height.get());
    let bound_w = (box_w.min(max) / align) * align;
    let bound_h = (box_h.min(max) / align) * align;
    // Round the aspect-derived axis straight to an aligned multiple before
    // clamping; rounding to a pixel first can push it past the box by one
    // alignment step. Compare the unclamped ideal to pick the limiting axis.
    let ideal_h = mul_div_round_aligned(src_h, bound_w, src_w, align);
    let (width, height) = if ideal_h <= bound_h {
        (bound_w, clamp_aligned(ideal_h, align, bound_h))
    } else {
        let ideal_w = mul_div_round_aligned(src_w, bound_h, src_h, align);
        (clamp_aligned(ideal_w, align, bound_w), bound_h)
    };
    Ok((width, height))
}

/// `(a * b / c)` rounded directly to the nearest multiple of `alignment`,
/// using wide arithmetic so two `u32` axes and the alignment cannot overflow.
///
/// Rounding to a whole pixel first and then aligning would shift the result
/// by up to half an alignment step (e.g. an ideal height of 562.5 at alignment
/// 2 would become 564 instead of 562).
fn mul_div_round_aligned(a: u128, b: u128, c: u128, alignment: u128) -> u128 {
    let denominator = c * alignment;
    ((a * b + denominator / 2) / denominator) * alignment
}

/// Clamps an already-aligned value into `alignment..=max`, never exceeding
/// the largest aligned multiple at or below `max`.
fn clamp_aligned(value: u128, alignment: u128, max: u128) -> u128 {
    let max_aligned = (max / alignment) * alignment;
    value.clamp(alignment, max_aligned.max(alignment))
}

/// Rounds `value` to the nearest multiple of `alignment`, clamped into
/// `alignment..=max` without ever exceeding `max`.
fn aligned_within(value: u128, alignment: u128, max: u128) -> u128 {
    let quotient = value / alignment;
    let remainder = value % alignment;
    let nearest = if remainder * 2 >= alignment {
        quotient + 1
    } else {
        quotient
    };
    clamp_aligned(nearest * alignment, alignment, max)
}

impl fmt::Display for ScaleSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact { width, height } => write!(f, "{width}x{height}"),
            Self::FitWidth { width } => write!(f, "{width}x?"),
            Self::FitHeight { height } => write!(f, "?x{height}"),
            Self::FitBox {
                max_width,
                max_height,
            } => write!(f, "fit:{max_width}x{max_height}"),
        }
    }
}

impl std::str::FromStr for ScaleSpec {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Interpolation kernel used during resizing. `Lanczos3` is the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum ResizeAlgorithm {
    Bilinear,
    Bicubic,
    #[default]
    Lanczos3,
}

impl ResizeAlgorithm {
    /// Parses a case-insensitive resize algorithm name.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidResizeAlgorithm`] for unknown names.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bilinear" => Ok(Self::Bilinear),
            "bicubic" => Ok(Self::Bicubic),
            "lanczos3" | "lanczos" => Ok(Self::Lanczos3),
            _ => Err(FilterError::InvalidResizeAlgorithm {
                raw: raw.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Lanczos3 => "lanczos3",
        }
    }
}

impl fmt::Display for ResizeAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_name())
    }
}

impl std::str::FromStr for ResizeAlgorithm {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A validated finite speed factor in `0.0625..=64.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct SpeedFactor(f64);

impl SpeedFactor {
    /// Minimum accepted factor (1/16 speed).
    pub const MIN: f64 = 0.0625;
    /// Maximum accepted factor (64x speed).
    pub const MAX: f64 = 64.0;
    /// Shared tolerance for deciding whether a speed is effectively `1.0`.
    ///
    /// Validation, the CLI, the DSP processor and the pipeline all use this
    /// constant so a near-unity factor can never be active in one layer and
    /// inactive in another.
    pub const UNITY_EPSILON: f64 = 1e-6;

    /// Creates a validated speed factor.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidSpeed`] when `speed` is not finite or is
    /// outside `0.0625..=64.0`.
    pub fn new(speed: f64) -> Result<Self, FilterError> {
        if !speed.is_finite() || !(Self::MIN..=Self::MAX).contains(&speed) {
            return Err(FilterError::InvalidSpeed {
                raw: speed.to_string(),
            });
        }
        Ok(Self(speed))
    }

    /// Parses a decimal factor, optionally suffixed with a case-insensitive `x`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidSpeed`] for malformed or out-of-range input.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let trimmed = raw.trim();
        let number = trimmed.strip_suffix(['x', 'X']).unwrap_or(trimmed).trim();
        let value = number
            .parse::<f64>()
            .map_err(|_| FilterError::InvalidSpeed {
                raw: raw.to_owned(),
            })?;
        Self::new(value).map_err(|_| FilterError::InvalidSpeed {
            raw: raw.to_owned(),
        })
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// Whether `speed` is effectively `1.0` under the shared tolerance.
    #[must_use]
    pub fn is_unity_value(speed: f64) -> bool {
        (speed - 1.0).abs() <= Self::UNITY_EPSILON
    }

    /// Whether this factor is effectively `1.0`.
    #[must_use]
    pub fn is_unity(self) -> bool {
        Self::is_unity_value(self.0)
    }
}

impl fmt::Display for SpeedFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::str::FromStr for SpeedFactor {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A validated finite target frame rate in `1e-6..=1000.0`.
///
/// This is the filter-layer FPS type. The frame-extraction layer's
/// `fastconv_domain::TargetFps` remains at the crate root; this type is only
/// re-exported from `fastconv_domain::filters`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct TargetFps(f64);

impl TargetFps {
    /// Minimum accepted rate (one frame per ~11.6 days).
    pub const MIN: f64 = 1e-6;
    /// Maximum accepted rate.
    pub const MAX: f64 = 1000.0;

    /// Creates a validated target FPS.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidFps`] when `fps` is not finite or is
    /// outside `1e-6..=1000.0`.
    pub fn new(fps: f64) -> Result<Self, FilterError> {
        if !fps.is_finite() || !(Self::MIN..=Self::MAX).contains(&fps) {
            return Err(FilterError::InvalidFps {
                raw: fps.to_string(),
            });
        }
        Ok(Self(fps))
    }

    /// Parses a decimal FPS (`29.97`, `60`) or a rational one (`30000/1001`).
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidFps`] or [`FilterError::InvalidFpsRatio`]
    /// for malformed, non-finite, zero-denominator, or out-of-range input.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let trimmed = raw.trim();
        let value = if trimmed.contains('/') {
            let parts: Vec<&str> = trimmed.split('/').collect();
            if parts.len() != 2 {
                return Err(FilterError::InvalidFpsRatio {
                    raw: raw.to_owned(),
                });
            }
            let numerator =
                parts[0]
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| FilterError::InvalidFpsRatio {
                        raw: raw.to_owned(),
                    })?;
            let denominator =
                parts[1]
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| FilterError::InvalidFpsRatio {
                        raw: raw.to_owned(),
                    })?;
            if !denominator.is_finite() || denominator.total_cmp(&0.0).is_eq() {
                return Err(FilterError::InvalidFpsRatio {
                    raw: raw.to_owned(),
                });
            }
            numerator / denominator
        } else {
            trimmed
                .parse::<f64>()
                .map_err(|_| FilterError::InvalidFps {
                    raw: raw.to_owned(),
                })?
        };
        Self::new(value).map_err(|_| FilterError::InvalidFps {
            raw: raw.to_owned(),
        })
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl fmt::Display for TargetFps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::str::FromStr for TargetFps {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Which strategy resolves a target FPS against the source timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum FpsMode {
    /// Resample frames to the requested rate without changing playback speed.
    #[default]
    Resample,
    /// Change playback speed so the source timeline conforms to the target FPS.
    Conform,
}

impl FpsMode {
    /// Parses a case-insensitive FPS mode name.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidFpsMode`] for unknown names.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "resample" => Ok(Self::Resample),
            "conform" => Ok(Self::Conform),
            _ => Err(FilterError::InvalidFpsMode {
                raw: raw.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Resample => "resample",
            Self::Conform => "conform",
        }
    }
}

impl fmt::Display for FpsMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_name())
    }
}

impl std::str::FromStr for FpsMode {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A single temporal (timeline-altering) video filter.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum TemporalFilter {
    /// Resample frames to a target FPS, keeping playback speed unchanged.
    ResampleFps { fps: TargetFps },
    /// Change playback speed, optionally pinning the output FPS.
    Speed {
        speed: SpeedFactor,
        output_fps: Option<TargetFps>,
    },
    /// Conform the source timeline to a target FPS by changing playback speed.
    ConformFps { fps: TargetFps },
}

impl TemporalFilter {
    /// Builds the single legal temporal filter from user-facing options.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::ConflictingSpeedAndConform`] when an explicit
    /// speed is combined with [`FpsMode::Conform`], or
    /// [`FilterError::ConformRequiresFps`] when conform mode has no FPS.
    pub fn from_options(
        speed: Option<SpeedFactor>,
        fps: Option<TargetFps>,
        mode: FpsMode,
    ) -> Result<Option<Self>, FilterError> {
        match (speed, fps, mode) {
            (Some(_), _, FpsMode::Conform) => Err(FilterError::ConflictingSpeedAndConform),
            (None, None, FpsMode::Conform) => Err(FilterError::ConformRequiresFps),
            (None, Some(fps), FpsMode::Conform) => Ok(Some(Self::ConformFps { fps })),
            (Some(speed), output_fps, FpsMode::Resample) => {
                Ok(Some(Self::Speed { speed, output_fps }))
            }
            (None, Some(fps), FpsMode::Resample) => Ok(Some(Self::ResampleFps { fps })),
            (None, None, FpsMode::Resample) => Ok(None),
        }
    }

    /// Multiplier applied to the source timeline by this filter.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidSourceFps`] when `src_fps` is not finite
    /// or not strictly positive.
    pub fn effective_speed(self, src_fps: f64) -> Result<f64, FilterError> {
        if !src_fps.is_finite() || src_fps <= 0.0 {
            return Err(FilterError::InvalidSourceFps {
                raw: src_fps.to_string(),
            });
        }
        match self {
            Self::ResampleFps { .. } => Ok(1.0),
            Self::Speed { speed, .. } => Ok(speed.get()),
            Self::ConformFps { fps } => Ok(fps.get() / src_fps),
        }
    }
}

impl fmt::Display for TemporalFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResampleFps { fps } => write!(f, "resample to {fps} fps"),
            Self::Speed { speed, output_fps } => match output_fps {
                Some(fps) => write!(f, "speed {speed}x at {fps} fps"),
                None => write!(f, "speed {speed}x"),
            },
            Self::ConformFps { fps } => write!(f, "conform to {fps} fps"),
        }
    }
}

/// How audio is timed when a speed filter changes a video's duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum AudioSpeedMode {
    /// Keep the original pitch while stretching/compressing audio.
    #[default]
    PreservePitch,
    /// Resample audio together with the video speed (pitch changes).
    Resample,
}

impl AudioSpeedMode {
    /// Parses a case-insensitive audio speed mode name.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidAudioSpeedMode`] for unknown names.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "preserve_pitch" | "preservepitch" => Ok(Self::PreservePitch),
            "resample" => Ok(Self::Resample),
            _ => Err(FilterError::InvalidAudioSpeedMode {
                raw: raw.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::PreservePitch => "preserve-pitch",
            Self::Resample => "resample",
        }
    }
}

impl fmt::Display for AudioSpeedMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_name())
    }
}

impl std::str::FromStr for AudioSpeedMode {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A validated chain of still-image filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct ImageFilterChain {
    scale: Option<ScaleSpec>,
    algorithm: ResizeAlgorithm,
}

impl ImageFilterChain {
    #[must_use]
    pub const fn new(scale: Option<ScaleSpec>, algorithm: ResizeAlgorithm) -> Self {
        Self { scale, algorithm }
    }

    #[must_use]
    pub const fn scale(self) -> Option<ScaleSpec> {
        self.scale
    }

    #[must_use]
    pub const fn algorithm(self) -> ResizeAlgorithm {
        self.algorithm
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.scale.is_none() && self.algorithm as u8 == ResizeAlgorithm::Lanczos3 as u8
    }
}

impl fmt::Display for ImageFilterChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.scale, self.algorithm) {
            (None, ResizeAlgorithm::Lanczos3) => f.write_str("no image filters"),
            (None, algorithm) => write!(f, "{algorithm} resize"),
            (Some(scale), ResizeAlgorithm::Lanczos3) => write!(f, "scale {scale}"),
            (Some(scale), algorithm) => write!(f, "scale {scale} ({algorithm})"),
        }
    }
}

/// A validated chain of video filters. Pixel and temporal filters are tracked
/// separately so plan validation can reject each family independently.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct VideoFilterChain {
    scale: Option<ScaleSpec>,
    algorithm: ResizeAlgorithm,
    temporal: Option<TemporalFilter>,
    audio_speed_mode: AudioSpeedMode,
}

impl VideoFilterChain {
    #[must_use]
    pub const fn new(
        scale: Option<ScaleSpec>,
        algorithm: ResizeAlgorithm,
        temporal: Option<TemporalFilter>,
        audio_speed_mode: AudioSpeedMode,
    ) -> Self {
        Self {
            scale,
            algorithm,
            temporal,
            audio_speed_mode,
        }
    }

    #[must_use]
    pub const fn scale(self) -> Option<ScaleSpec> {
        self.scale
    }

    #[must_use]
    pub const fn algorithm(self) -> ResizeAlgorithm {
        self.algorithm
    }

    #[must_use]
    pub const fn temporal(self) -> Option<TemporalFilter> {
        self.temporal
    }

    #[must_use]
    pub const fn audio_speed_mode(self) -> AudioSpeedMode {
        self.audio_speed_mode
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.scale.is_none()
            && self.algorithm as u8 == ResizeAlgorithm::Lanczos3 as u8
            && self.temporal.is_none()
            && self.audio_speed_mode as u8 == AudioSpeedMode::PreservePitch as u8
    }

    #[must_use]
    pub const fn has_pixel_filters(self) -> bool {
        self.scale.is_some() || self.algorithm as u8 != ResizeAlgorithm::Lanczos3 as u8
    }

    #[must_use]
    pub const fn has_temporal_filters(self) -> bool {
        self.temporal.is_some()
    }
}

impl Default for VideoFilterChain {
    fn default() -> Self {
        Self {
            scale: None,
            algorithm: ResizeAlgorithm::Lanczos3,
            temporal: None,
            audio_speed_mode: AudioSpeedMode::PreservePitch,
        }
    }
}

impl fmt::Display for VideoFilterChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut wrote = false;
        if self.has_pixel_filters() {
            write!(f, "{}", ImageFilterChain::new(self.scale, self.algorithm))?;
            wrote = true;
        }
        if let Some(temporal) = self.temporal {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "{temporal}")?;
            wrote = true;
        }
        if self.audio_speed_mode != AudioSpeedMode::PreservePitch {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "audio {}", self.audio_speed_mode)?;
            wrote = true;
        }
        if !wrote {
            f.write_str("no video filters")?;
        }
        Ok(())
    }
}

/// A validated chain of audio filters.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct AudioFilterChain {
    speed: Option<SpeedFactor>,
    speed_mode: AudioSpeedMode,
}

impl AudioFilterChain {
    /// Builds a chain, rejecting a speed mode that has no speed factor.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::AudioSpeedModeRequiresSpeed`] when `speed_mode`
    /// is `Resample` but `speed` is `None`; that state has no effect and is
    /// illegal for both plan validators.
    pub fn new(
        speed: Option<SpeedFactor>,
        speed_mode: AudioSpeedMode,
    ) -> Result<Self, FilterError> {
        if speed.is_none() && speed_mode != AudioSpeedMode::PreservePitch {
            return Err(FilterError::AudioSpeedModeRequiresSpeed);
        }
        Ok(Self { speed, speed_mode })
    }

    #[must_use]
    pub const fn speed(self) -> Option<SpeedFactor> {
        self.speed
    }

    #[must_use]
    pub const fn speed_mode(self) -> AudioSpeedMode {
        self.speed_mode
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.speed.is_none() && self.speed_mode as u8 == AudioSpeedMode::PreservePitch as u8
    }
}

impl fmt::Display for AudioFilterChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.speed, self.speed_mode) {
            (None, AudioSpeedMode::PreservePitch) => f.write_str("no audio filters"),
            (None, mode) => write!(f, "audio {mode}"),
            (Some(speed), AudioSpeedMode::PreservePitch) => write!(f, "audio speed {speed}x"),
            (Some(speed), mode) => write!(f, "audio speed {speed}x ({mode})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AudioFilterChain, AudioSpeedMode, FilterError, FpsMode, ImageFilterChain, ResizeAlgorithm,
        ScaleSpec, SpeedFactor, TargetFps, TemporalFilter, VideoFilterChain,
    };
    use std::num::NonZeroU32;
    use std::str::FromStr;

    fn nz(value: u32) -> Result<NonZeroU32, String> {
        NonZeroU32::new(value).ok_or_else(|| "value must be non-zero".to_owned())
    }

    #[test]
    fn parses_every_scale_syntax() -> Result<(), String> {
        assert_eq!(
            ScaleSpec::parse("1920x1080")?,
            ScaleSpec::Exact {
                width: nz(1920)?,
                height: nz(1080)?,
            }
        );
        assert_eq!(
            ScaleSpec::parse("1280X?")?,
            ScaleSpec::FitWidth { width: nz(1280)? }
        );
        assert_eq!(
            ScaleSpec::parse("?x720")?,
            ScaleSpec::FitHeight { height: nz(720)? }
        );
        assert_eq!(
            ScaleSpec::parse(" FIT:640x480 ")?,
            ScaleSpec::FitBox {
                max_width: nz(640)?,
                max_height: nz(480)?,
            }
        );
        assert_eq!(
            ScaleSpec::from_str("1x2")?,
            ScaleSpec::parse("1x2").map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn rejects_bad_scale_specs() {
        for raw in [
            "",
            " ",
            "?",
            "x",
            "?x?",
            "0x10",
            "10x0",
            "-1x10",
            "10x-1",
            "10x10x10",
            "fit:?x10",
            "fit:0x10",
            "fit:10x?",
            "fitx10",
            "10x999999999999999999999999",
            "10 px x10",
            "10xabc",
            "fit:",
        ] {
            assert!(ScaleSpec::parse(raw).is_err(), "must reject '{raw}'");
        }
        assert!(matches!(
            ScaleSpec::parse("?x?"),
            Err(FilterError::InvalidScale { .. })
        ));
    }

    #[test]
    fn resolves_exact_and_rejects_unaligned() -> Result<(), String> {
        let dims = ScaleSpec::Exact {
            width: nz(1920)?,
            height: nz(1080)?,
        }
        .resolve(3840, 2160, 2, 4096)
        .map_err(|e| e.to_string())?;
        assert_eq!((dims.width().get(), dims.height().get()), (1920, 1080));
        assert!(matches!(
            ScaleSpec::Exact {
                width: nz(801)?,
                height: nz(600)?
            }
            .resolve(1600, 1200, 2, 4096),
            Err(FilterError::UnalignedExact { .. })
        ));
        assert!(matches!(
            ScaleSpec::Exact {
                width: nz(5000)?,
                height: nz(100)?
            }
            .resolve(6000, 200, 2, 4096),
            Err(FilterError::DimensionLimit { .. })
        ));
        Ok(())
    }

    #[test]
    fn resolves_aspect_fits_with_alignment() -> Result<(), String> {
        let dims = ScaleSpec::FitWidth { width: nz(640)? }
            .resolve(1920, 1080, 8, 4096)
            .map_err(|e| e.to_string())?;
        assert_eq!(dims.width().get(), 640);
        assert_eq!(dims.height().get() % 8, 0);
        assert_eq!(dims.height().get(), 360);

        // The explicit height is aligned too, so 361 rounds down to 360.
        let dims = ScaleSpec::FitHeight { height: nz(361)? }
            .resolve(1920, 1080, 4, 4096)
            .map_err(|e| e.to_string())?;
        assert_eq!(dims.height().get(), 360);
        assert_eq!(dims.width().get() % 4, 0);

        let dims = ScaleSpec::FitBox {
            max_width: nz(1000)?,
            max_height: nz(1000)?,
        }
        .resolve(1920, 1080, 7, 4096)
        .map_err(|e| e.to_string())?;
        assert!(dims.width().get() <= 1000);
        assert!(dims.height().get() <= 1000);
        assert_eq!(dims.width().get() % 7, 0);
        assert_eq!(dims.height().get() % 7, 0);
        Ok(())
    }

    #[test]
    fn derived_axis_rounds_directly_to_alignment() -> Result<(), String> {
        // Ideal height is 562.5: the nearest even multiple is 562, not 564
        // (what rounding to 563 and then aligning would produce).
        let dims = ScaleSpec::FitWidth { width: nz(1000)? }
            .resolve(1920, 1080, 2, 4096)
            .map_err(|e| e.to_string())?;
        assert_eq!((dims.width().get(), dims.height().get()), (1000, 562));

        let dims = ScaleSpec::FitHeight { height: nz(562)? }
            .resolve(1920, 1080, 2, 4096)
            .map_err(|e| e.to_string())?;
        assert_eq!((dims.width().get(), dims.height().get()), (1000, 562));

        // Exact aspect cases are unchanged.
        let dims = ScaleSpec::FitWidth { width: nz(640)? }
            .resolve(1920, 1080, 2, 4096)
            .map_err(|e| e.to_string())?;
        assert_eq!((dims.width().get(), dims.height().get()), (640, 360));
        Ok(())
    }

    #[test]
    fn fit_width_aligns_odd_width_and_derived_height() -> Result<(), String> {
        let dims = ScaleSpec::FitWidth { width: nz(1001)? }
            .resolve(1920, 1080, 2, 4096)
            .map_err(|e| e.to_string())?;
        assert_eq!(dims.width().get() % 2, 0);
        assert_eq!(dims.height().get() % 2, 0);
        Ok(())
    }

    #[test]
    fn fit_box_smaller_than_alignment_is_rejected() -> Result<(), String> {
        let result = ScaleSpec::FitBox {
            max_width: nz(3)?,
            max_height: nz(5)?,
        }
        .resolve(1920, 1080, 4, 4096);
        assert!(matches!(result, Err(FilterError::InvalidResolution { .. })));
        Ok(())
    }

    #[test]
    fn fit_box_larger_than_max_dim_respects_max_dim() -> Result<(), String> {
        let dims = ScaleSpec::FitBox {
            max_width: nz(8192)?,
            max_height: nz(8192)?,
        }
        .resolve(1920, 1080, 2, 4096)
        .map_err(|e| e.to_string())?;
        assert!(dims.width().get() <= 4096);
        assert!(dims.height().get() <= 4096);
        assert_eq!(dims.width().get() % 2, 0);
        assert_eq!(dims.height().get() % 2, 0);
        Ok(())
    }

    #[test]
    fn rejects_invalid_resolution_inputs() -> Result<(), String> {
        let spec = ScaleSpec::FitWidth { width: nz(640)? };
        assert!(matches!(
            spec.resolve(0, 100, 2, 100),
            Err(FilterError::InvalidResolution { .. })
        ));
        assert!(matches!(
            spec.resolve(100, 0, 2, 100),
            Err(FilterError::InvalidResolution { .. })
        ));
        assert!(matches!(
            spec.resolve(100, 100, 0, 100),
            Err(FilterError::InvalidResolution { .. })
        ));
        assert!(matches!(
            spec.resolve(100, 100, 4, 2),
            Err(FilterError::InvalidResolution { .. })
        ));
        // A width larger than max_dim is rejected even though the derived
        // height fits; overflow-safe scaling must not wrap around.
        assert!(matches!(
            ScaleSpec::FitWidth {
                width: nz(u32::MAX)?,
            }
            .resolve(u32::MAX, u32::MAX, 2, 4096),
            Err(FilterError::DimensionLimit { .. })
        ));
        Ok(())
    }

    #[test]
    fn parses_resize_algorithms() -> Result<(), String> {
        assert_eq!(
            ResizeAlgorithm::parse("BILINEAR")?,
            ResizeAlgorithm::Bilinear
        );
        assert_eq!(ResizeAlgorithm::parse("bicubic")?, ResizeAlgorithm::Bicubic);
        assert_eq!(
            ResizeAlgorithm::parse("lanczos3")?,
            ResizeAlgorithm::Lanczos3
        );
        assert_eq!(ResizeAlgorithm::default(), ResizeAlgorithm::Lanczos3);
        assert_eq!(ResizeAlgorithm::Lanczos3.cli_name(), "lanczos3");
        assert_eq!(
            ResizeAlgorithm::from_str("magic"),
            Err(FilterError::InvalidResizeAlgorithm {
                raw: "magic".to_owned()
            })
        );
        Ok(())
    }

    #[test]
    fn parses_speed_factors() -> Result<(), String> {
        for raw in ["2", "2x", "2X", "0.5", "0.5x", " 64x ", "0.0625"] {
            assert!(SpeedFactor::parse(raw).is_ok(), "must accept '{raw}'");
        }
        assert_eq!(SpeedFactor::parse("2x")?.get(), 2.0);
        assert!(!SpeedFactor::parse("2x")?.is_unity());
        assert!(SpeedFactor::new(1.0).map_err(|e| e.to_string())?.is_unity());
        // Every layer uses the same tolerance: a factor inside the epsilon is
        // unity, one outside it is a real speed change.
        assert!(SpeedFactor::new(1.000_000_5).is_ok_and(SpeedFactor::is_unity));
        assert!(SpeedFactor::new(0.999_999_5).is_ok_and(SpeedFactor::is_unity));
        assert!(SpeedFactor::is_unity_value(1.000_000_5));
        assert!(!SpeedFactor::is_unity_value(1.000_01));
        for raw in [
            "0", "64.0001", "0.06249", "-1", "nan", "inf", "x", "", "2x2",
        ] {
            assert!(SpeedFactor::parse(raw).is_err(), "must reject '{raw}'");
        }
        assert!(SpeedFactor::new(f64::NAN).is_err());
        assert_eq!(SpeedFactor::parse("2")?.to_string(), "2");
        Ok(())
    }

    #[test]
    fn parses_target_fps() -> Result<(), String> {
        assert_eq!(TargetFps::parse("29.97")?.get(), 29.97);
        assert_eq!(TargetFps::parse("60")?.get(), 60.0);
        let rational = TargetFps::parse("30000/1001")?.get();
        assert!((rational - 29.970_029_97).abs() < 1e-6);
        for raw in [
            "0", "1e-7", "1000.1", "-5", "nan", "inf", "1/0", "1/2/3", "a/b",
        ] {
            assert!(TargetFps::parse(raw).is_err(), "must reject '{raw}'");
        }
        assert!(TargetFps::new(f64::NAN).is_err());
        Ok(())
    }

    #[test]
    fn parses_fps_and_audio_modes() -> Result<(), String> {
        assert_eq!(FpsMode::parse("RESAMPLE")?, FpsMode::Resample);
        assert_eq!(FpsMode::parse("conform")?, FpsMode::Conform);
        assert_eq!(FpsMode::default(), FpsMode::Resample);
        assert_eq!(FpsMode::Conform.cli_name(), "conform");
        assert_eq!(
            AudioSpeedMode::parse("preserve-pitch")?,
            AudioSpeedMode::PreservePitch
        );
        assert_eq!(AudioSpeedMode::parse("RESAMPLE")?, AudioSpeedMode::Resample);
        assert_eq!(AudioSpeedMode::default(), AudioSpeedMode::PreservePitch);
        assert_eq!(AudioSpeedMode::Resample.cli_name(), "resample");
        assert!(FpsMode::parse("speed").is_err());
        assert!(AudioSpeedMode::parse("mute").is_err());
        Ok(())
    }

    #[test]
    fn builds_temporal_filters_from_options() -> Result<(), String> {
        let fps = TargetFps::parse("30")?;
        let speed = SpeedFactor::parse("2x")?;
        assert_eq!(
            TemporalFilter::from_options(None, None, FpsMode::Resample)?,
            None
        );
        assert_eq!(
            TemporalFilter::from_options(None, Some(fps), FpsMode::Resample)?,
            Some(TemporalFilter::ResampleFps { fps })
        );
        assert_eq!(
            TemporalFilter::from_options(Some(speed), Some(fps), FpsMode::Resample)?,
            Some(TemporalFilter::Speed {
                speed,
                output_fps: Some(fps)
            })
        );
        assert_eq!(
            TemporalFilter::from_options(None, Some(fps), FpsMode::Conform)?,
            Some(TemporalFilter::ConformFps { fps })
        );
        assert_eq!(
            TemporalFilter::from_options(Some(speed), None, FpsMode::Conform),
            Err(FilterError::ConflictingSpeedAndConform)
        );
        assert_eq!(
            TemporalFilter::from_options(None, None, FpsMode::Conform),
            Err(FilterError::ConformRequiresFps)
        );
        Ok(())
    }

    #[test]
    fn computes_effective_speed() -> Result<(), String> {
        let fps = TargetFps::parse("30")?;
        let speed = SpeedFactor::parse("2x")?;
        assert_eq!(
            TemporalFilter::ResampleFps { fps }.effective_speed(25.0)?,
            1.0
        );
        assert_eq!(
            TemporalFilter::Speed {
                speed,
                output_fps: None
            }
            .effective_speed(25.0)?,
            2.0
        );
        let conform = TemporalFilter::ConformFps { fps };
        assert!((conform.effective_speed(60.0)? - 0.5).abs() < f64::EPSILON);
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            assert!(matches!(
                conform.effective_speed(bad),
                Err(FilterError::InvalidSourceFps { .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn chain_states_are_classified_correctly() -> Result<(), String> {
        let image = ImageFilterChain::default();
        assert!(image.is_empty());
        let image = ImageFilterChain::new(
            Some(ScaleSpec::FitWidth { width: nz(640)? }),
            ResizeAlgorithm::Bilinear,
        );
        assert!(!image.is_empty());
        assert_eq!(image.scale(), Some(ScaleSpec::FitWidth { width: nz(640)? }));
        assert_eq!(image.algorithm(), ResizeAlgorithm::Bilinear);

        let video = VideoFilterChain::default();
        assert!(video.is_empty());
        assert!(!video.has_pixel_filters());
        assert!(!video.has_temporal_filters());

        let video = VideoFilterChain::new(
            None,
            ResizeAlgorithm::Bilinear,
            Some(TemporalFilter::ResampleFps {
                fps: TargetFps::parse("30")?,
            }),
            AudioSpeedMode::Resample,
        );
        assert!(!video.is_empty());
        assert!(video.has_pixel_filters());
        assert!(video.has_temporal_filters());
        assert_eq!(
            video.temporal(),
            Some(TemporalFilter::ResampleFps {
                fps: TargetFps::parse("30")?
            })
        );
        assert_eq!(video.audio_speed_mode(), AudioSpeedMode::Resample);

        let audio = AudioFilterChain::default();
        assert!(audio.is_empty());
        let audio =
            AudioFilterChain::new(Some(SpeedFactor::parse("2x")?), AudioSpeedMode::Resample)?;
        assert!(AudioFilterChain::new(None, AudioSpeedMode::Resample).is_err());
        assert!(!audio.is_empty());
        assert_eq!(audio.speed(), Some(SpeedFactor::parse("2x")?));
        assert_eq!(audio.speed_mode(), AudioSpeedMode::Resample);
        Ok(())
    }
}
