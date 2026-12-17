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
use crate::json::{JsonValue, ToJson};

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
    /// A crop specification was malformed or out of bounds.
    InvalidCrop { raw: String, reason: String },
    /// A pad specification was malformed or out of bounds.
    InvalidPad { raw: String, reason: String },
    /// A rotate angle was neither 90, 180, nor 270.
    InvalidRotate { raw: String },
    /// A flip axis was neither `h` nor `v`.
    InvalidFlip { raw: String },
    /// A trim range was malformed, empty, or not exactly representable in µs.
    InvalidTrim { raw: String, reason: String },
    /// A trim range selected no samples/frames.
    EmptyTrim,
    /// A volume gain was non-finite, negative, or too large.
    InvalidVolume { raw: String },
    /// A colour string was neither a named colour nor `#RRGGBB`.
    InvalidColor { raw: String },
    /// A pad colour needs a supported YUV matrix/range conversion.
    UnsupportedColorMatrix,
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
            Self::InvalidCrop { raw, reason } => {
                write!(f, "invalid crop '{raw}': {reason}")
            }
            Self::InvalidPad { raw, reason } => write!(f, "invalid pad '{raw}': {reason}"),
            Self::InvalidRotate { raw } => {
                write!(f, "invalid rotate '{raw}' (expected 90, 180, or 270)")
            }
            Self::InvalidFlip { raw } => {
                write!(f, "invalid flip '{raw}' (expected h or v)")
            }
            Self::InvalidTrim { raw, reason } => {
                write!(f, "invalid trim '{raw}': {reason}")
            }
            Self::EmptyTrim => f.write_str("trim range is empty; start must be before end"),
            Self::InvalidVolume { raw } => write!(
                f,
                "invalid volume '{raw}' (expected a finite non-negative linear factor or a bounded dB value)"
            ),
            Self::InvalidColor { raw } => {
                write!(
                    f,
                    "invalid colour '{raw}' (expected black, white, or #RRGGBB)"
                )
            }
            Self::UnsupportedColorMatrix => f.write_str(
                "padding colour cannot be converted with an unsupported YUV matrix/range",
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

/// YUV→RGB matrix signalled by a source bitstream. `Unsupported` carries the
/// raw H.273 code so a pad colour conversion can reject it explicitly rather
/// than silently guessing a matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YuvMatrix {
    #[default]
    Bt601,
    Bt709,
    Bt2020,
    Unsupported(u8),
}

/// Luma range signalled by a source bitstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YuvRange {
    #[default]
    Limited,
    Full,
}

/// Signalled colour description carried with each decoded frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct YuvColor {
    pub matrix: YuvMatrix,
    pub range: YuvRange,
    /// False only when the source bitstream does not signal colour at all.
    pub signalled: bool,
}

impl YuvColor {
    #[must_use]
    pub const fn specified(matrix: YuvMatrix, range: YuvRange) -> Self {
        Self {
            matrix,
            range,
            signalled: true,
        }
    }
}

impl fmt::Display for YuvColor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let matrix = match self.matrix {
            YuvMatrix::Bt601 => "bt601",
            YuvMatrix::Bt709 => "bt709",
            YuvMatrix::Bt2020 => "bt2020",
            YuvMatrix::Unsupported(code) => return write!(f, "yuv(matrix={code})"),
        };
        let range = match self.range {
            YuvRange::Limited => "limited",
            YuvRange::Full => "full",
        };
        write!(f, "{matrix}/{range}")
    }
}

/// An 8-bit RGB colour used for padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RgbColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl RgbColor {
    /// Opaque black, the default pad colour.
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0 };
    /// Opaque white.
    pub const WHITE: Self = Self {
        r: 255,
        g: 255,
        b: 255,
    };

    /// Parses `black`, `white`, or `#RRGGBB` (case-insensitive hex).
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidColor`] for any other string.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "black" => return Ok(Self::BLACK),
            "white" => return Ok(Self::WHITE),
            _ => {}
        }
        let hex = trimmed
            .strip_prefix('#')
            .ok_or_else(|| FilterError::InvalidColor {
                raw: raw.to_owned(),
            })?;
        if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(FilterError::InvalidColor {
                raw: raw.to_owned(),
            });
        }
        let value = u32::from_str_radix(hex, 16).map_err(|_| FilterError::InvalidColor {
            raw: raw.to_owned(),
        })?;
        Ok(Self {
            r: u8::try_from(value >> 16).unwrap_or(u8::MAX),
            g: u8::try_from((value >> 8) & 0xff).unwrap_or(u8::MAX),
            b: u8::try_from(value & 0xff).unwrap_or(u8::MAX),
        })
    }

    /// Converts this colour to 8-bit YUV using the source matrix and range.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::UnsupportedColorMatrix`] for an unsupported
    /// signalled matrix: guessing would silently change the pad colour.
    #[allow(
        clippy::many_single_char_names,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "standard RGB/YUV matrix coefficient notation and a clamped 0..=255 conversion"
    )]
    pub fn to_yuv(self, matrix: YuvMatrix, range: YuvRange) -> Result<(u8, u8, u8), FilterError> {
        let (kr, kb) = match matrix {
            YuvMatrix::Bt601 => (0.299_f64, 0.114_f64),
            YuvMatrix::Bt709 => (0.2126_f64, 0.0722_f64),
            YuvMatrix::Bt2020 => (0.2627_f64, 0.0593_f64),
            YuvMatrix::Unsupported(_) => return Err(FilterError::UnsupportedColorMatrix),
        };
        let kg = 1.0 - kr - kb;
        let r = f64::from(self.r) / 255.0;
        let g = f64::from(self.g) / 255.0;
        let b = f64::from(self.b) / 255.0;
        let y = kr * r + kg * g + kb * b;
        let u = (b - y) / (2.0 * (1.0 - kb));
        let v = (r - y) / (2.0 * (1.0 - kr));
        let (y_scale, y_offset, c_scale, c_offset) = match range {
            YuvRange::Limited => (219.0_f64, 16.0_f64, 224.0_f64, 128.0_f64),
            YuvRange::Full => (255.0_f64, 0.0_f64, 255.0_f64, 128.0_f64),
        };
        let byte = |value: f64| -> u8 { value.round().clamp(0.0, 255.0) as u8 };
        Ok((
            byte(y * y_scale + y_offset),
            byte(u * c_scale + c_offset),
            byte(v * c_scale + c_offset),
        ))
    }
}

impl fmt::Display for RgbColor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::BLACK {
            f.write_str("black")
        } else if *self == Self::WHITE {
            f.write_str("white")
        } else {
            write!(f, "#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
        }
    }
}

impl std::str::FromStr for RgbColor {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A validated crop rectangle in source pixels.
///
/// Dimensions use [`NonZeroU32`] so a zero-area crop cannot be constructed at
/// all; offsets stay plain `u32` because `+0+0` is legal. Alignment and source
/// bounds are still checked by [`Self::resolve`], which depends on the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropSpec {
    pub width: NonZeroU32,
    pub height: NonZeroU32,
    pub x: u32,
    pub y: u32,
}

impl CropSpec {
    /// Parses `WxH+X+Y`; width and height must be positive whole numbers, while
    /// the x and y offsets may be zero (`+0+0` is valid). Source-dependent
    /// bounds are checked separately by [`Self::resolve`].
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidCrop`] for malformed input, zero or
    /// non-numeric width/height, or non-numeric offsets.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let invalid = |reason: String| FilterError::InvalidCrop {
            raw: raw.to_owned(),
            reason,
        };
        let parts: Vec<&str> = raw.trim().split('+').collect();
        if parts.len() != 3 {
            return Err(invalid("expected WxH+X+Y".to_owned()));
        }
        let dimensions: Vec<&str> = parts[0].split(['x', 'X']).collect();
        if dimensions.len() != 2 {
            return Err(invalid("expected WxH before the offset".to_owned()));
        }
        let parse = |value: &str, label: &str| {
            let value = value.trim();
            if value.is_empty() {
                return Err(invalid(format!("{label} must not be empty")));
            }
            let parsed = value
                .parse::<u32>()
                .map_err(|err| invalid(format!("{label} '{value}' is invalid: {err}")))?;
            NonZeroU32::new(parsed)
                .ok_or_else(|| invalid(format!("{label} must be greater than zero")))
        };
        let width = parse(dimensions[0], "width")?;
        let height = parse(dimensions[1], "height")?;
        // Offsets may legitimately be zero, so they use a separate parser.
        let offset = |value: &str, label: &str| {
            let value = value.trim();
            if value.is_empty() {
                return Err(invalid(format!("{label} must not be empty")));
            }
            value
                .parse::<u32>()
                .map_err(|err| invalid(format!("{label} '{value}' is invalid: {err}")))
        };
        Ok(Self {
            width,
            height,
            x: offset(parts[1], "x")?,
            y: offset(parts[2], "y")?,
        })
    }

    /// Validates this crop against a source geometry and pixel alignment.
    ///
    /// All four components must be divisible by `alignment`; YUV420 and NV12
    /// pass `2` so chroma planes stay aligned.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidCrop`] for zero source dimensions, zero
    /// alignment, out-of-bounds rectangles, or misaligned components.
    pub fn resolve(self, src_w: u32, src_h: u32, alignment: u32) -> Result<Self, FilterError> {
        let invalid = |reason: String| FilterError::InvalidCrop {
            raw: self.to_string(),
            reason,
        };
        if src_w == 0 || src_h == 0 {
            return Err(invalid("source dimensions must be non-zero".to_owned()));
        }
        if alignment == 0 {
            return Err(invalid("alignment must be greater than zero".to_owned()));
        }
        for (label, value) in [
            ("width", self.width.get()),
            ("height", self.height.get()),
            ("x", self.x),
            ("y", self.y),
        ] {
            if value % alignment != 0 {
                return Err(invalid(format!(
                    "{label} {value} is not divisible by alignment {alignment}"
                )));
            }
        }
        if self.width.get() > src_w.saturating_sub(self.x)
            || self.height.get() > src_h.saturating_sub(self.y)
        {
            return Err(invalid(format!(
                "crop {}x{}+{}+{} exceeds source {src_w}x{src_h}",
                self.width, self.height, self.x, self.y
            )));
        }
        Ok(self)
    }
}

impl fmt::Display for CropSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}+{}+{}", self.width, self.height, self.x, self.y)
    }
}

impl std::str::FromStr for CropSpec {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A validated pad request. Explicit offsets are optional; when absent the
/// source is centred and the offset is rounded down to the alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadSpec {
    pub width: u32,
    pub height: u32,
    pub x: Option<u32>,
    pub y: Option<u32>,
    pub color: RgbColor,
}

impl PadSpec {
    /// Parses `WxH`, `WxH:color`, `WxH:X:Y` or `WxH:X:Y:color`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidPad`] for malformed or zero input.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let invalid = |reason: String| FilterError::InvalidPad {
            raw: raw.to_owned(),
            reason,
        };
        let parts: Vec<&str> = raw.trim().split(':').collect();
        if parts.is_empty() || parts.len() > 4 {
            return Err(invalid("expected WxH[:X:Y][:color]".to_owned()));
        }
        let dimensions: Vec<&str> = parts[0].split(['x', 'X']).collect();
        if dimensions.len() != 2 {
            return Err(invalid("expected WxH before any offset".to_owned()));
        }
        let dimension = |value: &str, label: &str| {
            let value = value.trim();
            if value.is_empty() {
                return Err(invalid(format!("{label} must not be empty")));
            }
            let parsed = value
                .parse::<u32>()
                .map_err(|err| invalid(format!("{label} '{value}' is invalid: {err}")))?;
            if parsed == 0 {
                return Err(invalid(format!("{label} must be greater than zero")));
            }
            Ok(parsed)
        };
        let width = dimension(dimensions[0], "width")?;
        let height = dimension(dimensions[1], "height")?;

        let (x, y, color_part) = match parts.len() {
            1 => (None, None, None),
            2 => (None, None, Some(parts[1])),
            3 => {
                let offset = |value: &str, label: &str| {
                    let value = value.trim();
                    if value.is_empty() {
                        return Err(invalid(format!("{label} must not be empty")));
                    }
                    value
                        .parse::<u32>()
                        .map_err(|err| invalid(format!("{label} '{value}' is invalid: {err}")))
                };
                (
                    Some(offset(parts[1], "x")?),
                    Some(offset(parts[2], "y")?),
                    None,
                )
            }
            _ => {
                let offset = |value: &str, label: &str| {
                    let value = value.trim();
                    if value.is_empty() {
                        return Err(invalid(format!("{label} must not be empty")));
                    }
                    value
                        .parse::<u32>()
                        .map_err(|err| invalid(format!("{label} '{value}' is invalid: {err}")))
                };
                (
                    Some(offset(parts[1], "x")?),
                    Some(offset(parts[2], "y")?),
                    Some(parts[3]),
                )
            }
        };
        let color = match color_part {
            Some(raw_color) if !raw_color.trim().is_empty() => RgbColor::parse(raw_color)
                .map_err(|err| invalid(format!("invalid colour: {err}")))?,
            _ => RgbColor::BLACK,
        };
        if x.is_some() != y.is_some() {
            return Err(invalid("x and y offsets must be given together".to_owned()));
        }
        Ok(Self {
            width,
            height,
            x,
            y,
            color,
        })
    }

    /// Validates this pad against the post-scale/rotate source geometry.
    ///
    /// The target canvas must be at least as large as the source on both axes
    /// and divisible by `alignment`. Centred offsets are rounded down to the
    /// alignment; explicit offsets must be aligned and leave the source inside
    /// the canvas. The pad colour is converted with the signalled YUV
    /// matrix/range, rejecting unsupported matrices.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidPad`] or
    /// [`FilterError::UnsupportedColorMatrix`] for an illegal combination.
    pub fn resolve(
        self,
        src_w: u32,
        src_h: u32,
        alignment: u32,
        matrix: YuvMatrix,
        range: YuvRange,
    ) -> Result<PadRect, FilterError> {
        let invalid = |reason: String| FilterError::InvalidPad {
            raw: self.to_string(),
            reason,
        };
        if src_w == 0 || src_h == 0 || alignment == 0 {
            return Err(invalid(
                "source dimensions and alignment must be non-zero".to_owned(),
            ));
        }
        if self.width < src_w || self.height < src_h {
            return Err(invalid(format!(
                "pad {}x{} is smaller than source {src_w}x{src_h}",
                self.width, self.height
            )));
        }
        if !self.width.is_multiple_of(alignment) || !self.height.is_multiple_of(alignment) {
            return Err(invalid(format!(
                "pad dimensions must be divisible by alignment {alignment}"
            )));
        }
        let (x, y) = match (self.x, self.y) {
            (Some(x), Some(y)) => {
                if !x.is_multiple_of(alignment) || !y.is_multiple_of(alignment) {
                    return Err(invalid(format!(
                        "pad offsets must be divisible by alignment {alignment}"
                    )));
                }
                (x, y)
            }
            (None, None) => (
                ((self.width - src_w) / 2 / alignment) * alignment,
                ((self.height - src_h) / 2 / alignment) * alignment,
            ),
            _ => return Err(invalid("x and y offsets must be given together".to_owned())),
        };
        if x > self.width.saturating_sub(src_w) || y > self.height.saturating_sub(src_h) {
            return Err(invalid(format!(
                "pad offset {x}:{y} places {src_w}x{src_h} outside {}x{}",
                self.width, self.height
            )));
        }
        let (y_plane, u_plane, v_plane) = self.color.to_yuv(matrix, range)?;
        Ok(PadRect {
            width: self.width,
            height: self.height,
            x,
            y,
            y_plane,
            u_plane,
            v_plane,
        })
    }
}

impl fmt::Display for PadSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)?;
        if let (Some(x), Some(y)) = (self.x, self.y) {
            write!(f, ":{x}:{y}")?;
        }
        if self.color != RgbColor::BLACK {
            write!(f, ":{}", self.color)?;
        }
        Ok(())
    }
}

impl std::str::FromStr for PadSpec {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Fully resolved pad geometry and YUV fill colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadRect {
    pub width: u32,
    pub height: u32,
    pub x: u32,
    pub y: u32,
    pub y_plane: u8,
    pub u_plane: u8,
    pub v_plane: u8,
}

/// A 90-degree multiple rotation. 180 degrees keeps the source geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RotateAngle {
    Deg90,
    #[default]
    Deg180,
    Deg270,
}

impl RotateAngle {
    /// Parses `90`, `180`, or `270`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidRotate`] for any other value.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        match raw.trim() {
            "90" => Ok(Self::Deg90),
            "180" => Ok(Self::Deg180),
            "270" => Ok(Self::Deg270),
            _ => Err(FilterError::InvalidRotate {
                raw: raw.to_owned(),
            }),
        }
    }

    /// Applies the rotation to a source geometry.
    #[must_use]
    pub const fn dimensions(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Deg90 | Self::Deg270 => (height, width),
            Self::Deg180 => (width, height),
        }
    }
}

impl fmt::Display for RotateAngle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deg90 => f.write_str("90"),
            Self::Deg180 => f.write_str("180"),
            Self::Deg270 => f.write_str("270"),
        }
    }
}

impl std::str::FromStr for RotateAngle {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Axis about which a frame is mirrored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlipAxis {
    /// Mirror left-to-right.
    Horizontal,
    /// Mirror top-to-bottom.
    Vertical,
}

impl FlipAxis {
    /// Parses `h`, `v`, `horizontal`, or `vertical`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidFlip`] for any other value.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "h" | "horizontal" => Ok(Self::Horizontal),
            "v" | "vertical" => Ok(Self::Vertical),
            _ => Err(FilterError::InvalidFlip {
                raw: raw.to_owned(),
            }),
        }
    }
}

impl fmt::Display for FlipAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Horizontal => f.write_str("h"),
            Self::Vertical => f.write_str("v"),
        }
    }
}

impl std::str::FromStr for FlipAxis {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// An exact microsecond time range, parsed without floating-point arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrimRange {
    start_us: u64,
    end_us: u64,
}

fn parse_seconds_us(raw: &str) -> Result<u64, FilterError> {
    let invalid = |reason: String| FilterError::InvalidTrim {
        raw: raw.to_owned(),
        reason,
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(invalid("time must not be empty".to_owned()));
    }
    let (whole, fraction) = match raw.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (raw, None),
    };
    if whole.is_empty() || !whole.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid(format!("'{raw}' is not a non-negative time")));
    }
    let seconds = whole
        .parse::<u64>()
        .map_err(|err| invalid(format!("invalid seconds: {err}")))?;
    let micros = match fraction {
        None => 0,
        Some(fraction) => {
            if fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(invalid(format!("'{raw}' has an invalid fractional part")));
            }
            // More than six digits cannot be represented exactly in µs.
            if fraction.len() > 6 {
                return Err(invalid(
                    "fractional seconds must be at most 6 digits".to_owned(),
                ));
            }
            let digits = fraction
                .parse::<u32>()
                .map_err(|err| invalid(format!("invalid fractional seconds: {err}")))?;
            digits * 10_u32.pow(u32::try_from(6 - fraction.len()).unwrap_or(0))
        }
    };
    seconds
        .checked_mul(1_000_000)
        .and_then(|value| value.checked_add(u64::from(micros)))
        .ok_or_else(|| invalid("time is too large".to_owned()))
}

fn parse_clock_us(raw: &str) -> Result<u64, FilterError> {
    let invalid = |reason: String| FilterError::InvalidTrim {
        raw: raw.to_owned(),
        reason,
    };
    let parts: Vec<&str> = raw.trim().split(':').collect();
    if parts.len() == 1 {
        return parse_seconds_us(parts[0]);
    }
    if parts.len() != 2 && parts.len() != 3 {
        return Err(invalid("expected MM:SS or HH:MM:SS".to_owned()));
    }
    let unit = |value: &str| -> Result<u64, FilterError> {
        let value = value.trim();
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(invalid(format!("'{value}' is not a whole number")));
        }
        value
            .parse::<u64>()
            .map_err(|err| invalid(format!("invalid time component: {err}")))
    };
    let (hours, minutes, seconds) = if parts.len() == 2 {
        (0, unit(parts[0])?, parse_seconds_us(parts[1])?)
    } else {
        (
            unit(parts[0])?,
            unit(parts[1])?,
            parse_seconds_us(parts[2])?,
        )
    };
    if minutes >= 60 || seconds >= 60_000_000 {
        return Err(invalid(
            "minutes and seconds must be less than 60".to_owned(),
        ));
    }
    hours
        .checked_mul(3_600_000_000)
        .and_then(|value| value.checked_add(minutes * 60_000_000))
        .and_then(|value| value.checked_add(seconds))
        .ok_or_else(|| invalid("time is too large".to_owned()))
}

impl TrimRange {
    /// Parses `start..end` where each endpoint is seconds (`1.5`) or a clock
    /// (`HH:MM:SS.mmm` / `MM:SS.mmm`).
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidTrim`] for malformed, non-exact, or
    /// reversed ranges, and [`FilterError::EmptyTrim`] for equal endpoints.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let invalid = |reason: String| FilterError::InvalidTrim {
            raw: raw.to_owned(),
            reason,
        };
        let parts: Vec<&str> = raw.trim().split("..").collect();
        if parts.len() != 2 {
            return Err(invalid("expected start..end".to_owned()));
        }
        let start_us = parse_clock_us(parts[0])?;
        let end_us = parse_clock_us(parts[1])?;
        if start_us > end_us {
            return Err(invalid("start must not be after end".to_owned()));
        }
        if start_us == end_us {
            return Err(FilterError::EmptyTrim);
        }
        Ok(Self { start_us, end_us })
    }

    /// Creates a range from exact microsecond endpoints.
    ///
    /// This is the constructor for callers that already hold validated integer
    /// times (for example a mobile FFI record in milliseconds) and must not
    /// round-trip through text parsing.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidTrim`] when `start_us > end_us` and
    /// [`FilterError::EmptyTrim`] when they are equal.
    pub fn from_micros(start_us: u64, end_us: u64) -> Result<Self, FilterError> {
        if start_us > end_us {
            return Err(FilterError::InvalidTrim {
                raw: format!("{start_us}..{end_us}"),
                reason: "start must not be after end".to_owned(),
            });
        }
        if start_us == end_us {
            return Err(FilterError::EmptyTrim);
        }
        Ok(Self { start_us, end_us })
    }

    #[must_use]
    pub const fn start_us(self) -> u64 {
        self.start_us
    }

    #[must_use]
    pub const fn end_us(self) -> u64 {
        self.end_us
    }

    #[must_use]
    pub const fn duration_us(self) -> u64 {
        self.end_us - self.start_us
    }

    /// Whether a presentation timestamp falls inside this range.
    #[must_use]
    pub fn contains(self, pts_us: i64) -> bool {
        let Ok(pts) = u64::try_from(pts_us) else {
            return false;
        };
        pts >= self.start_us && pts < self.end_us
    }
}

impl fmt::Display for TrimRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}..{}",
            format_us(self.start_us),
            format_us(self.end_us)
        )
    }
}

fn format_us(micros: u64) -> String {
    let seconds = micros / 1_000_000;
    let fraction = micros % 1_000_000;
    if fraction == 0 {
        format!("{seconds}")
    } else {
        let padded = format!("{fraction:06}");
        let trimmed = padded.trim_end_matches('0');
        format!("{seconds}.{trimmed}")
    }
}

impl std::str::FromStr for TrimRange {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// A validated linear audio gain, optionally parsed from decibels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeGain(f64);

impl VolumeGain {
    /// Unity gain: no volume change.
    pub const UNITY: Self = Self(1.0);
    /// Largest accepted linear gain (equivalent to +40 dB).
    pub const MAX_LINEAR: f64 = 100.0;
    /// Largest accepted dB gain.
    pub const MAX_DB: f64 = 40.0;
    /// Smallest accepted dB gain (silence).
    pub const MIN_DB: f64 = -120.0;
    /// Shared tolerance for deciding whether a gain is effectively `1.0`.
    pub const UNITY_EPSILON: f64 = 1e-6;

    /// Creates a validated linear gain.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidVolume`] for a non-finite, negative, or
    /// oversized gain.
    pub fn new(gain: f64) -> Result<Self, FilterError> {
        if !gain.is_finite() || gain < 0.0 || gain > Self::MAX_LINEAR {
            return Err(FilterError::InvalidVolume {
                raw: gain.to_string(),
            });
        }
        Ok(Self(gain))
    }

    /// Parses a linear factor or a signed dB value suffixed with `dB`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidVolume`] for malformed or out-of-range
    /// input, including dB values that would overflow linear gain.
    pub fn parse(raw: &str) -> Result<Self, FilterError> {
        let trimmed = raw.trim();
        let invalid = || FilterError::InvalidVolume {
            raw: raw.to_owned(),
        };
        let db = if trimmed.to_ascii_lowercase().ends_with("db") {
            trimmed.get(..trimmed.len().saturating_sub(2))
        } else {
            None
        };
        if let Some(db) = db {
            let value = db.trim().parse::<f64>().map_err(|_| invalid())?;
            if !value.is_finite() || !(Self::MIN_DB..=Self::MAX_DB).contains(&value) {
                return Err(invalid());
            }
            let gain = 10_f64.powf(value / 20.0);
            if !gain.is_finite() || gain > Self::MAX_LINEAR {
                return Err(invalid());
            }
            return Self::new(gain).map_err(|_| invalid());
        }
        let number = trimmed.strip_suffix(['x', 'X']).unwrap_or(trimmed).trim();
        let gain = number.parse::<f64>().map_err(|_| invalid())?;
        Self::new(gain).map_err(|_| invalid())
    }

    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// Whether a linear gain is effectively unity.
    #[must_use]
    pub fn is_unity(self) -> bool {
        (self.0 - 1.0).abs() <= Self::UNITY_EPSILON
    }
}

impl fmt::Display for VolumeGain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::str::FromStr for VolumeGain {
    type Err = FilterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// How a source image is resized before encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
pub struct ImageFilterChain {
    scale: Option<ScaleSpec>,
    algorithm: ResizeAlgorithm,
    crop: Option<CropSpec>,
    pad: Option<PadSpec>,
    rotate: Option<RotateAngle>,
    flip: Option<FlipAxis>,
}

impl ImageFilterChain {
    #[must_use]
    pub const fn new(scale: Option<ScaleSpec>, algorithm: ResizeAlgorithm) -> Self {
        Self {
            scale,
            algorithm,
            crop: None,
            pad: None,
            rotate: None,
            flip: None,
        }
    }

    #[must_use]
    pub const fn with_crop(mut self, crop: CropSpec) -> Self {
        self.crop = Some(crop);
        self
    }

    #[must_use]
    pub const fn with_pad(mut self, pad: PadSpec) -> Self {
        self.pad = Some(pad);
        self
    }

    #[must_use]
    pub const fn with_rotate(mut self, rotate: RotateAngle) -> Self {
        self.rotate = Some(rotate);
        self
    }

    #[must_use]
    pub const fn with_flip(mut self, flip: FlipAxis) -> Self {
        self.flip = Some(flip);
        self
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
    pub const fn crop(self) -> Option<CropSpec> {
        self.crop
    }

    #[must_use]
    pub const fn pad(self) -> Option<PadSpec> {
        self.pad
    }

    #[must_use]
    pub const fn rotate(self) -> Option<RotateAngle> {
        self.rotate
    }

    #[must_use]
    pub const fn flip(self) -> Option<FlipAxis> {
        self.flip
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.scale.is_none()
            && self.algorithm as u8 == ResizeAlgorithm::Lanczos3 as u8
            && self.crop.is_none()
            && self.pad.is_none()
            && self.rotate.is_none()
            && self.flip.is_none()
    }

    /// True when a pixel motion (crop, rotate, flip or pad) is requested.
    #[must_use]
    pub const fn has_spatial_filters(self) -> bool {
        self.crop.is_some() || self.pad.is_some() || self.rotate.is_some() || self.flip.is_some()
    }

    /// Resolves the final geometry in the canonical order
    /// `crop -> rotate/flip -> scale -> pad`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] for an invalid crop, an unresolvable scale, an
    /// out-of-bounds pad, or dimensions outside the codec-facing axis limit.
    pub fn resolve_dimensions(
        self,
        src_w: u32,
        src_h: u32,
        alignment: u32,
    ) -> Result<(u32, u32), FilterError> {
        let (mut width, mut height) = match self.crop {
            Some(crop) => {
                let crop = crop.resolve(src_w, src_h, alignment)?;
                (crop.width.get(), crop.height.get())
            }
            None => (src_w, src_h),
        };
        if let Some(rotate) = self.rotate {
            (width, height) = rotate.dimensions(width, height);
        }
        // A flip is geometry-neutral and deliberately has no step here.
        if let Some(scale) = self.scale {
            let resolved = scale.resolve(width, height, alignment, u32::MAX)?;
            width = resolved.width().get();
            height = resolved.height().get();
        }
        if let Some(pad) = self.pad {
            let rect = pad.resolve(
                width,
                height,
                alignment,
                YuvMatrix::Bt601,
                YuvRange::Limited,
            )?;
            width = rect.width;
            height = rect.height;
        }
        Ok((width, height))
    }
}

impl fmt::Display for ImageFilterChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut wrote = false;
        if let Some(crop) = self.crop {
            write!(f, "crop {crop}")?;
            wrote = true;
        }
        if let Some(rotate) = self.rotate {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "rotate {rotate}")?;
            wrote = true;
        }
        if let Some(flip) = self.flip {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "flip {flip}")?;
            wrote = true;
        }
        if let Some(scale) = self.scale {
            if wrote {
                f.write_str(", ")?;
            }
            if self.algorithm == ResizeAlgorithm::Lanczos3 {
                write!(f, "scale {scale}")?;
            } else {
                write!(f, "scale {scale} ({})", self.algorithm)?;
            }
            wrote = true;
        } else if self.algorithm != ResizeAlgorithm::Lanczos3 {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "{} resize", self.algorithm)?;
            wrote = true;
        }
        if let Some(pad) = self.pad {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "pad {pad}")?;
            wrote = true;
        }
        if !wrote {
            f.write_str("no image filters")?;
        }
        Ok(())
    }
}

/// A validated chain of video filters. Pixel and temporal filters are tracked
/// separately so plan validation can reject each family independently.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoFilterChain {
    scale: Option<ScaleSpec>,
    algorithm: ResizeAlgorithm,
    temporal: Option<TemporalFilter>,
    audio_speed_mode: AudioSpeedMode,
    crop: Option<CropSpec>,
    pad: Option<PadSpec>,
    rotate: Option<RotateAngle>,
    flip: Option<FlipAxis>,
    trim: Option<TrimRange>,
    volume: Option<VolumeGain>,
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
            crop: None,
            pad: None,
            rotate: None,
            flip: None,
            trim: None,
            volume: None,
        }
    }

    /// Attaches the image-space stages shared with `ImageFilterChain`.
    #[must_use]
    pub const fn with_image_filters(mut self, image: ImageFilterChain) -> Self {
        self.scale = image.scale;
        self.algorithm = image.algorithm;
        self.crop = image.crop;
        self.pad = image.pad;
        self.rotate = image.rotate;
        self.flip = image.flip;
        self
    }

    /// Sets the temporal filter while preserving every spatial stage.
    #[must_use]
    pub const fn with_temporal(mut self, temporal: Option<TemporalFilter>) -> Self {
        self.temporal = temporal;
        self
    }

    /// Sets a streaming trim applied before speed/FPS retiming.
    #[must_use]
    pub const fn with_trim(mut self, trim: TrimRange) -> Self {
        self.trim = Some(trim);
        self
    }

    /// Sets a linear audio volume gain.
    #[must_use]
    pub const fn with_volume(mut self, volume: VolumeGain) -> Self {
        self.volume = Some(volume);
        self
    }

    #[must_use]
    pub const fn crop(self) -> Option<CropSpec> {
        self.crop
    }

    #[must_use]
    pub const fn pad(self) -> Option<PadSpec> {
        self.pad
    }

    #[must_use]
    pub const fn rotate(self) -> Option<RotateAngle> {
        self.rotate
    }

    #[must_use]
    pub const fn flip(self) -> Option<FlipAxis> {
        self.flip
    }

    #[must_use]
    pub const fn trim(self) -> Option<TrimRange> {
        self.trim
    }

    #[must_use]
    pub const fn volume(self) -> Option<VolumeGain> {
        self.volume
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
            && self.crop.is_none()
            && self.pad.is_none()
            && self.rotate.is_none()
            && self.flip.is_none()
            && self.trim.is_none()
            && self.volume.is_none()
    }

    #[must_use]
    pub const fn has_pixel_filters(self) -> bool {
        self.scale.is_some()
            || self.algorithm as u8 != ResizeAlgorithm::Lanczos3 as u8
            || self.crop.is_some()
            || self.pad.is_some()
            || self.rotate.is_some()
            || self.flip.is_some()
    }

    #[must_use]
    pub const fn has_temporal_filters(self) -> bool {
        self.temporal.is_some() || self.trim.is_some()
    }

    /// Resolves the final video geometry in the canonical filter order.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] for any invalid spatial stage.
    pub fn resolve_dimensions(
        self,
        src_w: u32,
        src_h: u32,
        alignment: u32,
    ) -> Result<(u32, u32), FilterError> {
        self.as_image_chain()
            .resolve_dimensions(src_w, src_h, alignment)
    }

    /// Views the spatial stages of this chain as an image chain.
    #[must_use]
    pub const fn as_image_chain(self) -> ImageFilterChain {
        ImageFilterChain {
            scale: self.scale,
            algorithm: self.algorithm,
            crop: self.crop,
            pad: self.pad,
            rotate: self.rotate,
            flip: self.flip,
        }
    }
}

impl Default for VideoFilterChain {
    fn default() -> Self {
        Self {
            scale: None,
            algorithm: ResizeAlgorithm::Lanczos3,
            temporal: None,
            audio_speed_mode: AudioSpeedMode::PreservePitch,
            crop: None,
            pad: None,
            rotate: None,
            flip: None,
            trim: None,
            volume: None,
        }
    }
}

impl fmt::Display for VideoFilterChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut wrote = false;
        if self.has_pixel_filters() {
            write!(f, "{}", self.as_image_chain())?;
            wrote = true;
        }
        if let Some(trim) = self.trim {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "trim {trim}")?;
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
        if let Some(volume) = self.volume {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "volume {volume}")?;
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
pub struct AudioFilterChain {
    speed: Option<SpeedFactor>,
    speed_mode: AudioSpeedMode,
    trim: Option<TrimRange>,
    volume: Option<VolumeGain>,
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
        Ok(Self {
            speed,
            speed_mode,
            trim: None,
            volume: None,
        })
    }

    /// Sets a streaming trim applied before speed and volume.
    #[must_use]
    pub const fn with_trim(mut self, trim: TrimRange) -> Self {
        self.trim = Some(trim);
        self
    }

    /// Sets a linear volume gain applied after speed.
    #[must_use]
    pub const fn with_volume(mut self, volume: VolumeGain) -> Self {
        self.volume = Some(volume);
        self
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
    pub const fn trim(self) -> Option<TrimRange> {
        self.trim
    }

    #[must_use]
    pub const fn volume(self) -> Option<VolumeGain> {
        self.volume
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.speed.is_none()
            && self.speed_mode as u8 == AudioSpeedMode::PreservePitch as u8
            && self.trim.is_none()
            && self.volume.is_none()
    }
}

impl fmt::Display for AudioFilterChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut wrote = false;
        if let Some(trim) = self.trim {
            write!(f, "trim {trim}")?;
            wrote = true;
        }
        match (self.speed, self.speed_mode) {
            (None, AudioSpeedMode::PreservePitch) => {}
            (None, mode) => {
                if wrote {
                    f.write_str(", ")?;
                }
                write!(f, "audio {mode}")?;
                wrote = true;
            }
            (Some(speed), AudioSpeedMode::PreservePitch) => {
                if wrote {
                    f.write_str(", ")?;
                }
                write!(f, "audio speed {speed}x")?;
                wrote = true;
            }
            (Some(speed), mode) => {
                if wrote {
                    f.write_str(", ")?;
                }
                write!(f, "audio speed {speed}x ({mode})")?;
                wrote = true;
            }
        }
        if let Some(volume) = self.volume {
            if wrote {
                f.write_str(", ")?;
            }
            write!(f, "volume {volume}")?;
            wrote = true;
        }
        if !wrote {
            f.write_str("no audio filters")?;
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl ToJson for YuvMatrix {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(match self {
            Self::Bt601 => JsonValue::variant("Bt601"),
            Self::Bt709 => JsonValue::variant("Bt709"),
            Self::Bt2020 => JsonValue::variant("Bt2020"),
            Self::Unsupported(value) => JsonValue::tagged("Unsupported", value.to_json()?),
        })
    }
}

#[cfg(feature = "serde")]
impl ToJson for YuvRange {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::variant(match self {
            Self::Limited => "Limited",
            Self::Full => "Full",
        }))
    }
}

#[cfg(feature = "serde")]
impl ToJson for YuvColor {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("matrix", self.matrix.to_json()?),
            ("range", self.range.to_json()?),
            ("signalled", self.signalled.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for RgbColor {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("r", self.r.to_json()?),
            ("g", self.g.to_json()?),
            ("b", self.b.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for CropSpec {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("width", self.width.to_json()?),
            ("height", self.height.to_json()?),
            ("x", self.x.to_json()?),
            ("y", self.y.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for PadSpec {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("width", self.width.to_json()?),
            ("height", self.height.to_json()?),
            ("x", self.x.to_json()?),
            ("y", self.y.to_json()?),
            ("color", self.color.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for PadRect {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("width", self.width.to_json()?),
            ("height", self.height.to_json()?),
            ("x", self.x.to_json()?),
            ("y", self.y.to_json()?),
            ("y_plane", self.y_plane.to_json()?),
            ("u_plane", self.u_plane.to_json()?),
            ("v_plane", self.v_plane.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for RotateAngle {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::variant(match self {
            Self::Deg90 => "Deg90",
            Self::Deg180 => "Deg180",
            Self::Deg270 => "Deg270",
        }))
    }
}

#[cfg(feature = "serde")]
impl ToJson for FlipAxis {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::variant(match self {
            Self::Horizontal => "Horizontal",
            Self::Vertical => "Vertical",
        }))
    }
}

#[cfg(feature = "serde")]
impl ToJson for TrimRange {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("start_us", self.start_us.to_json()?),
            ("end_us", self.end_us.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for VolumeGain {
    fn to_json(&self) -> Result<JsonValue, String> {
        self.0.to_json()
    }
}

#[cfg(feature = "serde")]
impl ToJson for ScaleSpec {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(match self {
            Self::Exact { width, height } => JsonValue::tagged(
                "Exact",
                JsonValue::object(vec![
                    ("width", width.to_json()?),
                    ("height", height.to_json()?),
                ]),
            ),
            Self::FitWidth { width } => JsonValue::tagged(
                "FitWidth",
                JsonValue::object(vec![("width", width.to_json()?)]),
            ),
            Self::FitHeight { height } => JsonValue::tagged(
                "FitHeight",
                JsonValue::object(vec![("height", height.to_json()?)]),
            ),
            Self::FitBox {
                max_width,
                max_height,
            } => JsonValue::tagged(
                "FitBox",
                JsonValue::object(vec![
                    ("max_width", max_width.to_json()?),
                    ("max_height", max_height.to_json()?),
                ]),
            ),
        })
    }
}

#[cfg(feature = "serde")]
impl ToJson for ResizeAlgorithm {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::variant(match self {
            Self::Bilinear => "Bilinear",
            Self::Bicubic => "Bicubic",
            Self::Lanczos3 => "Lanczos3",
        }))
    }
}

#[cfg(feature = "serde")]
impl ToJson for SpeedFactor {
    fn to_json(&self) -> Result<JsonValue, String> {
        self.0.to_json()
    }
}

#[cfg(feature = "serde")]
impl ToJson for TargetFps {
    fn to_json(&self) -> Result<JsonValue, String> {
        self.0.to_json()
    }
}

#[cfg(feature = "serde")]
impl ToJson for FpsMode {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::variant(match self {
            Self::Resample => "Resample",
            Self::Conform => "Conform",
        }))
    }
}

#[cfg(feature = "serde")]
impl ToJson for TemporalFilter {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(match self {
            Self::ResampleFps { fps } => JsonValue::tagged(
                "ResampleFps",
                JsonValue::object(vec![("fps", fps.to_json()?)]),
            ),
            Self::Speed { speed, output_fps } => JsonValue::tagged(
                "Speed",
                JsonValue::object(vec![
                    ("speed", speed.to_json()?),
                    ("output_fps", output_fps.to_json()?),
                ]),
            ),
            Self::ConformFps { fps } => JsonValue::tagged(
                "ConformFps",
                JsonValue::object(vec![("fps", fps.to_json()?)]),
            ),
        })
    }
}

#[cfg(feature = "serde")]
impl ToJson for AudioSpeedMode {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::variant(match self {
            Self::PreservePitch => "PreservePitch",
            Self::Resample => "Resample",
        }))
    }
}

#[cfg(feature = "serde")]
impl ToJson for ImageFilterChain {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("scale", self.scale.to_json()?),
            ("algorithm", self.algorithm.to_json()?),
            ("crop", self.crop.to_json()?),
            ("pad", self.pad.to_json()?),
            ("rotate", self.rotate.to_json()?),
            ("flip", self.flip.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for VideoFilterChain {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("scale", self.scale.to_json()?),
            ("algorithm", self.algorithm.to_json()?),
            ("temporal", self.temporal.to_json()?),
            ("audio_speed_mode", self.audio_speed_mode.to_json()?),
            ("crop", self.crop.to_json()?),
            ("pad", self.pad.to_json()?),
            ("rotate", self.rotate.to_json()?),
            ("flip", self.flip.to_json()?),
            ("trim", self.trim.to_json()?),
            ("volume", self.volume.to_json()?),
        ]))
    }
}

#[cfg(feature = "serde")]
impl ToJson for AudioFilterChain {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("speed", self.speed.to_json()?),
            ("speed_mode", self.speed_mode.to_json()?),
            ("trim", self.trim.to_json()?),
            ("volume", self.volume.to_json()?),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AudioFilterChain, AudioSpeedMode, CropSpec, FilterError, FlipAxis, FpsMode,
        ImageFilterChain, PadSpec, ResizeAlgorithm, RgbColor, RotateAngle, ScaleSpec, SpeedFactor,
        TargetFps, TemporalFilter, TrimRange, VideoFilterChain, VolumeGain, YuvMatrix, YuvRange,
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

    #[test]
    fn parses_and_resolves_crops() -> Result<(), String> {
        let crop = CropSpec::parse("  16X12+2+4 ")?;
        assert_eq!(
            crop,
            CropSpec {
                width: nz(16)?,
                height: nz(12)?,
                x: 2,
                y: 4
            }
        );
        assert_eq!(crop.to_string(), "16x12+2+4");
        assert!(crop.resolve(32, 32, 2).is_ok());
        // Zero dimensions are unrepresentable: the type itself carries
        // NonZeroU32 axes, so only the source-dependent check can reject a
        // rectangle that extends past the image.
        assert!(CropSpec::parse("2x2+6+0")?.resolve(4, 4, 2).is_err());
        assert!(matches!(
            CropSpec::parse("16x12+17+4")?.resolve(32, 32, 2),
            Err(FilterError::InvalidCrop { .. })
        ));
        assert!(matches!(
            crop.resolve(32, 32, 4),
            Err(FilterError::InvalidCrop { .. })
        ));
        for raw in [
            "",
            "16x12",
            "0x12+0+0",
            "16x0+0+0",
            "16x12+-1+0",
            "16x12+1",
            "-16x12+0+0",
        ] {
            assert!(CropSpec::parse(raw).is_err(), "must reject '{raw}'");
        }
        Ok(())
    }

    #[test]
    fn parses_pads_and_converts_colours() -> Result<(), String> {
        let pad = PadSpec::parse("1920x1080:10:20:#FF0000")?;
        assert_eq!(pad.x, Some(10));
        assert_eq!(pad.y, Some(20));
        assert_eq!(pad.color, RgbColor { r: 255, g: 0, b: 0 });
        let rect = pad.resolve(1280, 720, 2, YuvMatrix::Bt709, YuvRange::Limited)?;
        assert_eq!(
            (rect.width, rect.height, rect.x, rect.y),
            (1920, 1080, 10, 20)
        );
        assert_eq!(rect.y_plane, 63);
        assert_eq!(rect.u_plane, 102);
        assert_eq!(rect.v_plane, 240);

        let centred = PadSpec::parse("1920x1080")?.resolve(
            1280,
            720,
            2,
            YuvMatrix::Bt601,
            YuvRange::Limited,
        )?;
        assert_eq!((centred.x, centred.y), (320, 180));
        assert_eq!(centred.y_plane, 16);

        assert!(
            PadSpec::parse("100x100")
                .and_then(|spec| spec
                    .resolve(200, 200, 2, YuvMatrix::Bt601, YuvRange::Limited)
                    .map_err(|err| FilterError::InvalidPad {
                        raw: "100x100".to_owned(),
                        reason: err.to_string(),
                    }))
                .is_err()
        );
        assert_eq!(
            PadSpec::parse("100x100")?.resolve(
                50,
                50,
                2,
                YuvMatrix::Unsupported(10),
                YuvRange::Limited
            ),
            Err(FilterError::UnsupportedColorMatrix)
        );
        for raw in ["100", "0x100", "100x0", "100x100:1", "100x100:0:0:nope"] {
            assert!(PadSpec::parse(raw).is_err(), "must reject '{raw}'");
        }
        Ok(())
    }

    #[test]
    fn rotates_flips_and_colours_have_exact_syntax() -> Result<(), String> {
        assert_eq!(RotateAngle::parse("90")?, RotateAngle::Deg90);
        assert_eq!(RotateAngle::parse("270")?, RotateAngle::Deg270);
        assert_eq!(RotateAngle::Deg90.dimensions(1920, 1080), (1080, 1920));
        assert_eq!(RotateAngle::Deg180.dimensions(1920, 1080), (1920, 1080));
        assert!(RotateAngle::parse("45").is_err());
        assert_eq!(FlipAxis::parse("H")?, FlipAxis::Horizontal);
        assert_eq!(FlipAxis::parse("vertical")?, FlipAxis::Vertical);
        assert!(FlipAxis::parse("diagonal").is_err());
        assert_eq!(RgbColor::parse("black")?, RgbColor::BLACK);
        assert_eq!(RgbColor::parse("#fffFFF")?, RgbColor::WHITE);
        assert!(RgbColor::parse("red").is_err());
        Ok(())
    }

    #[test]
    fn trim_parses_seconds_and_clocks_exactly() -> Result<(), String> {
        let trim = TrimRange::parse("1.5..10")?;
        assert_eq!((trim.start_us(), trim.end_us()), (1_500_000, 10_000_000));
        assert!(trim.contains(1_500_000));
        assert!(!trim.contains(10_000_000));
        assert!(!trim.contains(-1));
        let clock = TrimRange::parse("00:00:01.250..00:01:00")?;
        assert_eq!((clock.start_us(), clock.end_us()), (1_250_000, 60_000_000));
        let minutes = TrimRange::parse("01:02.5..01:03")?;
        assert_eq!(minutes.start_us(), 62_500_000);
        assert_eq!(TrimRange::parse("1..1"), Err(FilterError::EmptyTrim));
        assert!(matches!(
            TrimRange::parse("2..1"),
            Err(FilterError::InvalidTrim { .. })
        ));
        for raw in [
            "1",
            "1..2..3",
            "1.1234567..2",
            "00:60:00..01:00:00",
            "a..2",
            "-1..2",
        ] {
            assert!(TrimRange::parse(raw).is_err(), "must reject '{raw}'");
        }
        Ok(())
    }

    #[test]
    fn volume_accepts_linear_and_decibels_only_in_bounds() -> Result<(), String> {
        assert_eq!(VolumeGain::parse("2")?.get(), 2.0);
        assert_eq!(VolumeGain::parse("0.5x")?, VolumeGain::new(0.5)?);
        let db = VolumeGain::parse("-6dB")?;
        assert!((db.get() - 10_f64.powf(-6.0 / 20.0)).abs() < 1e-12);
        assert!(VolumeGain::parse("+3db")?.get() > 1.0);
        assert!(VolumeGain::UNITY.is_unity());
        for raw in ["-1", "nan", "inf", "101", "41dB", "-121dB", "oops"] {
            assert!(VolumeGain::parse(raw).is_err(), "must reject '{raw}'");
        }
        Ok(())
    }

    #[test]
    fn chains_resolve_dimensions_in_canonical_order() -> Result<(), String> {
        let image = ImageFilterChain::new(None, ResizeAlgorithm::Lanczos3)
            .with_crop(CropSpec::parse("16x16+0+0")?)
            .with_rotate(RotateAngle::Deg90)
            .with_flip(FlipAxis::Horizontal)
            .with_pad(PadSpec::parse("32x32")?);
        assert_eq!(image.resolve_dimensions(32, 32, 2)?, (32, 32));
        assert!(image.has_spatial_filters());
        assert!(format!("{image}").contains("crop 16x16+0+0"));

        let video = VideoFilterChain::default()
            .with_image_filters(image)
            .with_trim(TrimRange::parse("1..2")?)
            .with_volume(VolumeGain::new(0.5)?);
        assert_eq!(video.resolve_dimensions(32, 32, 2)?, (32, 32));
        assert!(video.has_pixel_filters());
        assert!(video.has_temporal_filters());
        assert!(format!("{video}").contains("trim 1..2"));
        assert!(format!("{video}").contains("volume 0.5"));

        let audio = AudioFilterChain::new(None, AudioSpeedMode::PreservePitch)?
            .with_trim(TrimRange::parse("0..1")?)
            .with_volume(VolumeGain::parse("-6dB")?);
        assert!(!audio.is_empty());
        assert!(format!("{audio}").contains("volume"));
        Ok(())
    }
}
