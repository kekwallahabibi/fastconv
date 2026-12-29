//! Codestream, size, metadata, extra-channel, colour-encoding, and animation
//! headers (ISO/IEC 18181-1 Annex A).

use crate::bit_writer::{BitWriter, U2s, pack_signed};
use crate::error::{EncodeError, Result};

/// Codestream magic signature (`0xFF 0x0A`).
pub const CODESTREAM_SIGNATURE: [u8; 2] = [0xff, 0x0a];

const SIZE_CODERS: [U2s; 4] = [U2s::Bits(9), U2s::Bits(13), U2s::Bits(18), U2s::Bits(30)];

/// Image or frame dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeHeader {
    pub width: u32,
    pub height: u32,
}

impl SizeHeader {
    /// Encodes `width x height` using the compact `small` form when both
    /// dimensions are multiples of 8 in `8..=256`, otherwise the general form.
    ///
    /// # Errors
    /// Returns [`EncodeError`] if dimensions are zero, above `2^28` (the
    /// decoder ceiling), or writing fails.
    pub fn write(self, bw: &mut BitWriter) -> Result<()> {
        if self.width == 0 || self.height == 0 || self.width > (1 << 28) || self.height > (1 << 28)
        {
            return Err(EncodeError::InvalidDimensions {
                width: self.width as usize,
                height: self.height as usize,
            });
        }
        let small = self.width <= 256
            && self.height <= 256
            && self.width.is_multiple_of(8)
            && self.height.is_multiple_of(8);
        bw.write_bool(small);
        if small {
            bw.write_bits(u64::from(self.height / 8 - 1), 5);
            bw.write_bits(0, 3); // ratio = 0 (explicit width)
            bw.write_bits(u64::from(self.width / 8 - 1), 5);
        } else {
            bw.write_u2s(self.height - 1, &SIZE_CODERS)?;
            bw.write_bits(0, 3); // ratio = 0 (explicit width)
            bw.write_u2s(self.width - 1, &SIZE_CODERS)?;
        }
        bw.check()
    }
}

/// Sample bit depth header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitDepth {
    pub floating_point: bool,
    pub bits_per_sample: u32,
    pub exponent_bits: u32,
}

impl Default for BitDepth {
    fn default() -> Self {
        Self {
            floating_point: false,
            bits_per_sample: 8,
            exponent_bits: 0,
        }
    }
}

impl BitDepth {
    /// Writes the bit-depth fields.
    ///
    /// # Errors
    /// Returns [`EncodeError`] for invalid bit depths or writer failures.
    pub fn write(self, bw: &mut BitWriter) -> Result<()> {
        if self.floating_point {
            return Err(EncodeError::Unsupported("floating-point bit depth"));
        }
        if self.bits_per_sample == 0 || self.bits_per_sample > 31 {
            return Err(EncodeError::UnrepresentableValue("bits_per_sample"));
        }
        bw.write_bool(false);
        bw.write_u2s(
            self.bits_per_sample,
            &[
                U2s::Val(8),
                U2s::Val(10),
                U2s::Val(12),
                U2s::BitsOffset { n: 6, off: 1 },
            ],
        )
    }
}

/// Extra channel type discriminants from ISO/IEC 18181-1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraChannelType {
    Alpha = 0,
}

/// Extra channel metadata (currently alpha).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraChannelInfo {
    pub ec_type: ExtraChannelType,
    pub bit_depth: BitDepth,
    pub dim_shift: u32,
    pub name: String,
    pub alpha_associated: bool,
}

impl ExtraChannelInfo {
    /// Unassociated 8-bit alpha channel matching the spec `all_default` form.
    #[must_use]
    pub const fn alpha_u8() -> Self {
        Self {
            ec_type: ExtraChannelType::Alpha,
            bit_depth: BitDepth {
                floating_point: false,
                bits_per_sample: 8,
                exponent_bits: 0,
            },
            dim_shift: 0,
            name: String::new(),
            alpha_associated: false,
        }
    }

    fn is_all_default(&self) -> bool {
        self.ec_type == ExtraChannelType::Alpha
            && self.bit_depth == BitDepth::default()
            && self.dim_shift == 0
            && self.name.is_empty()
            && !self.alpha_associated
    }

    /// Writes the extra-channel descriptor.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on unrepresentable values or writer failures.
    pub fn write(&self, bw: &mut BitWriter) -> Result<()> {
        if self.is_all_default() {
            bw.write_bool(true);
            return bw.check();
        }
        if self.dim_shift > 3 {
            return Err(EncodeError::UnrepresentableValue("extra channel dim_shift"));
        }
        bw.write_bool(false);
        bw.write_enum(self.ec_type as u32)?;
        self.bit_depth.write(bw)?;
        bw.write_u2s(
            self.dim_shift,
            &[
                U2s::Val(0),
                U2s::Val(3),
                U2s::Val(4),
                U2s::BitsOffset { n: 3, off: 1 },
            ],
        )?;
        bw.write_string(&self.name)?;
        if self.ec_type == ExtraChannelType::Alpha {
            bw.write_bool(self.alpha_associated);
        }
        bw.check()
    }
}

/// Colour space discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    Rgb = 0,
    Gray = 1,
    Xyb = 2,
}

/// White point discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhitePoint {
    D65 = 1,
}

/// RGB primaries discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primaries {
    Srgb = 1,
}

/// Transfer function discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferFunction {
    Linear = 8,
    Srgb = 13,
}

/// Rendering intent discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderingIntent {
    Perceptual = 0,
    Relative = 1,
    Saturation = 2,
    Absolute = 3,
}

/// Structured colour encoding header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorEncoding {
    pub color_space: ColorSpace,
    pub white_point: WhitePoint,
    pub primaries: Primaries,
    pub transfer_function: TransferFunction,
    pub rendering_intent: RenderingIntent,
}

impl Default for ColorEncoding {
    fn default() -> Self {
        Self::srgb()
    }
}

impl ColorEncoding {
    /// Standard sRGB D65 relative-intent colour encoding (`all_default = true`).
    #[must_use]
    pub const fn srgb() -> Self {
        Self {
            color_space: ColorSpace::Rgb,
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer_function: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    /// Standard grayscale D65 sRGB-transfer colour encoding.
    #[must_use]
    pub const fn gray_srgb() -> Self {
        Self {
            color_space: ColorSpace::Gray,
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer_function: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    fn is_all_default(self) -> bool {
        self == Self::srgb()
    }

    /// Writes the colour encoding descriptor (without ICC payload).
    ///
    /// # Errors
    /// Returns [`EncodeError`] on writer failures.
    pub fn write(self, bw: &mut BitWriter) -> Result<()> {
        if self.is_all_default() {
            bw.write_bool(true);
            return bw.check();
        }
        bw.write_bool(false); // all_default
        bw.write_bool(false); // want_icc
        bw.write_enum(self.color_space as u32)?;
        if self.color_space != ColorSpace::Xyb {
            bw.write_enum(self.white_point as u32)?;
            if self.color_space != ColorSpace::Gray {
                bw.write_enum(self.primaries as u32)?;
            }
            bw.write_bool(false); // have_gamma
            bw.write_enum(self.transfer_function as u32)?;
        }
        bw.write_enum(self.rendering_intent as u32)?;
        bw.check()
    }
}

/// Animation timing header embedded inside `ImageMetadata` when `extra_fields` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationHeader {
    pub tps_numerator: u32,
    pub tps_denominator: u32,
    pub num_loops: u32,
    pub have_timecodes: bool,
}

impl AnimationHeader {
    /// Writes the animation header fields.
    ///
    /// # Errors
    /// Returns [`EncodeError`] if `tps_numerator` or `tps_denominator` is invalid.
    pub fn write(self, bw: &mut BitWriter) -> Result<()> {
        if self.tps_numerator == 0 || self.tps_denominator == 0 {
            return Err(EncodeError::UnrepresentableValue(
                "animation ticks per second",
            ));
        }
        bw.write_u2s(
            self.tps_numerator,
            &[
                U2s::Val(100),
                U2s::Val(1000),
                U2s::BitsOffset { n: 10, off: 1 },
                U2s::BitsOffset { n: 30, off: 1 },
            ],
        )?;
        bw.write_u2s(
            self.tps_denominator,
            &[
                U2s::Val(1),
                U2s::Val(1001),
                U2s::BitsOffset { n: 8, off: 1 },
                U2s::BitsOffset { n: 10, off: 1 },
            ],
        )?;
        bw.write_u2s(
            self.num_loops,
            &[U2s::Val(0), U2s::Bits(3), U2s::Bits(16), U2s::Bits(32)],
        )?;
        bw.write_bool(self.have_timecodes);
        bw.check()
    }
}

/// Image metadata header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageMetadata {
    /// EXIF orientation `1..=8` (`1` = identity).
    pub orientation: u32,
    pub animation: Option<AnimationHeader>,
    pub bit_depth: BitDepth,
    pub modular_16bit_sufficient: bool,
    pub extra_channels: Vec<ExtraChannelInfo>,
    pub xyb_encoded: bool,
    pub color_encoding: ColorEncoding,
}

impl Default for ImageMetadata {
    fn default() -> Self {
        Self {
            orientation: 1,
            animation: None,
            bit_depth: BitDepth::default(),
            modular_16bit_sufficient: true,
            extra_channels: Vec::new(),
            xyb_encoded: true,
            color_encoding: ColorEncoding::srgb(),
        }
    }
}

impl ImageMetadata {
    /// Returns metadata configured for a still image.
    #[must_use]
    pub fn still(gray: bool, has_alpha: bool, xyb_encoded: bool) -> Self {
        let extra_channels = if has_alpha {
            vec![ExtraChannelInfo::alpha_u8()]
        } else {
            Vec::new()
        };
        let color_encoding = if gray {
            ColorEncoding::gray_srgb()
        } else {
            ColorEncoding::srgb()
        };
        Self {
            orientation: 1,
            animation: None,
            bit_depth: BitDepth::default(),
            modular_16bit_sufficient: true,
            extra_channels,
            xyb_encoded,
            color_encoding,
        }
    }

    /// Returns metadata configured for an animated image sequence.
    #[must_use]
    pub fn animated(
        gray: bool,
        has_alpha: bool,
        xyb_encoded: bool,
        animation: AnimationHeader,
    ) -> Self {
        let mut meta = Self::still(gray, has_alpha, xyb_encoded);
        meta.animation = Some(animation);
        meta
    }

    fn is_all_default(&self) -> bool {
        self.orientation == 1
            && self.animation.is_none()
            && self.bit_depth == BitDepth::default()
            && self.modular_16bit_sufficient
            && self.extra_channels.is_empty()
            && self.xyb_encoded
            && self.color_encoding.is_all_default()
    }

    /// Writes `ImageMetadata` followed by default `CustomTransformData`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid fields or writer failures.
    pub fn write(&self, bw: &mut BitWriter) -> Result<()> {
        if !(1..=8).contains(&self.orientation) {
            return Err(EncodeError::UnrepresentableValue("orientation"));
        }
        if self.is_all_default() {
            bw.write_bool(true); // ImageMetadata.all_default
            bw.write_bool(true); // CustomTransformData.all_default
            return bw.check();
        }
        let extra_fields = self.orientation != 1 || self.animation.is_some();
        bw.write_bool(false); // all_default
        bw.write_bool(extra_fields);
        if extra_fields {
            bw.write_bits(u64::from(self.orientation - 1), 3);
            bw.write_bool(false); // have_intrinsic_size
            bw.write_bool(false); // have_preview
            bw.write_bool(self.animation.is_some());
            if let Some(anim) = self.animation {
                anim.write(bw)?;
            }
        }
        self.bit_depth.write(bw)?;
        bw.write_bool(self.modular_16bit_sufficient);
        let num_ec = u32::try_from(self.extra_channels.len())
            .map_err(|_| EncodeError::UnrepresentableValue("extra channel count"))?;
        bw.write_u2s(
            num_ec,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::BitsOffset { n: 4, off: 2 },
                U2s::BitsOffset { n: 12, off: 1 },
            ],
        )?;
        for ec in &self.extra_channels {
            ec.write(bw)?;
        }
        bw.write_bool(self.xyb_encoded);
        self.color_encoding.write(bw)?;
        if extra_fields {
            bw.write_bool(true); // ToneMapping.all_default
        }
        bw.write_u64_varlen(0); // ImageMetadata.extensions
        bw.write_bool(true); // CustomTransformData.all_default
        bw.check()
    }
}

/// Writes the full naked codestream file header (`0xFF 0x0A`, `SizeHeader`,
/// `ImageMetadata`, and default `CustomTransformData`).
///
/// # Errors
/// Returns [`EncodeError`] on invalid dimensions/metadata or writer failures.
pub fn write_file_header(
    size: SizeHeader,
    metadata: &ImageMetadata,
    bw: &mut BitWriter,
) -> Result<()> {
    bw.append_aligned_bytes(&CODESTREAM_SIGNATURE);
    size.write(bw)?;
    metadata.write(bw)?;
    bw.check()
}

/// Writes a signed `i32` field using zig-zag packing and `u2S`.
#[allow(
    dead_code,
    reason = "helper for signed header fields in Modular/VarDCT slices"
)]
pub(crate) fn write_signed_u2s(value: i32, coders: &[U2s; 4], bw: &mut BitWriter) -> Result<()> {
    bw.write_u2s(pack_signed(value), coders)
}
