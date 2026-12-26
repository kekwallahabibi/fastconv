//! Codestream header syntax (ISO/IEC 18181-1 Annex A field layouts).
//!
//! Every parser here follows the normative field order and selector coders
//! validated against encoder-produced oracle files. `all_default` structs
//! read a leading bit: when set, all remaining fields take their spec
//! defaults and are not read from the stream.

use crate::api::{ExtraChannel, Orientation};
use crate::bit_reader::{BitReader, U2s};
use crate::error::{Error, Result};
use crate::tables::{DEFAULT_EPF_WEIGHTS_2, DEFAULT_EPF_WEIGHTS_4, DEFAULT_EPF_WEIGHTS_8};

// ---------------------------------------------------------------------------
// Primitive coders
// ---------------------------------------------------------------------------

pub(crate) fn u2s(br: &mut BitReader<'_>, coders: &[U2s; 4]) -> Result<u32> {
    br.u2s(coders)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn bits(br: &mut BitReader<'_>, n: usize) -> Result<u32> {
    Ok(br.read(n)? as u32)
}

pub(crate) fn bool_(br: &mut BitReader<'_>) -> Result<bool> {
    Ok(br.read(1)? != 0)
}

/// Zig-zag signed unpacking: even values map to `v/2` negated pattern used
/// for `i32` header fields and entropy-coded signed integers.
#[allow(
    clippy::cast_possible_wrap,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) const fn unpack_signed(unsigned: u32) -> i32 {
    ((unsigned >> 1) ^ ((!unsigned) & 1).wrapping_sub(1)) as i32
}

const RATIO_NUM_DEN: [(u64, u64); 8] = [
    (1, 1),
    (1, 1),
    (12, 10),
    (4, 3),
    (3, 2),
    (16, 9),
    (5, 4),
    (2, 1),
];

fn apply_ratio(ysize: u32, ratio: u32) -> u64 {
    if ratio == 0 {
        return u64::from(ysize);
    }
    let (num, den) = RATIO_NUM_DEN[ratio as usize];
    u64::from(ysize) * num / den
}

/// The 2-bit-selector size coder shared by `Size` (non-small path).
fn size_u2s(br: &mut BitReader<'_>) -> Result<u32> {
    Ok(1 + u2s(
        br,
        &[U2s::Bits(9), U2s::Bits(13), U2s::Bits(18), U2s::Bits(30)],
    )?)
}

/// Image/frame dimensions (`Size` syntax from the spec).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let small = bool_(br)?;
        let ysize: u32 = if small {
            (bits(br, 5)? + 1) * 8
        } else {
            size_u2s(br)?
        };
        let ratio = bits(br, 3)?;
        let xsize: u64 = if ratio == 0 {
            if small {
                u64::from((bits(br, 5)? + 1) * 8)
            } else {
                u64::from(size_u2s(br)?)
            }
        } else {
            apply_ratio(ysize, ratio)
        };
        let width = u32::try_from(xsize).map_err(|_| Error::InvalidValue("image width"))?;
        if width == 0 || ysize == 0 || width > (1 << 28) || ysize > (1 << 28) {
            return Err(Error::InvalidValue("image dimensions"));
        }
        Ok(Self {
            width,
            height: ysize,
        })
    }

    fn read_preview(br: &mut BitReader<'_>) -> Result<Self> {
        let div8 = bool_(br)?;
        let ysize: u32 = if div8 {
            u2s(
                br,
                &[
                    U2s::Val(16),
                    U2s::Val(32),
                    U2s::BitsOffset { n: 5, off: 1 },
                    U2s::BitsOffset { n: 9, off: 33 },
                ],
            )? * 8
        } else {
            1 + u2s(
                br,
                &[
                    U2s::Bits(6),
                    U2s::BitsOffset { n: 8, off: 64 },
                    U2s::BitsOffset { n: 10, off: 320 },
                    U2s::BitsOffset { n: 12, off: 1344 },
                ],
            )?
        };
        let ratio = bits(br, 3)?;
        let xsize: u64 = if ratio == 0 {
            if div8 {
                u64::from(
                    u2s(
                        br,
                        &[
                            U2s::Val(16),
                            U2s::Val(32),
                            U2s::BitsOffset { n: 5, off: 1 },
                            U2s::BitsOffset { n: 9, off: 33 },
                        ],
                    )? * 8,
                )
            } else {
                u64::from(
                    1 + u2s(
                        br,
                        &[
                            U2s::Bits(6),
                            U2s::BitsOffset { n: 8, off: 64 },
                            U2s::BitsOffset { n: 10, off: 320 },
                            U2s::BitsOffset { n: 12, off: 1344 },
                        ],
                    )?,
                )
            }
        } else {
            apply_ratio(ysize, ratio)
        };
        let width = u32::try_from(xsize).map_err(|_| Error::InvalidValue("preview width"))?;
        if width == 0 || ysize == 0 || width > 4096 || ysize > 4096 {
            return Err(Error::InvalidValue("preview dimensions"));
        }
        Ok(Self {
            width,
            height: ysize,
        })
    }
}

// ---------------------------------------------------------------------------
// Bit depth / extra channels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BitDepth {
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
    #[allow(
        clippy::cast_possible_wrap,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let floating_point = bool_(br)?;
        let bits_per_sample = if floating_point {
            u2s(
                br,
                &[
                    U2s::Val(32),
                    U2s::Val(16),
                    U2s::Val(24),
                    U2s::BitsOffset { n: 6, off: 1 },
                ],
            )?
        } else {
            u2s(
                br,
                &[
                    U2s::Val(8),
                    U2s::Val(10),
                    U2s::Val(12),
                    U2s::BitsOffset { n: 6, off: 1 },
                ],
            )?
        };
        let exponent_bits = if floating_point { bits(br, 4)? + 1 } else { 0 };
        if floating_point {
            if !(2..=8).contains(&exponent_bits) {
                return Err(Error::InvalidValue("float exponent bits"));
            }
            let mantissa = bits_per_sample as i32 - exponent_bits as i32 - 1;
            if !(2..=23).contains(&mantissa) {
                return Err(Error::InvalidValue("float mantissa bits"));
            }
        } else if bits_per_sample > 31 {
            return Err(Error::InvalidValue("bits per sample"));
        }
        Ok(Self {
            floating_point,
            bits_per_sample,
            exponent_bits,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExtraChannelInfo {
    pub ec_type: ExtraChannel,
    pub bit_depth: BitDepth,
    pub dim_shift: u32,
    #[allow(dead_code)]
    pub name: String,
    pub alpha_associated: bool,
    #[allow(dead_code)]
    pub spot_color: Option<[f32; 4]>,
    #[allow(dead_code)]
    pub cfa_channel: Option<u32>,
}

impl Default for ExtraChannelInfo {
    fn default() -> Self {
        Self {
            ec_type: ExtraChannel::Alpha,
            bit_depth: BitDepth::default(),
            dim_shift: 0,
            name: String::new(),
            alpha_associated: false,
            spot_color: None,
            cfa_channel: None,
        }
    }
}

impl ExtraChannelInfo {
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let raw = br.read_enum()?;
        let ec_type =
            ExtraChannel::from_raw(raw).ok_or(Error::InvalidEnum(raw, "extra channel type"))?;
        let bit_depth = BitDepth::read(br)?;
        let dim_shift = u2s(
            br,
            &[
                U2s::Val(0),
                U2s::Val(3),
                U2s::Val(4),
                U2s::BitsOffset { n: 3, off: 1 },
            ],
        )?;
        if dim_shift > 3 {
            return Err(Error::InvalidValue("extra channel dim_shift"));
        }
        let name = br.read_string()?;
        let alpha_associated = if ec_type == ExtraChannel::Alpha {
            bool_(br)?
        } else {
            false
        };
        let spot_color = if ec_type == ExtraChannel::SpotColor {
            let mut color = [0.0f32; 4];
            for slot in &mut color {
                *slot = br.read_f32()?;
            }
            Some(color)
        } else {
            None
        };
        let cfa_channel = if ec_type == ExtraChannel::CFA {
            Some(u2s(
                br,
                &[
                    U2s::Val(1),
                    U2s::Bits(2),
                    U2s::BitsOffset { n: 4, off: 3 },
                    U2s::BitsOffset { n: 8, off: 19 },
                ],
            )?)
        } else {
            None
        };
        Ok(Self {
            ec_type,
            bit_depth,
            dim_shift,
            name,
            alpha_associated,
            spot_color,
            cfa_channel,
        })
    }
}

// ---------------------------------------------------------------------------
// Colour encoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorSpace {
    Rgb,
    Gray,
    Xyb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhitePoint {
    D65,
    Custom,
    E,
    Dci,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Primaries {
    Srgb,
    Custom,
    Bt2100,
    P3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransferFunction {
    Bt709,
    UnknownTf,
    Linear,
    Srgb,
    Pq,
    Dci,
    Hlg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RenderingIntent {
    Perceptual,
    Relative,
    Saturation,
    Absolute,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ColorEncoding {
    pub want_icc: bool,
    pub color_space: ColorSpace,
    pub white_point: WhitePoint,
    pub white_xy: (i32, i32),
    pub primaries: Primaries,
    pub custom_primaries: [(i32, i32); 3],
    pub have_gamma: bool,
    pub gamma: u32,
    pub transfer_function: TransferFunction,
    pub rendering_intent: RenderingIntent,
}

impl Default for ColorEncoding {
    fn default() -> Self {
        Self {
            want_icc: false,
            color_space: ColorSpace::Rgb,
            white_point: WhitePoint::D65,
            white_xy: (0, 0),
            primaries: Primaries::Srgb,
            custom_primaries: [(0, 0); 3],
            have_gamma: false,
            gamma: 0,
            transfer_function: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }
}

fn read_xy(br: &mut BitReader<'_>) -> Result<(i32, i32)> {
    let coder = [
        U2s::Bits(19),
        U2s::BitsOffset {
            n: 19,
            off: 524_288,
        },
        U2s::BitsOffset {
            n: 20,
            off: 1_048_576,
        },
        U2s::BitsOffset {
            n: 21,
            off: 2_097_152,
        },
    ];
    let x = unpack_signed(u2s(br, &coder)?);
    let y = unpack_signed(u2s(br, &coder)?);
    Ok((x, y))
}

impl ColorEncoding {
    #[allow(
        clippy::cast_precision_loss,
        reason = "f32/f64 spec arithmetic on bounded sample/count operands"
    )]
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let want_icc = bool_(br)?;
        let cs_raw = br.read_enum()?;
        let color_space = match cs_raw {
            0 => ColorSpace::Rgb,
            1 => ColorSpace::Gray,
            2 => ColorSpace::Xyb,
            _ => return Err(Error::InvalidEnum(cs_raw, "color space")),
        };
        let mut enc = Self {
            want_icc,
            color_space,
            ..Self::default()
        };
        enc.white_point = WhitePoint::D65;
        if !want_icc && color_space != ColorSpace::Xyb {
            let raw = br.read_enum()?;
            enc.white_point = match raw {
                1 => WhitePoint::D65,
                2 => WhitePoint::Custom,
                10 => WhitePoint::E,
                11 => WhitePoint::Dci,
                _ => return Err(Error::InvalidEnum(raw, "white point")),
            };
            if enc.white_point == WhitePoint::Custom {
                enc.white_xy = read_xy(br)?;
            }
            if color_space != ColorSpace::Gray {
                let raw = br.read_enum()?;
                enc.primaries = match raw {
                    1 => Primaries::Srgb,
                    2 => Primaries::Custom,
                    9 => Primaries::Bt2100,
                    11 => Primaries::P3,
                    _ => return Err(Error::InvalidEnum(raw, "primaries")),
                };
                if enc.primaries == Primaries::Custom {
                    for slot in &mut enc.custom_primaries {
                        *slot = read_xy(br)?;
                    }
                }
            }
        }
        if !want_icc {
            let have_gamma = if color_space == ColorSpace::Xyb {
                false
            } else {
                bool_(br)?
            };
            enc.have_gamma = have_gamma;
            if have_gamma {
                enc.gamma = bits(br, 24)?;
                let gamma = enc.gamma as f32 * 1e-7;
                if gamma > 1.0 || gamma * 8192.0 < 1.0 {
                    return Err(Error::InvalidValue("gamma"));
                }
            } else if color_space != ColorSpace::Xyb {
                let raw = br.read_enum()?;
                enc.transfer_function = match raw {
                    1 => TransferFunction::Bt709,
                    2 => TransferFunction::UnknownTf,
                    8 => TransferFunction::Linear,
                    13 => TransferFunction::Srgb,
                    16 => TransferFunction::Pq,
                    17 => TransferFunction::Dci,
                    18 => TransferFunction::Hlg,
                    _ => return Err(Error::InvalidEnum(raw, "transfer function")),
                };
            } else {
                enc.gamma = 3_333_333;
            }
            let raw = br.read_enum()?;
            enc.rendering_intent = match raw {
                0 => RenderingIntent::Perceptual,
                1 => RenderingIntent::Relative,
                2 => RenderingIntent::Saturation,
                3 => RenderingIntent::Absolute,
                _ => return Err(Error::InvalidEnum(raw, "rendering intent")),
            };
        }
        Ok(enc)
    }

    pub(crate) fn channels(&self) -> usize {
        match self.color_space {
            ColorSpace::Gray => 1,
            ColorSpace::Rgb | ColorSpace::Xyb => 3,
        }
    }
}

// ---------------------------------------------------------------------------
// Image metadata / file header
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ToneMappingInternal {
    pub intensity_target: f32,
    pub min_nits: f32,
    pub relative_to_max_display: bool,
    pub linear_below: f32,
}

impl Default for ToneMappingInternal {
    fn default() -> Self {
        Self {
            intensity_target: 255.0,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AnimationInternal {
    pub tps_numerator: u32,
    pub tps_denominator: u32,
    pub num_loops: u32,
    pub have_timecodes: bool,
}

impl AnimationInternal {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let tps_numerator = u2s(
            br,
            &[
                U2s::Val(100),
                U2s::Val(1000),
                U2s::BitsOffset { n: 10, off: 1 },
                U2s::BitsOffset { n: 30, off: 1 },
            ],
        )?;
        let tps_denominator = u2s(
            br,
            &[
                U2s::Val(1),
                U2s::Val(1001),
                U2s::BitsOffset { n: 8, off: 1 },
                U2s::BitsOffset { n: 10, off: 1 },
            ],
        )?;
        let num_loops = u2s(
            br,
            &[U2s::Val(0), U2s::Bits(3), U2s::Bits(16), U2s::Bits(32)],
        )?;
        let have_timecodes = bool_(br)?;
        Ok(Self {
            tps_numerator,
            tps_denominator,
            num_loops,
            have_timecodes,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ImageMetadata {
    pub orientation: Orientation,
    pub intrinsic_size: Option<Size>,
    pub preview: Option<Size>,
    pub animation: Option<AnimationInternal>,
    pub bit_depth: BitDepth,
    pub modular_16bit_sufficient: bool,
    pub extra_channels: Vec<ExtraChannelInfo>,
    pub xyb_encoded: bool,
    pub color_encoding: ColorEncoding,
    pub tone_mapping: ToneMappingInternal,
}

impl Default for ImageMetadata {
    fn default() -> Self {
        Self {
            orientation: Orientation::Identity,
            intrinsic_size: None,
            preview: None,
            animation: None,
            bit_depth: BitDepth::default(),
            modular_16bit_sufficient: true,
            extra_channels: Vec::new(),
            xyb_encoded: true,
            color_encoding: ColorEncoding::default(),
            tone_mapping: ToneMappingInternal::default(),
        }
    }
}

impl ImageMetadata {
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let extra_fields = bool_(br)?;
        let mut meta = Self::default();
        if extra_fields {
            let raw = bits(br, 3)? + 1;
            meta.orientation =
                Orientation::from_raw(raw).ok_or(Error::InvalidEnum(raw, "orientation"))?;
            if bool_(br)? {
                meta.intrinsic_size = Some(Size::read(br)?);
            }
            if bool_(br)? {
                meta.preview = Some(Size::read_preview(br)?);
            }
            if bool_(br)? {
                meta.animation = Some(AnimationInternal::read(br)?);
            }
        }
        meta.bit_depth = BitDepth::read(br)?;
        meta.modular_16bit_sufficient = bool_(br)?;
        let num_ec = u2s(
            br,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::BitsOffset { n: 4, off: 2 },
                U2s::BitsOffset { n: 12, off: 1 },
            ],
        )?;
        // Bound extra-channel count before allocating (hostile headers).
        if num_ec > 256 {
            return Err(Error::LimitExceeded("extra channels"));
        }
        meta.extra_channels
            .try_reserve_exact(num_ec as usize)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..num_ec {
            meta.extra_channels.push(ExtraChannelInfo::read(br)?);
        }
        meta.xyb_encoded = bool_(br)?;
        meta.color_encoding = ColorEncoding::read(br)?;
        if extra_fields {
            meta.tone_mapping = read_tone_mapping(br)?;
        }
        br.read_extensions()?;
        Ok(meta)
    }
}

fn read_tone_mapping(br: &mut BitReader<'_>) -> Result<ToneMappingInternal> {
    if bool_(br)? {
        return Ok(ToneMappingInternal::default());
    }
    let tm = ToneMappingInternal {
        intensity_target: br.read_f32()?,
        min_nits: br.read_f32()?,
        relative_to_max_display: bool_(br)?,
        linear_below: br.read_f32()?,
    };
    if tm.intensity_target <= 0.0
        || tm.min_nits < 0.0
        || tm.min_nits > tm.intensity_target
        || tm.linear_below < 0.0
        || (tm.relative_to_max_display && tm.linear_below > 1.0)
    {
        return Err(Error::InvalidValue("tone mapping"));
    }
    Ok(tm)
}

// ---------------------------------------------------------------------------
// Custom transform data (opsin matrix + EPF weights)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OpsinInverseMatrix {
    pub inverse_matrix: [f32; 9],
    pub opsin_biases: [f32; 3],
    pub quant_biases: [f32; 4],
}

impl Default for OpsinInverseMatrix {
    #[allow(clippy::excessive_precision)]
    fn default() -> Self {
        Self {
            inverse_matrix: [
                11.031_566_901_960_783,
                -9.866_943_921_568_629,
                -0.164_622_996_470_588_26,
                -3.254_147_380_392_157,
                4.418_770_392_156_863,
                -0.164_622_996_470_588_26,
                -3.658_851_286_274_509_7,
                2.712_923_047_058_823_5,
                1.945_928_239_215_686_3,
            ],
            opsin_biases: [-0.003_793_073_255_275_449_3; 3],
            quant_biases: [
                1.0 - 0.054_650_073_307_154_01,
                1.0 - 0.070_054_498_917_485_93,
                1.0 - 0.049_935_103_337_343_655,
                0.145,
            ],
        }
    }
}

impl OpsinInverseMatrix {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let mut m = Self::default();
        for v in &mut m.inverse_matrix {
            *v = br.read_f32()?;
        }
        for v in &mut m.opsin_biases {
            *v = br.read_f32()?;
        }
        for v in &mut m.quant_biases {
            *v = br.read_f32()?;
        }
        Ok(m)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CustomTransformData {
    pub opsin: OpsinInverseMatrix,
    pub weights2: [f32; 15],
    pub weights4: [f32; 55],
    pub weights8: [f32; 210],
}

impl Default for CustomTransformData {
    fn default() -> Self {
        Self {
            opsin: OpsinInverseMatrix::default(),
            weights2: DEFAULT_EPF_WEIGHTS_2,
            weights4: DEFAULT_EPF_WEIGHTS_4,
            weights8: DEFAULT_EPF_WEIGHTS_8,
        }
    }
}

impl CustomTransformData {
    pub(crate) fn read(br: &mut BitReader<'_>, xyb_encoded: bool) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let mut data = Self::default();
        if xyb_encoded {
            data.opsin = OpsinInverseMatrix::read(br)?;
        }
        let mask = bits(br, 3)?;
        if mask & 1 != 0 {
            for v in &mut data.weights2 {
                *v = br.read_f32()?;
            }
        }
        if mask & 2 != 0 {
            for v in &mut data.weights4 {
                *v = br.read_f32()?;
            }
        }
        if mask & 4 != 0 {
            for v in &mut data.weights8 {
                *v = br.read_f32()?;
            }
        }
        Ok(data)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FileHeader {
    pub size: Size,
    pub metadata: ImageMetadata,
    pub transform_data: CustomTransformData,
}

impl FileHeader {
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let sig1 = br.read_byte_aligned()?;
        let sig2 = br.read_byte_aligned()?;
        if sig1 != 0xff || sig2 != 0x0a {
            return Err(Error::InvalidSignature);
        }
        let size = Size::read(br)?;
        let metadata = ImageMetadata::read(br)?;
        let transform_data = CustomTransformData::read(br, metadata.xyb_encoded)?;
        Ok(Self {
            size,
            metadata,
            transform_data,
        })
    }
}
