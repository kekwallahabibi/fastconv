//! Public API types for `fc-av1-enc`, mirroring the subset of configuration,
//! color metadata, frame, plane, packet, and status types used by fastconv.

use std::fmt;

/// Maximum encoded frame width or height accepted by this encoder.
/// Matches AV1's 16-bit `max_frame_width_minus_1` ceiling while guarding
/// against pathological allocations.
pub(crate) const MAX_FRAME_DIM: usize = 16_384;

/// Maximum total pixels per frame (128 `MiPx`) to keep allocations bounded.
pub(crate) const MAX_FRAME_PIXELS: u64 = 128 * 1024 * 1024;

/// Color metadata types matching H.273 / AV1 `color_config()`.
pub mod color {
    /// Color primaries (H.273).
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(u8)]
    pub enum ColorPrimaries {
        /// BT.709 / sRGB primaries.
        BT709 = 1,
        /// Unspecified.
        #[default]
        Unspecified = 2,
        /// BT.470 System M.
        BT470M = 4,
        /// BT.470 System B/G.
        BT470BG = 5,
        /// BT.601 / SMPTE 170M.
        BT601 = 6,
        /// SMPTE 240M.
        SMPTE240 = 7,
        /// Generic film.
        GenericFilm = 8,
        /// BT.2020.
        BT2020 = 9,
        /// SMPTE ST 428-1 (XYZ).
        XYZ = 10,
        /// SMPTE RP 431-2.
        SMPTE431 = 11,
        /// SMPTE EG 432-1 (Display P3).
        SMPTE432 = 12,
        /// EBU Tech. 3213-E.
        EBU3213 = 22,
    }

    /// Transfer characteristics (H.273).
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(u8)]
    pub enum TransferCharacteristics {
        /// BT.709.
        BT709 = 1,
        /// Unspecified.
        #[default]
        Unspecified = 2,
        /// BT.470 System M.
        BT470M = 4,
        /// BT.470 System B/G.
        BT470BG = 5,
        /// BT.601 / SMPTE 170M.
        BT601 = 6,
        /// SMPTE 240M.
        SMPTE240 = 7,
        /// Linear.
        Linear = 8,
        /// Logarithmic (100:1).
        Log100 = 9,
        /// Logarithmic (316:1).
        Log100Sqrt10 = 10,
        /// IEC 61966-2-4.
        IEC61966 = 11,
        /// BT.1361.
        BT1361 = 12,
        /// IEC 61966-2-1 sRGB.
        SRGB = 13,
        /// BT.2020 10-bit.
        BT2020_10Bit = 14,
        /// BT.2020 12-bit.
        BT2020_12Bit = 15,
        /// SMPTE ST 2084 (PQ).
        SMPTE2084 = 16,
        /// SMPTE ST 428-1.
        SMPTE428 = 17,
        /// ARIB STD-B67 (HLG).
        HLG = 18,
    }

    /// Matrix coefficients (H.273).
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(u8)]
    pub enum MatrixCoefficients {
        /// Identity (RGB).
        Identity = 0,
        /// BT.709.
        BT709 = 1,
        /// Unspecified.
        #[default]
        Unspecified = 2,
        /// FCC Title 47 CFR 73.858.
        FCC = 4,
        /// BT.470 System B/G.
        BT470BG = 5,
        /// BT.601 / SMPTE 170M.
        BT601 = 6,
        /// SMPTE 240M.
        SMPTE240 = 7,
        /// `YCgCo`.
        YCgCo = 8,
        /// BT.2020 non-constant luminance.
        BT2020NCL = 9,
        /// BT.2020 constant luminance.
        BT2020CL = 10,
        /// SMPTE ST 2085.
        SMPTE2085 = 11,
        /// Chromaticity-derived non-constant luminance.
        ChromatNCL = 12,
        /// Chromaticity-derived constant luminance.
        ChromatCL = 13,
        /// `ICtCp`.
        ICtCp = 14,
    }

    /// Sample value range.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum PixelRange {
        /// Studio/limited range (`16..=235` luma, `16..=240` chroma).
        #[default]
        Limited,
        /// Full range (`0..=255`).
        Full,
    }

    /// Complete H.273 color description triple.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct ColorDescription {
        /// Color primaries.
        pub color_primaries: ColorPrimaries,
        /// Transfer characteristics.
        pub transfer_characteristics: TransferCharacteristics,
        /// Matrix coefficients.
        pub matrix_coefficients: MatrixCoefficients,
    }

    /// Chroma subsampling layout.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum ChromaSampling {
        /// 4:2:0 subsampling (half width and half height).
        #[default]
        Cs420,
        /// 4:2:2 subsampling (currently unsupported by this encoder).
        Cs422,
        /// 4:4:4 full-resolution chroma.
        Cs444,
        /// 4:0:0 monochrome (luma only).
        Cs400,
    }

    impl ChromaSampling {
        /// Returns `true` for monochrome (single-plane) input.
        #[must_use]
        pub const fn is_monochrome(self) -> bool {
            matches!(self, Self::Cs400)
        }

        /// Returns `(xdec, ydec)` bit shifts for chroma planes, or `None` for
        /// monochrome.
        #[must_use]
        pub const fn get_decimation(self) -> Option<(usize, usize)> {
            match self {
                Self::Cs420 => Some((1, 1)),
                Self::Cs422 => Some((1, 0)),
                Self::Cs444 => Some((0, 0)),
                Self::Cs400 => None,
            }
        }
    }
}

pub use color::ChromaSampling;
use color::{ColorDescription, PixelRange};

/// Rational time base (`num / den` seconds per frame).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rational {
    /// Numerator.
    pub num: u64,
    /// Denominator (must be non-zero).
    pub den: u64,
}

impl Rational {
    /// Creates a new rational value.
    #[must_use]
    pub const fn new(num: u64, den: u64) -> Self {
        Self { num, den }
    }
}

impl Default for Rational {
    fn default() -> Self {
        Self { num: 1, den: 30 }
    }
}

/// AV1 coded frame type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    non_camel_case_types,
    reason = "matches AV1 specification and caller API enum variant names"
)]
pub enum FrameType {
    /// Random-access intra keyframe resetting reference slots.
    KEY,
    /// Predicted frame referencing previously decoded frames.
    INTER,
    /// Intra-only frame that does not reset references.
    INTRA_ONLY,
    /// Switch frame.
    SWITCH,
}

/// Rate-distortion tuning mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Tune {
    /// Peak signal-to-noise ratio optimization.
    #[default]
    Psnr,
    /// Psychovisual tuning (uses same core distortion path in this encoder).
    Psychovisual,
}

/// Scene-cut detection aggressiveness.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SceneDetectionSpeed {
    /// Fast luma-histogram cut detection.
    Fast,
    /// Full-frame scene cut detection.
    #[default]
    Standard,
    /// Disable scene-cut detection.
    None,
}

/// Segmentation configuration level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SegmentationLevel {
    /// Disable segmentation.
    #[default]
    Disabled,
    /// Simple segmentation (not enabled by this encoder).
    Simple,
    /// Complex segmentation.
    Complex,
    /// Complex adaptive-quantization segmentation.
    ComplexAq,
}

/// Square partition block sizes supported by this encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[allow(
    non_camel_case_types,
    reason = "matches AV1 specification block size identifiers"
)]
pub enum BlockSize {
    /// 4x4 pixels.
    BLOCK_4X4,
    /// 8x8 pixels.
    BLOCK_8X8,
    /// 16x16 pixels.
    BLOCK_16X16,
    /// 32x32 pixels.
    BLOCK_32X32,
    /// 64x64 pixels.
    BLOCK_64X64,
    /// 128x128 pixels (superblocks use 64x64, clamped automatically).
    BLOCK_128X128,
}

/// Minimum and maximum partition block size range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionRange {
    /// Smallest allowed block size.
    pub min: BlockSize,
    /// Largest allowed block size.
    pub max: BlockSize,
}

impl PartitionRange {
    /// Creates a new partition size range.
    #[must_use]
    pub const fn new(min: BlockSize, max: BlockSize) -> Self {
        Self { min, max }
    }
}

/// Transform search settings.
#[allow(
    clippy::struct_excessive_bools,
    reason = "matches rav1e TransformSettings public API fields"
)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransformSettings {
    /// Search non-DCT transform types.
    pub rdo_tx_decision: bool,
    /// Signal `reduced_tx_set = 1` in frame headers.
    pub reduced_tx_set: bool,
    /// Score candidates in transform domain.
    pub tx_domain_distortion: bool,
    /// Estimate rate in transform domain.
    pub tx_domain_rate: bool,
}

/// Intra prediction settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PredictionSettings {
    /// Evaluate fine directional intra modes.
    pub fine_directional_intra: bool,
}

/// Partitioning settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionSettings {
    /// Allowed square partition block size range.
    pub partition_range: PartitionRange,
}

impl Default for PartitionSettings {
    fn default() -> Self {
        Self {
            partition_range: PartitionRange::new(BlockSize::BLOCK_8X8, BlockSize::BLOCK_64X64),
        }
    }
}

/// Encoder speed/quality preset parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeedSettings {
    /// Preset index (`0..=10`).
    pub preset: u8,
    /// Multi-reference flag (accepted for API parity; encoder uses `LAST_FRAME`).
    pub multiref: bool,
    /// Lookahead frame count (accepted for API parity; low-latency emits immediately).
    pub rdo_lookahead_frames: usize,
    /// Scene-cut detection speed.
    pub scene_detection_mode: SceneDetectionSpeed,
    /// Loop restoration flag (accepted for API parity; disabled in sequence header).
    pub lrf: bool,
    /// CDEF flag (accepted for API parity; disabled in sequence header).
    pub cdef: bool,
    /// Segmentation mode.
    pub segmentation: SegmentationLevel,
    /// Transform search settings.
    pub transform: TransformSettings,
    /// Intra prediction settings.
    pub prediction: PredictionSettings,
    /// Partition search bounds.
    pub partition: PartitionSettings,
}

impl SpeedSettings {
    /// Derives speed settings from a `0..=10` preset (`0` slowest, `10` fastest).
    #[must_use]
    pub const fn from_preset(speed: u8) -> Self {
        let clamped = if speed > 10 { 10 } else { speed };
        let (min_bs, max_bs) = if clamped >= 10 {
            (BlockSize::BLOCK_32X32, BlockSize::BLOCK_64X64)
        } else if clamped >= 8 {
            (BlockSize::BLOCK_16X16, BlockSize::BLOCK_64X64)
        } else if clamped >= 6 {
            (BlockSize::BLOCK_8X8, BlockSize::BLOCK_64X64)
        } else {
            (BlockSize::BLOCK_4X4, BlockSize::BLOCK_64X64)
        };
        Self {
            preset: clamped,
            multiref: false,
            rdo_lookahead_frames: 1,
            scene_detection_mode: if clamped >= 9 {
                SceneDetectionSpeed::None
            } else {
                SceneDetectionSpeed::Fast
            },
            lrf: false,
            cdef: false,
            segmentation: SegmentationLevel::Disabled,
            transform: TransformSettings {
                rdo_tx_decision: clamped <= 7,
                reduced_tx_set: true,
                tx_domain_distortion: clamped >= 8,
                tx_domain_rate: clamped >= 8,
            },
            prediction: PredictionSettings {
                fine_directional_intra: clamped <= 7,
            },
            partition: PartitionSettings {
                partition_range: PartitionRange::new(min_bs, max_bs),
            },
        }
    }
}

impl Default for SpeedSettings {
    fn default() -> Self {
        Self::from_preset(6)
    }
}

/// Complete configuration for an AV1 encoding session.
#[allow(
    clippy::struct_excessive_bools,
    reason = "matches rav1e EncoderConfig public API fields"
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderConfig {
    /// Visible frame width in luma samples.
    pub width: usize,
    /// Visible frame height in luma samples.
    pub height: usize,
    /// Sample bit depth (only `8` is supported).
    pub bit_depth: usize,
    /// Chroma subsampling format (`Cs420`, `Cs444`, or `Cs400`).
    pub chroma_sampling: ChromaSampling,
    /// Limited or full sample value range.
    pub pixel_range: PixelRange,
    /// Optional H.273 color description triple.
    pub color_description: Option<ColorDescription>,
    /// Emit a single-frame still-picture sequence (`reduced_still_picture_header = 1`).
    pub still_picture: bool,
    /// Low-latency mode (frames emit immediately with zero reorder delay).
    pub low_latency: bool,
    /// Target bitrate in bits/second (`0` selects constant quantizer mode).
    pub bitrate: i32,
    /// Minimum distance between keyframes.
    pub min_key_frame_interval: u64,
    /// Maximum distance between keyframes (`0` disables periodic keyframes).
    pub max_key_frame_interval: u64,
    /// Whether timing info was requested (not emitted in OBUs).
    pub enable_timing_info: bool,
    /// Error-resilient mode flag.
    pub error_resilient: bool,
    /// Base quantizer index (`0..=255`).
    pub quantizer: usize,
    /// Minimum quantizer index (`0..=255`) for rate control.
    pub min_quantizer: u8,
    /// Tuning mode.
    pub tune: Tune,
    /// Time base (`seconds per frame = num / den`).
    pub time_base: Rational,
    /// Requested tile count (`0` or `1` selects a single tile).
    pub tiles: usize,
    /// Speed preset settings.
    pub speed_settings: SpeedSettings,
}

impl EncoderConfig {
    /// Creates a default configuration tuned for the given `0..=10` speed preset.
    #[must_use]
    pub fn with_speed_preset(speed: u8) -> Self {
        Self {
            width: 0,
            height: 0,
            bit_depth: 8,
            chroma_sampling: ChromaSampling::Cs420,
            pixel_range: PixelRange::Limited,
            color_description: None,
            still_picture: false,
            low_latency: true,
            bitrate: 0,
            min_key_frame_interval: 12,
            max_key_frame_interval: 240,
            enable_timing_info: false,
            error_resilient: false,
            quantizer: 100,
            min_quantizer: 0,
            tune: Tune::Psnr,
            time_base: Rational::default(),
            tiles: 0,
            speed_settings: SpeedSettings::from_preset(speed),
        }
    }
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self::with_speed_preset(6)
    }
}

/// Builder wrapping [`EncoderConfig`] and worker thread count.
#[derive(Debug, Clone, Default)]
pub struct Config {
    pub(crate) enc: EncoderConfig,
    pub(crate) threads: usize,
}

impl Config {
    /// Creates a default encoder builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the [`EncoderConfig`].
    #[must_use]
    pub fn with_encoder_config(mut self, enc: EncoderConfig) -> Self {
        self.enc = enc;
        self
    }

    /// Sets the maximum worker thread count for parallel tile encoding.
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Validates configuration and constructs an encoding [`crate::Context`].
    ///
    /// # Errors
    ///
    /// Returns [`InvalidConfig`] if dimensions, bit depth, chroma sampling,
    /// quantizer, bitrate, time base, or keyframe intervals are unsupported or
    /// if initial allocation fails.
    pub fn new_context<T: Pixel>(&self) -> Result<crate::Context<T>, InvalidConfig> {
        crate::Context::new(self.enc.clone(), self.threads)
    }
}

/// Configuration validation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidConfig {
    /// Width or height is zero.
    ZeroDimension,
    /// Width, height, or pixel count exceeds encoder safety bounds.
    DimensionTooLarge,
    /// Only 8-bit encoding is supported.
    UnsupportedBitDepth(usize),
    /// Only 4:2:0, 4:4:4, and 4:0:0 chroma formats are supported.
    UnsupportedChromaSampling,
    /// Quantizer is outside `0..=255`.
    InvalidQuantizer(usize),
    /// Bitrate is negative.
    InvalidBitrate(i32),
    /// Time base numerator or denominator is zero.
    InvalidTimeBase,
    /// `min_key_frame_interval` exceeds `max_key_frame_interval` when non-zero.
    InvalidKeyFrameInterval,
    /// Error-resilient mode is not implemented (INTER frames would silently ignore it).
    UnsupportedErrorResilient,
    /// BT.709/sRGB/Identity description combined with non-4:4:4 sampling or limited range.
    InvalidColorDescription,
    /// Allocation failed during context initialization.
    AllocationFailed,
}

impl fmt::Display for InvalidConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => f.write_str("frame dimensions must be non-zero"),
            Self::DimensionTooLarge => f.write_str("frame dimensions exceed encoder limit"),
            Self::UnsupportedBitDepth(bd) => write!(f, "unsupported bit depth {bd} (expected 8)"),
            Self::UnsupportedChromaSampling => {
                f.write_str("unsupported chroma sampling (expected 4:2:0, 4:4:4, or 4:0:0)")
            }
            Self::InvalidQuantizer(q) => write!(f, "quantizer {q} out of range 0..=255"),
            Self::InvalidBitrate(br) => write!(f, "bitrate {br} must be non-negative"),
            Self::InvalidTimeBase => f.write_str("time base numerator and denominator must be > 0"),
            Self::InvalidKeyFrameInterval => {
                f.write_str("min_key_frame_interval exceeds max_key_frame_interval")
            }
            Self::UnsupportedErrorResilient => f.write_str("error_resilient mode is not supported"),
            Self::InvalidColorDescription => {
                f.write_str("identity color description requires 4:4:4 full-range input")
            }
            Self::AllocationFailed => f.write_str("failed to allocate AV1 encoder working buffers"),
        }
    }
}

impl std::error::Error for InvalidConfig {}

/// Status returned by `send_frame` and `receive_packet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderStatus {
    /// More frames are required before another packet can be emitted.
    NeedMoreData,
    /// Encoder cannot accept more input before draining packets.
    EnoughData,
    /// A frame was encoded internally without yielding a packet yet.
    Encoded,
    /// End of stream reached after `flush()`.
    LimitReached,
    /// An unrecoverable encoding or allocation error occurred.
    Failure,
    /// Context is not ready.
    NotReady,
}

impl fmt::Display for EncoderStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeedMoreData => f.write_str("need more data"),
            Self::EnoughData => f.write_str("enough data"),
            Self::Encoded => f.write_str("encoded"),
            Self::LimitReached => f.write_str("limit reached"),
            Self::Failure => f.write_str("encoder failure"),
            Self::NotReady => f.write_str("encoder not ready"),
        }
    }
}

impl std::error::Error for EncoderStatus {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
}

/// Sample element type supported by this encoder (8-bit `u8`).
pub trait Pixel: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// Converts sample to `u8`.
    fn into_u8(self) -> u8;
}

impl Pixel for u8 {
    #[inline]
    fn into_u8(self) -> u8 {
        self
    }
}

/// Plane geometry metadata exposed to callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneConfig {
    /// Visible width in samples.
    pub width: usize,
    /// Visible height in samples.
    pub height: usize,
    /// Horizontal subsampling shift (`0` or `1`).
    pub xdec: usize,
    /// Vertical subsampling shift (`0` or `1`).
    pub ydec: usize,
    /// Row stride in samples (`>= width`).
    pub stride: usize,
}

/// One contiguous sample plane with padded dimensions.
#[derive(Debug, Clone)]
pub struct Plane<T: Pixel> {
    /// Plane geometry metadata.
    pub cfg: PlaneConfig,
    pub(crate) data: Vec<T>,
}

impl<T: Pixel> Plane<T> {
    pub(crate) fn new_fallible(
        width: usize,
        height: usize,
        xdec: usize,
        ydec: usize,
        stride: usize,
        alloc_height: usize,
    ) -> Option<Self> {
        let len = stride.checked_mul(alloc_height)?;
        if len > isize::MAX as usize {
            return None;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len).ok()?;
        data.resize(len, T::default());
        Some(Self {
            cfg: PlaneConfig {
                width,
                height,
                xdec,
                ydec,
                stride,
            },
            data,
        })
    }

    pub(crate) fn empty(xdec: usize, ydec: usize) -> Self {
        Self {
            cfg: PlaneConfig {
                width: 0,
                height: 0,
                xdec,
                ydec,
                stride: 0,
            },
            data: Vec::new(),
        }
    }

    /// Iterates immutable rows starting at `(0, 0)`. Each slice has length `stride`.
    pub fn rows_iter(&self) -> impl Iterator<Item = &[T]> {
        let stride = self.cfg.stride.max(1);
        let len = if self.cfg.stride == 0 {
            0
        } else {
            self.data.len()
        };
        self.data[..len].chunks_exact(stride)
    }

    /// Iterates mutable rows starting at `(0, 0)`. Each slice has length `stride`.
    pub fn rows_iter_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        let stride = self.cfg.stride.max(1);
        let len = if self.cfg.stride == 0 {
            0
        } else {
            self.data.len()
        };
        self.data[..len].chunks_exact_mut(stride)
    }

    /// Returns the plane backing slice starting at visible pixel `(0, 0)`.
    #[must_use]
    pub fn data_origin(&self) -> &[T] {
        &self.data
    }

    /// Returns the mutable plane backing slice starting at visible pixel `(0, 0)`.
    #[must_use]
    pub fn data_origin_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}

/// Three-plane YUV (or Y + empty U/V for monochrome) frame.
#[derive(Debug, Clone)]
pub struct Frame<T: Pixel> {
    /// `[Y, U, V]` planes.
    pub planes: [Plane<T>; 3],
}

/// One encoded AV1 frame packet.
#[derive(Debug, Clone)]
pub struct Packet<T: Pixel> {
    /// Raw AV1 OBU bytes (sequence header on keyframes + `OBU_FRAME`).
    pub data: Vec<u8>,
    /// Zero-based input frame number.
    pub input_frameno: u64,
    /// Encoded frame type.
    pub frame_type: FrameType,
    pub(crate) _marker: std::marker::PhantomData<T>,
}
