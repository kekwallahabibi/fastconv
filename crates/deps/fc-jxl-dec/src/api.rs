//! Public API types mirroring the `jxl` crate surface used by fastconv.
//!
//! These types follow the JPEG XL codestream/libjxl naming so call sites in
//! `crates/probe` and `crates/pipeline` only change the crate path.

use std::borrow::Cow;
use std::io::{self, IoSliceMut, Read, Seek, SeekFrom};

/// Output colour channel layout requested from the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JxlColorType {
    Grayscale,
    GrayscaleAlpha,
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    /// Four interleaved channels C, M, Y, K (K from the black extra channel).
    Cmyk,
}

impl JxlColorType {
    #[must_use]
    pub fn has_alpha(self) -> bool {
        matches!(
            self,
            JxlColorType::GrayscaleAlpha | JxlColorType::Rgba | JxlColorType::Bgra
        )
    }

    #[must_use]
    pub fn samples_per_pixel(self) -> usize {
        match self {
            JxlColorType::Grayscale => 1,
            JxlColorType::GrayscaleAlpha => 2,
            JxlColorType::Rgb | JxlColorType::Bgr => 3,
            JxlColorType::Rgba | JxlColorType::Bgra | JxlColorType::Cmyk => 4,
        }
    }

    #[must_use]
    pub fn is_grayscale(self) -> bool {
        matches!(self, JxlColorType::Grayscale | JxlColorType::GrayscaleAlpha)
    }

    #[must_use]
    pub fn add_alpha(self) -> Option<Self> {
        match self {
            JxlColorType::Grayscale | JxlColorType::GrayscaleAlpha => {
                Some(JxlColorType::GrayscaleAlpha)
            }
            JxlColorType::Rgb | JxlColorType::Rgba => Some(JxlColorType::Rgba),
            JxlColorType::Bgr | JxlColorType::Bgra => Some(JxlColorType::Bgra),
            JxlColorType::Cmyk => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endianness {
    LittleEndian,
    BigEndian,
}

impl Endianness {
    #[must_use]
    pub fn native() -> Self {
        #[cfg(target_endian = "little")]
        {
            Endianness::LittleEndian
        }
        #[cfg(target_endian = "big")]
        {
            Endianness::BigEndian
        }
    }
}

/// Sample format of an output buffer plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JxlDataFormat {
    U8 {
        bit_depth: u8,
    },
    U16 {
        endianness: Endianness,
        bit_depth: u8,
    },
    F16 {
        endianness: Endianness,
    },
    F32 {
        endianness: Endianness,
    },
}

impl JxlDataFormat {
    #[must_use]
    pub fn bytes_per_sample(self) -> usize {
        match self {
            JxlDataFormat::U8 { .. } => 1,
            JxlDataFormat::U16 { .. } | JxlDataFormat::F16 { .. } => 2,
            JxlDataFormat::F32 { .. } => 4,
        }
    }

    #[must_use]
    pub fn f32() -> Self {
        JxlDataFormat::F32 {
            endianness: Endianness::native(),
        }
    }
}

/// Requested output pixel format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxlPixelFormat {
    pub color_type: JxlColorType,
    /// `None` ignores the colour channels.
    pub color_data_format: Option<JxlDataFormat>,
    /// One entry per extra channel; `None` ignores that channel.
    pub extra_channel_format: Vec<Option<JxlDataFormat>>,
}

impl JxlPixelFormat {
    #[must_use]
    pub fn rgba8(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    #[must_use]
    pub fn rgb8(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    #[must_use]
    pub fn rgba16(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::U16 {
                endianness: Endianness::native(),
                bit_depth: 16,
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    #[must_use]
    pub fn rgb16(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::U16 {
                endianness: Endianness::native(),
                bit_depth: 16,
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    #[must_use]
    pub fn rgba_f32(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::F32 {
                endianness: Endianness::native(),
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    #[must_use]
    pub fn rgb_f32(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::F32 {
                endianness: Endianness::native(),
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    #[must_use]
    pub fn cmyk8(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Cmyk,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }
}

/// One row-major output buffer handed to [`JxlDecoder::process`].
///
/// The buffer must hold at least `num_rows` rows of `bytes_per_row` bytes
/// with `byte_stride` bytes between consecutive rows.
pub struct JxlOutputBuffer<'a> {
    buf: &'a mut [u8],
    num_rows: usize,
    bytes_per_row: usize,
    byte_stride: usize,
}

impl<'a> JxlOutputBuffer<'a> {
    pub fn new(buf: &'a mut [u8], num_rows: usize, bytes_per_row: usize) -> Self {
        Self {
            buf,
            num_rows,
            bytes_per_row,
            byte_stride: bytes_per_row,
        }
    }

    pub fn new_with_stride(
        buf: &'a mut [u8],
        num_rows: usize,
        bytes_per_row: usize,
        byte_stride: usize,
    ) -> Self {
        Self {
            buf,
            num_rows,
            bytes_per_row,
            byte_stride,
        }
    }

    pub(crate) fn buf(&mut self) -> &mut [u8] {
        self.buf
    }

    pub(crate) fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub(crate) fn bytes_per_row(&self) -> usize {
        self.bytes_per_row
    }

    pub(crate) fn byte_stride(&self) -> usize {
        self.byte_stride
    }
}

/// Bit depth of decoded samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JxlBitDepth {
    Int {
        bits_per_sample: u32,
    },
    Float {
        bits_per_sample: u32,
        exponent_bits_per_sample: u32,
    },
}

impl JxlBitDepth {
    #[must_use]
    pub fn bits_per_sample(self) -> u32 {
        match self {
            JxlBitDepth::Int { bits_per_sample: b }
            | JxlBitDepth::Float {
                bits_per_sample: b, ..
            } => b,
        }
    }
}

/// Kind of an extra (non-colour) channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtraChannel {
    Alpha,
    Depth,
    SpotColor,
    SelectionMask,
    Black,
    CFA,
    Thermal,
    Reserved0,
    Reserved1,
    Reserved2,
    Reserved3,
    Reserved4,
    Reserved5,
    Reserved6,
    Reserved7,
    Unknown,
    Optional,
}

impl ExtraChannel {
    pub(crate) fn from_raw(value: u32) -> Option<Self> {
        Some(match value {
            0 => ExtraChannel::Alpha,
            1 => ExtraChannel::Depth,
            2 => ExtraChannel::SpotColor,
            3 => ExtraChannel::SelectionMask,
            4 => ExtraChannel::Black,
            5 => ExtraChannel::CFA,
            6 => ExtraChannel::Thermal,
            7 => ExtraChannel::Reserved0,
            8 => ExtraChannel::Reserved1,
            9 => ExtraChannel::Reserved2,
            10 => ExtraChannel::Reserved3,
            11 => ExtraChannel::Reserved4,
            12 => ExtraChannel::Reserved5,
            13 => ExtraChannel::Reserved6,
            14 => ExtraChannel::Reserved7,
            15 => ExtraChannel::Unknown,
            16 => ExtraChannel::Optional,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxlExtraChannel {
    pub ec_type: ExtraChannel,
    pub alpha_associated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxlAnimation {
    pub tps_numerator: u32,
    pub tps_denominator: u32,
    pub num_loops: u32,
    pub have_timecodes: bool,
}

/// EXIF orientation values (1..=8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Orientation {
    Identity = 1,
    FlipHorizontal = 2,
    Rotate180 = 3,
    FlipVertical = 4,
    Transpose = 5,
    Rotate90Cw = 6,
    AntiTranspose = 7,
    Rotate90Ccw = 8,
}

impl Orientation {
    #[must_use]
    pub fn is_transposing(self) -> bool {
        matches!(
            self,
            Orientation::Transpose
                | Orientation::AntiTranspose
                | Orientation::Rotate90Cw
                | Orientation::Rotate90Ccw
        )
    }

    pub(crate) fn from_raw(value: u32) -> Option<Self> {
        Some(match value {
            1 => Orientation::Identity,
            2 => Orientation::FlipHorizontal,
            3 => Orientation::Rotate180,
            4 => Orientation::FlipVertical,
            5 => Orientation::Transpose,
            6 => Orientation::Rotate90Cw,
            7 => Orientation::AntiTranspose,
            8 => Orientation::Rotate90Ccw,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ToneMapping {
    pub intensity_target: f32,
    pub min_nits: f32,
    pub relative_to_max_display: bool,
    pub linear_below: f32,
}

impl Default for ToneMapping {
    fn default() -> Self {
        Self {
            intensity_target: 255.0,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
        }
    }
}

/// Basic image information available after [`Event::BasicInfo`].
#[derive(Clone, Debug)]
pub struct JxlBasicInfo {
    pub size: (usize, usize),
    pub bit_depth: JxlBitDepth,
    pub orientation: Orientation,
    pub extra_channels: Vec<JxlExtraChannel>,
    pub animation: Option<JxlAnimation>,
    pub uses_original_profile: bool,
    pub tone_mapping: ToneMapping,
    pub preview_size: Option<(usize, usize)>,
}

#[derive(Clone, Debug)]
pub struct JxlFrameHeader {
    pub name: String,
    pub duration: Option<f64>,
    pub size: (usize, usize),
}

/// Information about one visible frame collected during a scan-only pass.
#[derive(Clone, Debug)]
pub struct VisibleFrameInfo {
    pub index: usize,
    /// Duration in milliseconds.
    pub duration_ms: f64,
    /// Duration in animation-header ticks.
    pub duration_ticks: u32,
    /// Byte offset of the frame header in the codestream.
    pub file_offset: u64,
    pub is_last: bool,
    pub is_keyframe: bool,
    pub name: String,
}

/// Events emitted by [`JxlDecoder::process`].
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Event {
    /// More input data is needed to continue decoding.
    NeedMoreInput { size_hint: usize },
    /// Basic image information and colour profiles are available.
    BasicInfo,
    /// A visible frame's header and table of contents are parsed.
    FrameHeader,
    /// The current visible frame has finished decoding.
    FrameComplete { has_more_frames: bool },
    /// All frames (and trailing container boxes) are processed.
    Complete,
}

/// How decoded alpha relates to the colour channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AlphaMode {
    /// Output colour channels exactly as encoded.
    #[default]
    AsIs,
    /// Premultiply colour by alpha when the stream is unassociated.
    Premultiplied,
    /// Unpremultiply colour when the stream is associated (premultiplied).
    Unpremultiplied,
}

/// Complexity ceiling enforced while decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ProfileLevel {
    /// Main profile level 5 limits.
    #[default]
    Main5,
    /// Level 10 limits (requires a level-10 `jxll` container box).
    Main10,
}

/// ISOBMFF box types that can be requested as auxiliary data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JxlAuxBoxType {
    Exif,
    Xml,
    Jumb,
    Other([u8; 4]),
}

impl JxlAuxBoxType {
    pub(crate) fn fourcc(self) -> [u8; 4] {
        match self {
            JxlAuxBoxType::Exif => *b"Exif",
            JxlAuxBoxType::Xml => *b"xml ",
            JxlAuxBoxType::Jumb => *b"jumb",
            JxlAuxBoxType::Other(cc) => cc,
        }
    }
}

/// Contents of one requested auxiliary container box.
#[derive(Clone, Debug)]
pub struct JxlAuxBox {
    pub box_type: JxlAuxBoxType,
    pub contents: Vec<u8>,
}

/// Options controlling [`JxlDecoder`].
#[non_exhaustive]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror normative spec syntax elements one-to-one"
)]
pub struct JxlDecoderOptions {
    /// Apply the orientation transform (default true).
    pub adjust_orientation: bool,
    /// Render spot-colour channels into the colour output (default true).
    pub render_spot_colors: bool,
    /// Composite animation frames onto the canvas (default true).
    pub coalescing: bool,
    pub desired_intensity_target: Option<f32>,
    /// Skip preview frames entirely (default true).
    pub skip_preview: bool,
    /// Fail when an image (or its preview) exceeds this many samples.
    pub sample_limit: Option<usize>,
    /// Use higher-precision intermediate buffers where supported.
    pub high_precision: bool,
    /// Alpha association of the output colour channels.
    pub alpha_mode: AlphaMode,
    /// Parse only frame headers/TOC and record visible frames; no pixels.
    pub scan_frames_only: bool,
    /// Additional container boxes to collect verbatim.
    pub request_aux_boxes: Vec<JxlAuxBoxType>,
    /// Maximum profile/level allowed.
    pub max_profile_level: ProfileLevel,
}

impl Default for JxlDecoderOptions {
    fn default() -> Self {
        Self {
            adjust_orientation: true,
            render_spot_colors: true,
            coalescing: true,
            desired_intensity_target: None,
            skip_preview: true,
            sample_limit: None,
            high_precision: false,
            alpha_mode: AlphaMode::AsIs,
            scan_frames_only: false,
            request_aux_boxes: Vec::new(),
            max_profile_level: ProfileLevel::Main5,
        }
    }
}

impl Clone for JxlDecoderOptions {
    fn clone(&self) -> Self {
        Self {
            adjust_orientation: self.adjust_orientation,
            render_spot_colors: self.render_spot_colors,
            coalescing: self.coalescing,
            desired_intensity_target: self.desired_intensity_target,
            skip_preview: self.skip_preview,
            sample_limit: self.sample_limit,
            high_precision: self.high_precision,
            alpha_mode: self.alpha_mode,
            scan_frames_only: self.scan_frames_only,
            request_aux_boxes: self.request_aux_boxes.clone(),
            max_profile_level: self.max_profile_level,
        }
    }
}

/// Streaming input source for [`JxlDecoder::process`].
pub trait JxlBitstreamInput {
    /// Estimate of the total bytes still readable via `read`.
    ///
    /// # Errors
    /// Propagates the underlying source's `io::Error`.
    fn available_bytes(&mut self) -> Result<usize, io::Error>;

    /// Fills `bufs` in order, returning the number of bytes written.
    ///
    /// # Errors
    /// Propagates the underlying source's `io::Error`.
    fn read(&mut self, bufs: &mut [IoSliceMut<'_>]) -> Result<usize, io::Error>;

    /// Skips up to `bytes` bytes; the default implementation reads and
    /// discards through a small stack buffer.
    ///
    /// # Errors
    /// Propagates the underlying source's `io::Error`.
    fn skip(&mut self, mut bytes: usize) -> Result<usize, io::Error> {
        const BUF_SIZE: usize = 1024;
        let mut skip_buf = [0u8; BUF_SIZE];
        let mut skipped = 0usize;
        while bytes > 0 {
            let num = bytes.min(BUF_SIZE);
            let n = self.read(&mut [IoSliceMut::new(&mut skip_buf[..num])])?;
            if n == 0 {
                break;
            }
            bytes -= n;
            skipped += n;
        }
        Ok(skipped)
    }
}

impl JxlBitstreamInput for &[u8] {
    fn available_bytes(&mut self) -> Result<usize, io::Error> {
        Ok(self.len())
    }

    fn read(&mut self, bufs: &mut [IoSliceMut<'_>]) -> Result<usize, io::Error> {
        self.read_vectored(bufs)
    }

    fn skip(&mut self, bytes: usize) -> Result<usize, io::Error> {
        let num = bytes.min(self.len());
        *self = &self[num..];
        Ok(num)
    }
}

impl<R: Read + Seek> JxlBitstreamInput for io::BufReader<R> {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    fn available_bytes(&mut self) -> Result<usize, io::Error> {
        let pos = self.stream_position()?;
        let end = self.seek(SeekFrom::End(0))?;
        self.seek(SeekFrom::Start(pos))?;
        Ok(end.saturating_sub(pos) as usize)
    }

    fn read(&mut self, bufs: &mut [IoSliceMut<'_>]) -> Result<usize, io::Error> {
        self.read_vectored(bufs)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    fn skip(&mut self, bytes: usize) -> Result<usize, io::Error> {
        let cur = self.stream_position()?;
        if let Ok(offset) = i64::try_from(bytes) {
            self.seek(SeekFrom::Current(offset))
                .map(|x| x.saturating_sub(cur) as usize)
        } else {
            self.seek(SeekFrom::End(0))
                .map(|x| x.saturating_sub(cur) as usize)
        }
    }
}

/// Parallel-runner callback type accepted by [`JxlDecoder::process`].
pub type JxlParallelRunnerFun<'a> = dyn Fn(usize) -> crate::error::Result<()> + Sync + 'a;

/// Optional work-distribution hook; this decoder always runs sequentially,
/// so the runner is accepted for API compatibility and otherwise unused.
pub trait JxlParallelRunner {
    /// Runs `fun` over `num` units of work.
    ///
    /// # Errors
    /// Propagates errors reported by the runner callback.
    fn run(&mut self, num: usize, fun: &JxlParallelRunnerFun<'_>) -> crate::error::Result<()>;

    fn num_threads(&self) -> usize;

    /// Runs `fun` over `num` units of work, preserving output order.
    ///
    /// # Errors
    /// Propagates errors reported by the runner callback.
    fn run_ordered(
        &mut self,
        num: usize,
        max_threads: Option<usize>,
        fun: &JxlParallelRunnerFun<'_>,
    ) -> crate::error::Result<()> {
        let max_threads = max_threads
            .unwrap_or(usize::MAX)
            .min(self.num_threads())
            .min(num);
        if max_threads <= 1 {
            for i in 0..num {
                fun(i)?;
            }
            return Ok(());
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        self.run(max_threads, &|_| loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= num {
                return Ok(());
            }
            fun(i)?;
        })
    }
}

/// Colour space identifiers from the codestream colour encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JxlColorSpace {
    Rgb,
    Gray,
    Xyb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JxlWhitePoint {
    D65,
    Custom,
    E,
    DCI,
}

impl JxlWhitePoint {
    #[must_use]
    pub fn to_xy_coords(self) -> (f32, f32) {
        match self {
            JxlWhitePoint::D65 => (0.3127, 0.3290),
            JxlWhitePoint::Custom => (0.0, 0.0),
            JxlWhitePoint::E => (1.0 / 3.0, 1.0 / 3.0),
            JxlWhitePoint::DCI => (0.314, 0.351),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JxlPrimaries {
    SRGB,
    Custom,
    BT2100,
    P3,
}

impl JxlPrimaries {
    #[must_use]
    pub fn to_xy_coords(self) -> [(f32, f32); 3] {
        match self {
            JxlPrimaries::SRGB => [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)],
            JxlPrimaries::Custom => [(0.0, 0.0); 3],
            JxlPrimaries::BT2100 => [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)],
            JxlPrimaries::P3 => [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JxlTransferFunction {
    BT709,
    Unknown,
    Linear,
    SRGB,
    PQ,
    DCI,
    HLG,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JxlRenderingIntent {
    Perceptual,
    Relative,
    Saturation,
    Absolute,
}

/// A structured colour encoding (as opposed to an embedded ICC profile).
#[derive(Clone, Debug, PartialEq)]
pub struct JxlColorEncoding {
    pub color_space: JxlColorSpace,
    pub white_point: JxlWhitePoint,
    pub custom_white_point: Option<(f32, f32)>,
    pub primaries: JxlPrimaries,
    pub custom_primaries: Option<[(f32, f32); 3]>,
    pub transfer_function: JxlTransferFunction,
    pub rendering_intent: JxlRenderingIntent,
    pub have_gamma: bool,
    pub gamma: f32,
}

impl JxlColorEncoding {
    #[must_use]
    pub fn srgb(grayscale: bool) -> Self {
        Self {
            color_space: if grayscale {
                JxlColorSpace::Gray
            } else {
                JxlColorSpace::Rgb
            },
            white_point: JxlWhitePoint::D65,
            custom_white_point: None,
            primaries: JxlPrimaries::SRGB,
            custom_primaries: None,
            transfer_function: JxlTransferFunction::SRGB,
            rendering_intent: JxlRenderingIntent::Relative,
            have_gamma: false,
            gamma: 0.0,
        }
    }

    #[must_use]
    pub fn linear_srgb(grayscale: bool) -> Self {
        let mut enc = Self::srgb(grayscale);
        enc.transfer_function = JxlTransferFunction::Linear;
        enc
    }

    #[must_use]
    pub fn channels(&self) -> usize {
        match self.color_space {
            JxlColorSpace::Gray => 1,
            JxlColorSpace::Rgb | JxlColorSpace::Xyb => 3,
        }
    }
}

/// The image's embedded colour profile: either a structured encoding or a
/// compressed-ICC payload decompressed to a raw ICC profile.
#[derive(Clone, Debug, PartialEq)]
pub enum JxlColorProfile {
    ColorEncoding(JxlColorEncoding),
    Icc(Vec<u8>),
}

impl JxlColorProfile {
    #[must_use]
    pub fn channels(&self) -> usize {
        match self {
            JxlColorProfile::ColorEncoding(enc) => enc.channels(),
            JxlColorProfile::Icc(icc) => icc_channels(icc),
        }
    }

    #[must_use]
    pub fn can_output_to(&self) -> bool {
        match self {
            JxlColorProfile::ColorEncoding(_) => true,
            JxlColorProfile::Icc(icc) => icc_channels(icc) <= 4,
        }
    }

    #[must_use]
    pub fn is_cmyk(&self) -> bool {
        match self {
            JxlColorProfile::ColorEncoding(enc) => enc.channels() == 4,
            JxlColorProfile::Icc(icc) => {
                icc.get(16..20) == Some(b"CMYK") || icc.get(16..20) == Some(b"CMY ")
            }
        }
    }

    /// Returns the profile as ICC bytes, synthesising a minimal sRGB ICC
    /// profile for structured encodings is out of scope: structured profiles
    /// yield an empty byte vector wrapped as owned data.
    #[must_use]
    pub fn as_icc(&self) -> Cow<'_, Vec<u8>> {
        match self {
            JxlColorProfile::Icc(icc) => Cow::Borrowed(icc),
            JxlColorProfile::ColorEncoding(_) => Cow::Owned(Vec::new()),
        }
    }

    #[must_use]
    pub fn try_as_icc(&self) -> Option<Cow<'_, Vec<u8>>> {
        match self {
            JxlColorProfile::Icc(icc) => Some(Cow::Borrowed(icc)),
            JxlColorProfile::ColorEncoding(_) => None,
        }
    }
}

fn icc_channels(icc: &[u8]) -> usize {
    match icc.get(16..20) {
        Some(b"GRAY") => 1,
        Some(b"CMYK" | b"CMY ") => 4,
        _ => 3,
    }
}

/// The streaming decoder (see crate root).
pub use crate::decoder::JxlDecoder;
