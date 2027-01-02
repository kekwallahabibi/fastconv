//! Safe managed public API matching the surface consumed by `fastconv-pipeline`.

use std::fmt;
use std::sync::Arc;

use crate::decoder::CoreDecoder;
use crate::frame::DecodedFrame;

/// Decoder error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Invalid or malformed AV1 bitstream data.
    InvalidData(String),
    /// Bitstream uses an unsupported AV1 feature or profile.
    Unsupported(String),
    /// Configured resource or frame-size limit exceeded.
    ResourceLimit(String),
    /// Allocation failure on untrusted media dimensions.
    OutOfMemory,
    /// Invalid decoder settings.
    InvalidSettings(String),
}

impl Error {
    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidData(msg.into())
    }

    pub(crate) fn unsupported(msg: impl Into<String>) -> Self {
        Self::Unsupported(msg.into())
    }

    pub(crate) fn limit(msg: impl Into<String>) -> Self {
        Self::ResourceLimit(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(m) => write!(f, "invalid AV1 bitstream: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported AV1 feature: {m}"),
            Self::ResourceLimit(m) => write!(f, "AV1 resource limit exceeded: {m}"),
            Self::OutOfMemory => f.write_str("AV1 frame buffer allocation failed"),
            Self::InvalidSettings(m) => write!(f, "invalid AV1 decoder settings: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Decoder configuration settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Worker thread count (this scalar single-threaded decoder ignores the
    /// value; `0` or any positive value is accepted).
    pub threads: u32,
    /// Hard display pixel count cap (`width * height`); `0` uses the built-in
    /// 128M-pixel safety ceiling.
    pub frame_size_limit: u32,
    /// Maximum frame delay (scalar decoder outputs synchronously with effective
    /// delay `1`; values `<= 64` are accepted for API compatibility).
    pub max_frame_delay: u32,
    /// Shared live heap byte budget for this decoder instance; `0` uses the
    /// built-in 1 GiB ceiling, and non-zero values are clamped to that ceiling.
    pub memory_limit_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threads: 1,
            frame_size_limit: 0,
            max_frame_delay: 1,
            memory_limit_bytes: 0,
        }
    }
}

/// Decoded chroma subsampling layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelLayout {
    /// Monochrome (Y plane only).
    I400,
    /// 4:2:0 planar.
    I420,
    /// 4:2:2 planar.
    I422,
    /// 4:4:4 planar.
    I444,
}

/// Color primaries (H.273 / CICP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorPrimaries {
    Unknown = 0,
    BT709 = 1,
    Unspecified = 2,
    BT470M = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    Film = 8,
    BT2020 = 9,
    XYZ = 10,
    SMPTE431 = 11,
    SMPTE432 = 12,
    EBU3213 = 22,
}

impl ColorPrimaries {
    #[must_use]
    pub(crate) const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::BT709,
            2 => Self::Unspecified,
            4 => Self::BT470M,
            5 => Self::BT470BG,
            6 => Self::BT601,
            7 => Self::SMPTE240,
            8 => Self::Film,
            9 => Self::BT2020,
            10 => Self::XYZ,
            11 => Self::SMPTE431,
            12 => Self::SMPTE432,
            22 => Self::EBU3213,
            _ => Self::Unknown,
        }
    }
}

/// Transfer characteristics (H.273 / CICP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TransferCharacteristics {
    Unknown = 0,
    BT709 = 1,
    Unspecified = 2,
    BT470M = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    Linear = 8,
    Log100 = 9,
    Log100Sqrt10 = 10,
    IEC61966 = 11,
    BT1361 = 12,
    SRGB = 13,
    BT202010 = 14,
    BT202012 = 15,
    PQ = 16,
    SMPTE428 = 17,
    HLG = 18,
}

impl TransferCharacteristics {
    #[must_use]
    pub(crate) const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::BT709,
            2 => Self::Unspecified,
            4 => Self::BT470M,
            5 => Self::BT470BG,
            6 => Self::BT601,
            7 => Self::SMPTE240,
            8 => Self::Linear,
            9 => Self::Log100,
            10 => Self::Log100Sqrt10,
            11 => Self::IEC61966,
            12 => Self::BT1361,
            13 => Self::SRGB,
            14 => Self::BT202010,
            15 => Self::BT202012,
            16 => Self::PQ,
            17 => Self::SMPTE428,
            18 => Self::HLG,
            _ => Self::Unknown,
        }
    }
}

/// Matrix coefficients (H.273 / CICP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MatrixCoefficients {
    Identity = 0,
    BT709 = 1,
    Unspecified = 2,
    Reserved = 3,
    FCC = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    YCgCo = 8,
    BT2020NCL = 9,
    BT2020CL = 10,
    SMPTE2085 = 11,
    ChromaDerivedNCL = 12,
    ChromaDerivedCL = 13,
    ICtCp = 14,
}

impl MatrixCoefficients {
    #[must_use]
    pub(crate) const fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::Identity,
            1 => Self::BT709,
            2 => Self::Unspecified,
            4 => Self::FCC,
            5 => Self::BT470BG,
            6 => Self::BT601,
            7 => Self::SMPTE240,
            8 => Self::YCgCo,
            9 => Self::BT2020NCL,
            10 => Self::BT2020CL,
            11 => Self::SMPTE2085,
            12 => Self::ChromaDerivedNCL,
            13 => Self::ChromaDerivedCL,
            14 => Self::ICtCp,
            _ => Self::Reserved,
        }
    }
}

/// Sample value range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    Limited,
    Full,
}

/// Frame color description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorInfo {
    pub primaries: ColorPrimaries,
    pub transfer_characteristics: TransferCharacteristics,
    pub matrix_coefficients: MatrixCoefficients,
    pub color_range: ColorRange,
}

/// A decoded AV1 frame sharing its immutable planar buffers via `Arc`.
#[derive(Clone, Debug)]
pub struct Frame {
    pub(crate) inner: Arc<DecodedFrame>,
}

impl Frame {
    /// Display width in luma samples.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.inner.width
    }

    /// Display height in luma samples.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.inner.height
    }

    /// Bit depth (`8`, `10`, or `12`).
    #[must_use]
    pub fn bit_depth(&self) -> u8 {
        self.inner.bit_depth
    }

    /// Chroma subsampling layout.
    #[must_use]
    pub fn pixel_layout(&self) -> PixelLayout {
        self.inner.layout
    }

    /// Signalled color metadata.
    #[must_use]
    pub fn color_info(&self) -> ColorInfo {
        self.inner.color_info
    }

    /// Total heap bytes allocated for this frame's planar buffers.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.inner.allocated_bytes()
    }

    /// View of the decoded pixel planes.
    #[must_use]
    pub fn planes(&self) -> Planes<'_> {
        if self.inner.bit_depth == 8 {
            Planes::Depth8(Planes8 { frame: &self.inner })
        } else {
            Planes::Depth16(Planes16 { frame: &self.inner })
        }
    }
}

/// Typed view over 8-bit or high-bit-depth (10/12-bit) frame planes.
pub enum Planes<'a> {
    Depth8(Planes8<'a>),
    Depth16(Planes16<'a>),
}

/// View over 8-bit planar buffers.
pub struct Planes8<'a> {
    frame: &'a DecodedFrame,
}

impl<'a> Planes8<'a> {
    /// Luma plane.
    #[must_use]
    pub fn y(&self) -> PlaneView8<'a> {
        PlaneView8 {
            data: self.frame.y_u8(),
            stride: self.frame.y_stride,
            width: self.frame.width as usize,
            height: self.frame.height as usize,
        }
    }

    /// Cb (U) plane, or `None` for `I400`.
    #[must_use]
    pub fn u(&self) -> Option<PlaneView8<'a>> {
        let data = self.frame.u_u8()?;
        Some(PlaneView8 {
            data,
            stride: self.frame.uv_stride,
            width: self.frame.uv_width as usize,
            height: self.frame.uv_height as usize,
        })
    }

    /// Cr (V) plane, or `None` for `I400`.
    #[must_use]
    pub fn v(&self) -> Option<PlaneView8<'a>> {
        let data = self.frame.v_u8()?;
        Some(PlaneView8 {
            data,
            stride: self.frame.uv_stride,
            width: self.frame.uv_width as usize,
            height: self.frame.uv_height as usize,
        })
    }
}

/// View over 10/12-bit planar buffers stored in `u16`.
pub struct Planes16<'a> {
    frame: &'a DecodedFrame,
}

impl<'a> Planes16<'a> {
    /// Luma plane.
    #[must_use]
    pub fn y(&self) -> PlaneView16<'a> {
        PlaneView16 {
            data: self.frame.y_u16(),
            stride: self.frame.y_stride,
            width: self.frame.width as usize,
            height: self.frame.height as usize,
        }
    }

    /// Cb (U) plane, or `None` for `I400`.
    #[must_use]
    pub fn u(&self) -> Option<PlaneView16<'a>> {
        let data = self.frame.u_u16()?;
        Some(PlaneView16 {
            data,
            stride: self.frame.uv_stride,
            width: self.frame.uv_width as usize,
            height: self.frame.uv_height as usize,
        })
    }

    /// Cr (V) plane, or `None` for `I400`.
    #[must_use]
    pub fn v(&self) -> Option<PlaneView16<'a>> {
        let data = self.frame.v_u16()?;
        Some(PlaneView16 {
            data,
            stride: self.frame.uv_stride,
            width: self.frame.uv_width as usize,
            height: self.frame.uv_height as usize,
        })
    }
}

/// Read-only view of one 8-bit plane.
pub struct PlaneView8<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> PlaneView8<'a> {
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    #[must_use]
    pub fn row(&self, y: usize) -> &'a [u8] {
        if y >= self.height {
            return &[];
        }
        let start = y.saturating_mul(self.stride);
        let end = start.saturating_add(self.width);
        self.data.get(start..end).unwrap_or(&[])
    }

    pub fn rows(&'a self) -> impl Iterator<Item = &'a [u8]> + 'a {
        (0..self.height).map(|y| self.row(y))
    }
}

/// Read-only view of one 10/12-bit plane.
pub struct PlaneView16<'a> {
    data: &'a [u16],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> PlaneView16<'a> {
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    #[must_use]
    pub fn row(&self, y: usize) -> &'a [u16] {
        if y >= self.height {
            return &[];
        }
        let start = y.saturating_mul(self.stride);
        let end = start.saturating_add(self.width);
        self.data.get(start..end).unwrap_or(&[])
    }

    pub fn rows(&'a self) -> impl Iterator<Item = &'a [u16]> + 'a {
        (0..self.height).map(|y| self.row(y))
    }
}

/// Pure-Rust AV1 decoder instance.
pub struct Decoder {
    inner: CoreDecoder,
}

impl Decoder {
    /// Creates a decoder with default settings.
    ///
    /// # Errors
    /// Returns [`Error`] if decoder initialization fails.
    pub fn new() -> Result<Self> {
        Self::with_settings(Settings::default())
    }

    /// Creates a decoder with explicit [`Settings`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidSettings`] on invalid settings.
    pub fn with_settings(settings: Settings) -> Result<Self> {
        Ok(Self {
            inner: CoreDecoder::new(settings)?,
        })
    }

    /// Feeds one AV1 temporal unit / packet (low-overhead OBU sequence; not
    /// Annex-B length-prefixed format) and returns the next ready decoded frame
    /// if available. Passing an empty slice polls queued frames without adding
    /// new data.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid bitstream syntax, unsupported features, or
    /// resource-limit violations.
    pub fn decode(&mut self, data: &[u8]) -> Result<Option<Frame>> {
        self.inner.decode(data)
    }

    /// Returns the next buffered output frame, if any.
    ///
    /// # Errors
    /// Returns [`Error`] if a pending frame fails decoding.
    pub fn get_frame(&mut self) -> Result<Option<Frame>> {
        self.inner.get_frame()
    }

    /// Drains all remaining output frames and resets decoder state.
    ///
    /// # Errors
    /// Returns [`Error`] if flushing fails.
    pub fn flush(&mut self) -> Result<Vec<Frame>> {
        self.inner.flush()
    }
}
