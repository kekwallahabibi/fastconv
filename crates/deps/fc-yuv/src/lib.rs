//! In-tree YUV colour conversion built from scratch: RGB/RGBA to planar
//! YUV 4:2:0 / 4:4:4 / NV12, YUV (4:0:0, 4:2:0, 4:2:2, 4:4:4, NV12) and GBR
//! back to RGB/RGBA, plus RGB<->BGR row swizzles.
//!
//! The implementation is safe, dependency-free Rust. Each
//! `(matrix, range)` pair has its own explicit `>>16` fixed-point kernel
//! (see the `kernels` module); the conversion loops are fused single passes
//! specialised per kernel, per format and per pixel width. Strides are in
//! samples (= bytes for the 8-bit planes here); zero dimensions, a stride
//! smaller than its row, or any buffer shorter than
//! `(rows - 1) * stride + row_len` is an error, never a panic. Odd sizes
//! use `ceil(w/2) x ceil(h/2)` chroma with edge replication, and RGBA alpha
//! is ignored on the way to YUV (255 on the way back).

#![forbid(unsafe_code)]

mod convert;
mod kernels;

use std::fmt;

use convert::{
    ChromaLayout, validate_biplanar_forward, validate_biplanar_inverse, validate_gbr,
    validate_gray_inverse, validate_planar_forward, validate_planar_inverse, validate_swizzle,
};
use kernels::{
    Bt601FullFwd, Bt601FullInv, Bt601LimitedFwd, Bt601LimitedInv, Bt709FullFwd, Bt709FullInv,
    Bt709LimitedFwd, Bt709LimitedInv, Bt2020FullFwd, Bt2020FullInv, Bt2020LimitedFwd,
    Bt2020LimitedInv, FccFullFwd, FccFullInv, FccLimitedFwd, FccLimitedInv, Smpte240FullFwd,
    Smpte240FullInv, Smpte240LimitedFwd, Smpte240LimitedInv,
};

/// Signal range of the YUV samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YuvRange {
    /// Studio range: luma `16..=235`, chroma `16..=240`.
    Limited,
    /// Full `0..=255` range on every plane.
    Full,
}

/// Colour matrix coefficients (H.273 `Kr`/`Kb`):
/// BT.601 `.299/.114`, BT.709 `.2126/.0722`, BT.2020 `.2627/.0593`,
/// SMPTE 240 `.212/.087`, FCC `.30/.11`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YuvStandardMatrix {
    /// BT.601.
    Bt601,
    /// BT.709.
    Bt709,
    /// BT.2020 (non-constant luminance).
    Bt2020,
    /// SMPTE 240.
    Smpte240,
    /// FCC Title 47.
    Fcc,
}

/// Conversion tuning knob. Only `Balanced` exists today; it is accepted and
/// has no effect beyond selecting these exact integer kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YuvConversionMode {
    /// Balanced speed/accuracy integer conversion.
    Balanced,
}

/// Caller-owned mutable plane storage.
#[derive(Debug)]
pub enum BufferStoreMut<'a> {
    /// A borrowed slice the caller already owns.
    Borrowed(&'a mut [u8]),
}

/// Read-only planar YUV image (any subsampling; strides in samples).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YuvPlanarImage<'a> {
    /// Luma plane.
    pub y_plane: &'a [u8],
    /// Luma row stride in samples.
    pub y_stride: u32,
    /// U (Cb) plane.
    pub u_plane: &'a [u8],
    /// U row stride in samples.
    pub u_stride: u32,
    /// V (Cr) plane.
    pub v_plane: &'a [u8],
    /// V row stride in samples.
    pub v_stride: u32,
    /// Visible width in luma samples.
    pub width: u32,
    /// Visible height in luma samples.
    pub height: u32,
}

/// Mutable planar YUV image (any subsampling; strides in samples).
#[derive(Debug)]
pub struct YuvPlanarImageMut<'a> {
    /// Luma plane.
    pub y_plane: BufferStoreMut<'a>,
    /// Luma row stride in samples.
    pub y_stride: u32,
    /// U (Cb) plane.
    pub u_plane: BufferStoreMut<'a>,
    /// U row stride in samples.
    pub u_stride: u32,
    /// V (Cr) plane.
    pub v_plane: BufferStoreMut<'a>,
    /// V row stride in samples.
    pub v_stride: u32,
    /// Visible width in luma samples.
    pub width: u32,
    /// Visible height in luma samples.
    pub height: u32,
}

/// Read-only biplanar (NV12) image: luma plus interleaved U/V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YuvBiPlanarImage<'a> {
    /// Luma plane.
    pub y_plane: &'a [u8],
    /// Luma row stride in samples.
    pub y_stride: u32,
    /// Interleaved U/V plane (`U` at even offsets).
    pub uv_plane: &'a [u8],
    /// UV row stride in samples.
    pub uv_stride: u32,
    /// Visible width in luma samples.
    pub width: u32,
    /// Visible height in luma samples.
    pub height: u32,
}

/// Mutable biplanar (NV12) image: luma plus interleaved U/V.
#[derive(Debug)]
pub struct YuvBiPlanarImageMut<'a> {
    /// Luma plane.
    pub y_plane: BufferStoreMut<'a>,
    /// Luma row stride in samples.
    pub y_stride: u32,
    /// Interleaved U/V plane (`U` at even offsets).
    pub uv_plane: BufferStoreMut<'a>,
    /// UV row stride in samples.
    pub uv_stride: u32,
    /// Visible width in luma samples.
    pub width: u32,
    /// Visible height in luma samples.
    pub height: u32,
}

/// Read-only grayscale (4:0:0) image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YuvGrayImage<'a> {
    /// Luma plane.
    pub y_plane: &'a [u8],
    /// Luma row stride in samples.
    pub y_stride: u32,
    /// Visible width in samples.
    pub width: u32,
    /// Visible height in samples.
    pub height: u32,
}

/// Conversion input validation failures.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum YuvError {
    /// Width or height was zero.
    ZeroDimension,
    /// A checked size computation overflowed.
    SizeOverflow,
    /// A stride was smaller than the row it must carry.
    InvalidStride {
        /// Plane or buffer that carried the stride.
        plane: &'static str,
        /// Stride that was supplied.
        stride: u32,
        /// Minimum stride the row requires.
        required: u32,
    },
    /// A buffer was shorter than its rows require.
    BufferTooShort {
        /// Plane or buffer that was too short.
        plane: &'static str,
        /// Buffer length that was supplied.
        len: usize,
        /// Minimum length the rows require.
        required: usize,
    },
}

impl fmt::Display for YuvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "image width and height must be non-zero"),
            Self::SizeOverflow => write!(f, "image size computation overflowed"),
            Self::InvalidStride {
                plane,
                stride,
                required,
            } => write!(
                f,
                "{plane} stride {stride} is below the required {required}"
            ),
            Self::BufferTooShort {
                plane,
                len,
                required,
            } => write!(
                f,
                "{plane} buffer length {len} is below the required {required}"
            ),
        }
    }
}

impl std::error::Error for YuvError {}

// ---------------------------------------------------------------------------
// Dispatch: one match per format onto the explicit per-matrix kernel loop.
// ---------------------------------------------------------------------------

fn dispatch420<const BPP: usize>(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let geom = validate_planar_forward::<BPP>(image, src, src_stride, true)?;
    match (range, matrix) {
        (YuvRange::Full, YuvStandardMatrix::Bt601) => {
            convert::forward420_loop::<Bt601FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt601) => {
            convert::forward420_loop::<Bt601LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt709) => {
            convert::forward420_loop::<Bt709FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt709) => {
            convert::forward420_loop::<Bt709LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt2020) => {
            convert::forward420_loop::<Bt2020FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt2020) => {
            convert::forward420_loop::<Bt2020LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Smpte240) => {
            convert::forward420_loop::<Smpte240FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Smpte240) => {
            convert::forward420_loop::<Smpte240LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Fcc) => {
            convert::forward420_loop::<FccFullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Fcc) => {
            convert::forward420_loop::<FccLimitedFwd, BPP>(image, src, geom);
        }
    }
    Ok(())
}

fn dispatch444<const BPP: usize>(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let geom = validate_planar_forward::<BPP>(image, src, src_stride, false)?;
    match (range, matrix) {
        (YuvRange::Full, YuvStandardMatrix::Bt601) => {
            convert::forward444_loop::<Bt601FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt601) => {
            convert::forward444_loop::<Bt601LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt709) => {
            convert::forward444_loop::<Bt709FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt709) => {
            convert::forward444_loop::<Bt709LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt2020) => {
            convert::forward444_loop::<Bt2020FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt2020) => {
            convert::forward444_loop::<Bt2020LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Smpte240) => {
            convert::forward444_loop::<Smpte240FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Smpte240) => {
            convert::forward444_loop::<Smpte240LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Fcc) => {
            convert::forward444_loop::<FccFullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Fcc) => {
            convert::forward444_loop::<FccLimitedFwd, BPP>(image, src, geom);
        }
    }
    Ok(())
}

fn dispatch_nv12<const BPP: usize>(
    image: &mut YuvBiPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let geom = validate_biplanar_forward::<BPP>(image, src, src_stride)?;
    match (range, matrix) {
        (YuvRange::Full, YuvStandardMatrix::Bt601) => {
            convert::forward_nv12_loop::<Bt601FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt601) => {
            convert::forward_nv12_loop::<Bt601LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt709) => {
            convert::forward_nv12_loop::<Bt709FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt709) => {
            convert::forward_nv12_loop::<Bt709LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt2020) => {
            convert::forward_nv12_loop::<Bt2020FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt2020) => {
            convert::forward_nv12_loop::<Bt2020LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Smpte240) => {
            convert::forward_nv12_loop::<Smpte240FullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Smpte240) => {
            convert::forward_nv12_loop::<Smpte240LimitedFwd, BPP>(image, src, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Fcc) => {
            convert::forward_nv12_loop::<FccFullFwd, BPP>(image, src, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Fcc) => {
            convert::forward_nv12_loop::<FccLimitedFwd, BPP>(image, src, geom);
        }
    }
    Ok(())
}

macro_rules! dispatch_inverse {
    ($name:ident, $layout:expr, $loop_name:ident) => {
        fn $name<const BPP: usize>(
            image: &YuvPlanarImage,
            dst: &mut [u8],
            dst_stride: u32,
            range: YuvRange,
            matrix: YuvStandardMatrix,
        ) -> Result<(), YuvError> {
            let geom = validate_planar_inverse::<BPP>(image, dst, dst_stride, $layout)?;
            match (range, matrix) {
                (YuvRange::Full, YuvStandardMatrix::Bt601) => {
                    convert::$loop_name::<Bt601FullInv, BPP>(image, dst, geom)
                }
                (YuvRange::Limited, YuvStandardMatrix::Bt601) => {
                    convert::$loop_name::<Bt601LimitedInv, BPP>(image, dst, geom)
                }
                (YuvRange::Full, YuvStandardMatrix::Bt709) => {
                    convert::$loop_name::<Bt709FullInv, BPP>(image, dst, geom)
                }
                (YuvRange::Limited, YuvStandardMatrix::Bt709) => {
                    convert::$loop_name::<Bt709LimitedInv, BPP>(image, dst, geom)
                }
                (YuvRange::Full, YuvStandardMatrix::Bt2020) => {
                    convert::$loop_name::<Bt2020FullInv, BPP>(image, dst, geom)
                }
                (YuvRange::Limited, YuvStandardMatrix::Bt2020) => {
                    convert::$loop_name::<Bt2020LimitedInv, BPP>(image, dst, geom)
                }
                (YuvRange::Full, YuvStandardMatrix::Smpte240) => {
                    convert::$loop_name::<Smpte240FullInv, BPP>(image, dst, geom)
                }
                (YuvRange::Limited, YuvStandardMatrix::Smpte240) => {
                    convert::$loop_name::<Smpte240LimitedInv, BPP>(image, dst, geom)
                }
                (YuvRange::Full, YuvStandardMatrix::Fcc) => {
                    convert::$loop_name::<FccFullInv, BPP>(image, dst, geom)
                }
                (YuvRange::Limited, YuvStandardMatrix::Fcc) => {
                    convert::$loop_name::<FccLimitedInv, BPP>(image, dst, geom)
                }
            }
            Ok(())
        }
    };
}

dispatch_inverse!(
    dispatch_inverse420,
    ChromaLayout::Subsampled420,
    inverse420_loop
);
dispatch_inverse!(
    dispatch_inverse422,
    ChromaLayout::Subsampled422,
    inverse422_loop
);
dispatch_inverse!(dispatch_inverse444, ChromaLayout::Full, inverse444_loop);

fn dispatch_inverse_nv12<const BPP: usize>(
    image: &YuvBiPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let geom = validate_biplanar_inverse::<BPP>(image, dst, dst_stride)?;
    match (range, matrix) {
        (YuvRange::Full, YuvStandardMatrix::Bt601) => {
            convert::inverse_nv12_loop::<Bt601FullInv, BPP>(image, dst, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt601) => {
            convert::inverse_nv12_loop::<Bt601LimitedInv, BPP>(image, dst, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt709) => {
            convert::inverse_nv12_loop::<Bt709FullInv, BPP>(image, dst, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt709) => {
            convert::inverse_nv12_loop::<Bt709LimitedInv, BPP>(image, dst, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Bt2020) => {
            convert::inverse_nv12_loop::<Bt2020FullInv, BPP>(image, dst, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Bt2020) => {
            convert::inverse_nv12_loop::<Bt2020LimitedInv, BPP>(image, dst, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Smpte240) => {
            convert::inverse_nv12_loop::<Smpte240FullInv, BPP>(image, dst, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Smpte240) => {
            convert::inverse_nv12_loop::<Smpte240LimitedInv, BPP>(image, dst, geom);
        }
        (YuvRange::Full, YuvStandardMatrix::Fcc) => {
            convert::inverse_nv12_loop::<FccFullInv, BPP>(image, dst, geom);
        }
        (YuvRange::Limited, YuvStandardMatrix::Fcc) => {
            convert::inverse_nv12_loop::<FccLimitedInv, BPP>(image, dst, geom);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Forward conversions (RGB/RGBA -> YUV). Alpha is ignored.
// ---------------------------------------------------------------------------

/// Packed RGB8 -> planar YUV 4:2:0.
///
/// # Errors
///
/// [`YuvError::ZeroDimension`] for zero size,
/// [`YuvError::InvalidStride`] when a stride is smaller than its row, and
/// [`YuvError::BufferTooShort`] when the source or a plane is too short.
pub fn rgb_to_yuv420(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch420::<3>(image, src, src_stride, range, matrix)
}

/// Packed RGBA8 -> planar YUV 4:2:0 (alpha ignored).
///
/// # Errors
///
/// See [`rgb_to_yuv420`].
pub fn rgba_to_yuv420(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch420::<4>(image, src, src_stride, range, matrix)
}

/// Packed RGB8 -> planar YUV 4:4:4.
///
/// # Errors
///
/// See [`rgb_to_yuv420`].
pub fn rgb_to_yuv444(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch444::<3>(image, src, src_stride, range, matrix)
}

/// Packed RGBA8 -> planar YUV 4:4:4 (alpha ignored).
///
/// # Errors
///
/// See [`rgb_to_yuv420`].
pub fn rgba_to_yuv444(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch444::<4>(image, src, src_stride, range, matrix)
}

/// Packed RGB8 -> NV12 (biplanar 4:2:0, U/V interleaved).
///
/// # Errors
///
/// See [`rgb_to_yuv420`].
pub fn rgb_to_yuv_nv12(
    image: &mut YuvBiPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch_nv12::<3>(image, src, src_stride, range, matrix)
}

/// Packed RGBA8 -> NV12 (alpha ignored).
///
/// # Errors
///
/// See [`rgb_to_yuv420`].
pub fn rgba_to_yuv_nv12(
    image: &mut YuvBiPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch_nv12::<4>(image, src, src_stride, range, matrix)
}

// ---------------------------------------------------------------------------
// Inverse conversions (YUV -> packed RGB/RGBA). Alpha out is 255.
// ---------------------------------------------------------------------------

/// Planar YUV 4:2:0 -> packed RGB8 (nearest chroma).
///
/// # Errors
///
/// [`YuvError::ZeroDimension`] for zero size,
/// [`YuvError::InvalidStride`] when a stride is smaller than its row, and
/// [`YuvError::BufferTooShort`] when a plane or the destination is too short.
pub fn yuv420_to_rgb(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    dispatch_inverse420::<3>(image, dst, dst_stride, range, matrix)
}

/// Planar YUV 4:2:0 -> packed RGBA8 (nearest chroma, alpha 255).
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv420_to_rgba(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    dispatch_inverse420::<4>(image, dst, dst_stride, range, matrix)
}

/// Planar YUV 4:2:2 -> packed RGB8 (nearest chroma).
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv422_to_rgb(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    dispatch_inverse422::<3>(image, dst, dst_stride, range, matrix)
}

/// Planar YUV 4:2:2 -> packed RGBA8 (nearest chroma, alpha 255).
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv422_to_rgba(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    dispatch_inverse422::<4>(image, dst, dst_stride, range, matrix)
}

/// Planar YUV 4:4:4 -> packed RGB8.
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv444_to_rgb(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    dispatch_inverse444::<3>(image, dst, dst_stride, range, matrix)
}

/// Planar YUV 4:4:4 -> packed RGBA8 (alpha 255).
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv444_to_rgba(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    dispatch_inverse444::<4>(image, dst, dst_stride, range, matrix)
}

/// Grayscale 4:0:0 -> packed RGB8 (`R = G = B` = range-expanded luma). The
/// matrix is accepted for signature symmetry and ignored.
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv400_to_rgb(
    image: &YuvGrayImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    _matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let geom = validate_gray_inverse::<3>(image, dst, dst_stride)?;
    convert::gray_loop::<3>(image, dst, geom, range);
    Ok(())
}

/// Grayscale 4:0:0 -> packed RGBA8 (alpha 255).
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv400_to_rgba(
    image: &YuvGrayImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    _matrix: YuvStandardMatrix,
) -> Result<(), YuvError> {
    let geom = validate_gray_inverse::<4>(image, dst, dst_stride)?;
    convert::gray_loop::<4>(image, dst, geom, range);
    Ok(())
}

/// NV12 -> packed RGB8 (nearest chroma).
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn yuv_nv12_to_rgb(
    image: &YuvBiPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
    matrix: YuvStandardMatrix,
    _mode: YuvConversionMode,
) -> Result<(), YuvError> {
    dispatch_inverse_nv12::<3>(image, dst, dst_stride, range, matrix)
}

/// GBR planes (plane 0 = G, plane 1 = B, plane 2 = R) -> packed RGB8. Only
/// the range expansion applies; there is no colour matrix.
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn gbr_to_rgb(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
) -> Result<(), YuvError> {
    let geom = validate_gbr::<3>(image, dst, dst_stride)?;
    convert::gbr_loop::<3>(image, dst, geom, range);
    Ok(())
}

/// GBR planes (plane 0 = G, plane 1 = B, plane 2 = R) -> packed RGBA8.
///
/// # Errors
///
/// See [`yuv420_to_rgb`].
pub fn gbr_to_rgba(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    dst_stride: u32,
    range: YuvRange,
) -> Result<(), YuvError> {
    let geom = validate_gbr::<4>(image, dst, dst_stride)?;
    convert::gbr_loop::<4>(image, dst, geom, range);
    Ok(())
}

// ---------------------------------------------------------------------------
// Channel swizzles.
// ---------------------------------------------------------------------------

/// Packed RGB8 -> packed BGR8, honouring both strides.
///
/// # Errors
///
/// [`YuvError::ZeroDimension`] for zero size,
/// [`YuvError::InvalidStride`] when a stride is smaller than its row, and
/// [`YuvError::BufferTooShort`] when either buffer is too short.
pub fn rgb_to_bgr(
    src: &[u8],
    src_stride: u32,
    dst: &mut [u8],
    dst_stride: u32,
    width: u32,
    height: u32,
) -> Result<(), YuvError> {
    let geom = validate_swizzle::<3>(src, src_stride, dst, dst_stride, width, height)?;
    convert::swizzle_loop::<3>(src, dst, geom);
    Ok(())
}

/// Packed RGBA8 -> packed BGRA8 (alpha preserved), honouring both strides.
///
/// # Errors
///
/// See [`rgb_to_bgr`].
pub fn rgba_to_bgra(
    src: &[u8],
    src_stride: u32,
    dst: &mut [u8],
    dst_stride: u32,
    width: u32,
    height: u32,
) -> Result<(), YuvError> {
    let geom = validate_swizzle::<4>(src, src_stride, dst, dst_stride, width, height)?;
    convert::swizzle_loop::<4>(src, dst, geom);
    Ok(())
}
