//! Validation plus the fused single-pass conversion loops.
//!
//! Every public entry point validates geometry, strides and buffer lengths
//! exactly once here (checked arithmetic, no panics), then dispatches to a
//! loop specialised on the per-matrix kernel type and the source pixel
//! width (`const BPP`: 3 for RGB, 4 for RGBA). The forward 4:2:0 / NV12
//! loops compute luma for the four pixels of a 2x2 block and chroma once
//! from their rounded average in the same pass over the block; the 4:4:4
//! loop fuses luma and chroma per pixel. Odd sizes replicate the rightmost
//! column / bottom row (chroma dimensions are `ceil(w/2) x ceil(h/2)`).

use crate::kernels::{ForwardKernel, InverseKernel, clamp_u8};
use crate::{
    BufferStoreMut, YuvBiPlanarImage, YuvBiPlanarImageMut, YuvError, YuvGrayImage, YuvPlanarImage,
    YuvPlanarImageMut, YuvRange,
};

/// Validated forward geometry: visible size, chroma size, packed src stride.
#[derive(Clone, Copy)]
pub(crate) struct ForwardGeom {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) chroma_width: usize,
    pub(crate) chroma_height: usize,
    pub(crate) src_stride: usize,
}

/// Validated inverse geometry: visible size, chroma size, packed dst stride.
#[derive(Clone, Copy)]
pub(crate) struct InverseGeom {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) dst_stride: usize,
}

/// Validated swizzle geometry.
#[derive(Clone, Copy)]
pub(crate) struct SwizzleGeom {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) src_stride: usize,
    pub(crate) dst_stride: usize,
}

/// Chroma plane geometry for an inverse format.
#[derive(Clone, Copy)]
pub(crate) enum ChromaLayout {
    /// `ceil(w/2) x ceil(h/2)` chroma.
    Subsampled420,
    /// `ceil(w/2) x h` chroma.
    Subsampled422,
    /// `w x h` chroma.
    Full,
}

fn to_usize(value: u32) -> Result<usize, YuvError> {
    usize::try_from(value).map_err(|_| YuvError::SizeOverflow)
}

fn dims(width: u32, height: u32) -> Result<(usize, usize), YuvError> {
    if width == 0 || height == 0 {
        return Err(YuvError::ZeroDimension);
    }
    Ok((to_usize(width)?, to_usize(height)?))
}

/// Minimum buffer length for `rows` rows of `row_len` samples at `stride`.
fn required_len(rows: usize, stride: u32, row_len: usize) -> Result<usize, YuvError> {
    let stride = to_usize(stride)?;
    rows.checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|head| head.checked_add(row_len))
        .ok_or(YuvError::SizeOverflow)
}

/// Require `stride >= row_len` and `len >= (rows-1)*stride + row_len`,
/// naming the plane/buffer in the diagnostic payload.
fn check_buffer(
    plane: &'static str,
    len: usize,
    rows: usize,
    stride: u32,
    row_len: usize,
) -> Result<(), YuvError> {
    if usize::try_from(stride).unwrap_or(usize::MAX) < row_len {
        return Err(YuvError::InvalidStride {
            plane,
            stride,
            required: u32::try_from(row_len).unwrap_or(u32::MAX),
        });
    }
    let required = required_len(rows, stride, row_len)?;
    if len < required {
        return Err(YuvError::BufferTooShort {
            plane,
            len,
            required,
        });
    }
    Ok(())
}

fn row_len(width: usize, bpp: usize) -> Result<usize, YuvError> {
    width.checked_mul(bpp).ok_or(YuvError::SizeOverflow)
}

fn chroma_size(layout: ChromaLayout, width: usize, height: usize) -> (usize, usize) {
    match layout {
        ChromaLayout::Subsampled420 => (width.div_ceil(2), height.div_ceil(2)),
        ChromaLayout::Subsampled422 => (width.div_ceil(2), height),
        ChromaLayout::Full => (width, height),
    }
}

pub(crate) fn validate_planar_forward<const BPP: usize>(
    image: &YuvPlanarImageMut,
    src: &[u8],
    src_stride: u32,
    subsampled: bool,
) -> Result<ForwardGeom, YuvError> {
    let (width, height) = dims(image.width, image.height)?;
    let layout = if subsampled {
        ChromaLayout::Subsampled420
    } else {
        ChromaLayout::Full
    };
    let (chroma_width, chroma_height) = chroma_size(layout, width, height);
    let BufferStoreMut::Borrowed(y) = &image.y_plane;
    let BufferStoreMut::Borrowed(u) = &image.u_plane;
    let BufferStoreMut::Borrowed(v) = &image.v_plane;
    check_buffer(
        "source",
        src.len(),
        height,
        src_stride,
        row_len(width, BPP)?,
    )?;
    check_buffer("luma plane", y.len(), height, image.y_stride, width)?;
    check_buffer(
        "U plane",
        u.len(),
        chroma_height,
        image.u_stride,
        chroma_width,
    )?;
    check_buffer(
        "V plane",
        v.len(),
        chroma_height,
        image.v_stride,
        chroma_width,
    )?;
    Ok(ForwardGeom {
        width,
        height,
        chroma_width,
        chroma_height,
        src_stride: to_usize(src_stride)?,
    })
}

pub(crate) fn validate_biplanar_forward<const BPP: usize>(
    image: &YuvBiPlanarImageMut,
    src: &[u8],
    src_stride: u32,
) -> Result<ForwardGeom, YuvError> {
    let (width, height) = dims(image.width, image.height)?;
    let (chroma_width, chroma_height) = chroma_size(ChromaLayout::Subsampled420, width, height);
    let uv_row = row_len(chroma_width, 2)?;
    let BufferStoreMut::Borrowed(y) = &image.y_plane;
    let BufferStoreMut::Borrowed(uv) = &image.uv_plane;
    check_buffer(
        "source",
        src.len(),
        height,
        src_stride,
        row_len(width, BPP)?,
    )?;
    check_buffer("luma plane", y.len(), height, image.y_stride, width)?;
    check_buffer(
        "interleaved chroma plane",
        uv.len(),
        chroma_height,
        image.uv_stride,
        uv_row,
    )?;
    Ok(ForwardGeom {
        width,
        height,
        chroma_width,
        chroma_height,
        src_stride: to_usize(src_stride)?,
    })
}

pub(crate) fn validate_planar_inverse<const BPP: usize>(
    image: &YuvPlanarImage,
    dst: &[u8],
    dst_stride: u32,
    layout: ChromaLayout,
) -> Result<InverseGeom, YuvError> {
    let (width, height) = dims(image.width, image.height)?;
    let (chroma_width, chroma_height) = chroma_size(layout, width, height);
    check_buffer(
        "destination",
        dst.len(),
        height,
        dst_stride,
        row_len(width, BPP)?,
    )?;
    check_buffer(
        "luma plane",
        image.y_plane.len(),
        height,
        image.y_stride,
        width,
    )?;
    check_buffer(
        "U plane",
        image.u_plane.len(),
        chroma_height,
        image.u_stride,
        chroma_width,
    )?;
    check_buffer(
        "V plane",
        image.v_plane.len(),
        chroma_height,
        image.v_stride,
        chroma_width,
    )?;
    Ok(InverseGeom {
        width,
        height,
        dst_stride: to_usize(dst_stride)?,
    })
}

pub(crate) fn validate_gray_inverse<const BPP: usize>(
    image: &YuvGrayImage,
    dst: &[u8],
    dst_stride: u32,
) -> Result<InverseGeom, YuvError> {
    let (width, height) = dims(image.width, image.height)?;
    check_buffer(
        "destination",
        dst.len(),
        height,
        dst_stride,
        row_len(width, BPP)?,
    )?;
    check_buffer(
        "luma plane",
        image.y_plane.len(),
        height,
        image.y_stride,
        width,
    )?;
    Ok(InverseGeom {
        width,
        height,
        dst_stride: to_usize(dst_stride)?,
    })
}

pub(crate) fn validate_biplanar_inverse<const BPP: usize>(
    image: &YuvBiPlanarImage,
    dst: &[u8],
    dst_stride: u32,
) -> Result<InverseGeom, YuvError> {
    let (width, height) = dims(image.width, image.height)?;
    let (chroma_width, chroma_height) = chroma_size(ChromaLayout::Subsampled420, width, height);
    let uv_row = row_len(chroma_width, 2)?;
    check_buffer(
        "destination",
        dst.len(),
        height,
        dst_stride,
        row_len(width, BPP)?,
    )?;
    check_buffer(
        "luma plane",
        image.y_plane.len(),
        height,
        image.y_stride,
        width,
    )?;
    check_buffer(
        "interleaved chroma plane",
        image.uv_plane.len(),
        chroma_height,
        image.uv_stride,
        uv_row,
    )?;
    Ok(InverseGeom {
        width,
        height,
        dst_stride: to_usize(dst_stride)?,
    })
}

pub(crate) fn validate_gbr<const BPP: usize>(
    image: &YuvPlanarImage,
    dst: &[u8],
    dst_stride: u32,
) -> Result<InverseGeom, YuvError> {
    // GBR planes are full-size G/B/R components, so every plane validates
    // against the visible geometry, exactly like a 4:4:4 image, but the
    // diagnostics name the component each plane actually carries.
    let (width, height) = dims(image.width, image.height)?;
    check_buffer(
        "green plane",
        image.y_plane.len(),
        height,
        image.y_stride,
        width,
    )?;
    check_buffer(
        "blue plane",
        image.u_plane.len(),
        height,
        image.u_stride,
        width,
    )?;
    check_buffer(
        "red plane",
        image.v_plane.len(),
        height,
        image.v_stride,
        width,
    )?;
    check_buffer(
        "destination",
        dst.len(),
        height,
        dst_stride,
        row_len(width, BPP)?,
    )?;
    Ok(InverseGeom {
        width,
        height,
        dst_stride: to_usize(dst_stride)?,
    })
}

pub(crate) fn validate_swizzle<const BPP: usize>(
    src: &[u8],
    src_stride: u32,
    dst: &[u8],
    dst_stride: u32,
    width: u32,
    height: u32,
) -> Result<SwizzleGeom, YuvError> {
    let (width, height) = dims(width, height)?;
    let row = row_len(width, BPP)?;
    check_buffer("source", src.len(), height, src_stride, row)?;
    check_buffer("destination", dst.len(), height, dst_stride, row)?;
    Ok(SwizzleGeom {
        width,
        height,
        src_stride: to_usize(src_stride)?,
        dst_stride: to_usize(dst_stride)?,
    })
}

/// `(red, green, blue)` of pixel `x` in a packed row slice.
#[inline]
fn pixel_at<const BPP: usize>(row: &[u8], x: usize) -> (i32, i32, i32) {
    let base = x * BPP;
    (
        i32::from(row[base]),
        i32::from(row[base + 1]),
        i32::from(row[base + 2]),
    )
}

#[inline]
fn write_pixel<const BPP: usize>(row: &mut [u8], x: usize, rgb: (u8, u8, u8)) {
    let base = x * BPP;
    row[base] = rgb.0;
    row[base + 1] = rgb.1;
    row[base + 2] = rgb.2;
    if BPP == 4 {
        row[base + 3] = 255;
    }
}

fn planar_mut<'s>(
    image: &'s mut YuvPlanarImageMut<'_>,
) -> (&'s mut [u8], &'s mut [u8], &'s mut [u8]) {
    let YuvPlanarImageMut {
        y_plane,
        u_plane,
        v_plane,
        ..
    } = image;
    let BufferStoreMut::Borrowed(y) = y_plane;
    let BufferStoreMut::Borrowed(u) = u_plane;
    let BufferStoreMut::Borrowed(v) = v_plane;
    (&mut **y, &mut **u, &mut **v)
}

fn biplanar_mut<'s>(image: &'s mut YuvBiPlanarImageMut<'_>) -> (&'s mut [u8], &'s mut [u8]) {
    let YuvBiPlanarImageMut {
        y_plane, uv_plane, ..
    } = image;
    let BufferStoreMut::Borrowed(y) = y_plane;
    let BufferStoreMut::Borrowed(uv) = uv_plane;
    (&mut **y, &mut **uv)
}

/// Fused 4:2:0: two source rows at a time, luma for every pixel plus one
/// chroma sample from the rounded 2x2 average, edge-replicated.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn forward420_loop<K: ForwardKernel, const BPP: usize>(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    geom: ForwardGeom,
) {
    let ys = usize::try_from(image.y_stride).unwrap_or(usize::MAX);
    let us = usize::try_from(image.u_stride).unwrap_or(usize::MAX);
    let vs = usize::try_from(image.v_stride).unwrap_or(usize::MAX);
    let (y_plane, u_plane, v_plane) = planar_mut(image);
    let last_x = geom.width - 1;
    let last_y = geom.height - 1;
    for cy in 0..geom.chroma_height {
        let row0 = cy * 2;
        let row1 = (row0 + 1).min(last_y);
        let src0 = &src[row0 * geom.src_stride..];
        let src1 = &src[row1 * geom.src_stride..];
        for cx in 0..geom.chroma_width {
            let col0 = cx * 2;
            let col1 = (col0 + 1).min(last_x);
            let p00 = pixel_at::<BPP>(src0, col0);
            let p01 = pixel_at::<BPP>(src0, col1);
            let p10 = pixel_at::<BPP>(src1, col0);
            let p11 = pixel_at::<BPP>(src1, col1);
            y_plane[row0 * ys + col0] = K::luma(p00.0, p00.1, p00.2);
            y_plane[row0 * ys + col1] = K::luma(p01.0, p01.1, p01.2);
            y_plane[row1 * ys + col0] = K::luma(p10.0, p10.1, p10.2);
            y_plane[row1 * ys + col1] = K::luma(p11.0, p11.1, p11.2);
            let avg = (
                (p00.0 + p01.0 + p10.0 + p11.0 + 2) / 4,
                (p00.1 + p01.1 + p10.1 + p11.1 + 2) / 4,
                (p00.2 + p01.2 + p10.2 + p11.2 + 2) / 4,
            );
            let (chroma_u, chroma_v) = K::chroma(avg.0, avg.1, avg.2);
            u_plane[cy * us + cx] = chroma_u;
            v_plane[cy * vs + cx] = chroma_v;
        }
    }
}

/// Fused 4:4:4: luma and chroma for every pixel in one row pass.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn forward444_loop<K: ForwardKernel, const BPP: usize>(
    image: &mut YuvPlanarImageMut,
    src: &[u8],
    geom: ForwardGeom,
) {
    let y_stride = usize::try_from(image.y_stride).unwrap_or(usize::MAX);
    let u_stride = usize::try_from(image.u_stride).unwrap_or(usize::MAX);
    let v_stride = usize::try_from(image.v_stride).unwrap_or(usize::MAX);
    let (y_plane, u_plane, v_plane) = planar_mut(image);
    for row_index in 0..geom.height {
        let src_row = &src[row_index * geom.src_stride..];
        let y_start = row_index * y_stride;
        let y_row = &mut y_plane[y_start..y_start + geom.width];
        let u_start = row_index * u_stride;
        let u_row = &mut u_plane[u_start..u_start + geom.width];
        let v_start = row_index * v_stride;
        let v_row = &mut v_plane[v_start..v_start + geom.width];
        for x in 0..geom.width {
            let (red, green, blue) = pixel_at::<BPP>(src_row, x);
            let (luma, chroma_u, chroma_v) = K::pixel(red, green, blue);
            y_row[x] = luma;
            u_row[x] = chroma_u;
            v_row[x] = chroma_v;
        }
    }
}

/// Fused NV12: like 4:2:0, with `U, V` interleaved into the UV plane.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn forward_nv12_loop<K: ForwardKernel, const BPP: usize>(
    image: &mut YuvBiPlanarImageMut,
    src: &[u8],
    geom: ForwardGeom,
) {
    let y_stride = usize::try_from(image.y_stride).unwrap_or(usize::MAX);
    let uv_stride = usize::try_from(image.uv_stride).unwrap_or(usize::MAX);
    let (y_plane, uv_plane) = biplanar_mut(image);
    let last_x = geom.width - 1;
    let last_y = geom.height - 1;
    for cy in 0..geom.chroma_height {
        let row0 = cy * 2;
        let row1 = (row0 + 1).min(last_y);
        let src0 = &src[row0 * geom.src_stride..];
        let src1 = &src[row1 * geom.src_stride..];
        for cx in 0..geom.chroma_width {
            let col0 = cx * 2;
            let col1 = (col0 + 1).min(last_x);
            let p00 = pixel_at::<BPP>(src0, col0);
            let p01 = pixel_at::<BPP>(src0, col1);
            let p10 = pixel_at::<BPP>(src1, col0);
            let p11 = pixel_at::<BPP>(src1, col1);
            y_plane[row0 * y_stride + col0] = K::luma(p00.0, p00.1, p00.2);
            y_plane[row0 * y_stride + col1] = K::luma(p01.0, p01.1, p01.2);
            y_plane[row1 * y_stride + col0] = K::luma(p10.0, p10.1, p10.2);
            y_plane[row1 * y_stride + col1] = K::luma(p11.0, p11.1, p11.2);
            let avg = (
                (p00.0 + p01.0 + p10.0 + p11.0 + 2) / 4,
                (p00.1 + p01.1 + p10.1 + p11.1 + 2) / 4,
                (p00.2 + p01.2 + p10.2 + p11.2 + 2) / 4,
            );
            let (chroma_u, chroma_v) = K::chroma(avg.0, avg.1, avg.2);
            let uv_base = cy * uv_stride + cx * 2;
            uv_plane[uv_base] = chroma_u;
            uv_plane[uv_base + 1] = chroma_v;
        }
    }
}

/// sample at `(x, y)` of a plane, as the kernel input triple.
/// Strides of a planar image, converted once per conversion.
#[derive(Clone, Copy)]
struct Strides {
    y: usize,
    u: usize,
    v: usize,
}

fn strides(image: &YuvPlanarImage) -> Strides {
    Strides {
        y: usize::try_from(image.y_stride).unwrap_or(usize::MAX),
        u: usize::try_from(image.u_stride).unwrap_or(usize::MAX),
        v: usize::try_from(image.v_stride).unwrap_or(usize::MAX),
    }
}

#[inline]
fn sample(
    image: &YuvPlanarImage,
    strides: Strides,
    x: usize,
    y: usize,
    cx: usize,
    cy: usize,
) -> (i32, i32, i32) {
    (
        i32::from(image.y_plane[y * strides.y + x]),
        i32::from(image.u_plane[cy * strides.u + cx]),
        i32::from(image.v_plane[cy * strides.v + cx]),
    )
}

/// Inverse 4:2:0 with nearest chroma (`x/2`, `y/2`).
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn inverse420_loop<K: InverseKernel, const BPP: usize>(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    geom: InverseGeom,
) {
    let strides = strides(image);
    for y in 0..geom.height {
        let dst_start = y * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        for x in 0..geom.width {
            let triple = sample(image, strides, x, y, x / 2, y / 2);
            write_pixel::<BPP>(dst_row, x, K::rgb(triple.0, triple.1, triple.2));
        }
    }
}

/// Inverse 4:2:2 with nearest chroma (`x/2`, same row).
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn inverse422_loop<K: InverseKernel, const BPP: usize>(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    geom: InverseGeom,
) {
    let strides = strides(image);
    for y in 0..geom.height {
        let dst_start = y * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        for x in 0..geom.width {
            let triple = sample(image, strides, x, y, x / 2, y);
            write_pixel::<BPP>(dst_row, x, K::rgb(triple.0, triple.1, triple.2));
        }
    }
}

/// Inverse 4:4:4: chroma at the same `(x, y)`.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn inverse444_loop<K: InverseKernel, const BPP: usize>(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    geom: InverseGeom,
) {
    let strides = strides(image);
    for y in 0..geom.height {
        let dst_start = y * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        for x in 0..geom.width {
            let triple = sample(image, strides, x, y, x, y);
            write_pixel::<BPP>(dst_row, x, K::rgb(triple.0, triple.1, triple.2));
        }
    }
}

/// Inverse NV12 with nearest chroma (`x/2`, `y/2`), `U`/`V` interleaved.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn inverse_nv12_loop<K: InverseKernel, const BPP: usize>(
    image: &YuvBiPlanarImage,
    dst: &mut [u8],
    geom: InverseGeom,
) {
    let y_stride = usize::try_from(image.y_stride).unwrap_or(usize::MAX);
    let uv_stride = usize::try_from(image.uv_stride).unwrap_or(usize::MAX);
    for y in 0..geom.height {
        let dst_start = y * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        let chroma_y = y / 2;
        for x in 0..geom.width {
            let uv_base = chroma_y * uv_stride + (x / 2) * 2;
            let triple = (
                i32::from(image.y_plane[y * y_stride + x]),
                i32::from(image.uv_plane[uv_base]),
                i32::from(image.uv_plane[uv_base + 1]),
            );
            write_pixel::<BPP>(dst_row, x, K::rgb(triple.0, triple.1, triple.2));
        }
    }
}

/// Range expansion shared by the grayscale and GBR paths: limited range is
/// `(value - 16) * 255 / 219` in `>>16` fixed point, clamped.
#[inline]
fn expand(value: u8, range: YuvRange) -> u8 {
    match range {
        YuvRange::Full => value,
        YuvRange::Limited => clamp_u8((((i32::from(value) - 16) * 76_309) + 32_768) >> 16),
    }
}

/// Grayscale (4:0:0) expansion: `R = G = B = expanded luma`.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn gray_loop<const BPP: usize>(
    image: &YuvGrayImage,
    dst: &mut [u8],
    geom: InverseGeom,
    range: YuvRange,
) {
    let y_stride = usize::try_from(image.y_stride).unwrap_or(usize::MAX);
    for y in 0..geom.height {
        let dst_start = y * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        for x in 0..geom.width {
            let gray = expand(image.y_plane[y * y_stride + x], range);
            write_pixel::<BPP>(dst_row, x, (gray, gray, gray));
        }
    }
}

/// GBR expansion: plane 0 is G, plane 1 is B, plane 2 is R; only the range
/// expansion applies, no colour matrix.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn gbr_loop<const BPP: usize>(
    image: &YuvPlanarImage,
    dst: &mut [u8],
    geom: InverseGeom,
    range: YuvRange,
) {
    let g_stride = usize::try_from(image.y_stride).unwrap_or(usize::MAX);
    let b_stride = usize::try_from(image.u_stride).unwrap_or(usize::MAX);
    let r_stride = usize::try_from(image.v_stride).unwrap_or(usize::MAX);
    for y in 0..geom.height {
        let dst_start = y * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        for x in 0..geom.width {
            let red = expand(image.v_plane[y * r_stride + x], range);
            let green = expand(image.y_plane[y * g_stride + x], range);
            let blue = expand(image.u_plane[y * b_stride + x], range);
            write_pixel::<BPP>(dst_row, x, (red, green, blue));
        }
    }
}

/// Per-row channel swap (`R <-> B`, alpha preserved) honouring strides.
#[allow(
    clippy::many_single_char_names,
    reason = "image coordinates are canonical single-letter names"
)]
pub(crate) fn swizzle_loop<const BPP: usize>(src: &[u8], dst: &mut [u8], geom: SwizzleGeom) {
    for row_index in 0..geom.height {
        let src_start = row_index * geom.src_stride;
        let src_row = &src[src_start..src_start + geom.width * BPP];
        let dst_start = row_index * geom.dst_stride;
        let dst_row = &mut dst[dst_start..dst_start + geom.width * BPP];
        for x in 0..geom.width {
            let base = x * BPP;
            dst_row[base] = src_row[base + 2];
            dst_row[base + 1] = src_row[base + 1];
            dst_row[base + 2] = src_row[base];
            if BPP == 4 {
                dst_row[base + 3] = src_row[base + 3];
            }
        }
    }
}
