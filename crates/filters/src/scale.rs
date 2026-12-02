//! SIMD image resizing with bounded, reusable buffers.
//!
//! This module wraps `fast_image_resize` (MIT OR Apache-2.0) so every decoded
//! frame can be scaled in place on a worker thread without allocating a fresh
//! image or scratch buffer per frame. All byte counts are validated with
//! checked arithmetic against a configurable memory cap *before* any
//! [`Vec::resize`], so hostile dimensions cannot trigger a huge allocation.
//!
//! Only 8-bit packed and planar formats are supported; alpha-aware algorithms
//! are selected per packed format and never round-trip through RGB for YUV.

use std::fmt;
use std::mem::size_of;

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

/// Default per-resizer byte cap: 512 MiB of scratch buffers.
pub const DEFAULT_MAX_SCALE_BUFFER_BYTES: usize = 512 * 1024 * 1024;

/// An 8-bit packed pixel layout understood by [`PackedResizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedPixelFormat {
    /// Single luma channel (1 byte per pixel).
    L8,
    /// Luma + alpha (2 bytes per pixel).
    La8,
    /// Red/green/blue (3 bytes per pixel).
    Rgb8,
    /// Red/green/blue/alpha (4 bytes per pixel).
    Rgba8,
}

impl PackedPixelFormat {
    /// Number of bytes in one packed pixel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::L8 => 1,
            Self::La8 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    /// The matching `fast_image_resize` pixel type.
    #[must_use]
    pub const fn pixel_type(self) -> PixelType {
        match self {
            Self::L8 => PixelType::U8,
            Self::La8 => PixelType::U8x2,
            Self::Rgb8 => PixelType::U8x3,
            Self::Rgba8 => PixelType::U8x4,
        }
    }

    /// Whether this layout carries alpha that must be premultiplied during convolution.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::La8 | Self::Rgba8)
    }
}

/// Filter kernel used by a resize. Matches `fastconv_domain::ResizeAlgorithm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResizeAlgorithm {
    /// Linear interpolation (fastest).
    Bilinear,
    /// Catmull-Rom bicubic interpolation.
    Bicubic,
    /// Windowed sinc with three lobes (sharpest, default).
    #[default]
    Lanczos3,
}

impl From<fastconv_domain::ResizeAlgorithm> for ResizeAlgorithm {
    fn from(value: fastconv_domain::ResizeAlgorithm) -> Self {
        match value {
            fastconv_domain::ResizeAlgorithm::Bilinear => Self::Bilinear,
            fastconv_domain::ResizeAlgorithm::Bicubic => Self::Bicubic,
            fastconv_domain::ResizeAlgorithm::Lanczos3 => Self::Lanczos3,
        }
    }
}

/// Failures raised while validating or executing a resize.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScaleError {
    /// A source or destination axis was zero.
    ZeroDimensions,
    /// YUV420/NV12 requires even width and height.
    OddYuvDimensions { width: u32, height: u32 },
    /// A row pitch was smaller than the corresponding plane width.
    PitchTooSmall {
        axis: &'static str,
        pitch: usize,
        width: usize,
    },
    /// A caller-provided input buffer was shorter than its declared geometry.
    BufferTooSmall {
        label: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A required byte count exceeded the configured memory cap.
    MemoryCapExceeded {
        label: &'static str,
        requested: usize,
        max: usize,
    },
    /// `fast_image_resize` rejected a resize operation.
    ResizeFailed(String),
}

impl fmt::Display for ScaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimensions => f.write_str("resize dimensions must be non-zero"),
            Self::OddYuvDimensions { width, height } => write!(
                f,
                "4:2:0 resize requires even dimensions, got {width}x{height}"
            ),
            Self::PitchTooSmall { axis, pitch, width } => write!(
                f,
                "{axis} pitch {pitch} is smaller than the required row width {width}"
            ),
            Self::BufferTooSmall {
                label,
                expected,
                actual,
            } => write!(
                f,
                "{label} buffer is too small: expected at least {expected} bytes, got {actual}"
            ),
            Self::MemoryCapExceeded {
                label,
                requested,
                max,
            } => write!(
                f,
                "{label} needs {requested} bytes which exceeds the {max}-byte scale buffer cap"
            ),
            Self::ResizeFailed(reason) => write!(f, "resize failed: {reason}"),
        }
    }
}

impl std::error::Error for ScaleError {}

/// Computes `width * height * bytes_per_pixel` with overflow and cap checks.
fn checked_bytes(
    label: &'static str,
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
    max: usize,
) -> Result<usize, ScaleError> {
    let w = usize::try_from(width).map_err(|_| ScaleError::MemoryCapExceeded {
        label,
        requested: usize::MAX,
        max,
    })?;
    let h = usize::try_from(height).map_err(|_| ScaleError::MemoryCapExceeded {
        label,
        requested: usize::MAX,
        max,
    })?;
    let pixels = w.checked_mul(h).ok_or(ScaleError::MemoryCapExceeded {
        label,
        requested: usize::MAX,
        max,
    })?;
    let bytes = pixels
        .checked_mul(bytes_per_pixel)
        .ok_or(ScaleError::MemoryCapExceeded {
            label,
            requested: usize::MAX,
            max,
        })?;
    if bytes > max {
        return Err(ScaleError::MemoryCapExceeded {
            label,
            requested: bytes,
            max,
        });
    }
    Ok(bytes)
}

fn checked_pitched_bytes(
    label: &'static str,
    pitch: usize,
    rows: usize,
    max: usize,
) -> Result<usize, ScaleError> {
    let bytes = pitch
        .checked_mul(rows)
        .ok_or(ScaleError::MemoryCapExceeded {
            label,
            requested: usize::MAX,
            max,
        })?;
    if bytes > max {
        return Err(ScaleError::MemoryCapExceeded {
            label,
            requested: bytes,
            max,
        });
    }
    Ok(bytes)
}

fn require_non_zero(width: u32, height: u32) -> Result<(), ScaleError> {
    if width == 0 || height == 0 {
        Err(ScaleError::ZeroDimensions)
    } else {
        Ok(())
    }
}

fn require_even(width: u32, height: u32) -> Result<(), ScaleError> {
    require_non_zero(width, height)?;
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(ScaleError::OddYuvDimensions { width, height });
    }
    Ok(())
}

fn options(algorithm: ResizeAlgorithm, use_alpha: bool) -> ResizeOptions {
    let filter = match algorithm {
        ResizeAlgorithm::Bilinear => FilterType::Bilinear,
        ResizeAlgorithm::Bicubic => FilterType::CatmullRom,
        ResizeAlgorithm::Lanczos3 => FilterType::Lanczos3,
    };
    ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(filter))
        .use_alpha(use_alpha)
}

fn resize_error(err: fast_image_resize::ResizeError) -> ScaleError {
    ScaleError::ResizeFailed(err.to_string())
}

fn cap_error(label: &'static str, max: usize) -> ScaleError {
    ScaleError::MemoryCapExceeded {
        label,
        requested: usize::MAX,
        max,
    }
}

/// Filter support (kernel radius in source pixels) used by the crate.
fn filter_support(algorithm: ResizeAlgorithm) -> usize {
    match algorithm {
        ResizeAlgorithm::Bilinear => 1,
        ResizeAlgorithm::Bicubic => 2,
        ResizeAlgorithm::Lanczos3 => 3,
    }
}

/// Bytes reserved by `fast_image_resize` for one axis' coefficient tables.
///
/// `precompute_coefficients` allocates `window_size` `f64` weights and one
/// `Bound` (two `u32`s) per destination pixel, where
/// `window_size = ceil(support * max(in/out, 1.0)) * 2 + 1`. The extra radius
/// absorbs the crate's `f64` rounding, so the result is an upper bound.
fn coefficients_bytes(
    label: &'static str,
    in_size: usize,
    out_size: usize,
    support: usize,
    max: usize,
) -> Result<usize, ScaleError> {
    let radius = if in_size >= out_size {
        let scaled = support
            .checked_mul(in_size)
            .ok_or_else(|| cap_error(label, max))?;
        let whole = scaled / out_size;
        let fraction = usize::from(scaled % out_size != 0);
        whole
            .checked_add(fraction)
            .and_then(|r| r.checked_add(1))
            .ok_or_else(|| cap_error(label, max))?
    } else {
        support
            .checked_add(1)
            .ok_or_else(|| cap_error(label, max))?
    };
    let window = radius
        .checked_mul(2)
        .and_then(|w| w.checked_add(1))
        .ok_or_else(|| cap_error(label, max))?;
    let per_pixel = window
        .checked_mul(size_of::<f64>())
        .and_then(|bytes| bytes.checked_add(2 * size_of::<u32>()))
        .ok_or_else(|| cap_error(label, max))?;
    out_size
        .checked_mul(per_pixel)
        .ok_or_else(|| cap_error(label, max))
}

/// Conservative upper bound on the backend workspace used by one convolution
/// resize, split into (a) the images `fast_image_resize` retains internally
/// and (b) the coefficient tables it allocates per resize call.
///
/// Keeping the two apart matters: `Resizer::size_of_internal_buffers()` already
/// reports the retained images' capacity, so a budget must count
/// `max(estimated_images, retained_capacity) + coefficients`, not the sum of
/// both estimates (which would double-charge the retained images).
///
/// `get_temp_image_from_buffer` adds one pixel as an alignment gap, so that
/// gap is included for both images. For 8-bit pixels the crate performs the
/// vertical pass first and uses a temp image of at most
/// `src_width * dst_height * bpp`; both pass orders are covered by taking the
/// larger of the two orientations. Equal dimensions take the crate's
/// `copy_image` path and need no workspace at all.
#[allow(
    clippy::too_many_arguments,
    reason = "source/destination geometry, pixel size, alpha use and filter support are independent workspace inputs"
)]
fn convolution_workspace_bytes(
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    bytes_per_pixel: usize,
    use_alpha: bool,
    support: usize,
    max: usize,
) -> Result<(usize, usize), ScaleError> {
    if src_width == dst_width && src_height == dst_height {
        return Ok((0, 0));
    }
    let label = "resize workspace";
    let sw = usize::try_from(src_width).map_err(|_| cap_error(label, max))?;
    let sh = usize::try_from(src_height).map_err(|_| cap_error(label, max))?;
    let dw = usize::try_from(dst_width).map_err(|_| cap_error(label, max))?;
    let dh = usize::try_from(dst_height).map_err(|_| cap_error(label, max))?;

    let vertical_first = sw.checked_mul(dh).ok_or_else(|| cap_error(label, max))?;
    let horizontal_first = dw.checked_mul(sh).ok_or_else(|| cap_error(label, max))?;
    let temp_bytes = vertical_first
        .max(horizontal_first)
        .checked_mul(bytes_per_pixel)
        .and_then(|bytes| bytes.checked_add(bytes_per_pixel))
        .ok_or_else(|| cap_error(label, max))?;

    let alpha_bytes = if use_alpha {
        sw.checked_mul(sh)
            .and_then(|pixels| pixels.checked_mul(bytes_per_pixel))
            .and_then(|bytes| bytes.checked_add(bytes_per_pixel))
            .ok_or_else(|| cap_error(label, max))?
    } else {
        0
    };

    let horizontal = coefficients_bytes(label, sw, dw, support, max)?;
    let vertical = coefficients_bytes(label, sh, dh, support, max)?;
    let images = temp_bytes
        .checked_add(alpha_bytes)
        .ok_or_else(|| cap_error(label, max))?;
    let coefficients = horizontal
        .checked_add(vertical)
        .ok_or_else(|| cap_error(label, max))?;
    Ok((images, coefficients))
}

/// `(retained_images, per_resize_coefficients)` for one convolution plane.
type PlaneWorkspace = (usize, usize);

/// Workspace estimates for the luma and chroma planes of one YUV resize.
///
/// Each tuple is `(retained_images, per_resize_coefficients)` for one plane;
/// the planes resize sequentially, so a budget keeps the largest image charge
/// and sums the (conservatively) independent coefficient charges.
fn yuv_workspace_bytes(
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    chroma_bytes_per_pixel: usize,
    support: usize,
    max: usize,
) -> Result<(PlaneWorkspace, PlaneWorkspace), ScaleError> {
    let luma = convolution_workspace_bytes(
        src_width, src_height, dst_width, dst_height, 1, false, support, max,
    )?;
    let chroma = convolution_workspace_bytes(
        src_width / 2,
        src_height / 2,
        dst_width / 2,
        dst_height / 2,
        chroma_bytes_per_pixel,
        false,
        support,
        max,
    )?;
    Ok((luma, chroma))
}

/// Rejects a resize whose simultaneously live buffers exceed the cap.
///
/// Callers pass every byte count they own plus the backend estimate; the sum
/// is checked before any buffer grows.
fn ensure_budget(label: &'static str, parts: &[usize], max: usize) -> Result<(), ScaleError> {
    let mut total = 0_usize;
    for part in parts {
        total = total
            .checked_add(*part)
            .ok_or_else(|| cap_error(label, max))?;
    }
    if total > max {
        return Err(ScaleError::MemoryCapExceeded {
            label,
            requested: total,
            max,
        });
    }
    Ok(())
}

/// Grows a reusable buffer to exactly `len` bytes.
///
/// `Vec::resize` uses amortized `reserve`, which can grow capacity to roughly
/// twice `len`; a budget that charged only `len` would then undercount the
/// memory actually live. `try_reserve_exact` keeps the post-grow capacity at
/// `len`, so `ensure_budget` remains an upper bound.
fn resize_exact(
    label: &'static str,
    buf: &mut Vec<u8>,
    len: usize,
    max: usize,
) -> Result<(), ScaleError> {
    if len > buf.len() {
        buf.try_reserve_exact(len - buf.len())
            .map_err(|_| cap_error(label, max))?;
    }
    buf.resize(len, 0_u8);
    Ok(())
}

/// Copies tight rows out of a pitched plane into a reusable tight buffer.
fn gather_rows(
    src: &[u8],
    src_pitch: usize,
    row_bytes: usize,
    rows: usize,
    cap: usize,
    dst: &mut Vec<u8>,
) -> Result<(), ScaleError> {
    let needed = row_bytes
        .checked_mul(rows)
        .ok_or(ScaleError::MemoryCapExceeded {
            label: "scratch plane",
            requested: usize::MAX,
            max: cap,
        })?;
    if needed > cap {
        return Err(ScaleError::MemoryCapExceeded {
            label: "scratch plane",
            requested: needed,
            max: cap,
        });
    }
    resize_exact("scratch plane", dst, needed, cap)?;
    // Minimum source length that covers every pitched row: the last row's end
    // offset. Reporting a single row's offset would understate the requirement.
    let required_end = rows
        .saturating_sub(1)
        .checked_mul(src_pitch)
        .and_then(|offset| offset.checked_add(row_bytes))
        .ok_or(ScaleError::MemoryCapExceeded {
            label: "source plane",
            requested: usize::MAX,
            max: DEFAULT_MAX_SCALE_BUFFER_BYTES,
        })?;
    for row in 0..rows {
        let start = row
            .checked_mul(src_pitch)
            .and_then(|offset| offset.checked_add(row_bytes))
            .ok_or(ScaleError::MemoryCapExceeded {
                label: "source plane",
                requested: usize::MAX,
                max: DEFAULT_MAX_SCALE_BUFFER_BYTES,
            })?;
        let slice =
            src.get(start.wrapping_sub(row_bytes)..start)
                .ok_or(ScaleError::BufferTooSmall {
                    label: "source plane",
                    expected: required_end,
                    actual: src.len(),
                })?;
        let out = row * row_bytes;
        let actual = dst.len();
        dst.get_mut(out..out + row_bytes)
            .ok_or(ScaleError::BufferTooSmall {
                label: "scratch plane",
                expected: out + row_bytes,
                actual,
            })?
            .copy_from_slice(slice);
    }
    Ok(())
}

/// Scatters tight rows into a pitched destination plane.
fn scatter_rows(
    src: &[u8],
    row_bytes: usize,
    rows: usize,
    dst: &mut [u8],
    dst_pitch: usize,
) -> Result<(), ScaleError> {
    for row in 0..rows {
        let input = row * row_bytes;
        let start = row
            .checked_mul(dst_pitch)
            .ok_or(ScaleError::MemoryCapExceeded {
                label: "destination plane",
                requested: usize::MAX,
                max: DEFAULT_MAX_SCALE_BUFFER_BYTES,
            })?;
        let slice = src
            .get(input..input + row_bytes)
            .ok_or(ScaleError::BufferTooSmall {
                label: "resized plane",
                expected: input + row_bytes,
                actual: src.len(),
            })?;
        let actual = dst.len();
        let out = dst
            .get_mut(start..start + row_bytes)
            .ok_or(ScaleError::BufferTooSmall {
                label: "destination plane",
                expected: start + row_bytes,
                actual,
            })?;
        out.copy_from_slice(slice);
    }
    Ok(())
}

/// A reusable SIMD resizer for 8-bit packed pixel buffers.
#[derive(Debug)]
pub struct PackedResizer {
    resizer: Resizer,
    max_buffer_bytes: usize,
}

impl Default for PackedResizer {
    fn default() -> Self {
        Self::new()
    }
}

impl PackedResizer {
    /// Creates a resizer with the default 512 MiB scratch cap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_buffer_bytes(DEFAULT_MAX_SCALE_BUFFER_BYTES)
    }

    /// Creates a resizer with a custom scratch cap.
    #[must_use]
    pub fn with_max_buffer_bytes(max_buffer_bytes: usize) -> Self {
        Self {
            resizer: Resizer::new(),
            max_buffer_bytes,
        }
    }

    /// Returns the configured scratch cap.
    #[must_use]
    pub const fn max_buffer_bytes(&self) -> usize {
        self.max_buffer_bytes
    }

    /// Replaces the scratch cap. Applied before the next resize.
    pub fn set_max_buffer_bytes(&mut self, max_buffer_bytes: usize) {
        self.max_buffer_bytes = max_buffer_bytes;
    }

    /// Resizes `src` into the reusable `dst` buffer.
    ///
    /// `dst` is grown (never shrunk) to the exact destination byte count, so a
    /// worker that processes many same-sized frames performs no further heap
    /// allocation. An identity resize (`src` and `dst` dimensions equal) is a
    /// plain copy.
    ///
    /// # Errors
    ///
    /// Returns [`ScaleError`] for zero dimensions, a short input buffer, an
    /// arithmetic overflow, or a byte count above the configured cap.
    #[allow(
        clippy::too_many_arguments,
        reason = "source/destination geometry, format and algorithm are all independent inputs"
    )]
    pub fn resize_into(
        &mut self,
        src: &[u8],
        src_width: u32,
        src_height: u32,
        format: PackedPixelFormat,
        dst: &mut Vec<u8>,
        dst_width: u32,
        dst_height: u32,
        algorithm: ResizeAlgorithm,
    ) -> Result<(), ScaleError> {
        require_non_zero(src_width, src_height)?;
        require_non_zero(dst_width, dst_height)?;
        let bpp = format.bytes_per_pixel();
        let src_bytes = checked_bytes("source", src_width, src_height, bpp, self.max_buffer_bytes)?;
        let dst_bytes = checked_bytes(
            "destination",
            dst_width,
            dst_height,
            bpp,
            self.max_buffer_bytes,
        )?;
        if src.len() < src_bytes {
            return Err(ScaleError::BufferTooSmall {
                label: "source",
                expected: src_bytes,
                actual: src.len(),
            });
        }
        let src = &src[..src_bytes];

        if src_width == dst_width && src_height == dst_height {
            resize_exact("destination", dst, dst_bytes, self.max_buffer_bytes)?;
            dst[..src_bytes].copy_from_slice(src);
            return Ok(());
        }

        // The backend's convolution and alpha buffers are invisible to the
        // individual checks above; budget them together with our own buffers
        // before `dst` grows or `resize` allocates internally. The retained
        // internal images and the freshly allocated coefficient tables are
        // separate: count `max(estimated_images, retained)` once, then add the
        // coefficient tables.
        let (workspace_images, workspace_coefficients) = convolution_workspace_bytes(
            src_width,
            src_height,
            dst_width,
            dst_height,
            bpp,
            format.has_alpha(),
            filter_support(algorithm),
            self.max_buffer_bytes,
        )?;
        ensure_budget(
            "packed resize",
            &[
                src_bytes,
                dst.capacity().max(dst_bytes),
                workspace_images.max(self.resizer.size_of_internal_buffers()),
                workspace_coefficients,
            ],
            self.max_buffer_bytes,
        )?;

        let src_image = ImageRef::new(src_width, src_height, src, format.pixel_type())
            .map_err(|err| ScaleError::ResizeFailed(err.to_string()))?;
        resize_exact("destination", dst, dst_bytes, self.max_buffer_bytes)?;
        let mut dst_image = Image::from_slice_u8(dst_width, dst_height, dst, format.pixel_type())
            .map_err(|err| ScaleError::ResizeFailed(err.to_string()))?;
        let opts = options(algorithm, format.has_alpha());
        self.resizer
            .resize(&src_image, &mut dst_image, Some(&opts))
            .map_err(resize_error)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "a plane resize needs both geometries, a pixel type and the shared resizer/cap"
)]
fn resize_plane(
    resizer: &mut Resizer,
    max_buffer_bytes: usize,
    src: &[u8],
    src_width: u32,
    src_height: u32,
    dst: &mut Vec<u8>,
    dst_width: u32,
    dst_height: u32,
    pixel_type: PixelType,
    opts: &ResizeOptions,
) -> Result<(), ScaleError> {
    let bpp = pixel_type.size();
    let expected = checked_bytes("source plane", src_width, src_height, bpp, max_buffer_bytes)?;
    let out_bytes = checked_bytes(
        "destination plane",
        dst_width,
        dst_height,
        bpp,
        max_buffer_bytes,
    )?;
    if src.len() < expected {
        return Err(ScaleError::BufferTooSmall {
            label: "source plane",
            expected,
            actual: src.len(),
        });
    }
    let src_image = ImageRef::new(src_width, src_height, &src[..expected], pixel_type)
        .map_err(|err| ScaleError::ResizeFailed(err.to_string()))?;
    resize_exact("destination plane", dst, out_bytes, max_buffer_bytes)?;
    let mut dst_image = Image::from_slice_u8(dst_width, dst_height, dst, pixel_type)
        .map_err(|err| ScaleError::ResizeFailed(err.to_string()))?;
    resizer
        .resize(&src_image, &mut dst_image, Some(opts))
        .map_err(resize_error)
}

/// A reusable SIMD resizer for planar YUV420 and interleaved NV12 buffers.
///
/// Luma is resized as `PixelType::U8` and chroma as `U8` (planar) or `U8x2`
/// (NV12), always with alpha blending disabled. No RGB conversion happens.
#[derive(Debug)]
pub struct Yuv420Resizer {
    resizer: Resizer,
    max_buffer_bytes: usize,
    y_in: Vec<u8>,
    uv_in: Vec<u8>,
    y_out: Vec<u8>,
    uv_out: Vec<u8>,
}

impl Default for Yuv420Resizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Yuv420Resizer {
    /// Creates a resizer with the default 512 MiB scratch cap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_buffer_bytes(DEFAULT_MAX_SCALE_BUFFER_BYTES)
    }

    /// Creates a resizer with a custom scratch cap.
    #[must_use]
    pub fn with_max_buffer_bytes(max_buffer_bytes: usize) -> Self {
        Self {
            resizer: Resizer::new(),
            max_buffer_bytes,
            y_in: Vec::new(),
            uv_in: Vec::new(),
            y_out: Vec::new(),
            uv_out: Vec::new(),
        }
    }

    /// Returns the configured scratch cap.
    #[must_use]
    pub const fn max_buffer_bytes(&self) -> usize {
        self.max_buffer_bytes
    }

    /// Replaces the scratch cap. Applied before the next resize.
    pub fn set_max_buffer_bytes(&mut self, max_buffer_bytes: usize) {
        self.max_buffer_bytes = max_buffer_bytes;
    }

    /// Resizes planar YUV420 (`Y`, `U`, `V`) into reusable destination planes.
    ///
    /// # Errors
    ///
    /// Returns [`ScaleError`] for odd/zero dimensions, short input planes, an
    /// arithmetic overflow, or a byte count above the configured cap.
    #[allow(
        clippy::too_many_arguments,
        reason = "three source planes, three destination planes and two geometries are all required inputs"
    )]
    pub fn resize_yuv420_into(
        &mut self,
        src_y: &[u8],
        src_u: &[u8],
        src_v: &[u8],
        src_width: u32,
        src_height: u32,
        dst_y: &mut Vec<u8>,
        dst_u: &mut Vec<u8>,
        dst_v: &mut Vec<u8>,
        dst_width: u32,
        dst_height: u32,
        algorithm: ResizeAlgorithm,
    ) -> Result<(), ScaleError> {
        require_even(src_width, src_height)?;
        require_even(dst_width, dst_height)?;
        let (sw, sh, cap) = (src_width / 2, src_height / 2, self.max_buffer_bytes);
        let (dw, dh) = (dst_width / 2, dst_height / 2);
        let y_src = checked_bytes("source Y", src_width, src_height, 1, cap)?;
        let u_src = checked_bytes("source U", sw, sh, 1, cap)?;
        let v_src = checked_bytes("source V", sw, sh, 1, cap)?;
        for (label, plane, expected) in [
            ("source Y", src_y, y_src),
            ("source U", src_u, u_src),
            ("source V", src_v, v_src),
        ] {
            if plane.len() < expected {
                return Err(ScaleError::BufferTooSmall {
                    label,
                    expected,
                    actual: plane.len(),
                });
            }
        }
        let y_dst = checked_bytes("destination Y", dst_width, dst_height, 1, cap)?;
        let u_dst = checked_bytes("destination U", dw, dh, 1, cap)?;
        let v_dst = checked_bytes("destination V", dw, dh, 1, cap)?;

        if src_width == dst_width && src_height == dst_height {
            let y_len = usize::try_from(src_width).unwrap_or(usize::MAX)
                * usize::try_from(src_height).unwrap_or(usize::MAX);
            let c_len = usize::try_from(sw).unwrap_or(usize::MAX)
                * usize::try_from(sh).unwrap_or(usize::MAX);
            resize_exact("destination Y", dst_y, y_len, cap)?;
            resize_exact("destination U", dst_u, c_len, cap)?;
            resize_exact("destination V", dst_v, c_len, cap)?;
            dst_y[..y_len].copy_from_slice(&src_y[..y_len]);
            dst_u[..c_len].copy_from_slice(&src_u[..c_len]);
            dst_v[..c_len].copy_from_slice(&src_v[..c_len]);
            return Ok(());
        }

        // One backend image buffer is reused across the three sequential
        // plane resizes, so charge its largest estimate once (or the capacity
        // an earlier call retained, if larger) plus both planes' per-resize
        // coefficient tables.
        let support = filter_support(algorithm);
        let ((luma_images, luma_coeffs), (chroma_images, chroma_coeffs)) = yuv_workspace_bytes(
            src_width, src_height, dst_width, dst_height, 1, support, cap,
        )?;
        ensure_budget(
            "YUV420 resize",
            &[
                y_src,
                u_src,
                v_src,
                dst_y.capacity().max(y_dst),
                dst_u.capacity().max(u_dst),
                dst_v.capacity().max(v_dst),
                luma_images
                    .max(chroma_images)
                    .max(self.resizer.size_of_internal_buffers()),
                luma_coeffs
                    .checked_add(chroma_coeffs)
                    .ok_or_else(|| cap_error("YUV420 resize", cap))?,
            ],
            cap,
        )?;

        let opts = options(algorithm, false);
        resize_plane(
            &mut self.resizer,
            cap,
            src_y,
            src_width,
            src_height,
            dst_y,
            dst_width,
            dst_height,
            PixelType::U8,
            &opts,
        )?;
        resize_plane(
            &mut self.resizer,
            cap,
            src_u,
            sw,
            sh,
            dst_u,
            dw,
            dh,
            PixelType::U8,
            &opts,
        )?;
        resize_plane(
            &mut self.resizer,
            cap,
            src_v,
            sw,
            sh,
            dst_v,
            dw,
            dh,
            PixelType::U8,
            &opts,
        )
    }

    /// Resizes interleaved NV12 into reusable, optionally pitch-padded planes.
    ///
    /// `*_pitch` values are byte strides. When both source and destination
    /// pitches equal their plane widths the resize runs directly on the caller
    /// buffers; otherwise reusable internal scratch repacks the rows.
    ///
    /// # Errors
    ///
    /// Returns [`ScaleError`] for odd/zero dimensions, pitches smaller than the
    /// plane width, short input buffers, an arithmetic overflow, or a byte count
    /// above the configured cap.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "NV12 validation, pitch handling and both tight/pitched resize paths belong to one atomic operation"
    )]
    pub fn resize_nv12_into(
        &mut self,
        src_y: &[u8],
        src_uv: &[u8],
        src_width: u32,
        src_height: u32,
        src_y_pitch: usize,
        src_uv_pitch: usize,
        dst_y: &mut Vec<u8>,
        dst_uv: &mut Vec<u8>,
        dst_width: u32,
        dst_height: u32,
        dst_y_pitch: usize,
        dst_uv_pitch: usize,
        algorithm: ResizeAlgorithm,
    ) -> Result<(), ScaleError> {
        require_even(src_width, src_height)?;
        require_even(dst_width, dst_height)?;
        let sw = usize::try_from(src_width).unwrap_or(usize::MAX);
        let sh = usize::try_from(src_height).unwrap_or(usize::MAX);
        let dw = usize::try_from(dst_width).unwrap_or(usize::MAX);
        let dh = usize::try_from(dst_height).unwrap_or(usize::MAX);
        let src_uv_width = sw / 2;
        let src_uv_rows = sh / 2;
        let dst_uv_width = dw / 2;
        let dst_uv_rows = dh / 2;

        if src_y_pitch < sw {
            return Err(ScaleError::PitchTooSmall {
                axis: "source Y",
                pitch: src_y_pitch,
                width: sw,
            });
        }
        if src_uv_pitch < src_uv_width * 2 {
            return Err(ScaleError::PitchTooSmall {
                axis: "source UV",
                pitch: src_uv_pitch,
                width: src_uv_width * 2,
            });
        }
        if dst_y_pitch < dw {
            return Err(ScaleError::PitchTooSmall {
                axis: "destination Y",
                pitch: dst_y_pitch,
                width: dw,
            });
        }
        if dst_uv_pitch < dst_uv_width * 2 {
            return Err(ScaleError::PitchTooSmall {
                axis: "destination UV",
                pitch: dst_uv_pitch,
                width: dst_uv_width * 2,
            });
        }

        let src_y_bytes =
            checked_pitched_bytes("source Y", src_y_pitch, sh, self.max_buffer_bytes)?;
        let src_uv_bytes = checked_pitched_bytes(
            "source UV",
            src_uv_pitch,
            src_uv_rows,
            self.max_buffer_bytes,
        )?;
        let dst_y_bytes =
            checked_pitched_bytes("destination Y", dst_y_pitch, dh, self.max_buffer_bytes)?;
        let dst_uv_bytes = checked_pitched_bytes(
            "destination UV",
            dst_uv_pitch,
            dst_uv_rows,
            self.max_buffer_bytes,
        )?;
        checked_bytes(
            "source Y tight",
            src_width,
            src_height,
            1,
            self.max_buffer_bytes,
        )?;
        checked_bytes(
            "source UV tight",
            src_width / 2,
            src_height / 2,
            2,
            self.max_buffer_bytes,
        )?;
        checked_bytes(
            "destination Y tight",
            dst_width,
            dst_height,
            1,
            self.max_buffer_bytes,
        )?;
        checked_bytes(
            "destination UV tight",
            dst_width / 2,
            dst_height / 2,
            2,
            self.max_buffer_bytes,
        )?;
        if src_y.len() < src_y_bytes {
            return Err(ScaleError::BufferTooSmall {
                label: "source Y",
                expected: src_y_bytes,
                actual: src_y.len(),
            });
        }
        if src_uv.len() < src_uv_bytes {
            return Err(ScaleError::BufferTooSmall {
                label: "source UV",
                expected: src_uv_bytes,
                actual: src_uv.len(),
            });
        }

        let opts = options(algorithm, false);
        let support = filter_support(algorithm);
        let ((luma_images, luma_coeffs), (chroma_images, chroma_coeffs)) = yuv_workspace_bytes(
            src_width,
            src_height,
            dst_width,
            dst_height,
            2,
            support,
            self.max_buffer_bytes,
        )?;
        let workspace_images = luma_images
            .max(chroma_images)
            .max(self.resizer.size_of_internal_buffers());
        let workspace_coefficients = luma_coeffs
            .checked_add(chroma_coeffs)
            .ok_or_else(|| cap_error("NV12 resize", self.max_buffer_bytes))?;
        if src_y_pitch == sw
            && src_uv_pitch == src_uv_width * 2
            && dst_y_pitch == dw
            && dst_uv_pitch == dst_uv_width * 2
        {
            let y_tight = checked_bytes(
                "destination Y",
                dst_width,
                dst_height,
                1,
                self.max_buffer_bytes,
            )?;
            let uv_tight = checked_bytes(
                "destination UV",
                dst_width / 2,
                dst_height / 2,
                2,
                self.max_buffer_bytes,
            )?;
            // The tight path works directly on the caller buffers: no
            // repacking scratch is retained or budgeted here.
            ensure_budget(
                "NV12 resize",
                &[
                    src_y_bytes,
                    src_uv_bytes,
                    dst_y.capacity().max(y_tight),
                    dst_uv.capacity().max(uv_tight),
                    workspace_images,
                    workspace_coefficients,
                ],
                self.max_buffer_bytes,
            )?;
            resize_exact("destination Y", dst_y, y_tight, self.max_buffer_bytes)?;
            resize_exact("destination UV", dst_uv, uv_tight, self.max_buffer_bytes)?;
            resize_plane(
                &mut self.resizer,
                self.max_buffer_bytes,
                &src_y[..src_y_bytes],
                src_width,
                src_height,
                dst_y,
                dst_width,
                dst_height,
                PixelType::U8,
                &opts,
            )?;
            return resize_plane(
                &mut self.resizer,
                self.max_buffer_bytes,
                &src_uv[..src_uv_bytes],
                src_width / 2,
                src_height / 2,
                dst_uv,
                dst_width / 2,
                dst_height / 2,
                PixelType::U8x2,
                &opts,
            );
        }

        // Four repacking buffers stay live until the scatter pass. Budget them
        // together, including capacity retained from earlier calls on this
        // resizer, before any of them grows.
        let y_in_need = checked_bytes(
            "NV12 luma scratch",
            src_width,
            src_height,
            1,
            self.max_buffer_bytes,
        )?;
        let uv_in_need = checked_bytes(
            "NV12 chroma scratch",
            src_width / 2,
            src_height / 2,
            2,
            self.max_buffer_bytes,
        )?;
        let y_out_need = checked_bytes(
            "NV12 luma scratch",
            dst_width,
            dst_height,
            1,
            self.max_buffer_bytes,
        )?;
        let uv_out_need = checked_bytes(
            "NV12 chroma scratch",
            dst_width / 2,
            dst_height / 2,
            2,
            self.max_buffer_bytes,
        )?;
        ensure_budget(
            "NV12 repacking scratch",
            &[
                src_y_bytes,
                src_uv_bytes,
                dst_y.capacity().max(dst_y_bytes),
                dst_uv.capacity().max(dst_uv_bytes),
                self.y_in.capacity().max(y_in_need),
                self.uv_in.capacity().max(uv_in_need),
                self.y_out.capacity().max(y_out_need),
                self.uv_out.capacity().max(uv_out_need),
                workspace_images,
                workspace_coefficients,
            ],
            self.max_buffer_bytes,
        )?;
        gather_rows(
            &src_y[..src_y_bytes],
            src_y_pitch,
            sw,
            sh,
            self.max_buffer_bytes,
            &mut self.y_in,
        )?;
        gather_rows(
            &src_uv[..src_uv_bytes],
            src_uv_pitch,
            src_uv_width * 2,
            src_uv_rows,
            self.max_buffer_bytes,
            &mut self.uv_in,
        )?;
        resize_plane(
            &mut self.resizer,
            self.max_buffer_bytes,
            &self.y_in,
            src_width,
            src_height,
            &mut self.y_out,
            dst_width,
            dst_height,
            PixelType::U8,
            &opts,
        )?;
        resize_plane(
            &mut self.resizer,
            self.max_buffer_bytes,
            &self.uv_in,
            src_width / 2,
            src_height / 2,
            &mut self.uv_out,
            dst_width / 2,
            dst_height / 2,
            PixelType::U8x2,
            &opts,
        )?;
        resize_exact("destination Y", dst_y, dst_y_bytes, self.max_buffer_bytes)?;
        resize_exact(
            "destination UV",
            dst_uv,
            dst_uv_bytes,
            self.max_buffer_bytes,
        )?;
        scatter_rows(&self.y_out, dw, dh, dst_y, dst_y_pitch)?;
        scatter_rows(
            &self.uv_out,
            dst_uv_width * 2,
            dst_uv_rows,
            dst_uv,
            dst_uv_pitch,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_MAX_SCALE_BUFFER_BYTES, PackedPixelFormat, PackedResizer, ResizeAlgorithm,
        ScaleError, Yuv420Resizer, resize_exact,
    };

    fn filled(format: PackedPixelFormat, width: u32, height: u32) -> Vec<u8> {
        let len = usize::try_from(width).unwrap_or(0)
            * usize::try_from(height).unwrap_or(0)
            * format.bytes_per_pixel();
        (0..len)
            .map(|i| u8::try_from((i * 37) % 256).unwrap_or(0))
            .collect()
    }

    #[test]
    fn resize_exact_does_not_over_allocate_a_reused_buffer() -> Result<(), ScaleError> {
        let mut buf = vec![0_u8; 600];
        resize_exact("test buffer", &mut buf, 1100, 2048)?;
        // `Vec::resize` with amortized growth would leave capacity at ~2000;
        // the budget charges exactly 1100, so the grown capacity must match.
        assert_eq!(buf.capacity(), 1100);
        assert_eq!(buf.len(), 1100);
        resize_exact("test buffer", &mut buf, 400, 2048)?;
        assert_eq!(buf.capacity(), 1100);
        assert_eq!(buf.len(), 400);
        Ok(())
    }

    #[test]
    fn pixel_formats_map_to_fast_image_resize_types() {
        assert_eq!(PackedPixelFormat::L8.bytes_per_pixel(), 1);
        assert_eq!(PackedPixelFormat::La8.bytes_per_pixel(), 2);
        assert_eq!(PackedPixelFormat::Rgb8.bytes_per_pixel(), 3);
        assert_eq!(PackedPixelFormat::Rgba8.bytes_per_pixel(), 4);
        assert!(PackedPixelFormat::La8.has_alpha());
        assert!(PackedPixelFormat::Rgba8.has_alpha());
        assert!(!PackedPixelFormat::L8.has_alpha());
        assert!(!PackedPixelFormat::Rgb8.has_alpha());
        assert_eq!(DEFAULT_MAX_SCALE_BUFFER_BYTES, 512 * 1024 * 1024);
    }

    #[test]
    fn resizes_every_packed_format_with_every_algorithm() -> Result<(), ScaleError> {
        for format in [
            PackedPixelFormat::L8,
            PackedPixelFormat::La8,
            PackedPixelFormat::Rgb8,
            PackedPixelFormat::Rgba8,
        ] {
            for algorithm in [
                ResizeAlgorithm::Bilinear,
                ResizeAlgorithm::Bicubic,
                ResizeAlgorithm::Lanczos3,
            ] {
                let src = filled(format, 16, 12);
                let mut dst = Vec::new();
                let mut resizer = PackedResizer::new();
                resizer.resize_into(&src, 16, 12, format, &mut dst, 8, 6, algorithm)?;
                assert_eq!(
                    dst.len(),
                    8 * 6 * format.bytes_per_pixel(),
                    "{format:?}/{algorithm:?}"
                );
                // A second resize reuses the allocation.
                let capacity = dst.capacity();
                resizer.resize_into(&src, 16, 12, format, &mut dst, 8, 6, algorithm)?;
                assert_eq!(dst.capacity(), capacity, "worker buffer was reallocated");
            }
        }
        Ok(())
    }

    #[test]
    fn identity_resize_is_a_copy() -> Result<(), ScaleError> {
        let src = filled(PackedPixelFormat::Rgba8, 8, 8);
        let mut dst = Vec::new();
        let mut resizer = PackedResizer::new();
        resizer.resize_into(
            &src,
            8,
            8,
            PackedPixelFormat::Rgba8,
            &mut dst,
            8,
            8,
            ResizeAlgorithm::Lanczos3,
        )?;
        assert_eq!(dst, src);
        Ok(())
    }

    #[test]
    fn rejects_zero_dims_short_buffers_and_cap() {
        let src = filled(PackedPixelFormat::Rgb8, 8, 8);
        let mut dst = Vec::new();
        let mut resizer = PackedResizer::new();
        assert_eq!(
            resizer.resize_into(
                &src,
                0,
                8,
                PackedPixelFormat::Rgb8,
                &mut dst,
                8,
                8,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::ZeroDimensions)
        );
        assert!(matches!(
            resizer.resize_into(
                &src[..10],
                8,
                8,
                PackedPixelFormat::Rgb8,
                &mut dst,
                4,
                4,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::BufferTooSmall { .. })
        ));
        let mut capped = PackedResizer::with_max_buffer_bytes(10);
        assert!(matches!(
            capped.resize_into(
                &src,
                8,
                8,
                PackedPixelFormat::Rgb8,
                &mut dst,
                4,
                4,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        assert!(dst.is_empty(), "destination grew before the cap check");
    }

    fn yuv420(w: u32, h: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y_len = usize::try_from(w).unwrap_or(0) * usize::try_from(h).unwrap_or(0);
        let c_len = y_len / 4;
        (
            (0..y_len)
                .map(|i| u8::try_from(i % 251).unwrap_or(0))
                .collect(),
            (0..c_len)
                .map(|i| u8::try_from(i % 127).unwrap_or(0))
                .collect(),
            (0..c_len)
                .map(|i| u8::try_from(i % 97).unwrap_or(0))
                .collect(),
        )
    }

    #[test]
    fn resizes_planar_yuv420_and_rejects_invalid_dims() -> Result<(), ScaleError> {
        let (y, u, v) = yuv420(16, 12);
        let mut resizer = Yuv420Resizer::new();
        let (mut dy, mut du, mut dv) = (Vec::new(), Vec::new(), Vec::new());
        resizer.resize_yuv420_into(
            &y,
            &u,
            &v,
            16,
            12,
            &mut dy,
            &mut du,
            &mut dv,
            8,
            6,
            ResizeAlgorithm::Bicubic,
        )?;
        assert_eq!((dy.len(), du.len(), dv.len()), (48, 12, 12));

        assert!(matches!(
            resizer.resize_yuv420_into(
                &y,
                &u,
                &v,
                15,
                12,
                &mut dy,
                &mut du,
                &mut dv,
                8,
                6,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::OddYuvDimensions { .. })
        ));
        assert_eq!(
            resizer.resize_yuv420_into(
                &y,
                &u,
                &v,
                0,
                12,
                &mut dy,
                &mut du,
                &mut dv,
                8,
                6,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::ZeroDimensions)
        );
        let mut capped = Yuv420Resizer::with_max_buffer_bytes(16);
        assert!(matches!(
            capped.resize_yuv420_into(
                &y,
                &u,
                &v,
                16,
                12,
                &mut dy,
                &mut du,
                &mut dv,
                8,
                6,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn nv12_tight_and_padded_pitches_match_planar_yuv420() -> Result<(), ScaleError> {
        let (y, u, v) = yuv420(16, 12);
        let mut uv = Vec::with_capacity(16 * 12 / 2);
        for i in 0..(16 * 12 / 4) {
            uv.extend_from_slice(&[u[i], v[i]]);
        }
        let mut resizer = Yuv420Resizer::new();
        let (mut tight_y, mut tight_uv) = (Vec::new(), Vec::new());
        resizer.resize_nv12_into(
            &y,
            &uv,
            16,
            12,
            16,
            16,
            &mut tight_y,
            &mut tight_uv,
            8,
            6,
            8,
            8,
            ResizeAlgorithm::Bilinear,
        )?;
        let (mut dy, mut du, mut dv) = (Vec::new(), Vec::new(), Vec::new());
        resizer.resize_yuv420_into(
            &y,
            &u,
            &v,
            16,
            12,
            &mut dy,
            &mut du,
            &mut dv,
            8,
            6,
            ResizeAlgorithm::Bilinear,
        )?;
        assert_eq!(tight_y, dy);
        for i in 0..(8 * 6 / 4) {
            assert_eq!(&tight_uv[i * 2..i * 2 + 2], &[du[i], dv[i]]);
        }

        // Padded source and destination rows must produce the same tight pixels.
        let (py, puv) = padded_nv12(&y, &uv, 16, 12, 20, 24);
        let (mut out_y, mut out_uv) = (Vec::new(), Vec::new());
        resizer.resize_nv12_into(
            &py,
            &puv,
            16,
            12,
            20,
            24,
            &mut out_y,
            &mut out_uv,
            8,
            6,
            12,
            16,
            ResizeAlgorithm::Bilinear,
        )?;
        for row in 0..6_usize {
            assert_eq!(
                &out_y[row * 12..row * 12 + 8],
                &tight_y[row * 8..row * 8 + 8]
            );
        }
        for row in 0..3_usize {
            assert_eq!(
                &out_uv[row * 16..row * 16 + 8],
                &tight_uv[row * 8..row * 8 + 8]
            );
        }
        Ok(())
    }

    fn padded_nv12(
        y: &[u8],
        uv: &[u8],
        w: u32,
        h: u32,
        yp: usize,
        uvp: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let (width, height) = (
            usize::try_from(w).unwrap_or(0),
            usize::try_from(h).unwrap_or(0),
        );
        let mut py = vec![0_u8; yp * height];
        for row in 0..height {
            py[row * yp..row * yp + width].copy_from_slice(&y[row * width..row * width + width]);
        }
        let mut puv = vec![0_u8; uvp * (height / 2)];
        for row in 0..height / 2 {
            let row_bytes = width;
            puv[row * uvp..row * uvp + row_bytes]
                .copy_from_slice(&uv[row * row_bytes..row * row_bytes + row_bytes]);
        }
        (py, puv)
    }

    #[test]
    fn nv12_rejects_odd_dims_bad_pitches_and_short_buffers() {
        let (y, uv) = (vec![0_u8; 16 * 12], vec![0_u8; 16 * 12 / 2]);
        let mut resizer = Yuv420Resizer::new();
        let (mut dy, mut du) = (Vec::new(), Vec::new());
        assert!(matches!(
            resizer.resize_nv12_into(
                &y,
                &uv,
                15,
                12,
                16,
                16,
                &mut dy,
                &mut du,
                8,
                6,
                8,
                8,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::OddYuvDimensions { .. })
        ));
        assert!(matches!(
            resizer.resize_nv12_into(
                &y,
                &uv,
                16,
                12,
                12,
                16,
                &mut dy,
                &mut du,
                8,
                6,
                8,
                8,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::PitchTooSmall { .. })
        ));
        assert!(matches!(
            resizer.resize_nv12_into(
                &y[..10],
                &uv,
                16,
                12,
                16,
                16,
                &mut dy,
                &mut du,
                8,
                6,
                8,
                8,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::BufferTooSmall { .. })
        ));
    }

    #[test]
    fn workspace_cap_rejects_resize_that_individual_checks_allow() {
        let src = filled(PackedPixelFormat::Rgba8, 1024, 1024);
        let mut dst = Vec::new();
        let mut resizer = PackedResizer::with_max_buffer_bytes(8 * 1024 * 1024);
        // Source (4 MiB) and destination (1 MiB) fit individually; the alpha
        // buffer plus the two-pass intermediate image do not.
        assert!(matches!(
            resizer.resize_into(
                &src,
                1024,
                1024,
                PackedPixelFormat::Rgba8,
                &mut dst,
                512,
                512,
                ResizeAlgorithm::Lanczos3
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        assert!(
            dst.is_empty(),
            "destination grew before the workspace check"
        );
    }

    #[test]
    fn identity_resize_still_succeeds_under_a_tight_cap() -> Result<(), ScaleError> {
        let src = filled(PackedPixelFormat::Rgba8, 64, 64);
        let mut dst = Vec::new();
        let mut resizer = PackedResizer::with_max_buffer_bytes(20_000);
        resizer.resize_into(
            &src,
            64,
            64,
            PackedPixelFormat::Rgba8,
            &mut dst,
            64,
            64,
            ResizeAlgorithm::Lanczos3,
        )?;
        assert_eq!(dst, src);

        // The same cap rejects a non-identity resize of the same source:
        // convolution workspace is required there.
        let mut small = Vec::new();
        assert!(matches!(
            resizer.resize_into(
                &src,
                64,
                64,
                PackedPixelFormat::Rgba8,
                &mut small,
                32,
                32,
                ResizeAlgorithm::Lanczos3
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn yuv420_workspace_is_budgeted_with_all_planes() {
        let (y, u, v) = yuv420(1024, 1024);
        let mut resizer = Yuv420Resizer::with_max_buffer_bytes(2 * 1024 * 1024);
        let (mut dy, mut du, mut dv) = (Vec::new(), Vec::new(), Vec::new());
        // Every individual plane fits under 2 MiB; the three planes together
        // plus the shared convolution workspace do not.
        assert!(matches!(
            resizer.resize_yuv420_into(
                &y,
                &u,
                &v,
                1024,
                1024,
                &mut dy,
                &mut du,
                &mut dv,
                512,
                512,
                ResizeAlgorithm::Lanczos3
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        assert!(dy.is_empty() && du.is_empty() && dv.is_empty());
    }

    fn nv12(w: u32, h: u32) -> (Vec<u8>, Vec<u8>) {
        let y_len = usize::try_from(w).unwrap_or(0) * usize::try_from(h).unwrap_or(0);
        (
            (0..y_len)
                .map(|i| u8::try_from(i % 251).unwrap_or(0))
                .collect(),
            (0..y_len / 2)
                .map(|i| u8::try_from(i % 127).unwrap_or(0))
                .collect(),
        )
    }

    #[test]
    fn nv12_padded_scratch_is_budgeted_together() {
        let (y, uv) = nv12(64, 64);
        let (py, puv) = padded_nv12(&y, &uv, 64, 64, 68, 68);
        let mut resizer = Yuv420Resizer::with_max_buffer_bytes(10 * 1024);
        let (mut dy, mut du) = (Vec::new(), Vec::new());
        // Every single buffer is under 10 KiB (largest: 4608 bytes), but the
        // four repacking buffers sum to 12 KiB.
        assert!(matches!(
            resizer.resize_nv12_into(
                &py,
                &puv,
                64,
                64,
                68,
                68,
                &mut dy,
                &mut du,
                64,
                64,
                72,
                72,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        assert!(dy.is_empty() && du.is_empty());
        assert!(
            resizer.y_in.is_empty()
                && resizer.uv_in.is_empty()
                && resizer.y_out.is_empty()
                && resizer.uv_out.is_empty(),
            "scratch grew before the combined cap check"
        );
    }

    #[test]
    fn nv12_padded_scratch_budget_includes_retained_capacity() -> Result<(), ScaleError> {
        let (y, uv) = nv12(128, 128);
        let (py, puv) = padded_nv12(&y, &uv, 128, 128, 132, 132);
        let (mut dy, mut du) = (Vec::new(), Vec::new());
        let mut resizer = Yuv420Resizer::with_max_buffer_bytes(1024 * 1024);
        resizer.resize_nv12_into(
            &py,
            &puv,
            128,
            128,
            132,
            132,
            &mut dy,
            &mut du,
            128,
            128,
            140,
            140,
            ResizeAlgorithm::Bilinear,
        )?;
        let retained = resizer.y_in.capacity();
        assert!(retained >= 128 * 128);

        resizer.set_max_buffer_bytes(40_000);
        let (small_y, small_uv) = nv12(64, 64);
        let (spy, spuv) = padded_nv12(&small_y, &small_uv, 64, 64, 68, 68);
        let (mut sdy, mut sdu) = (Vec::new(), Vec::new());
        // The 64x64 need is ~25 KiB, below 40 KiB; only the scratch capacity
        // retained from the earlier 128x128 call pushes it over the cap.
        assert!(matches!(
            resizer.resize_nv12_into(
                &spy,
                &spuv,
                64,
                64,
                68,
                68,
                &mut sdy,
                &mut sdu,
                64,
                64,
                72,
                72,
                ResizeAlgorithm::Bilinear
            ),
            Err(ScaleError::MemoryCapExceeded { .. })
        ));
        assert_eq!(resizer.y_in.capacity(), retained);
        assert!(sdy.is_empty() && sdu.is_empty());
        Ok(())
    }

    #[test]
    fn nv12_tight_path_retains_no_repacking_scratch() -> Result<(), ScaleError> {
        let (y, uv) = nv12(16, 12);
        let mut resizer = Yuv420Resizer::new();
        let (mut dy, mut du) = (Vec::new(), Vec::new());
        resizer.resize_nv12_into(
            &y,
            &uv,
            16,
            12,
            16,
            16,
            &mut dy,
            &mut du,
            8,
            6,
            8,
            8,
            ResizeAlgorithm::Bilinear,
        )?;
        assert!(
            resizer.y_in.is_empty()
                && resizer.uv_in.is_empty()
                && resizer.y_out.is_empty()
                && resizer.uv_out.is_empty()
        );
        Ok(())
    }
}
