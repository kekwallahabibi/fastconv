//! WebP still and animated image coding from scratch: RIFF container
//! (VP8X/ICCP/ANIM/ANMF/ALPH), VP8 lossy intra frames (RFC 6386), and
//! VP8L lossless frames (RFC 9649 section 3), behind the small API
//! surface fastconv uses: [`WebPDecoder`], [`oneshot`] decode helpers,
//! and [`EncodeRequest`] with [`LossyConfig`]/[`LosslessConfig`].
//!
//! RGB conversion for lossy frames uses BT.601 limited-range through
//! the `fc-yuv` leaf crate. All decoding is bounds-checked against a
//! caller-settable memory limit (default 512 MiB of decoded pixels);
//! malformed streams produce [`DecodeError`] values, never panics.
//!
//! The encoder exposes two effort buckets: methods `<= 3` skip `B_PRED` and
//! try a reduced VP8L predictor set, while methods `>= 4` use the full search.
//! There are no finer tiers, so `Best` (6) matches `Balanced` (4).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "dimensions are bounded by the format (14-bit VP8 frames, 8-bit channels, masked shifts); each cast site operates on a validated range"
)]
#![forbid(unsafe_code)]

mod tables;
mod vp8;
mod vp8l;

use std::fmt;
use std::num::NonZeroU16;

/// Default cap on decoded pixel storage, mirroring the pipeline's
/// animation budget.
pub const DEFAULT_MEMORY_LIMIT: usize = 512 * 1024 * 1024;

/// Fixed cap on retained container metadata (chunk and frame descriptors,
/// in bytes) so a file of zero-length chunks cannot grow the index unbounded.
const METADATA_BUDGET: usize = 16 * 1024 * 1024;

/// Decoding failures. [`DecodeError::NoMoreFrames`] terminates an
/// animated stream; the other variants describe malformed input or a
/// frame that exceeds the memory limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// No further animated frames are available.
    NoMoreFrames,
    /// The bitstream or container is malformed.
    Invalid(String),
    /// Decoded pixels would exceed the configured memory limit.
    LimitExceeded(String),
}

impl DecodeError {
    /// Borrowed view of this error, mirroring the call-shape the
    /// pipeline matches on (`err.error()`).
    #[must_use]
    pub fn error(&self) -> &Self {
        self
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoMoreFrames => write!(f, "no more frames"),
            Self::Invalid(msg) => write!(f, "invalid webp: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "webp memory limit exceeded: {msg}"),
        }
    }
}

impl std::error::Error for DecodeError {}

fn invalid(msg: &str) -> DecodeError {
    DecodeError::Invalid(msg.to_owned())
}

/// Encoder failures (bad input geometry or buffer length).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// Caller supplied inconsistent dimensions or pixel data.
    InvalidInput(String),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid webp encode request: {msg}"),
        }
    }
}

impl std::error::Error for EncodeError {}

fn encode_invalid(msg: String) -> EncodeError {
    EncodeError::InvalidInput(msg)
}

fn alloc_zeroed(bytes: usize) -> Result<Vec<u8>, EncodeError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes)
        .map_err(|_| encode_invalid("buffer allocation failed".to_owned()))?;
    buf.resize(bytes, 0);
    Ok(buf)
}

/// Animation loop behaviour reported by [`WebPDecoder::loop_count`].
pub mod decoder {
    use std::num::NonZeroU16;

    /// Number of times an animation repeats: forever, or a finite
    /// count of additional plays.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum LoopCount {
        /// Loop indefinitely (ANIM loop count 0).
        Forever,
        /// Play the given number of times in total.
        Times(NonZeroU16),
    }
}

/// Packed pixel layout of encoder input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelLayout {
    /// One byte per pixel (luma), replicated to RGB.
    L8,
    /// Luma plus alpha, two bytes per pixel.
    La8,
    /// Packed RGB, three bytes per pixel.
    Rgb8,
    /// Packed RGBA, four bytes per pixel.
    Rgba8,
}

impl PixelLayout {
    const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::L8 => 1,
            Self::La8 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    const fn has_alpha(self) -> bool {
        matches!(self, Self::La8 | Self::Rgba8)
    }
}

/// Lossy (VP8) encoder configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossyConfig {
    quality: f32,
    method: u8,
}

impl LossyConfig {
    #[must_use]
    pub fn new() -> Self {
        Self {
            quality: 75.0,
            method: 4,
        }
    }

    #[must_use]
    pub fn with_quality(mut self, quality: f32) -> Self {
        self.quality = quality;
        self
    }

    /// Set the encoder effort bucket.
    ///
    /// Methods `<= 3` disable the `B_PRED` search; methods `>= 4`
    /// (Balanced and Best) enable it. The encoder has no finer search
    /// tiers, so `Best` currently produces the same output as `Balanced`.
    #[must_use]
    pub fn with_method(mut self, method: u8) -> Self {
        self.method = method;
        self
    }
}

impl Default for LossyConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Lossless (VP8L) encoder configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LosslessConfig {
    method: u8,
}

impl LosslessConfig {
    #[must_use]
    pub fn new() -> Self {
        Self { method: 4 }
    }

    /// Set the encoder effort bucket.
    ///
    /// Methods `<= 3` try a reduced predictor subset; methods `>= 4`
    /// (Balanced and Best) try all 14 VP8L predictors. The encoder has no
    /// finer search tiers, so `Best` currently produces the same output as
    /// `Balanced`.
    #[must_use]
    pub fn with_method(mut self, method: u8) -> Self {
        self.method = method;
        self
    }
}

impl Default for LosslessConfig {
    fn default() -> Self {
        Self::new()
    }
}

enum EncodeKind<'a> {
    Lossy(&'a LossyConfig),
    Lossless(&'a LosslessConfig),
}

/// A prepared still-image encode.
pub struct EncodeRequest<'a> {
    kind: EncodeKind<'a>,
    pixels: &'a [u8],
    layout: PixelLayout,
    width: u32,
    height: u32,
}

impl<'a> EncodeRequest<'a> {
    #[must_use]
    pub fn lossy(
        config: &'a LossyConfig,
        pixels: &'a [u8],
        layout: PixelLayout,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            kind: EncodeKind::Lossy(config),
            pixels,
            layout,
            width,
            height,
        }
    }

    #[must_use]
    pub fn lossless(
        config: &'a LosslessConfig,
        pixels: &'a [u8],
        layout: PixelLayout,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            kind: EncodeKind::Lossless(config),
            pixels,
            layout,
            width,
            height,
        }
    }

    /// # Errors
    ///
    /// Returns [`EncodeError`] when dimensions are zero or exceed the
    /// format limits, quality is non-finite, or the pixel buffer does
    /// not match the layout geometry.
    pub fn encode(self) -> Result<Vec<u8>, EncodeError> {
        self.encode_inner()
    }

    /// Replace `output` with the encoded file bytes.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] for the same invalid-input cases as
    /// [`EncodeRequest::encode`].
    pub fn encode_into(self, output: &mut Vec<u8>) -> Result<(), EncodeError> {
        let encoded = self.encode_inner()?;
        output.clear();
        output
            .try_reserve(encoded.len())
            .map_err(|_| encode_invalid("output buffer allocation failed".to_owned()))?;
        output.extend_from_slice(&encoded);
        Ok(())
    }

    fn encode_inner(self) -> Result<Vec<u8>, EncodeError> {
        let (w, h) = (self.width as usize, self.height as usize);
        if self.width == 0 || self.height == 0 {
            return Err(encode_invalid("dimensions must be non-zero".to_owned()));
        }
        let expected = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(self.layout.bytes_per_pixel()))
            .ok_or_else(|| encode_invalid("pixel buffer size overflow".to_owned()))?;
        if self.pixels.len() != expected {
            return Err(encode_invalid(format!(
                "pixel buffer is {} bytes, expected {expected} for {}x{} {:?}",
                self.pixels.len(),
                self.width,
                self.height,
                self.layout
            )));
        }
        match self.kind {
            EncodeKind::Lossless(config) => {
                encode_lossless(self.pixels, self.layout, w, h, config.method)
            }
            EncodeKind::Lossy(config) => encode_lossy(self.pixels, self.layout, w, h, *config),
        }
    }
}

// ---------------------------------------------------------------------------
// Container writing helpers.
// ---------------------------------------------------------------------------

fn write_chunk(out: &mut Vec<u8>, fourcc: [u8; 4], payload: &[u8]) -> Result<(), EncodeError> {
    let len = u32::try_from(payload.len())
        .map_err(|_| encode_invalid("chunk payload exceeds u32".to_owned()))?;
    let needed = out
        .len()
        .checked_add(8)
        .and_then(|n| n.checked_add(payload.len()))
        .and_then(|n| n.checked_add(payload.len() % 2))
        .ok_or_else(|| encode_invalid("chunk size overflow".to_owned()))?;
    out.try_reserve(needed.saturating_sub(out.len()))
        .map_err(|_| encode_invalid("chunk allocation failed".to_owned()))?;
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    Ok(())
}

fn wrap_riff(chunks: &[u8]) -> Result<Vec<u8>, EncodeError> {
    let riff_size = u32::try_from(chunks.len() + 4)
        .map_err(|_| encode_invalid("RIFF size exceeds u32".to_owned()))?;
    let total = chunks
        .len()
        .checked_add(12)
        .ok_or_else(|| encode_invalid("RIFF size overflow".to_owned()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| encode_invalid("RIFF allocation failed".to_owned()))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(chunks);
    Ok(out)
}

fn to_argb(pixels: &[u8], layout: PixelLayout, npixels: usize) -> Result<Vec<u32>, EncodeError> {
    let mut argb = Vec::new();
    argb.try_reserve_exact(npixels)
        .map_err(|_| encode_invalid("pixel buffer allocation failed".to_owned()))?;
    match layout {
        PixelLayout::L8 => {
            for &v in pixels {
                let g = u32::from(v);
                argb.push(0xff00_0000 | (g << 16) | (g << 8) | g);
            }
        }
        PixelLayout::La8 => {
            for pair in pixels.as_chunks::<2>().0 {
                let g = u32::from(pair[0]);
                let a = u32::from(pair[1]);
                argb.push((a << 24) | (g << 16) | (g << 8) | g);
            }
        }
        PixelLayout::Rgb8 => {
            for trio in pixels.as_chunks::<3>().0 {
                argb.push(
                    0xff00_0000
                        | (u32::from(trio[0]) << 16)
                        | (u32::from(trio[1]) << 8)
                        | u32::from(trio[2]),
                );
            }
        }
        PixelLayout::Rgba8 => {
            for quad in pixels.as_chunks::<4>().0 {
                argb.push(
                    (u32::from(quad[3]) << 24)
                        | (u32::from(quad[0]) << 16)
                        | (u32::from(quad[1]) << 8)
                        | u32::from(quad[2]),
                );
            }
        }
    }
    Ok(argb)
}

fn encode_lossless(
    pixels: &[u8],
    layout: PixelLayout,
    w: usize,
    h: usize,
    method: u8,
) -> Result<Vec<u8>, EncodeError> {
    if w > 16384 || h > 16384 {
        return Err(encode_invalid(
            "lossless dimensions exceed 16384".to_owned(),
        ));
    }
    let npixels = w * h;
    let argb = to_argb(pixels, layout, npixels)?;
    let alpha_used = argb.iter().any(|&px| (px >> 24) != 0xff);
    let payload = vp8l::encode(&argb, w, h, alpha_used, method >= 4)?;
    let mut chunks = Vec::new();
    write_chunk(&mut chunks, *b"VP8L", &payload)?;
    wrap_riff(&chunks)
}

#[allow(
    clippy::too_many_lines,
    reason = "layout conversion and container assembly follow the still-image encode path"
)]
fn encode_lossy(
    pixels: &[u8],
    layout: PixelLayout,
    w: usize,
    h: usize,
    config: LossyConfig,
) -> Result<Vec<u8>, EncodeError> {
    if w > 16383 || h > 16383 {
        return Err(encode_invalid("lossy dimensions exceed 16383".to_owned()));
    }
    if !config.quality.is_finite() {
        return Err(encode_invalid("quality must be finite".to_owned()));
    }
    let quality = config.quality.clamp(0.0, 100.0);
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut y_plane = alloc_zeroed(w * h)?;
    let mut u_plane = alloc_zeroed(cw * ch)?;
    let mut v_plane = alloc_zeroed(cw * ch)?;
    let mut image = fc_yuv::YuvPlanarImageMut {
        y_plane: fc_yuv::BufferStoreMut::Borrowed(&mut y_plane),
        y_stride: u32::try_from(w).unwrap_or(u32::MAX),
        u_plane: fc_yuv::BufferStoreMut::Borrowed(&mut u_plane),
        u_stride: u32::try_from(cw).unwrap_or(u32::MAX),
        v_plane: fc_yuv::BufferStoreMut::Borrowed(&mut v_plane),
        v_stride: u32::try_from(cw).unwrap_or(u32::MAX),
        width: u32::try_from(w).unwrap_or(u32::MAX),
        height: u32::try_from(h).unwrap_or(u32::MAX),
    };
    let convert = |image: &mut fc_yuv::YuvPlanarImageMut<'_>,
                   src: &[u8],
                   stride: usize,
                   rgba: bool|
     -> Result<(), EncodeError> {
        let stride32 = u32::try_from(stride).unwrap_or(u32::MAX);
        let res = if rgba {
            fc_yuv::rgba_to_yuv420(
                image,
                src,
                stride32,
                fc_yuv::YuvRange::Limited,
                fc_yuv::YuvStandardMatrix::Bt601,
                fc_yuv::YuvConversionMode::Balanced,
            )
        } else {
            fc_yuv::rgb_to_yuv420(
                image,
                src,
                stride32,
                fc_yuv::YuvRange::Limited,
                fc_yuv::YuvStandardMatrix::Bt601,
                fc_yuv::YuvConversionMode::Balanced,
            )
        };
        res.map_err(|err| encode_invalid(format!("yuv conversion failed: {err}")))
    };
    match layout {
        PixelLayout::Rgb8 => convert(&mut image, pixels, w * 3, false)?,
        PixelLayout::Rgba8 => convert(&mut image, pixels, w * 4, true)?,
        PixelLayout::L8 => {
            let mut rgb = Vec::new();
            rgb.try_reserve_exact(w * h * 3)
                .map_err(|_| encode_invalid("pixel buffer allocation failed".to_owned()))?;
            for &v in pixels {
                rgb.extend_from_slice(&[v, v, v]);
            }
            convert(&mut image, &rgb, w * 3, false)?;
        }
        PixelLayout::La8 => {
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(w * h * 4)
                .map_err(|_| encode_invalid("pixel buffer allocation failed".to_owned()))?;
            for pair in pixels.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[pair[0], pair[0], pair[0], pair[1]]);
            }
            convert(&mut image, &rgba, w * 4, true)?;
        }
    }
    // Alpha plane, when any sample is not opaque.
    let alpha_plane: Option<Vec<u8>> = if layout.has_alpha() {
        let step = layout.bytes_per_pixel();
        let alpha_off = step - 1;
        let any_transparent = pixels
            .iter()
            .skip(alpha_off)
            .step_by(step)
            .any(|&a| a != 255);
        if any_transparent {
            let mut alpha = Vec::new();
            alpha
                .try_reserve_exact(w * h)
                .map_err(|_| encode_invalid("alpha buffer allocation failed".to_owned()))?;
            alpha.extend(pixels.iter().skip(alpha_off).step_by(step).copied());
            Some(alpha)
        } else {
            None
        }
    } else {
        None
    };
    let vp8_payload =
        vp8::encode_intra(&y_plane, &u_plane, &v_plane, w, h, quality, config.method)?;
    let mut chunks = Vec::new();
    if let Some(alpha) = &alpha_plane {
        let mut vp8x = vec![0_u8; 10];
        vp8x[0] = 0x10; // alpha flag
        let wm1 = (w - 1) as u32;
        let hm1 = (h - 1) as u32;
        vp8x[4..7].copy_from_slice(&wm1.to_le_bytes()[..3]);
        vp8x[7..10].copy_from_slice(&hm1.to_le_bytes()[..3]);
        write_chunk(&mut chunks, *b"VP8X", &vp8x)?;
        let alpha_payload = vp8l::encode_alpha(alpha, w, h)?;
        let mut alph = Vec::new();
        alph.try_reserve_exact(1 + alpha_payload.len())
            .map_err(|_| encode_invalid("alpha buffer allocation failed".to_owned()))?;
        alph.push(0x01); // filtering 0, preprocessing 0, compression 1 (VP8L)
        alph.extend_from_slice(&alpha_payload);
        write_chunk(&mut chunks, *b"ALPH", &alph)?;
    }
    write_chunk(&mut chunks, *b"VP8 ", &vp8_payload)?;
    wrap_riff(&chunks)
}

// ---------------------------------------------------------------------------
// Container parsing.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Chunk<'a> {
    fourcc: &'a [u8],
    payload: &'a [u8],
}

fn reserve_metadata<T>(vec: &mut Vec<T>, budget: usize, what: &str) -> Result<(), DecodeError> {
    let elem = std::mem::size_of::<T>().max(1);
    if vec.capacity().saturating_mul(elem) > budget {
        return Err(DecodeError::LimitExceeded(format!(
            "{what} exceeds metadata budget"
        )));
    }
    if vec.len() < vec.capacity() {
        return Ok(());
    }
    let max = budget / elem;
    if vec.len() >= max {
        return Err(DecodeError::LimitExceeded(format!(
            "{what} exceeds metadata budget"
        )));
    }
    let grow = vec.len().clamp(8, 1024).min(max - vec.len());
    vec.try_reserve_exact(grow)
        .map_err(|_| DecodeError::LimitExceeded(format!("{what} exceeds memory")))?;
    if vec.capacity().saturating_mul(elem) > budget {
        return Err(DecodeError::LimitExceeded(format!(
            "{what} exceeds metadata budget"
        )));
    }
    Ok(())
}

fn chunks_of(data: &[u8], metadata_budget: usize) -> Result<Vec<Chunk<'_>>, DecodeError> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(invalid("missing RIFF/WEBP header"));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if riff_size < 12 {
        return Err(invalid("invalid RIFF size"));
    }
    let riff_end = riff_size
        .checked_add(8)
        .ok_or_else(|| invalid("RIFF size overflow"))?;
    if riff_end > data.len() {
        return Err(invalid("truncated RIFF data"));
    }
    let data = &data[..riff_end];
    let mut chunks = Vec::new();
    let mut pos = 12_usize;
    while pos + 8 <= data.len() {
        reserve_metadata(&mut chunks, metadata_budget, "WebP chunk index")?;
        let fourcc = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        let start = pos + 8;
        let end = start
            .checked_add(size)
            .ok_or_else(|| invalid("chunk size overflow"))?;
        if end > data.len() {
            return Err(invalid("chunk extends past end of file"));
        }
        chunks.push(Chunk {
            fourcc,
            payload: &data[start..end],
        });
        let padded_end = end
            .checked_add(size & 1)
            .ok_or_else(|| invalid("chunk size overflow"))?;
        if padded_end > data.len() {
            // A final odd chunk may omit its pad byte at EOF in the wild;
            // anything else is truncation.
            if size & 1 == 1 && end == data.len() {
                pos = data.len();
            } else {
                return Err(invalid("chunk padding extends past end of file"));
            }
        } else {
            pos = padded_end;
        }
    }
    if pos != data.len() {
        return Err(invalid("trailing bytes after final chunk"));
    }
    Ok(chunks)
}

fn read24le(b: &[u8]) -> u32 {
    u32::from(b.first().copied().unwrap_or(0))
        | (u32::from(b.get(1).copied().unwrap_or(0)) << 8)
        | (u32::from(b.get(2).copied().unwrap_or(0)) << 16)
}

#[derive(Clone, Copy)]
struct FrameDesc {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    duration_ms: u32,
    blend: bool,
    dispose_to_background: bool,
    declares_alpha: bool,
    payload_start: usize,
    payload_end: usize,
}

enum Parsed {
    Still {
        width: u32,
        height: u32,
        has_alpha: bool,
        alph: Option<(usize, usize)>, // payload range offset into file bytes (header byte included)
        bitstream: (usize, usize, bool), // start, end, is_vp8l
    },
    Animated {
        width: u32,
        height: u32,
        has_alpha: bool,
        loop_count: decoder::LoopCount,
        frames: Vec<FrameDesc>,
    },
}

/// Streaming WebP decoder over an in-memory file.
pub struct WebPDecoder<'a> {
    data: &'a [u8],
    parsed: Parsed,
    memory_limit: usize,
    canvas: Option<Vec<u8>>,
    prev_rect: Option<(usize, usize, usize, usize)>,
    prev_dispose_to_background: bool,
    prev_was_keyframe: bool,
    next_frame: usize,
}

impl<'a> WebPDecoder<'a> {
    /// Parse a WebP file's container and report its canvas.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] when the RIFF container is malformed,
    /// chunks are truncated or out of order, dimensions are zero or
    /// exceed the format range, or an animated file has no frames.
    /// The caller-settable memory limit is enforced on decode.
    pub fn new(data: &'a [u8]) -> Result<Self, DecodeError> {
        Self::new_with_metadata_budget(data, METADATA_BUDGET)
    }

    /// Parse a WebP file while capping retained container metadata to at most
    /// `metadata_budget` bytes (the default constructor uses 16 MiB). Callers
    /// that already retain input/output buffers can pass their remaining
    /// shared allowance so construction cannot exceed the combined peak.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] for the same malformed inputs as [`Self::new`]
    /// and [`DecodeError::LimitExceeded`] when the container index would
    /// exceed `metadata_budget`.
    #[allow(
        clippy::too_many_lines,
        reason = "container walk mirrors the RFC 9649 chunk order (VP8X, ANIM, frames, still bitstream)"
    )]
    pub fn new_with_metadata_budget(
        data: &'a [u8],
        metadata_budget: usize,
    ) -> Result<Self, DecodeError> {
        let metadata_budget = metadata_budget.min(METADATA_BUDGET);
        let chunks = chunks_of(data, metadata_budget)?;
        if chunks.is_empty() {
            return Err(invalid("no chunks in webp file"));
        }
        // Offsets of each payload within `data` for later slicing.
        let offset_of = |payload: &[u8]| -> usize {
            // Payload slices borrowed from data: recover the offset via
            // pointer arithmetic on the underlying buffer.
            let base = data.as_ptr() as usize;
            let ptr = payload.as_ptr() as usize;
            ptr.saturating_sub(base)
        };
        let first = &chunks[0];
        let mut vp8x: Option<(u8, u32, u32)> = None;
        let mut idx = 0_usize;
        if first.fourcc == b"VP8X" {
            if first.payload.len() < 10 {
                return Err(invalid("vp8x chunk too short"));
            }
            vp8x = Some((
                first.payload[0],
                read24le(&first.payload[4..7]) + 1,
                read24le(&first.payload[7..10]) + 1,
            ));
            idx = 1;
        }
        let (x_flags, x_w, x_h) = vp8x.unwrap_or((0, 0, 0));
        let animated = x_flags & 0x02 != 0;
        let x_alpha = x_flags & 0x10 != 0;
        if animated {
            let mut loop_count = decoder::LoopCount::Forever;
            let mut frames: Vec<FrameDesc> = Vec::new();
            let chunk_bytes = chunks
                .capacity()
                .saturating_mul(std::mem::size_of::<Chunk>());
            let frame_budget = metadata_budget.saturating_sub(chunk_bytes);
            let max_frames = frame_budget / std::mem::size_of::<FrameDesc>().max(1);
            let mut has_anim = false;
            // libwebp's WebPAnimDecoder clears the canvas to transparent
            // black and ignores the ANIM background color (a hint only).
            // Track whether compositing can leave transparent pixels even
            // when no frame itself declares alpha (a subrect first frame or
            // background disposal), so the output layout carries alpha.
            let mut anim_transparent = false;
            let mut prev_dispose: Option<bool> = None;
            for chunk in chunks.iter().skip(idx) {
                match chunk.fourcc {
                    b"ANIM" => {
                        if chunk.payload.len() < 6 {
                            return Err(invalid("anim chunk too short"));
                        }
                        has_anim = true;
                        let loops = u16::from_le_bytes([chunk.payload[4], chunk.payload[5]]);
                        loop_count = if loops == 0 {
                            decoder::LoopCount::Forever
                        } else {
                            decoder::LoopCount::Times(
                                NonZeroU16::new(loops).unwrap_or(NonZeroU16::MIN),
                            )
                        };
                    }
                    b"ANMF" => {
                        if chunk.payload.len() < 16 {
                            return Err(invalid("anmf chunk too short"));
                        }
                        let p = chunk.payload;
                        let fx = read24le(&p[0..3]) as usize * 2;
                        let fy = read24le(&p[3..6]) as usize * 2;
                        let fw = read24le(&p[6..9]) as usize + 1;
                        let fh = read24le(&p[9..12]) as usize + 1;
                        let duration = read24le(&p[12..15]);
                        let flags = p[15];
                        if fx + fw > x_w as usize || fy + fh > x_h as usize {
                            return Err(invalid("anmf frame exceeds canvas"));
                        }
                        // Inside the frame, an ALPH or VP8L alpha bit
                        // marks the frame as declaring alpha.
                        let inner_start = offset_of(&p[16..]);
                        let inner_end = inner_start + p.len() - 16;
                        let frame_alpha = frame_has_alpha(&data[inner_start..inner_end]);
                        let dispose_to_background = flags & 0x01 != 0;
                        let opaque_full = !frame_alpha
                            && fx == 0
                            && fy == 0
                            && fw == x_w as usize
                            && fh == x_h as usize;
                        anim_transparent |= frame_alpha
                            || match prev_dispose {
                                // Frame 1 must cover the zero-filled canvas.
                                None => !opaque_full,
                                // A background dispose leaves a hole unless
                                // this frame repaints everything.
                                Some(prev_disposed) => prev_disposed && !opaque_full,
                            };
                        prev_dispose = Some(dispose_to_background);
                        if frames.len() >= max_frames {
                            return Err(DecodeError::LimitExceeded(
                                "animation frame index exceeds metadata budget".to_owned(),
                            ));
                        }
                        reserve_metadata(&mut frames, frame_budget, "animation frame index")?;
                        frames.push(FrameDesc {
                            x: fx,
                            y: fy,
                            w: fw,
                            h: fh,
                            duration_ms: duration,
                            blend: flags & 0x02 == 0,
                            dispose_to_background,
                            declares_alpha: frame_alpha,
                            payload_start: inner_start,
                            payload_end: inner_end,
                        });
                    }
                    _ => {}
                }
            }
            if !has_anim {
                return Err(invalid("animated webp has no anim chunk"));
            }
            if frames.is_empty() {
                return Err(invalid("animated webp has no frames"));
            }
            // Format-level bounds only; the caller-settable memory limit is
            // enforced on the first decode so `set_memory_limit` can raise it.
            check_canvas(x_w, x_h, usize::MAX)?;
            return Ok(Self {
                data,
                parsed: Parsed::Animated {
                    width: x_w,
                    height: x_h,
                    has_alpha: x_alpha || anim_transparent,
                    loop_count,
                    frames,
                },
                memory_limit: DEFAULT_MEMORY_LIMIT,
                canvas: None,
                prev_rect: None,
                prev_dispose_to_background: true,
                prev_was_keyframe: false,
                next_frame: 0,
            });
        }
        // Still image.
        let mut alph: Option<(usize, usize)> = None;
        let mut bitstream: Option<(usize, usize, bool)> = None;
        for chunk in chunks.iter().skip(idx) {
            match chunk.fourcc {
                b"ALPH" => {
                    if alph.is_some() {
                        return Err(invalid("duplicate alpha chunk"));
                    }
                    let start = offset_of(chunk.payload);
                    alph = Some((start, start + chunk.payload.len()));
                }
                b"VP8 " => {
                    if bitstream.is_some() {
                        return Err(invalid("duplicate image bitstream chunk"));
                    }
                    let start = offset_of(chunk.payload);
                    bitstream = Some((start, start + chunk.payload.len(), false));
                }
                b"VP8L" => {
                    if bitstream.is_some() {
                        return Err(invalid("duplicate image bitstream chunk"));
                    }
                    let start = offset_of(chunk.payload);
                    bitstream = Some((start, start + chunk.payload.len(), true));
                }
                _ => {}
            }
        }
        let (bs_start, bs_end, is_vp8l) =
            bitstream.ok_or_else(|| invalid("no image bitstream chunk"))?;
        let payload = &data[bs_start..bs_end];
        let (width, height, stream_alpha) = if is_vp8l {
            let (w, h, a) = vp8l::parse_header(payload)?;
            (w, h, a)
        } else {
            let (w, h) = vp8::frame_dimensions(payload)?;
            (w, h, false)
        };
        if x_w != 0 && (x_w != width || x_h != height) {
            return Err(invalid("vp8x canvas size does not match bitstream size"));
        }
        let has_alpha = x_alpha || alph.is_some() || stream_alpha;
        // Format-level bounds only; the memory limit is enforced at decode.
        check_canvas(width, height, usize::MAX)?;
        Ok(Self {
            data,
            parsed: Parsed::Still {
                width,
                height,
                has_alpha,
                alph,
                bitstream: (bs_start, bs_end, is_vp8l),
            },
            memory_limit: DEFAULT_MEMORY_LIMIT,
            canvas: None,
            prev_rect: None,
            prev_dispose_to_background: true,
            prev_was_keyframe: false,
            next_frame: 0,
        })
    }

    pub fn set_memory_limit(&mut self, limit: usize) {
        self.memory_limit = limit;
    }

    /// Validate that the image fits the configured memory limit without
    /// decoding it. Callers can reject oversized geometry before sizing a
    /// destination buffer.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LimitExceeded`] when the decoded pixels exceed
    /// the configured memory limit.
    pub fn check_memory_limit(&self) -> Result<(), DecodeError> {
        self.check_next_frame_limit()
    }

    fn next_frame_peak(&self) -> Result<usize, DecodeError> {
        match &self.parsed {
            Parsed::Still {
                width,
                height,
                bitstream: (_, _, is_vp8l),
                ..
            } => {
                let frame_bytes = self.frame_bytes()?;
                if *is_vp8l {
                    // VP8L keeps its ARGB pixels while the RGBA copy is built.
                    frame_bytes.checked_mul(2).ok_or_else(|| {
                        DecodeError::LimitExceeded("canvas size overflow".to_owned())
                    })
                } else {
                    // VP8 keeps the visible YUV planes while the RGBA copy is
                    // built. The VP8 plane/state peak is checked internally.
                    let w = *width as usize;
                    let h = *height as usize;
                    let cw = w.div_ceil(2);
                    let ch = h.div_ceil(2);
                    let yuv_bytes = w
                        .checked_mul(h)
                        .and_then(|n| n.checked_add(2 * cw * ch))
                        .ok_or_else(|| {
                            DecodeError::LimitExceeded("canvas size overflow".to_owned())
                        })?;
                    frame_bytes.checked_add(yuv_bytes).ok_or_else(|| {
                        DecodeError::LimitExceeded("canvas size overflow".to_owned())
                    })
                }
            }
            Parsed::Animated {
                width,
                height,
                frames,
                ..
            } => {
                let frame = frames
                    .get(self.next_frame)
                    .ok_or(DecodeError::NoMoreFrames)?;
                let canvas_bytes = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))?;
                let frame_bytes = frame
                    .w
                    .checked_mul(frame.h)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
                let frame_peak = frame_bytes
                    .checked_mul(2)
                    .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
                let pixel_peak = if self.canvas.is_some() {
                    // Canvas is already live while the next frame decodes.
                    canvas_bytes.checked_add(frame_peak)
                } else {
                    // Frame 0 decodes before the canvas exists; afterwards the
                    // canvas is allocated while the decoded frame is live.
                    let composite = canvas_bytes.checked_add(frame_bytes).ok_or_else(|| {
                        DecodeError::LimitExceeded("canvas size overflow".to_owned())
                    })?;
                    Some(frame_peak.max(composite))
                }
                .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))?;
                let frame_index_bytes = frames
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FrameDesc>());
                pixel_peak
                    .checked_add(frame_index_bytes)
                    .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))
            }
        }
    }

    fn check_next_frame_limit(&self) -> Result<(), DecodeError> {
        if self.next_frame_peak()? > self.memory_limit {
            return Err(DecodeError::LimitExceeded(
                "decoded canvas exceeds memory limit".to_owned(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        match &self.parsed {
            Parsed::Still { width, height, .. } | Parsed::Animated { width, height, .. } => {
                (*width, *height)
            }
        }
    }

    #[must_use]
    pub fn is_animated(&self) -> bool {
        matches!(self.parsed, Parsed::Animated { .. })
    }

    #[must_use]
    pub fn has_alpha(&self) -> bool {
        match &self.parsed {
            Parsed::Still { has_alpha, .. } | Parsed::Animated { has_alpha, .. } => *has_alpha,
        }
    }

    #[must_use]
    pub fn loop_count(&self) -> decoder::LoopCount {
        match &self.parsed {
            Parsed::Animated { loop_count, .. } => *loop_count,
            Parsed::Still { .. } => decoder::LoopCount::Forever,
        }
    }

    #[must_use]
    pub fn output_buffer_size(&self) -> Option<usize> {
        let (w, h) = self.dimensions();
        let bpp = if self.has_alpha() { 4_usize } else { 3_usize };
        (w as usize).checked_mul(h as usize)?.checked_mul(bpp)
    }

    fn frame_bytes(&self) -> Result<usize, DecodeError> {
        let (w, h) = self.dimensions();
        (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))
    }

    fn check_limit(&self) -> Result<(), DecodeError> {
        if self.frame_bytes()? > self.memory_limit {
            return Err(DecodeError::LimitExceeded(
                "decoded canvas exceeds memory limit".to_owned(),
            ));
        }
        Ok(())
    }

    /// Decode the still image (or first frame of an animation built
    /// from whole-canvas frames) into the caller's buffer in the
    /// decoder's native output layout (RGB, or RGBA with alpha).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] when the bitstream is malformed, the
    /// decoded canvas exceeds the memory limit, or `dst` is too small.
    pub fn read_image(&mut self, dst: &mut [u8]) -> Result<(), DecodeError> {
        let need = self
            .output_buffer_size()
            .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
        if dst.len() < need {
            return Err(invalid("destination buffer too small"));
        }
        if self.is_animated() {
            let _ = self.read_frame(dst)?;
            return Ok(());
        }
        self.check_limit()?;
        let rgba = self.decode_still_rgba()?;
        write_rgba_into(&rgba, dst, self.has_alpha())
    }

    /// Decode the next animated frame onto the canvas, copy the canvas
    /// out in the native layout, and return its duration in ms.
    ///
    /// For a still image, the first call decodes it and returns `0`;
    /// later calls return [`DecodeError::NoMoreFrames`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::NoMoreFrames`] at end of stream, and
    /// other [`DecodeError`] values for malformed frames, memory-limit
    /// violations, or a too-small `dst`.
    #[allow(
        clippy::too_many_lines,
        reason = "frame decode validates limits, disposal, blending and layout in the RFC 9649 order"
    )]
    pub fn read_frame(&mut self, dst: &mut [u8]) -> Result<u32, DecodeError> {
        if !self.is_animated() {
            // Still image: behave like a one-frame animation.
            if self.next_frame > 0 {
                return Err(DecodeError::NoMoreFrames);
            }
            self.read_image(dst)?;
            self.next_frame = 1;
            return Ok(0);
        }
        let need = self
            .output_buffer_size()
            .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
        if dst.len() < need {
            return Err(invalid("destination buffer too small"));
        }
        let Parsed::Animated {
            width,
            height,
            has_alpha,
            frames,
            ..
        } = &self.parsed
        else {
            return Err(invalid("not an animated image"));
        };
        let (canvas_w, canvas_h) = (*width as usize, *height as usize);
        let frame_idx = self.next_frame;
        let Some(frame) = frames.get(frame_idx).copied() else {
            return Err(DecodeError::NoMoreFrames);
        };
        // Canvas, the frame being decoded (lossless: decoded pixels plus the
        // RGBA output copy) and the retained frame index are live at once.
        self.check_next_frame_limit()?;
        let canvas_bytes = canvas_w
            .checked_mul(canvas_h)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))?;
        let is_full = frame.w == canvas_w && frame.h == canvas_h;
        let is_keyframe = match self.prev_rect {
            None => true,
            Some((_, _, prev_w, prev_h)) => {
                ((!frame.declares_alpha || !frame.blend) && is_full)
                    || (self.prev_dispose_to_background
                        && ((prev_w == canvas_w && prev_h == canvas_h) || self.prev_was_keyframe))
            }
        };
        let frame_rgba = self.decode_frame_rgba(&frame)?;
        if self.canvas.is_none() {
            let mut canvas = Vec::new();
            canvas.try_reserve_exact(canvas_bytes).map_err(|_| {
                DecodeError::LimitExceeded("canvas allocation exceeds memory".to_owned())
            })?;
            canvas.resize(canvas_bytes, 0);
            self.canvas = Some(canvas);
        }
        let cleared_rect = if is_keyframe {
            Some((0, 0, canvas_w, canvas_h))
        } else if self.prev_dispose_to_background {
            self.prev_rect
        } else {
            None
        };
        let canvas = self
            .canvas
            .as_mut()
            .ok_or_else(|| invalid("canvas missing"))?;
        if is_keyframe {
            canvas.fill(0);
        } else if self.prev_dispose_to_background
            && let Some((rx, ry, rw, rh)) = self.prev_rect
        {
            fill_rect(canvas, canvas_w, rx, ry, rw, rh, [0, 0, 0, 0]);
        }
        composite_rect(canvas, canvas_w, &frame, &frame_rgba, cleared_rect);
        let canvas = self
            .canvas
            .as_ref()
            .ok_or_else(|| invalid("canvas missing"))?;
        write_rgba_into(canvas, dst, *has_alpha)?;
        self.prev_rect = Some((frame.x, frame.y, frame.w, frame.h));
        self.prev_dispose_to_background = frame.dispose_to_background;
        self.prev_was_keyframe = is_keyframe;
        self.next_frame += 1;
        Ok(frame.duration_ms)
    }

    fn decode_still_yuv(&self) -> Result<Yuv420Planes, DecodeError> {
        let Parsed::Still { bitstream, .. } = &self.parsed else {
            return Err(invalid("not a still image"));
        };
        let (bs_start, bs_end, is_vp8l) = *bitstream;
        if is_vp8l {
            return Err(invalid("lossless frame has no yuv planes"));
        }
        let payload = self
            .data
            .get(bs_start..bs_end)
            .ok_or_else(|| invalid("bitstream range out of bounds"))?;
        let yuv = vp8::decode_intra(payload, self.memory_limit)?;
        let (w, h) = (yuv.width as u32, yuv.height as u32);
        Ok((yuv.y, yuv.u, yuv.v, w, h))
    }

    fn decode_still_rgba(&self) -> Result<Vec<u8>, DecodeError> {
        let Parsed::Still {
            width,
            height,
            alph,
            bitstream,
            ..
        } = &self.parsed
        else {
            return Err(invalid("not a still image"));
        };
        let (bs_start, bs_end, is_vp8l) = *bitstream;
        let payload = self
            .data
            .get(bs_start..bs_end)
            .ok_or_else(|| invalid("bitstream range out of bounds"))?;
        if is_vp8l {
            let (pixels, w, h, _) = vp8l::decode(payload, self.memory_limit)?;
            let rgba_len = pixels
                .len()
                .checked_mul(4)
                .ok_or_else(|| DecodeError::LimitExceeded("pixel count overflow".to_owned()))?;
            // The decoded ARGB pixels stay live while the RGBA copy is built.
            let combined = rgba_len
                .checked_mul(2)
                .ok_or_else(|| DecodeError::LimitExceeded("pixel count overflow".to_owned()))?;
            if combined > self.memory_limit {
                return Err(DecodeError::LimitExceeded(
                    "decoded image exceeds memory limit".to_owned(),
                ));
            }
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_len).map_err(|_| {
                DecodeError::LimitExceeded("decoded image exceeds memory".to_owned())
            })?;
            for px in pixels {
                rgba.push(((px >> 16) & 0xff) as u8);
                rgba.push(((px >> 8) & 0xff) as u8);
                rgba.push((px & 0xff) as u8);
                rgba.push(((px >> 24) & 0xff) as u8);
            }
            let _ = (w, h);
            return Ok(rgba);
        }
        let yuv = vp8::decode_intra(payload, self.memory_limit)?;
        let mut rgba = yuv_to_rgba(&yuv, self.memory_limit)?;
        drop(yuv);
        if let Some((a_start, a_end)) = alph {
            let alpha_data = self
                .data
                .get(*a_start..*a_end)
                .ok_or_else(|| invalid("alpha range out of bounds"))?;
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .ok_or_else(|| DecodeError::LimitExceeded("alpha size overflow".to_owned()))?;
            let combined = rgba
                .len()
                .checked_add(expected)
                .ok_or_else(|| DecodeError::LimitExceeded("alpha size overflow".to_owned()))?;
            if combined > self.memory_limit {
                return Err(DecodeError::LimitExceeded(
                    "decoded alpha exceeds memory limit".to_owned(),
                ));
            }
            let remaining = self.memory_limit.saturating_sub(rgba.len());
            let alpha =
                decode_alpha_chunk(alpha_data, *width as usize, *height as usize, remaining)?;
            for (px, &a) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(alpha.iter()) {
                px[3] = a;
            }
        }
        Ok(rgba)
    }

    fn decode_frame_rgba(&self, frame: &FrameDesc) -> Result<Vec<u8>, DecodeError> {
        let inner = self
            .data
            .get(frame.payload_start..frame.payload_end)
            .ok_or_else(|| invalid("frame range out of bounds"))?;
        let (retained_metadata, canvas_bytes) = match &self.parsed {
            Parsed::Animated { frames, .. } => {
                let retained = frames
                    .capacity()
                    .saturating_mul(std::mem::size_of::<FrameDesc>());
                (retained, self.canvas.as_ref().map_or(0, Vec::len))
            }
            Parsed::Still { .. } => {
                return Err(invalid("not an animated image"));
            }
        };
        let base_bytes = canvas_bytes
            .checked_add(retained_metadata)
            .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))?;
        decode_subchunks_rgba(inner, frame.w, frame.h, self.memory_limit, base_bytes)
    }
}

fn check_canvas(w: u32, h: u32, limit: usize) -> Result<(), DecodeError> {
    if w == 0 || h == 0 {
        return Err(invalid("zero canvas dimension"));
    }
    let pixels = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))?;
    if pixels > u32::MAX as usize {
        return Err(invalid("canvas pixel count exceeds u32 range"));
    }
    if pixels
        .checked_mul(4)
        .ok_or_else(|| DecodeError::LimitExceeded("canvas size overflow".to_owned()))?
        > limit
    {
        return Err(DecodeError::LimitExceeded(
            "decoded canvas exceeds memory limit".to_owned(),
        ));
    }
    Ok(())
}

fn frame_has_alpha(inner: &[u8]) -> bool {
    let mut pos = 0_usize;
    while pos + 8 <= inner.len() {
        let fourcc = &inner[pos..pos + 4];
        let size = u32::from_le_bytes([
            inner[pos + 4],
            inner[pos + 5],
            inner[pos + 6],
            inner[pos + 7],
        ]) as usize;
        let start = pos + 8;
        let end = start.saturating_add(size);
        if end > inner.len() {
            return false;
        }
        if fourcc == b"ALPH" {
            return true;
        }
        if fourcc == b"VP8L"
            && let Ok((_, _, alpha)) = vp8l::parse_header(&inner[start..end])
            && alpha
        {
            return true;
        }
        pos = end + (size & 1);
    }
    false
}

#[allow(
    clippy::too_many_lines,
    reason = "frame subchunk scanning validates metadata, dimensions, alpha and memory limits in one pass"
)]
fn decode_subchunks_rgba(
    inner: &[u8],
    w: usize,
    h: usize,
    limit: usize,
    base_bytes: usize,
) -> Result<Vec<u8>, DecodeError> {
    let available = limit.checked_sub(base_bytes).ok_or_else(|| {
        DecodeError::LimitExceeded("decoded frame exceeds memory limit".to_owned())
    })?;
    let frame_bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
    let frame_peak = frame_bytes
        .checked_mul(2)
        .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
    if frame_peak > available {
        return Err(DecodeError::LimitExceeded(
            "decoded frame exceeds memory limit".to_owned(),
        ));
    }
    let mut alph: Option<&[u8]> = None;
    let mut bitstream: Option<&[u8]> = None;
    let mut is_vp8l = false;
    // Scan the frame's subchunks in place: no descriptor vector is retained
    // while the canvas and caller buffers are live.
    let mut pos = 0_usize;
    while pos + 8 <= inner.len() {
        let fourcc = &inner[pos..pos + 4];
        let size = u32::from_le_bytes([
            inner[pos + 4],
            inner[pos + 5],
            inner[pos + 6],
            inner[pos + 7],
        ]) as usize;
        let start = pos + 8;
        let end = start
            .checked_add(size)
            .ok_or_else(|| invalid("subchunk size overflow"))?;
        let padded_end = end
            .checked_add(size & 1)
            .ok_or_else(|| invalid("subchunk size overflow"))?;
        if padded_end > inner.len() {
            return Err(invalid("subchunk padding extends past frame"));
        }
        let payload = &inner[start..end];
        match fourcc {
            b"ALPH" => {
                if alph.is_some() {
                    return Err(invalid("duplicate frame alpha subchunk"));
                }
                alph = Some(payload);
            }
            b"VP8L" => {
                if bitstream.is_some() {
                    return Err(invalid("duplicate frame bitstream subchunk"));
                }
                bitstream = Some(payload);
                is_vp8l = true;
            }
            b"VP8 " => {
                if bitstream.is_some() {
                    return Err(invalid("duplicate frame bitstream subchunk"));
                }
                bitstream = Some(payload);
                is_vp8l = false;
            }
            _ => {}
        }
        pos = padded_end;
    }
    if pos != inner.len() {
        return Err(invalid("trailing bytes after frame subchunks"));
    }
    let payload = bitstream.ok_or_else(|| invalid("frame has no bitstream subchunk"))?;
    if is_vp8l {
        let (fw, fh, _) = vp8l::parse_header(payload)?;
        if fw as usize != w || fh as usize != h {
            return Err(invalid("vp8l frame header size does not match anmf size"));
        }
        let (pixels, _, _, _) = vp8l::decode(payload, available)?;
        if pixels.len() != w * h {
            return Err(invalid("vp8l frame size does not match anmf size"));
        }
        let rgba_len = pixels
            .len()
            .checked_mul(4)
            .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
        let combined = rgba_len
            .checked_mul(2)
            .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
        if combined > available {
            return Err(DecodeError::LimitExceeded(
                "decoded frame exceeds memory limit".to_owned(),
            ));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(rgba_len)
            .map_err(|_| DecodeError::LimitExceeded("frame exceeds memory".to_owned()))?;
        for px in pixels {
            out.push(((px >> 16) & 0xff) as u8);
            out.push(((px >> 8) & 0xff) as u8);
            out.push((px & 0xff) as u8);
            out.push(((px >> 24) & 0xff) as u8);
        }
        return Ok(out);
    }
    let (fw, fh) = vp8::frame_dimensions(payload)?;
    if fw as usize != w || fh as usize != h {
        return Err(invalid("vp8 frame header size does not match anmf size"));
    }
    let yuv = vp8::decode_intra(payload, available)?;
    let mut out = yuv_to_rgba(&yuv, available)?;
    drop(yuv);
    if let Some(alpha_data) = alph {
        let expected = w
            .checked_mul(h)
            .ok_or_else(|| DecodeError::LimitExceeded("alpha size overflow".to_owned()))?;
        let combined = out
            .len()
            .checked_add(expected)
            .ok_or_else(|| DecodeError::LimitExceeded("alpha size overflow".to_owned()))?;
        if combined > available {
            return Err(DecodeError::LimitExceeded(
                "decoded alpha exceeds memory limit".to_owned(),
            ));
        }
        let remaining = available.saturating_sub(out.len());
        let alpha = decode_alpha_chunk(alpha_data, w, h, remaining)?;
        for (px, &a) in out.as_chunks_mut::<4>().0.iter_mut().zip(alpha.iter()) {
            px[3] = a;
        }
    }
    Ok(out)
}

/// Decode an ALPH chunk payload (header byte + alpha bitstream) into
/// per-pixel alpha values with the signalled filter inverted.
#[allow(
    clippy::many_single_char_names,
    reason = "alpha filter geometry follows the RFC 9649 figure 11 A/B/C/X notation"
)]
fn decode_alpha_chunk(
    payload: &[u8],
    w: usize,
    h: usize,
    limit: usize,
) -> std::result::Result<Vec<u8>, DecodeError> {
    let Some((&header, rest)) = payload.split_first() else {
        return Err(invalid("empty alpha chunk"));
    };
    let filter = (header >> 2) & 0x3;
    let compression = header & 0x3;
    let expected = w
        .checked_mul(h)
        .ok_or_else(|| DecodeError::LimitExceeded("alpha plane size overflow".to_owned()))?;
    if expected > limit {
        return Err(DecodeError::LimitExceeded(
            "alpha plane exceeds memory limit".to_owned(),
        ));
    }
    let raw = match compression {
        0 => {
            if rest.len() != expected {
                return Err(invalid("alpha plane size mismatch"));
            }
            let mut raw = Vec::new();
            raw.try_reserve_exact(expected)
                .map_err(|_| DecodeError::LimitExceeded("alpha plane exceeds memory".to_owned()))?;
            raw.extend_from_slice(rest);
            raw
        }
        1 => vp8l::decode_alpha_stream(rest, w, h, limit)?,
        _ => return Err(invalid("unknown alpha compression method")),
    };
    if raw.len() != expected {
        return Err(invalid("alpha plane size mismatch"));
    }
    if filter == 0 {
        return Ok(raw);
    }
    let mut out = raw;
    for y in 0..h {
        for x in 0..w {
            let pred: i32 = if x == 0 && y == 0 {
                0
            } else if x == 0 {
                i32::from(out[(y - 1) * w])
            } else if y == 0 {
                i32::from(out[y * w + x - 1])
            } else {
                let a = i32::from(out[y * w + x - 1]);
                let b = i32::from(out[(y - 1) * w + x]);
                let c = i32::from(out[(y - 1) * w + x - 1]);
                match filter {
                    1 => a,
                    2 => b,
                    _ => (a + b - c).clamp(0, 255),
                }
            };
            let idx = y * w + x;
            let v = (pred + i32::from(out[idx])) % 256;
            out[idx] = u8::try_from(v).unwrap_or(0);
        }
    }
    Ok(out)
}

use vp8::DecodedYuv;

fn yuv_to_rgba(yuv: &DecodedYuv, limit: usize) -> Result<Vec<u8>, DecodeError> {
    let (w, h) = (yuv.width, yuv.height);
    let cw = w.div_ceil(2);
    let len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| DecodeError::LimitExceeded("decoded image size overflow".to_owned()))?;
    let source_len = yuv
        .y
        .len()
        .checked_add(yuv.u.len())
        .and_then(|n| n.checked_add(yuv.v.len()))
        .ok_or_else(|| DecodeError::LimitExceeded("decoded image size overflow".to_owned()))?;
    let combined = source_len
        .checked_add(len)
        .ok_or_else(|| DecodeError::LimitExceeded("decoded image size overflow".to_owned()))?;
    if combined > limit {
        return Err(DecodeError::LimitExceeded(
            "decoded image exceeds memory limit".to_owned(),
        ));
    }
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(len)
        .map_err(|_| DecodeError::LimitExceeded("decoded image exceeds memory".to_owned()))?;
    rgba.resize(len, 0);
    let image = fc_yuv::YuvPlanarImage {
        y_plane: &yuv.y,
        y_stride: u32::try_from(w).unwrap_or(u32::MAX),
        u_plane: &yuv.u,
        u_stride: u32::try_from(cw).unwrap_or(u32::MAX),
        v_plane: &yuv.v,
        v_stride: u32::try_from(cw).unwrap_or(u32::MAX),
        width: u32::try_from(w).unwrap_or(u32::MAX),
        height: u32::try_from(h).unwrap_or(u32::MAX),
    };
    fc_yuv::yuv420_to_rgba(
        &image,
        &mut rgba,
        u32::try_from(w * 4).unwrap_or(u32::MAX),
        fc_yuv::YuvRange::Limited,
        fc_yuv::YuvStandardMatrix::Bt601,
    )
    .map_err(|err| invalid(&format!("yuv to rgb conversion failed: {err}")))?;
    Ok(rgba)
}

fn write_rgba_into(rgba: &[u8], dst: &mut [u8], with_alpha: bool) -> Result<(), DecodeError> {
    if with_alpha {
        if dst.len() < rgba.len() {
            return Err(invalid("destination buffer too small"));
        }
        dst[..rgba.len()].copy_from_slice(rgba);
        return Ok(());
    }
    let npixels = rgba.len() / 4;
    let need = npixels
        .checked_mul(3)
        .ok_or_else(|| DecodeError::LimitExceeded("pixel count overflow".to_owned()))?;
    if dst.len() < need {
        return Err(invalid("destination buffer too small"));
    }
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        dst[i * 3..i * 3 + 3].copy_from_slice(&px[..3]);
    }
    Ok(())
}

fn fill_rect(
    canvas: &mut [u8],
    canvas_w: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    rgba: [u8; 4],
) {
    for row in 0..h {
        let start = ((y + row) * canvas_w + x) * 4;
        if let Some(slice) = canvas.get_mut(start..start + w * 4) {
            for px in slice.as_chunks_mut::<4>().0 {
                px.copy_from_slice(&rgba);
            }
        }
    }
}

fn composite_rect(
    canvas: &mut [u8],
    canvas_w: usize,
    frame: &FrameDesc,
    src: &[u8],
    cleared: Option<(usize, usize, usize, usize)>,
) {
    for row in 0..frame.h {
        let cy = frame.y + row;
        let dstart = (cy * canvas_w + frame.x) * 4;
        let sstart = row * frame.w * 4;
        let Some(dst_row) = canvas.get_mut(dstart..dstart + frame.w * 4) else {
            continue;
        };
        let Some(src_row) = src.get(sstart..sstart + frame.w * 4) else {
            continue;
        };
        for (col, (d, s)) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<4>().0)
            .enumerate()
        {
            let src_px = [s[0], s[1], s[2], s[3]];
            let cx = frame.x + col;
            let in_cleared = cleared.is_some_and(|(rx, ry, rw, rh)| {
                cx >= rx && cx < rx + rw && cy >= ry && cy < ry + rh
            });
            if !frame.blend || src_px[3] == 255 || in_cleared {
                *d = src_px;
            } else {
                *d = blend_pixel(src_px, [d[0], d[1], d[2], d[3]]);
            }
        }
    }
}

/// Port of libwebp `WebPAnimDecoder`'s `BlendPixelNonPremult`: the exact
/// integer rounding is part of the animated output contract.
fn blend_pixel(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let src_a = u32::from(src[3]);
    if src_a == 0 {
        return dst;
    }
    let dst_a = u32::from(dst[3]);
    let dst_factor_a = (dst_a * (256 - src_a)) >> 8;
    let blend_a = src_a + dst_factor_a;
    let scale = (1_u32 << 24) / blend_a;
    let mut out = [0_u8; 4];
    out[3] = u8::try_from(blend_a).unwrap_or(255);
    for c in 0..3 {
        let num = u32::from(src[c]) * src_a + u32::from(dst[c]) * dst_factor_a;
        let v = (u64::from(num) * u64::from(scale)) >> 24;
        out[c] = u8::try_from(v.min(255)).unwrap_or(255);
    }
    out
}

/// Packed YUV 4:2:0 planes plus dimensions returned by
/// [`oneshot::decode_yuv420`].
pub type Yuv420Planes = (Vec<u8>, Vec<u8>, Vec<u8>, u32, u32);

/// One-shot decode helpers.
pub mod oneshot {
    use super::{DEFAULT_MEMORY_LIMIT, DecodeError, WebPDecoder};

    /// Decode to packed RGB8. Returns `(pixels, width, height)`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] when `data` is not a decodable WebP file.
    pub fn decode_rgb(data: &[u8]) -> Result<(Vec<u8>, u32, u32), DecodeError> {
        let rgba = decode_rgba_inner(data)?;
        let (w, h) = (rgba.1, rgba.2);
        let rgb_len = rgba
            .0
            .len()
            .checked_div(4)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| DecodeError::LimitExceeded("pixel count overflow".to_owned()))?;
        let combined = rgba
            .0
            .len()
            .checked_add(rgb_len)
            .ok_or_else(|| DecodeError::LimitExceeded("pixel count overflow".to_owned()))?;
        if combined > DEFAULT_MEMORY_LIMIT {
            return Err(DecodeError::LimitExceeded(
                "decoded image exceeds memory limit".to_owned(),
            ));
        }
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(rgb_len)
            .map_err(|_| DecodeError::LimitExceeded("decoded image exceeds memory".to_owned()))?;
        for px in rgba.0.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        Ok((rgb, w, h))
    }

    /// Decode to packed RGBA8. Returns `(pixels, width, height)`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] when `data` is not a decodable WebP file.
    pub fn decode_rgba(data: &[u8]) -> Result<(Vec<u8>, u32, u32), DecodeError> {
        decode_rgba_inner(data)
    }

    /// Decode a still lossy frame to packed YUV 4:2:0 planes.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] for animated or lossless input and for
    /// malformed bitstreams.
    pub fn decode_yuv420(data: &[u8]) -> Result<super::Yuv420Planes, DecodeError> {
        let decoder = WebPDecoder::new(data)?;
        if decoder.is_animated() {
            return Err(DecodeError::Invalid(
                "animated webp has no single yuv frame".to_owned(),
            ));
        }
        decoder.decode_still_yuv()
    }

    fn decode_rgba_inner(data: &[u8]) -> Result<(Vec<u8>, u32, u32), DecodeError> {
        let mut decoder = WebPDecoder::new(data)?;
        let (w, h) = decoder.dimensions();
        if decoder.is_animated() {
            let need = decoder
                .output_buffer_size()
                .ok_or_else(|| DecodeError::LimitExceeded("frame size overflow".to_owned()))?;
            // The output buffer and the decoder's internal canvas/frame peak
            // must fit together under the default limit.
            let remaining = DEFAULT_MEMORY_LIMIT.checked_sub(need).ok_or_else(|| {
                DecodeError::LimitExceeded("decoded image exceeds memory limit".to_owned())
            })?;
            decoder.set_memory_limit(remaining);
            // Reject an oversized canvas before sizing the output buffer.
            decoder.check_next_frame_limit()?;
            let mut native = Vec::new();
            native.try_reserve_exact(need).map_err(|_| {
                DecodeError::LimitExceeded("decoded image exceeds memory".to_owned())
            })?;
            native.resize(need, 0);
            let _ = decoder.read_frame(&mut native)?;
            if decoder.has_alpha() {
                return Ok((native, w, h));
            }
            let rgba_len = native.len() / 3 * 4;
            let canvas_bytes = decoder.canvas.as_ref().map_or(0, Vec::len);
            let combined = canvas_bytes
                .checked_add(native.len())
                .and_then(|n| n.checked_add(rgba_len))
                .ok_or_else(|| DecodeError::LimitExceeded("pixel count overflow".to_owned()))?;
            if combined > DEFAULT_MEMORY_LIMIT {
                return Err(DecodeError::LimitExceeded(
                    "decoded image exceeds memory limit".to_owned(),
                ));
            }
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_len).map_err(|_| {
                DecodeError::LimitExceeded("decoded image exceeds memory".to_owned())
            })?;
            for px in native.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            return Ok((rgba, w, h));
        }
        decoder.read_image_rgba()
    }
}

impl WebPDecoder<'_> {
    fn read_image_rgba(&mut self) -> Result<(Vec<u8>, u32, u32), DecodeError> {
        self.check_limit()?;
        let rgba = self.decode_still_rgba()?;
        let (w, h) = self.dimensions();
        Ok((rgba, w, h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_index_is_bounded_by_the_metadata_budget() {
        let max_chunks = METADATA_BUDGET / std::mem::size_of::<Chunk>().max(1);
        let len = 12 + 8 * (max_chunks + 1);
        let mut bytes = vec![0_u8; len];
        bytes[0..4].copy_from_slice(b"RIFF");
        let riff_size = u32::try_from(len - 8).unwrap_or(0);
        bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
        bytes[8..12].copy_from_slice(b"WEBP");
        assert!(matches!(
            chunks_of(&bytes, METADATA_BUDGET),
            Err(DecodeError::LimitExceeded(_))
        ));

        // A frame index cannot reuse budget already held by the chunk index:

        // VP8X (animated, 1x1) + zero-length chunks + ANIM + ANMF = max-1.
        let mut combined = Vec::new();
        let preamble = 12 + 18 + 8 * (max_chunks - 4);
        combined.resize(preamble, 0_u8);
        combined[0..4].copy_from_slice(b"RIFF");
        combined[8..12].copy_from_slice(b"WEBP");
        combined[12..16].copy_from_slice(b"VP8X");
        combined[16..20].copy_from_slice(&10_u32.to_le_bytes());
        combined[20] = 0x02; // animation flag, 1x1 canvas
        combined.extend_from_slice(b"ANIM");
        combined.extend_from_slice(&6_u32.to_le_bytes());
        combined.extend_from_slice(&[0_u8; 6]);
        combined.extend_from_slice(b"ANMF");
        combined.extend_from_slice(&16_u32.to_le_bytes());
        combined.extend_from_slice(&[0_u8; 15]);
        combined.push(0x02);
        let riff_size = u32::try_from(combined.len() - 8).unwrap_or(0);
        combined[4..8].copy_from_slice(&riff_size.to_le_bytes());
        assert!(matches!(
            WebPDecoder::new(&combined),
            Err(DecodeError::LimitExceeded(_))
        ));
    }

    #[test]
    fn container_rejects_trailing_bytes_and_missing_padding() {
        // One valid empty chunk followed by four trailing bytes inside RIFF.
        let mut riff = vec![0_u8; 24];
        riff[0..4].copy_from_slice(b"RIFF");
        riff[4..8].copy_from_slice(&16_u32.to_le_bytes());
        riff[8..12].copy_from_slice(b"WEBP");
        assert!(matches!(
            chunks_of(&riff, METADATA_BUDGET),
            Err(DecodeError::Invalid(_))
        ));

        // Valid subchunk followed by trailing incomplete bytes.
        let mut subchunks = vec![0_u8; 11];
        assert!(matches!(
            decode_subchunks_rgba(&subchunks, 1, 1, 1024, 0),
            Err(DecodeError::Invalid(_))
        ));
        // Odd-sized final subchunk with its pad byte missing.
        subchunks.clear();
        subchunks.extend_from_slice(b"VP8 ");
        subchunks.extend_from_slice(&1_u32.to_le_bytes());
        subchunks.push(0);
        assert!(matches!(
            decode_subchunks_rgba(&subchunks, 1, 1, 1024, 0),
            Err(DecodeError::Invalid(_))
        ));
    }
}
