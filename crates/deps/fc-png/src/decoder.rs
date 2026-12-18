//! PNG/APNG decoding: chunk state machine, header pre-scan and row-wise
//! unfiltering into the caller's buffer.

use std::io::Read;

use crate::{BitDepth, ColorType, DecodingError, Transformations, filter, filter_bpp};

/// The eight-byte PNG signature.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Maximum legal chunk length (2^31 - 1 per RFC 2083).
const MAX_CHUNK_LENGTH: u32 = 0x7FFF_FFFF;

/// Adam7 passes as `(x start, y start, x step, y step)`.
const ADAM7: [(u32, u32, u32, u32); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// Memory ceiling for one decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum bytes for decompressed data and auxiliary allocations.
    pub bytes: usize,
}

impl Default for Limits {
    /// No limit unless a caller asks for one: the staging buffers are
    /// proportional to the image dimensions the caller already validated, and
    /// the replaced `png` crate likewise never counted the caller's full frame
    /// buffer. Callers handling untrusted dimensions validate them first (the
    /// pipeline plan) or set an explicit limit (animation decoding).
    fn default() -> Self {
        Self { bytes: usize::MAX }
    }
}

/// Decoder options that are not memory limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    skip_ancillary_crc_failures: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            skip_ancillary_crc_failures: true,
        }
    }
}

impl DecodeOptions {
    /// When `true` (the default), an ancillary chunk with a bad CRC is skipped
    /// and decoding continues. When `false`, the CRC mismatch is an error.
    pub const fn set_skip_ancillary_crc_failures(&mut self, skip: bool) {
        self.skip_ancillary_crc_failures = skip;
    }
}

/// Transparency metadata from a `tRNS` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trns {
    /// The single transparent greyscale sample.
    Grayscale(u16),
    /// The transparent truecolour sample.
    Rgb(u16, u16, u16),
    /// Per-palette-entry alpha values (shorter than the palette means opaque).
    Palette(Vec<u8>),
}

/// `acTL` animation metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimationControl {
    /// Number of frames, including a default image that is part of the animation.
    pub num_frames: u32,
    /// Number of plays; zero means infinite.
    pub num_plays: u32,
}

/// `fcTL` frame disposal operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisposeOp {
    /// Leave the frame on the canvas.
    None,
    /// Clear the frame rectangle to transparent black.
    Background,
    /// Restore the canvas region covered by the frame.
    Previous,
}

/// `fcTL` frame blend operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOp {
    /// Replace the canvas pixels with the frame.
    Source,
    /// Alpha-composite the frame over the canvas.
    Over,
}

/// `fcTL` frame metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameControl {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame left offset on the canvas.
    pub x_offset: u32,
    /// Frame top offset on the canvas.
    pub y_offset: u32,
    /// Delay numerator.
    pub delay_num: u16,
    /// Delay denominator (zero means hundredths of a second).
    pub delay_den: u16,
    /// What to do with the frame region after it is displayed.
    pub dispose_op: DisposeOp,
    /// How to combine the frame with the canvas.
    pub blend_op: BlendOp,
}

/// `IHDR` and header-chunk metadata.
#[derive(Debug, Clone)]
pub struct Info {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Colour type exactly as stored in `IHDR`.
    pub color_type: ColorType,
    /// Bit depth exactly as stored in `IHDR`.
    pub bit_depth: BitDepth,
    /// Parsed `tRNS` chunk, if any.
    pub trns: Option<Trns>,
    /// Parsed `acTL` chunk, if any.
    pub animation_control: Option<AnimationControl>,
    /// The `fcTL` seen before `IDAT`, if any: the default image is then frame zero.
    pub frame_control: Option<FrameControl>,
    /// Whether `IHDR` selected Adam7 interlacing.
    pub(crate) interlaced: bool,
    /// Raw `PLTE` entries (RGB triples).
    pub(crate) palette: Option<Vec<u8>>,
}

impl Info {
    /// The `acTL` animation metadata, if the image is animated.
    #[must_use]
    pub fn animation_control(&self) -> Option<&AnimationControl> {
        self.animation_control.as_ref()
    }

    /// The `fcTL` metadata read before `IDAT`, if the default image is frame zero.
    #[must_use]
    pub fn frame_control(&self) -> Option<&FrameControl> {
        self.frame_control.as_ref()
    }
}

/// Metadata for one decoded frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Output colour type after transformations.
    pub color_type: ColorType,
    /// Output bit depth after transformations.
    pub bit_depth: BitDepth,
    /// Output row stride in bytes.
    pub line_size: usize,
}

impl FrameInfo {
    /// Output bytes for the whole frame (`line_size * height`).
    #[must_use]
    pub fn buffer_size(&self) -> usize {
        self.line_size
            .saturating_mul(usize::try_from(self.height).unwrap_or(usize::MAX))
    }
}

/// Chunk header plus the unread payload/CRC state of the current chunk.
struct CurrentChunk {
    kind: [u8; 4],
    remaining: u32,
    crc: u32,
}

/// Pull-based PNG chunk reader: one chunk at a time, CRC updated as data is
/// consumed, so IDAT payloads never need to be buffered whole by the parser.
struct ChunkStream<R> {
    source: R,
    current: Option<CurrentChunk>,
}

impl<R: Read> ChunkStream<R> {
    const fn new(source: R) -> Self {
        Self {
            source,
            current: None,
        }
    }

    /// Reads the next chunk header into `current`.
    fn start_chunk(&mut self) -> Result<(), DecodingError> {
        if self.current.is_some() {
            return Err(DecodingError::Format(
                "chunk started before the previous one ended",
            ));
        }
        let mut header = [0_u8; 8];
        self.source.read_exact(&mut header)?;
        let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if length > MAX_CHUNK_LENGTH {
            return Err(DecodingError::Format("chunk length exceeds 2^31-1"));
        }
        let kind = [header[4], header[5], header[6], header[7]];
        self.current = Some(CurrentChunk {
            kind,
            remaining: length,
            crc: fc_deflate::crc32(&kind),
        });
        Ok(())
    }

    fn current_kind(&self) -> Option<[u8; 4]> {
        self.current.as_ref().map(|chunk| chunk.kind)
    }

    fn current_length(&self) -> Option<u32> {
        self.current.as_ref().map(|chunk| {
            // `remaining` plus what was already consumed is the header length;
            // callers only use this before consuming any data.
            chunk.remaining
        })
    }

    /// Reads exactly `out.len()` payload bytes.
    fn read_into(&mut self, out: &mut [u8]) -> Result<(), DecodingError> {
        let current = self
            .current
            .as_mut()
            .ok_or(DecodingError::Format("no chunk in progress"))?;
        let length = u32::try_from(out.len())
            .map_err(|_| DecodingError::Format("chunk read is too large"))?;
        if length > current.remaining {
            return Err(DecodingError::Format("chunk read exceeds its length"));
        }
        self.source.read_exact(out)?;
        current.crc = fc_deflate::crc32_update(current.crc, out);
        current.remaining -= length;
        Ok(())
    }

    /// Appends the rest of the payload, failing before allocating past `cap`.
    fn append_remaining(&mut self, out: &mut Vec<u8>, cap: usize) -> Result<(), DecodingError> {
        let remaining = self
            .current
            .as_ref()
            .ok_or(DecodingError::Format("no chunk in progress"))?
            .remaining;
        let length = usize::try_from(remaining).map_err(|_| DecodingError::LimitsExceeded)?;
        let total = out
            .len()
            .checked_add(length)
            .ok_or(DecodingError::LimitsExceeded)?;
        if total > cap {
            return Err(DecodingError::LimitsExceeded);
        }
        out.reserve(length.min(32 * 1024));
        let mut buffer = vec![0_u8; 32 * 1024];
        let step = u32::try_from(buffer.len()).unwrap_or(u32::MAX);
        let mut left = remaining;
        while left > 0 {
            let take = left.min(step);
            let take_length = usize::try_from(take).map_err(|_| DecodingError::LimitsExceeded)?;
            self.read_into(&mut buffer[..take_length])?;
            out.extend_from_slice(&buffer[..take_length]);
            left -= take;
        }
        Ok(())
    }

    /// Discards the rest of the payload while keeping the CRC up to date.
    fn skip_remaining(&mut self) -> Result<(), DecodingError> {
        let mut buffer = vec![0_u8; 32 * 1024];
        loop {
            let remaining = self
                .current
                .as_ref()
                .ok_or(DecodingError::Format("no chunk in progress"))?
                .remaining;
            if remaining == 0 {
                return Ok(());
            }
            let take = remaining.min(u32::try_from(buffer.len()).unwrap_or(u32::MAX));
            let take_length = usize::try_from(take).map_err(|_| DecodingError::LimitsExceeded)?;
            self.read_into(&mut buffer[..take_length])?;
        }
    }

    /// Reads the stored CRC and compares it. With `lenient`, a mismatch in an
    /// ancillary chunk is reported as `Ok(false)` (the chunk is dropped).
    fn end_chunk_with_policy(&mut self, lenient: bool) -> Result<bool, DecodingError> {
        let current = self
            .current
            .take()
            .ok_or(DecodingError::Format("no chunk in progress"))?;
        let mut stored = [0_u8; 4];
        self.source.read_exact(&mut stored)?;
        if u32::from_be_bytes(stored) == current.crc {
            return Ok(true);
        }
        if lenient && is_ancillary(current.kind) {
            return Ok(false);
        }
        Err(DecodingError::CrcMismatch {
            chunk: current.kind,
        })
    }

    /// Ends a critical chunk: its CRC must always match.
    fn end_chunk(&mut self) -> Result<(), DecodingError> {
        self.end_chunk_with_policy(false).map(|_matched| ())
    }
}

/// Whether the chunk type's first letter is lowercase (ancillary bit).
const fn is_ancillary(kind: [u8; 4]) -> bool {
    kind[0] & 0x20 != 0
}

/// Whether the chunk type's first letter is uppercase (critical bit).
const fn is_critical(kind: [u8; 4]) -> bool {
    !is_ancillary(kind)
}

/// Output colour layout after the requested transformations.
#[derive(Debug, Clone, Copy)]
struct OutputLayout {
    color: ColorType,
    depth: BitDepth,
    bytes_per_pixel: usize,
}

/// How one source scanline becomes output samples.
#[derive(Debug, Clone, Copy)]
enum RowTransform {
    /// Samples already have their output width; copy.
    Copy,
    /// 16-bit samples keep only their high byte.
    Strip16,
    /// Sub-byte greyscale scaled to 8 bits.
    GraySub8(u8),
    /// Sub-byte greyscale scaled to 8 bits, with `tRNS` alpha.
    GraySub8Trns(u8, u16),
    /// Palette lookup to RGB.
    IndexedRgb,
    /// Palette lookup to RGBA.
    IndexedRgba,
    /// Greyscale plus `tRNS` alpha, 8-bit samples.
    GrayAlpha8(u16),
    /// Greyscale plus `tRNS` alpha, 16-bit samples.
    GrayAlpha16(u16),
    /// Greyscale plus `tRNS` alpha, 16-bit stripped to 8.
    GrayAlpha16To8(u16),
    /// Truecolour plus `tRNS` alpha, 8-bit samples.
    RgbAlpha8([u16; 3]),
    /// Truecolour plus `tRNS` alpha, 16-bit samples.
    RgbAlpha16([u16; 3]),
    /// Truecolour plus `tRNS` alpha, 16-bit stripped to 8.
    RgbAlpha16To8([u16; 3]),
}

/// Computes the post-transform output layout.
fn output_layout(info: &Info, transformations: Transformations) -> OutputLayout {
    let expand = transformations.contains(Transformations::EXPAND);
    let strip = transformations.contains(Transformations::STRIP_16);
    let mut color = info.color_type;
    let mut depth = info.bit_depth;
    if expand {
        match color {
            ColorType::Indexed => {
                color = if info.trns.is_some() {
                    ColorType::Rgba
                } else {
                    ColorType::Rgb
                };
                depth = BitDepth::Eight;
            }
            ColorType::Grayscale => {
                if matches!(depth, BitDepth::One | BitDepth::Two | BitDepth::Four) {
                    depth = BitDepth::Eight;
                }
                if info.trns.is_some() {
                    color = ColorType::GrayscaleAlpha;
                }
            }
            ColorType::Rgb => {
                if info.trns.is_some() {
                    color = ColorType::Rgba;
                }
            }
            ColorType::GrayscaleAlpha | ColorType::Rgba => {}
        }
    }
    if strip && depth == BitDepth::Sixteen {
        depth = BitDepth::Eight;
    }
    let channels = color.channels();
    let sample_bytes = depth.sample_bytes();
    OutputLayout {
        color,
        depth,
        bytes_per_pixel: channels.saturating_mul(sample_bytes),
    }
}

/// Selects the per-row conversion for the requested transformations.
fn row_transform(info: &Info, transformations: Transformations) -> RowTransform {
    let expand = transformations.contains(Transformations::EXPAND);
    let strip = transformations.contains(Transformations::STRIP_16);
    let sixteen = info.bit_depth == BitDepth::Sixteen;
    if !expand {
        return if sixteen && strip {
            RowTransform::Strip16
        } else {
            RowTransform::Copy
        };
    }
    match info.color_type {
        ColorType::Indexed => match info.trns {
            Some(Trns::Palette(_)) => RowTransform::IndexedRgba,
            _ => RowTransform::IndexedRgb,
        },
        ColorType::Grayscale => {
            let scale = match info.bit_depth {
                BitDepth::One => Some(255),
                BitDepth::Two => Some(85),
                BitDepth::Four => Some(17),
                BitDepth::Eight | BitDepth::Sixteen => None,
            };
            if let Some(scale) = scale {
                return if let Some(Trns::Grayscale(value)) = info.trns {
                    RowTransform::GraySub8Trns(scale, value)
                } else {
                    RowTransform::GraySub8(scale)
                };
            }
            if let Some(Trns::Grayscale(value)) = info.trns {
                return match (sixteen, strip) {
                    (false, _) => RowTransform::GrayAlpha8(value),
                    (true, false) => RowTransform::GrayAlpha16(value),
                    (true, true) => RowTransform::GrayAlpha16To8(value),
                };
            }
            if sixteen && strip {
                RowTransform::Strip16
            } else {
                RowTransform::Copy
            }
        }
        ColorType::Rgb => {
            if let Some(Trns::Rgb(red, green, blue)) = info.trns {
                let transparent = [red, green, blue];
                return match (sixteen, strip) {
                    (false, _) => RowTransform::RgbAlpha8(transparent),
                    (true, false) => RowTransform::RgbAlpha16(transparent),
                    (true, true) => RowTransform::RgbAlpha16To8(transparent),
                };
            }
            if sixteen && strip {
                RowTransform::Strip16
            } else {
                RowTransform::Copy
            }
        }
        ColorType::GrayscaleAlpha | ColorType::Rgba => {
            if sixteen && strip {
                RowTransform::Strip16
            } else {
                RowTransform::Copy
            }
        }
    }
}

/// Reads one PNG/APNG stream.
pub struct Reader<R: Read> {
    stream: ChunkStream<R>,
    info: Info,
    limits: Limits,
    skip_ancillary_crc_failures: bool,
    layout: OutputLayout,
    transform: RowTransform,
    next_sequence: u32,
    pending_control: Option<FrameControl>,
    remaining_frames: u32,
    finished: bool,
    image_decoded: bool,
}

impl<R: Read> Reader<R> {
    /// Header metadata.
    #[must_use]
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// The post-transform output colour type and bit depth.
    #[must_use]
    pub fn output_color_type(&self) -> (ColorType, BitDepth) {
        (self.layout.color, self.layout.depth)
    }

    /// Bytes needed for one full-canvas frame, or `None` if the size overflows
    /// `isize` (the largest buffer a Rust allocation can hold).
    #[must_use]
    pub fn output_buffer_size(&self) -> Option<usize> {
        let width = usize::try_from(self.info.width).ok()?;
        let height = usize::try_from(self.info.height).ok()?;
        let size = width
            .checked_mul(height)?
            .checked_mul(self.layout.bytes_per_pixel)?;
        (size <= isize::MAX.unsigned_abs()).then_some(size)
    }

    /// Decodes the next frame into `buffer`.
    ///
    /// # Errors
    ///
    /// Returns an error for truncated or corrupt streams, unsupported chunk
    /// layouts, a buffer smaller than the frame, or data exceeding [`Limits`].
    pub fn next_frame(&mut self, buffer: &mut [u8]) -> Result<FrameInfo, DecodingError> {
        if self.finished || self.remaining_frames == 0 {
            return Err(DecodingError::Parameter(
                "PNG stream is finished".to_owned(),
            ));
        }
        // Ancillary chunks may sit between a frame control and its data; skip
        // them exactly like the header scan does.
        let kind = loop {
            if self.stream.current.is_none() {
                self.stream.start_chunk()?;
            }
            let kind = self
                .stream
                .current_kind()
                .ok_or(DecodingError::Format("chunk stream ended unexpectedly"))?;
            if kind == *b"IDAT" || kind == *b"fdAT" {
                break kind;
            }
            if is_critical(kind) {
                return Err(DecodingError::Parameter(
                    "no image data to decode".to_owned(),
                ));
            }
            self.stream.skip_remaining()?;
            self.stream.end_chunk_with_policy(self.lenient_crc())?;
        };
        if kind == *b"IDAT" {
            if self.image_decoded {
                return Err(DecodingError::Parameter(
                    "image data was already decoded".to_owned(),
                ));
            }
        } else if self.pending_control.is_none() {
            return Err(DecodingError::Format("fdAT without a frame control"));
        }
        let (frame_width, frame_height) = match self.pending_control {
            Some(control) => (control.width, control.height),
            None => (self.info.width, self.info.height),
        };
        // Downstream sizes its scratch with the canvas and expects interlaced
        // sub-frames to be rejected through a line-size mismatch. Full-canvas
        // frames are fine; reject only sub-frames explicitly instead of
        // relying on a heuristic.
        if self.info.interlaced
            && self.info.animation_control.is_some()
            && (frame_width != self.info.width || frame_height != self.info.height)
        {
            return Err(DecodingError::Parameter(
                "interlaced APNG sub-frames are not supported".to_owned(),
            ));
        }
        let raw_len = filtered_size(
            frame_width,
            frame_height,
            self.info.color_type,
            self.info.bit_depth,
            self.info.interlaced,
        )
        .ok_or_else(|| {
            DecodingError::Parameter("frame dimensions overflow the address space".to_owned())
        })?;
        if raw_len > self.limits.bytes {
            return Err(DecodingError::LimitsExceeded);
        }
        let row_out = usize::try_from(frame_width)
            .ok()
            .and_then(|width| width.checked_mul(self.layout.bytes_per_pixel))
            .ok_or(DecodingError::LimitsExceeded)?;
        let out_len = usize::try_from(frame_height)
            .ok()
            .and_then(|height| row_out.checked_mul(height))
            .ok_or(DecodingError::LimitsExceeded)?;
        if out_len > self.limits.bytes {
            return Err(DecodingError::LimitsExceeded);
        }
        if buffer.len() < out_len {
            return Err(DecodingError::Parameter(
                "output buffer is smaller than the frame".to_owned(),
            ));
        }
        let compressed = self.collect_frame_data(kind)?;
        let raw = fc_deflate::zlib_decompress(&compressed, raw_len)?;
        drop(compressed);
        if raw.len() != raw_len {
            return Err(DecodingError::Format(
                "decompressed image data has the wrong length",
            ));
        }
        self.render_frame(&raw, &mut buffer[..out_len], frame_width, frame_height)?;
        if kind == *b"IDAT" {
            self.image_decoded = true;
        }
        self.remaining_frames = self.remaining_frames.saturating_sub(1);
        // A frame control belongs to exactly one data sequence: a later fdAT
        // needs a fresh fcTL.
        self.pending_control = None;
        Ok(FrameInfo {
            width: frame_width,
            height: frame_height,
            color_type: self.layout.color,
            bit_depth: self.layout.depth,
            line_size: row_out,
        })
    }

    /// Advances to the next APNG frame control without inflating the previous
    /// frame's payload.
    ///
    /// # Errors
    ///
    /// Returns [`DecodingError::Parameter`] at the end of the animation, and a
    /// format error for corrupt chunk streams or sequence numbers.
    pub fn next_frame_info(&mut self) -> Result<&FrameControl, DecodingError> {
        if self.finished {
            return Err(DecodingError::Parameter("no more APNG frames".to_owned()));
        }
        if self.stream.current.is_none() {
            self.stream.start_chunk()?;
        }
        let mut skipped_frame = false;
        loop {
            let kind = self
                .stream
                .current_kind()
                .ok_or(DecodingError::Format("chunk stream ended unexpectedly"))?;
            if kind == *b"IDAT" || kind == *b"fdAT" {
                self.skip_data_chunk(kind)?;
                skipped_frame = true;
                if self.stream.current.is_none() {
                    self.stream.start_chunk()?;
                }
                continue;
            }
            if skipped_frame {
                // One whole data sequence was skipped instead of decoded.
                self.remaining_frames = self.remaining_frames.saturating_sub(1);
                skipped_frame = false;
            }
            if kind == *b"fcTL" {
                let length = self
                    .stream
                    .current_length()
                    .ok_or(DecodingError::Format("no chunk in progress"))?;
                if let Some(control) = self.read_fctl(length)? {
                    self.pending_control = Some(control);
                    return self.pending_control_ref();
                }
                if self.stream.current.is_none() {
                    self.stream.start_chunk()?;
                }
                continue;
            }
            if kind == *b"IEND" {
                if self.stream.current_length() != Some(0) {
                    return Err(DecodingError::Format("IEND chunk carries data"));
                }
                self.stream.skip_remaining()?;
                self.stream.end_chunk()?;
                self.finished = true;
                if self.info.animation_control.is_some() && self.remaining_frames > 0 {
                    return Err(DecodingError::Format(
                        "APNG ended before all declared frames were read",
                    ));
                }
                return Err(DecodingError::Parameter("no more APNG frames".to_owned()));
            }
            if kind == *b"acTL" {
                return Err(DecodingError::Format("acTL after image data"));
            }
            if is_critical(kind) {
                return Err(DecodingError::Format(
                    "unexpected critical chunk after image data",
                ));
            }
            self.stream.skip_remaining()?;
            self.stream.end_chunk_with_policy(self.lenient_crc())?;
            if self.stream.current.is_none() {
                self.stream.start_chunk()?;
            }
        }
    }

    /// Consumes the rest of the stream up to and including `IEND`, verifying
    /// chunk CRCs but never inflating image data.
    ///
    /// # Errors
    ///
    /// Returns an error for truncated streams, bad CRCs (per the decode
    /// options) or unknown critical chunks.
    pub fn finish(&mut self) -> Result<(), DecodingError> {
        loop {
            if self.stream.current.is_none() {
                if self.finished {
                    return Ok(());
                }
                self.stream.start_chunk()?;
            }
            let kind = self
                .stream
                .current_kind()
                .ok_or(DecodingError::Format("chunk stream ended unexpectedly"))?;
            if kind == *b"IEND" {
                if self.stream.current_length() != Some(0) {
                    return Err(DecodingError::Format("IEND chunk carries data"));
                }
                self.stream.skip_remaining()?;
                self.stream.end_chunk()?;
                self.finished = true;
                return Ok(());
            }
            if kind == *b"fdAT" {
                self.skip_data_chunk(kind)?;
                continue;
            }
            if kind == *b"IDAT" {
                self.stream.skip_remaining()?;
                self.stream.end_chunk()?;
                continue;
            }
            if kind == *b"fcTL" {
                // `finish` may follow a partially read animation: consume the
                // control chunk's sequence number so later fdAT chunks keep
                // their order check. The sequence counts only once the CRC is
                // accepted.
                let mut sequence = [0_u8; 4];
                self.stream.read_into(&mut sequence)?;
                self.stream.skip_remaining()?;
                if self.stream.end_chunk_with_policy(self.lenient_crc())? {
                    self.check_sequence(u32::from_be_bytes(sequence), "fcTL")?;
                }
                continue;
            }
            if kind == *b"acTL" {
                self.stream.skip_remaining()?;
                self.stream.end_chunk_with_policy(self.lenient_crc())?;
                continue;
            }
            if is_critical(kind) {
                return Err(DecodingError::Format("unexpected critical chunk"));
            }
            self.stream.skip_remaining()?;
            self.stream.end_chunk_with_policy(self.lenient_crc())?;
        }
    }

    fn pending_control_ref(&self) -> Result<&FrameControl, DecodingError> {
        self.pending_control
            .as_ref()
            .ok_or_else(|| DecodingError::Parameter("no APNG frame control is pending".to_owned()))
    }

    /// Whether a bad CRC in an ancillary chunk may be skipped.
    fn lenient_crc(&self) -> bool {
        self.skip_ancillary_crc_failures
    }

    fn check_sequence(&mut self, sequence: u32, chunk: &'static str) -> Result<(), DecodingError> {
        if sequence != self.next_sequence {
            return Err(DecodingError::Format(match chunk {
                "fdAT" => "fdAT sequence number out of order",
                _ => "fcTL sequence number out of order",
            }));
        }
        self.next_sequence = self.next_sequence.wrapping_add(1);
        Ok(())
    }

    /// Skips the payload of an `IDAT`/`fdAT` chunk without inflating it.
    fn skip_data_chunk(&mut self, kind: [u8; 4]) -> Result<(), DecodingError> {
        let sequence = if kind == *b"fdAT" {
            let mut sequence = [0_u8; 4];
            self.stream.read_into(&mut sequence)?;
            Some(u32::from_be_bytes(sequence))
        } else {
            None
        };
        self.stream.skip_remaining()?;
        if !self.stream.end_chunk_with_policy(self.lenient_crc())? {
            return Err(DecodingError::Format("fdAT chunk failed its CRC"));
        }
        if let Some(sequence) = sequence {
            self.check_sequence(sequence, "fdAT")?;
        }
        Ok(())
    }

    /// Collects the compressed payload of the current frame.
    fn collect_frame_data(&mut self, kind: [u8; 4]) -> Result<Vec<u8>, DecodingError> {
        // The compressed stream is bounded by the caller's memory budget, not
        // by the filtered size: valid zlib streams can be larger than their
        // payload (stored blocks, empty blocks, wasteful Huffman codes).
        // Inflation itself is still bounded exactly by `zlib_decompress`.
        let cap = self.limits.bytes;
        let mut compressed = Vec::new();
        loop {
            if self.stream.current.is_none() {
                self.stream.start_chunk()?;
            }
            let current = self
                .stream
                .current_kind()
                .ok_or(DecodingError::Format("chunk stream ended unexpectedly"))?;
            if current != kind {
                // Tolerate ancillary metadata embedded between the data chunks
                // of one frame. A control chunk, the other data kind or a
                // critical chunk starts something new and ends this frame.
                if current == *b"fcTL"
                    || current == *b"acTL"
                    || current == *b"IDAT"
                    || current == *b"fdAT"
                    || is_critical(current)
                {
                    break;
                }
                self.stream.skip_remaining()?;
                self.stream.end_chunk_with_policy(self.lenient_crc())?;
                continue;
            }
            if kind == *b"fdAT" {
                let mut sequence = [0_u8; 4];
                self.stream.read_into(&mut sequence)?;
                self.check_sequence(u32::from_be_bytes(sequence), "fdAT")?;
            }
            self.stream.append_remaining(&mut compressed, cap)?;
            if !self.stream.end_chunk_with_policy(self.lenient_crc())? {
                return Err(DecodingError::Format("fdAT chunk failed its CRC"));
            }
        }
        Ok(compressed)
    }

    /// Unfilters, deinterlaces and transforms one frame into `output`.
    fn render_frame(
        &self,
        raw: &[u8],
        output: &mut [u8],
        width: u32,
        height: u32,
    ) -> Result<(), DecodingError> {
        if self.info.interlaced {
            self.render_interlaced(raw, output, width, height)
        } else {
            self.render_sequential(raw, output, width, height)
        }
    }

    fn render_sequential(
        &self,
        raw: &[u8],
        output: &mut [u8],
        width: u32,
        height: u32,
    ) -> Result<(), DecodingError> {
        let channels = self.info.color_type.channels();
        let row_raw = crate::row_bytes(
            usize::try_from(width).map_err(|_| DecodingError::LimitsExceeded)?,
            channels,
            self.info.bit_depth,
        )
        .ok_or(DecodingError::LimitsExceeded)?;
        let row_out = usize::try_from(width)
            .ok()
            .and_then(|value| value.checked_mul(self.layout.bytes_per_pixel))
            .ok_or(DecodingError::LimitsExceeded)?;
        let bpp = filter_bpp(self.info.color_type, self.info.bit_depth);
        let height = usize::try_from(height).map_err(|_| DecodingError::LimitsExceeded)?;
        let mut previous = vec![0_u8; row_raw];
        let mut current = vec![0_u8; row_raw];
        let mut samples = Vec::new();
        let mut packed = 0_usize;
        for row_index in 0..height {
            let scanline = raw
                .get(packed..packed.saturating_add(row_raw).saturating_add(1))
                .ok_or(DecodingError::Format("truncated image data"))?;
            packed = packed.saturating_add(row_raw).saturating_add(1);
            current.copy_from_slice(&scanline[1..]);
            filter::unfilter_row(scanline[0], &mut current, &previous, bpp)
                .map_err(DecodingError::Format)?;
            let out_row = output
                .get_mut(row_index.saturating_mul(row_out)..)
                .and_then(|rest| rest.get_mut(..row_out))
                .ok_or(DecodingError::Parameter(
                    "output buffer is smaller than the frame".to_owned(),
                ))?;
            self.transform_row(&current, out_row, &mut samples, true)?;
            std::mem::swap(&mut previous, &mut current);
        }
        Ok(())
    }

    fn render_interlaced(
        &self,
        raw: &[u8],
        output: &mut [u8],
        width: u32,
        height: u32,
    ) -> Result<(), DecodingError> {
        let channels = self.info.color_type.channels();
        let sample_bytes = self.info.bit_depth.sample_bytes();
        let width_usize = usize::try_from(width).map_err(|_| DecodingError::LimitsExceeded)?;
        let height_usize = usize::try_from(height).map_err(|_| DecodingError::LimitsExceeded)?;
        // Deinterlaced source samples, in the same unpacked layout the row
        // transform consumes (sub-byte samples occupy one byte each).
        let image_row = width_usize
            .checked_mul(channels)
            .and_then(|value| value.checked_mul(sample_bytes))
            .ok_or(DecodingError::LimitsExceeded)?;
        let image_len = image_row
            .checked_mul(height_usize)
            .ok_or(DecodingError::LimitsExceeded)?;
        if image_len > self.limits.bytes {
            return Err(DecodingError::LimitsExceeded);
        }
        let mut image = vec![0_u8; image_len];
        let mut previous = Vec::new();
        let mut current = Vec::new();
        let mut samples = Vec::new();
        let mut packed = 0_usize;
        for (x_start, y_start, x_step, y_step) in ADAM7 {
            let pass_width = pass_extent(width, x_start, x_step);
            let pass_height = pass_extent(height, y_start, y_step);
            if pass_width == 0 || pass_height == 0 {
                continue;
            }
            let pass_width_usize =
                usize::try_from(pass_width).map_err(|_| DecodingError::LimitsExceeded)?;
            let pass_height_usize =
                usize::try_from(pass_height).map_err(|_| DecodingError::LimitsExceeded)?;
            let row_raw = crate::row_bytes(pass_width_usize, channels, self.info.bit_depth)
                .ok_or(DecodingError::LimitsExceeded)?;
            let bpp = filter_bpp(self.info.color_type, self.info.bit_depth);
            previous.clear();
            previous.resize(row_raw, 0);
            current.clear();
            current.resize(row_raw, 0);
            for pass_row in 0..pass_height_usize {
                let scanline = raw
                    .get(packed..packed.saturating_add(row_raw).saturating_add(1))
                    .ok_or(DecodingError::Format("truncated image data"))?;
                packed = packed.saturating_add(row_raw).saturating_add(1);
                current.copy_from_slice(&scanline[1..]);
                filter::unfilter_row(scanline[0], &mut current, &previous, bpp)
                    .map_err(DecodingError::Format)?;
                let pass_samples: &[u8] = if self.info.bit_depth.bits() < 8 {
                    samples.clear();
                    unpack_row(
                        &current,
                        pass_width_usize.saturating_mul(channels),
                        self.info.bit_depth,
                        &mut samples,
                    );
                    &samples
                } else {
                    &current
                };
                for pass_column in 0..pass_width_usize {
                    let x = usize::try_from(x_start).unwrap_or(0).saturating_add(
                        pass_column.saturating_mul(usize::try_from(x_step).unwrap_or(1)),
                    );
                    let y = usize::try_from(y_start).unwrap_or(0).saturating_add(
                        pass_row.saturating_mul(usize::try_from(y_step).unwrap_or(1)),
                    );
                    if x >= width_usize || y >= height_usize {
                        continue;
                    }
                    let pixel = channels.saturating_mul(sample_bytes);
                    let source_start = pass_column.saturating_mul(pixel);
                    let target_start = y
                        .saturating_mul(image_row)
                        .saturating_add(x.saturating_mul(pixel));
                    let source = pass_samples
                        .get(source_start..source_start.saturating_add(pixel))
                        .ok_or(DecodingError::Format("truncated pass row"))?;
                    let target = image
                        .get_mut(target_start..target_start.saturating_add(pixel))
                        .ok_or(DecodingError::Format("pass pixel outside the image"))?;
                    target.copy_from_slice(source);
                }
                std::mem::swap(&mut previous, &mut current);
            }
        }
        let row_out = width_usize
            .checked_mul(self.layout.bytes_per_pixel)
            .ok_or(DecodingError::LimitsExceeded)?;
        for row_index in 0..height_usize {
            let source = image
                .get(row_index.saturating_mul(image_row)..)
                .and_then(|rest| rest.get(..image_row))
                .ok_or(DecodingError::Format("truncated image data"))?;
            let target = output
                .get_mut(row_index.saturating_mul(row_out)..)
                .and_then(|rest| rest.get_mut(..row_out))
                .ok_or(DecodingError::Parameter(
                    "output buffer is smaller than the frame".to_owned(),
                ))?;
            self.transform_row(source, target, &mut samples, false)?;
        }
        Ok(())
    }

    /// Converts one source row (packed when `packed` and sub-byte) into the
    /// output layout.
    fn transform_row(
        &self,
        source: &[u8],
        output: &mut [u8],
        samples: &mut Vec<u8>,
        packed: bool,
    ) -> Result<(), DecodingError> {
        let pixels = output
            .len()
            .checked_div(self.layout.bytes_per_pixel)
            .ok_or(DecodingError::Parameter(
                "output row has no pixels".to_owned(),
            ))?;
        let source: &[u8] = if packed && self.info.bit_depth.bits() < 8 {
            let count = pixels.saturating_mul(self.info.color_type.channels());
            samples.clear();
            unpack_row(source, count, self.info.bit_depth, samples);
            samples
        } else {
            source
        };
        match self.transform {
            RowTransform::Copy => transform_copy(source, output)?,
            RowTransform::Strip16 => transform_strip16(source, output),
            RowTransform::GraySub8(scale) => transform_gray_sub8(source, output, scale),
            RowTransform::GraySub8Trns(scale, transparent) => {
                transform_gray_sub8_trns(source, output, scale, transparent);
            }
            RowTransform::IndexedRgb | RowTransform::IndexedRgba => {
                self.expand_indexed(source, output)?;
            }
            RowTransform::GrayAlpha8(transparent) => {
                transform_gray_alpha8(source, output, transparent);
            }
            RowTransform::GrayAlpha16(transparent) => {
                transform_gray_alpha16(source, output, transparent)?;
            }
            RowTransform::GrayAlpha16To8(transparent) => {
                transform_gray_alpha16_to_8(source, output, transparent)?;
            }
            RowTransform::RgbAlpha8(transparent) => {
                transform_rgb_alpha8(source, output, transparent)?;
            }
            RowTransform::RgbAlpha16(transparent) => {
                transform_rgb_alpha16(source, output, transparent)?;
            }
            RowTransform::RgbAlpha16To8(transparent) => {
                transform_rgb_alpha16_to_8(source, output, transparent)?;
            }
        }
        Ok(())
    }

    /// Palette expansion for indexed images.
    fn expand_indexed(&self, source: &[u8], output: &mut [u8]) -> Result<(), DecodingError> {
        let palette = self
            .info
            .palette
            .as_deref()
            .ok_or(DecodingError::Format("indexed image has no palette"))?;
        let entries = palette.len() / 3;
        let alpha = match (&self.info.trns, self.transform) {
            (Some(Trns::Palette(alpha)), RowTransform::IndexedRgba) => Some(alpha.as_slice()),
            (_, RowTransform::IndexedRgb) => None,
            _ => {
                return Err(DecodingError::Format(
                    "indexed image is missing its palette alpha",
                ));
            }
        };
        let pixel_bytes = if alpha.is_some() { 4 } else { 3 };
        for (index, &value) in source.iter().enumerate() {
            let entry = usize::from(value);
            if entry >= entries {
                return Err(DecodingError::Format("palette index out of range"));
            }
            let base = entry.saturating_mul(3);
            let target_start = index.saturating_mul(pixel_bytes);
            let target = output
                .get_mut(target_start..target_start.saturating_add(pixel_bytes))
                .ok_or(DecodingError::Parameter(
                    "output row is too small".to_owned(),
                ))?;
            target[..3].copy_from_slice(&palette[base..base.saturating_add(3)]);
            if let Some(alpha) = alpha {
                target[3] = alpha.get(entry).copied().unwrap_or(255);
            }
        }
        Ok(())
    }

    /// Reads header chunks up to the first `IDAT`, storing the ancillary data
    /// later frames need.
    fn prescan(&mut self) -> Result<(), DecodingError> {
        loop {
            self.stream.start_chunk()?;
            let kind = self
                .stream
                .current_kind()
                .ok_or(DecodingError::Format("no chunk in progress"))?;
            let length = self
                .stream
                .current_length()
                .ok_or(DecodingError::Format("no chunk in progress"))?;
            if kind == *b"IDAT" {
                if self.info.color_type == ColorType::Indexed && self.info.palette.is_none() {
                    return Err(DecodingError::Format("indexed image is missing PLTE"));
                }
                return Ok(());
            }
            if kind == *b"IEND" {
                return Err(DecodingError::Format("missing IDAT chunk"));
            }
            if kind == *b"IHDR" {
                return Err(DecodingError::Format("duplicate IHDR chunk"));
            }
            if kind == *b"PLTE" {
                self.read_plte(length)?;
            } else if kind == *b"tRNS" {
                self.read_trns()?;
            } else if kind == *b"acTL" {
                self.read_actl(length)?;
            } else if kind == *b"fcTL" {
                if let Some(control) = self.read_fctl(length)? {
                    if self.info.frame_control.is_some() {
                        return Err(DecodingError::Format(
                            "more than one fcTL before the image data",
                        ));
                    }
                    // The default image's control must describe the full
                    // canvas (PNG 3 §11.3.6.2).
                    if control.width != self.info.width
                        || control.height != self.info.height
                        || control.x_offset != 0
                        || control.y_offset != 0
                    {
                        return Err(DecodingError::Format(
                            "the fcTL before IDAT must match IHDR",
                        ));
                    }
                    self.info.frame_control = Some(control);
                }
            } else if is_critical(kind) {
                return Err(DecodingError::Format("unknown critical chunk"));
            } else {
                self.stream.skip_remaining()?;
                self.stream.end_chunk_with_policy(self.lenient_crc())?;
            }
        }
    }

    fn read_plte(&mut self, length: u32) -> Result<(), DecodingError> {
        let length = usize::try_from(length).map_err(|_| DecodingError::LimitsExceeded)?;
        if length == 0 || length % 3 != 0 || length > 768 {
            return Err(DecodingError::Format("invalid PLTE length"));
        }
        if self.info.palette.is_some() {
            return Err(DecodingError::Format("duplicate PLTE chunk"));
        }
        let mut data = Vec::new();
        self.stream.append_remaining(&mut data, self.limits.bytes)?;
        self.stream.end_chunk()?;
        if self.info.color_type == ColorType::Indexed {
            let max_entries = 1_usize << self.info.bit_depth.bits();
            if data.len() / 3 > max_entries {
                return Err(DecodingError::Format(
                    "PLTE has more entries than the bit depth allows",
                ));
            }
        }
        self.info.palette = Some(data);
        Ok(())
    }

    fn read_trns(&mut self) -> Result<(), DecodingError> {
        if self.info.trns.is_some() {
            return Err(DecodingError::Format("duplicate tRNS chunk"));
        }
        // Validate the claimed length before touching the payload: a hostile
        // header could otherwise reserve gigabytes for a tRNS that can never
        // be longer than a few hundred bytes.
        let length = self
            .stream
            .current_length()
            .ok_or(DecodingError::Format("no chunk in progress"))?;
        let max_length = match self.info.color_type {
            ColorType::Indexed => 256,
            ColorType::Grayscale => 2,
            ColorType::Rgb => 6,
            ColorType::GrayscaleAlpha | ColorType::Rgba => {
                return Err(DecodingError::Format(
                    "tRNS is invalid for a colour type with alpha",
                ));
            }
        };
        if length > max_length {
            return Err(DecodingError::Format("tRNS has the wrong length"));
        }
        let mut data = Vec::new();
        self.stream
            .append_remaining(&mut data, usize::try_from(max_length).unwrap_or(usize::MAX))?;
        if !self.stream.end_chunk_with_policy(self.lenient_crc())? {
            return Ok(());
        }
        match self.info.color_type {
            ColorType::Indexed => {
                let palette = self
                    .info
                    .palette
                    .as_ref()
                    .ok_or(DecodingError::Format("tRNS before PLTE"))?;
                if data.len() > palette.len() / 3 {
                    return Err(DecodingError::Format(
                        "tRNS has more entries than the palette",
                    ));
                }
                self.info.trns = Some(Trns::Palette(data));
            }
            ColorType::Grayscale => {
                let bytes: [u8; 2] = data
                    .as_slice()
                    .try_into()
                    .map_err(|_| DecodingError::Format("tRNS must be 2 bytes for greyscale"))?;
                self.info.trns = Some(Trns::Grayscale(u16::from_be_bytes(bytes)));
            }
            ColorType::Rgb => {
                let bytes: [u8; 6] = data
                    .as_slice()
                    .try_into()
                    .map_err(|_| DecodingError::Format("tRNS must be 6 bytes for truecolour"))?;
                self.info.trns = Some(Trns::Rgb(
                    u16::from_be_bytes([bytes[0], bytes[1]]),
                    u16::from_be_bytes([bytes[2], bytes[3]]),
                    u16::from_be_bytes([bytes[4], bytes[5]]),
                ));
            }
            ColorType::GrayscaleAlpha | ColorType::Rgba => {
                return Err(DecodingError::Format(
                    "tRNS is invalid for a colour type with alpha",
                ));
            }
        }
        Ok(())
    }

    fn read_actl(&mut self, length: u32) -> Result<(), DecodingError> {
        if length != 8 {
            return Err(DecodingError::Format("acTL must be 8 bytes"));
        }
        let mut data = [0_u8; 8];
        self.stream.read_into(&mut data)?;
        if !self.stream.end_chunk_with_policy(self.lenient_crc())? {
            return Ok(());
        }
        if self.info.animation_control.is_some() {
            return Err(DecodingError::Format("duplicate acTL chunk"));
        }
        let num_frames = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let num_plays = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
        // The APNG spec forbids zero frames and limits both fields to 2^31-1.
        // Like the replaced `png` crate, ignore a malformed `acTL` instead of
        // rejecting an image that still decodes as a plain PNG.
        if num_frames == 0 || num_frames > 0x7FFF_FFFF || num_plays > 0x7FFF_FFFF {
            return Ok(());
        }
        self.info.animation_control = Some(AnimationControl {
            num_frames,
            num_plays,
        });
        Ok(())
    }

    fn read_fctl(&mut self, length: u32) -> Result<Option<FrameControl>, DecodingError> {
        if length != 26 {
            return Err(DecodingError::Format("fcTL must be 26 bytes"));
        }
        let mut data = [0_u8; 26];
        self.stream.read_into(&mut data)?;
        if !self.stream.end_chunk_with_policy(self.lenient_crc())? {
            return Ok(None);
        }
        let sequence = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        self.check_sequence(sequence, "fcTL")?;
        Ok(Some(parse_frame_control(
            &data,
            self.info.width,
            self.info.height,
        )?))
    }
}

/// Writes the source samples unchanged.
fn transform_copy(source: &[u8], output: &mut [u8]) -> Result<(), DecodingError> {
    let available = source.get(..output.len()).ok_or(DecodingError::Format(
        "source row is shorter than the output row",
    ))?;
    output.copy_from_slice(available);
    Ok(())
}

/// Keeps the high byte of every 16-bit sample.
fn transform_strip16(source: &[u8], output: &mut [u8]) {
    for (out, pair) in output.iter_mut().zip(source.as_chunks::<2>().0) {
        *out = pair[0];
    }
}

/// Scales sub-byte greyscale samples to 8 bits.
fn transform_gray_sub8(source: &[u8], output: &mut [u8], scale: u8) {
    for (out, &value) in output.iter_mut().zip(source) {
        *out = value.saturating_mul(scale);
    }
}

/// Scales sub-byte greyscale samples to 8 bits and expands `tRNS` to alpha.
fn transform_gray_sub8_trns(source: &[u8], output: &mut [u8], scale: u8, transparent: u16) {
    for (index, &value) in source.iter().enumerate() {
        let base = index.saturating_mul(2);
        if let Some(target) = output.get_mut(base..base.saturating_add(2)) {
            target[0] = value.saturating_mul(scale);
            target[1] = if u16::from(value) == transparent {
                0
            } else {
                255
            };
        }
    }
}

/// Greyscale plus `tRNS` alpha at 8 bits per sample.
fn transform_gray_alpha8(source: &[u8], output: &mut [u8], transparent: u16) {
    for (index, &value) in source.iter().enumerate() {
        let base = index.saturating_mul(2);
        if let Some(target) = output.get_mut(base..base.saturating_add(2)) {
            target[0] = value;
            target[1] = if u16::from(value) == transparent {
                0
            } else {
                255
            };
        }
    }
}

/// Greyscale plus `tRNS` alpha at 16 bits per sample.
fn transform_gray_alpha16(
    source: &[u8],
    output: &mut [u8],
    transparent: u16,
) -> Result<(), DecodingError> {
    for (index, pair) in source.as_chunks::<2>().0.iter().enumerate() {
        let value = u16::from_be_bytes([pair[0], pair[1]]);
        let base = index.saturating_mul(4);
        let target =
            output
                .get_mut(base..base.saturating_add(4))
                .ok_or(DecodingError::Parameter(
                    "output row is too small".to_owned(),
                ))?;
        target[0] = pair[0];
        target[1] = pair[1];
        let alpha: [u8; 2] = if value == transparent {
            [0, 0]
        } else {
            [0xFF, 0xFF]
        };
        target[2] = alpha[0];
        target[3] = alpha[1];
    }
    Ok(())
}

/// Greyscale plus `tRNS` alpha, 16-bit source stripped to 8.
fn transform_gray_alpha16_to_8(
    source: &[u8],
    output: &mut [u8],
    transparent: u16,
) -> Result<(), DecodingError> {
    for (index, pair) in source.as_chunks::<2>().0.iter().enumerate() {
        let value = u16::from_be_bytes([pair[0], pair[1]]);
        let base = index.saturating_mul(2);
        let target =
            output
                .get_mut(base..base.saturating_add(2))
                .ok_or(DecodingError::Parameter(
                    "output row is too small".to_owned(),
                ))?;
        target[0] = pair[0];
        target[1] = if value == transparent { 0 } else { 255 };
    }
    Ok(())
}

/// Truecolour plus `tRNS` alpha at 8 bits per sample.
fn transform_rgb_alpha8(
    source: &[u8],
    output: &mut [u8],
    transparent: [u16; 3],
) -> Result<(), DecodingError> {
    for (index, pixel) in source.as_chunks::<3>().0.iter().enumerate() {
        let base = index.saturating_mul(4);
        let target =
            output
                .get_mut(base..base.saturating_add(4))
                .ok_or(DecodingError::Parameter(
                    "output row is too small".to_owned(),
                ))?;
        target[..3].copy_from_slice(pixel);
        let matches = u16::from(pixel[0]) == transparent[0]
            && u16::from(pixel[1]) == transparent[1]
            && u16::from(pixel[2]) == transparent[2];
        target[3] = if matches { 0 } else { 255 };
    }
    Ok(())
}

/// Truecolour plus `tRNS` alpha at 16 bits per sample.
fn transform_rgb_alpha16(
    source: &[u8],
    output: &mut [u8],
    transparent: [u16; 3],
) -> Result<(), DecodingError> {
    for (index, pixel) in source.as_chunks::<6>().0.iter().enumerate() {
        let red = u16::from_be_bytes([pixel[0], pixel[1]]);
        let green = u16::from_be_bytes([pixel[2], pixel[3]]);
        let blue = u16::from_be_bytes([pixel[4], pixel[5]]);
        let base = index.saturating_mul(8);
        let target =
            output
                .get_mut(base..base.saturating_add(8))
                .ok_or(DecodingError::Parameter(
                    "output row is too small".to_owned(),
                ))?;
        target[..6].copy_from_slice(pixel);
        let alpha: [u8; 2] = if [red, green, blue] == transparent {
            [0, 0]
        } else {
            [0xFF, 0xFF]
        };
        target[6] = alpha[0];
        target[7] = alpha[1];
    }
    Ok(())
}

/// Truecolour plus `tRNS` alpha, 16-bit source stripped to 8.
fn transform_rgb_alpha16_to_8(
    source: &[u8],
    output: &mut [u8],
    transparent: [u16; 3],
) -> Result<(), DecodingError> {
    for (index, pixel) in source.as_chunks::<6>().0.iter().enumerate() {
        let red = u16::from_be_bytes([pixel[0], pixel[1]]);
        let green = u16::from_be_bytes([pixel[2], pixel[3]]);
        let blue = u16::from_be_bytes([pixel[4], pixel[5]]);
        let base = index.saturating_mul(4);
        let target =
            output
                .get_mut(base..base.saturating_add(4))
                .ok_or(DecodingError::Parameter(
                    "output row is too small".to_owned(),
                ))?;
        target[0] = pixel[0];
        target[1] = pixel[2];
        target[2] = pixel[4];
        target[3] = if [red, green, blue] == transparent {
            0
        } else {
            255
        };
    }
    Ok(())
}

fn parse_frame_control(
    data: &[u8; 26],
    canvas_width: u32,
    canvas_height: u32,
) -> Result<FrameControl, DecodingError> {
    let width = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let height = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
    let x_offset = u32::from_be_bytes([data[12], data[13], data[14], data[15]]);
    let y_offset = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let delay_num = u16::from_be_bytes([data[20], data[21]]);
    let delay_den = u16::from_be_bytes([data[22], data[23]]);
    let dispose_op = match data[24] {
        0 => DisposeOp::None,
        1 => DisposeOp::Background,
        2 => DisposeOp::Previous,
        _ => return Err(DecodingError::Format("invalid APNG dispose operation")),
    };
    let blend_op = match data[25] {
        0 => BlendOp::Source,
        1 => BlendOp::Over,
        _ => return Err(DecodingError::Format("invalid APNG blend operation")),
    };
    if width == 0 || height == 0 {
        return Err(DecodingError::Format("APNG frame has zero width or height"));
    }
    let within_width = x_offset
        .checked_add(width)
        .is_some_and(|end| end <= canvas_width);
    let within_height = y_offset
        .checked_add(height)
        .is_some_and(|end| end <= canvas_height);
    if !within_width || !within_height {
        return Err(DecodingError::Format(
            "APNG frame rectangle exceeds the canvas",
        ));
    }
    Ok(FrameControl {
        width,
        height,
        x_offset,
        y_offset,
        delay_num,
        delay_den,
        dispose_op,
        blend_op,
    })
}

/// Filtered (pre-unfilter) byte count for one frame.
fn filtered_size(
    width: u32,
    height: u32,
    color: ColorType,
    depth: BitDepth,
    interlaced: bool,
) -> Option<usize> {
    let channels = color.channels();
    if !interlaced {
        return crate::row_bytes(usize::try_from(width).ok()?, channels, depth)?
            .checked_add(1)?
            .checked_mul(usize::try_from(height).ok()?);
    }
    let mut total = 0_usize;
    for (x_start, y_start, x_step, y_step) in ADAM7 {
        let pass_width = pass_extent(width, x_start, x_step);
        let pass_height = pass_extent(height, y_start, y_step);
        if pass_width == 0 || pass_height == 0 {
            continue;
        }
        let pass_row = crate::row_bytes(usize::try_from(pass_width).ok()?, channels, depth)?;
        total = total.checked_add(
            pass_row
                .checked_add(1)?
                .checked_mul(usize::try_from(pass_height).ok()?)?,
        )?;
    }
    Some(total)
}

/// Extent of one Adam7 pass along one axis.
fn pass_extent(size: u32, start: u32, step: u32) -> u32 {
    if size <= start {
        0
    } else {
        (size - start).div_ceil(step)
    }
}

/// Unpacks sub-byte samples from `packed` into one byte per sample.
fn unpack_row(packed: &[u8], count: usize, depth: BitDepth, out: &mut Vec<u8>) {
    let bits = usize::try_from(depth.bits()).unwrap_or(8);
    let mask = u8::try_from((1_u16 << bits) - 1).unwrap_or(0xFF);
    out.clear();
    out.reserve(count);
    for index in 0..count {
        let bit = index.saturating_mul(bits);
        let byte = packed.get(bit / 8).copied().unwrap_or(0);
        let shift = 8_usize.saturating_sub(bits).saturating_sub(bit % 8);
        out.push((byte >> shift) & mask);
    }
}

/// A configured PNG/APNG decoder.
pub struct Decoder<R: Read> {
    source: R,
    transformations: Transformations,
    limits: Limits,
    options: DecodeOptions,
}

impl<R: Read> Decoder<R> {
    /// Creates a decoder with default transformations, no memory limit and
    /// lenient ancillary CRCs.
    pub fn new(source: R) -> Self {
        Self::new_with_options(source, DecodeOptions::default())
    }

    /// Creates a decoder with explicit [`DecodeOptions`].
    pub fn new_with_options(source: R, options: DecodeOptions) -> Self {
        Self {
            source,
            transformations: Transformations::default(),
            limits: Limits::default(),
            options,
        }
    }

    /// Requests output transformations.
    pub fn set_transformations(&mut self, transformations: Transformations) {
        self.transformations = transformations;
    }

    /// Bounds memory use while decoding.
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// Accepted for API compatibility: text chunks are always skipped because
    /// no caller consumes their content.
    #[allow(
        clippy::unused_self,
        reason = "the setter mirrors the png API; text content is never exposed"
    )]
    pub fn set_ignore_text_chunk(&mut self, _ignore: bool) {}

    /// Accepted for API compatibility: ICC profiles are never decompressed.
    #[allow(
        clippy::unused_self,
        reason = "the setter mirrors the png API; ICC content is never exposed"
    )]
    pub fn set_ignore_iccp_chunk(&mut self, _ignore: bool) {}

    /// Reads the signature, `IHDR` and every header chunk up to the first
    /// `IDAT`, returning a [`Reader`] positioned at the image data.
    ///
    /// # Errors
    ///
    /// Returns an error for a bad signature, invalid or missing `IHDR`, an
    /// invalid colour/depth combination, corrupt header chunk CRCs, or an
    /// unknown critical chunk before the image data.
    pub fn read_info(self) -> Result<Reader<R>, DecodingError> {
        let mut stream = ChunkStream::new(self.source);
        let mut signature = [0_u8; 8];
        stream.source.read_exact(&mut signature)?;
        if signature != SIGNATURE {
            return Err(DecodingError::Format("invalid PNG signature"));
        }
        stream.start_chunk()?;
        if stream.current_kind() != Some(*b"IHDR") {
            return Err(DecodingError::Format("IHDR must be the first chunk"));
        }
        if stream.current_length() != Some(13) {
            return Err(DecodingError::Format("IHDR must be 13 bytes"));
        }
        let mut header = [0_u8; 13];
        stream.read_into(&mut header)?;
        stream.end_chunk()?;
        let width = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let height = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
        if width == 0 || height == 0 {
            return Err(DecodingError::Format("image dimensions must be nonzero"));
        }
        let bit_depth =
            BitDepth::from_code(header[8]).ok_or(DecodingError::Format("invalid bit depth"))?;
        let color_type =
            ColorType::from_code(header[9]).ok_or(DecodingError::Format("invalid colour type"))?;
        if !crate::valid_color_depth(color_type, bit_depth) {
            return Err(DecodingError::Format(
                "invalid colour type and bit depth combination",
            ));
        }
        if header[10] != 0 {
            return Err(DecodingError::Format("unsupported compression method"));
        }
        if header[11] != 0 {
            return Err(DecodingError::Format("unsupported filter method"));
        }
        let interlaced = match header[12] {
            0 => false,
            1 => true,
            _ => return Err(DecodingError::Format("unsupported interlace method")),
        };
        let info = Info {
            width,
            height,
            color_type,
            bit_depth,
            trns: None,
            animation_control: None,
            frame_control: None,
            interlaced,
            palette: None,
        };
        let layout = output_layout(&info, self.transformations);
        let transform = row_transform(&info, self.transformations);
        let mut reader = Reader {
            stream,
            info,
            limits: self.limits,
            skip_ancillary_crc_failures: self.options.skip_ancillary_crc_failures,
            layout,
            transform,
            next_sequence: 0,
            pending_control: None,
            remaining_frames: 1,
            finished: false,
            image_decoded: false,
        };
        reader.prescan()?;
        reader.layout = output_layout(&reader.info, self.transformations);
        reader.transform = row_transform(&reader.info, self.transformations);
        reader.pending_control = reader.info.frame_control;
        reader.remaining_frames = match reader.info.animation_control {
            // The default image is an extra frame when no `fcTL` precedes it.
            Some(animation) => animation
                .num_frames
                .saturating_add(u32::from(reader.info.frame_control.is_none())),
            None => 1,
        };
        Ok(reader)
    }
}
