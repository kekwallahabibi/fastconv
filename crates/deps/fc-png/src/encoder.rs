//! PNG/APNG encoding: chunk writing, adaptive scanline filtering and per-frame
//! zlib streams.

use std::io::Write;

use crate::filter;
use crate::{BitDepth, BlendOp, ColorType, Compression, DisposeOp, EncodingError};

/// Chunk size for `IDAT`/`fdAT` payloads.
const DATA_CHUNK_BYTES: usize = 8192;

/// The eight-byte PNG signature.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// APNG frame-control values staged by the `Writer` setters until the next
/// `write_image_data`.
#[derive(Debug, Clone, Copy)]
struct PendingControl {
    width: Option<u32>,
    height: Option<u32>,
    x_offset: u32,
    y_offset: u32,
    delay_num: u16,
    delay_den: u16,
    dispose_op: DisposeOp,
    blend_op: BlendOp,
}

impl Default for PendingControl {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            x_offset: 0,
            y_offset: 0,
            delay_num: 0,
            delay_den: 0,
            dispose_op: DisposeOp::None,
            blend_op: BlendOp::Source,
        }
    }
}

/// Configures and writes one PNG or APNG image.
pub struct Encoder<W: Write> {
    writer: W,
    width: u32,
    height: u32,
    color: ColorType,
    depth: BitDepth,
    compression: Compression,
    animated: Option<(u32, u32)>,
    sep_def_img: bool,
}

impl<W: Write> Encoder<W> {
    /// Creates an encoder for a `width` x `height` image.
    pub fn new(writer: W, width: u32, height: u32) -> Self {
        Self {
            writer,
            width,
            height,
            color: ColorType::Grayscale,
            depth: BitDepth::Eight,
            compression: Compression::default(),
            animated: None,
            sep_def_img: false,
        }
    }

    /// Sets the source colour type.
    pub fn set_color(&mut self, color: ColorType) {
        self.color = color;
    }

    /// Sets the source bit depth.
    pub fn set_depth(&mut self, depth: BitDepth) {
        self.depth = depth;
    }

    /// Selects the compression effort.
    pub fn set_compression(&mut self, compression: Compression) {
        self.compression = compression;
    }

    /// Marks the image as animated (`acTL`). Must be called before
    /// [`Encoder::write_header`].
    ///
    /// # Errors
    ///
    /// Returns an error if animation was already configured or `num_frames`
    /// is zero.
    pub fn set_animated(&mut self, num_frames: u32, num_plays: u32) -> Result<(), EncodingError> {
        if self.animated.is_some() {
            return Err(EncodingError::Parameter(
                "animation is already configured".to_owned(),
            ));
        }
        if num_frames == 0 {
            return Err(EncodingError::Parameter(
                "animated PNG needs at least one frame".to_owned(),
            ));
        }
        // The APNG spec limits both counts to 2^31-1. `u32::MAX` is the
        // deferred-count sentinel the animation pipeline patches after finish.
        if num_frames != u32::MAX && num_frames > 0x7FFF_FFFF {
            return Err(EncodingError::Parameter(
                "the APNG frame count exceeds 2^31-1".to_owned(),
            ));
        }
        if num_plays > 0x7FFF_FFFF {
            return Err(EncodingError::Parameter(
                "the APNG play count exceeds 2^31-1".to_owned(),
            ));
        }
        self.animated = Some((num_frames, num_plays));
        Ok(())
    }

    /// Keeps the default image out of the animation (`fcTL` after `IDAT`).
    ///
    /// # Errors
    ///
    /// Returns an error when the image is not animated.
    pub fn set_sep_def_img(&mut self, separate: bool) -> Result<(), EncodingError> {
        if self.animated.is_none() {
            return Err(EncodingError::Parameter(
                "a separate default image requires an animated PNG".to_owned(),
            ));
        }
        self.sep_def_img = separate;
        Ok(())
    }

    /// Writes the signature, `IHDR` and, when animated, `acTL` immediately
    /// after `IHDR`.
    ///
    /// # Errors
    ///
    /// Returns an error for zero dimensions, an invalid colour/depth pair, or
    /// a failed write.
    pub fn write_header(self) -> Result<Writer<W>, EncodingError> {
        if self.width == 0 || self.height == 0 {
            return Err(EncodingError::Format("image dimensions must be nonzero"));
        }
        if !crate::valid_color_depth(self.color, self.depth) {
            return Err(EncodingError::Format(
                "invalid colour type and bit depth combination",
            ));
        }
        if self.color == ColorType::Indexed {
            // Indexed output needs a `PLTE` chunk and the encoder has no
            // palette API, so writing one would produce an undecodable file.
            return Err(EncodingError::Format(
                "indexed colour is not supported by the encoder",
            ));
        }
        let mut writer = Writer {
            inner: self.writer,
            width: self.width,
            height: self.height,
            color: self.color,
            depth: self.depth,
            compression: self.compression,
            animated: self.animated,
            sep_def_img: self.sep_def_img,
            animation_frames: 0,
            sequence: 0,
            pending: PendingControl::default(),
            state: WriterState::Header,
        };
        writer.inner.write_all(&SIGNATURE)?;
        let mut header = [0_u8; 13];
        header[0..4].copy_from_slice(&self.width.to_be_bytes());
        header[4..8].copy_from_slice(&self.height.to_be_bytes());
        header[8] = self.depth.code();
        header[9] = self.color.code();
        // Compression method 0 (DEFLATE), filter method 0, no interlacing.
        write_chunk(&mut writer.inner, *b"IHDR", &header)?;
        if let Some((num_frames, num_plays)) = self.animated {
            let mut animation = [0_u8; 8];
            animation[0..4].copy_from_slice(&num_frames.to_be_bytes());
            animation[4..8].copy_from_slice(&num_plays.to_be_bytes());
            write_chunk(&mut writer.inner, *b"acTL", &animation)?;
        }
        Ok(writer)
    }
}

/// Lifecycle of a [`Writer`]'s output stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriterState {
    /// Header written, no image data yet.
    Header,
    /// At least one image or animation frame was written successfully.
    Image,
    /// An output error left a partial chunk behind: the stream is unusable.
    Poisoned,
    /// `IEND` was written.
    Finished,
}

/// Writes image data and animation frame controls for one PNG/APNG stream.
pub struct Writer<W: Write> {
    inner: W,
    width: u32,
    height: u32,
    color: ColorType,
    depth: BitDepth,
    compression: Compression,
    animated: Option<(u32, u32)>,
    sep_def_img: bool,
    animation_frames: u32,
    sequence: u32,
    pending: PendingControl,
    state: WriterState,
}

impl<W: Write> Writer<W> {
    fn require_animated(&self) -> Result<(), EncodingError> {
        if self.animated.is_some() {
            Ok(())
        } else {
            Err(EncodingError::Parameter(
                "APNG frame control requires an animated PNG".to_owned(),
            ))
        }
    }

    /// Sets the delay of the next frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the image is not animated.
    pub fn set_frame_delay(&mut self, num: u16, den: u16) -> Result<(), EncodingError> {
        self.require_animated()?;
        self.pending.delay_num = num;
        self.pending.delay_den = den;
        Ok(())
    }

    /// Sets the disposal of the next frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the image is not animated.
    pub fn set_dispose_op(&mut self, op: DisposeOp) -> Result<(), EncodingError> {
        self.require_animated()?;
        self.pending.dispose_op = op;
        Ok(())
    }

    /// Sets the blend operation of the next frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the image is not animated.
    pub fn set_blend_op(&mut self, op: BlendOp) -> Result<(), EncodingError> {
        self.require_animated()?;
        self.pending.blend_op = op;
        Ok(())
    }

    /// Sets the rectangle of the next frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the image is not animated or the rectangle does
    /// not fit on the canvas.
    pub fn set_frame_dimension(&mut self, width: u32, height: u32) -> Result<(), EncodingError> {
        self.require_animated()?;
        if width == 0 || height == 0 || width > self.width || height > self.height {
            return Err(EncodingError::Parameter(format!(
                "frame dimensions {width}x{height} do not fit the {}x{} canvas",
                self.width, self.height
            )));
        }
        self.pending.width = Some(width);
        self.pending.height = Some(height);
        Ok(())
    }

    /// Sets the position of the next frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the image is not animated or the position is off
    /// the canvas.
    pub fn set_frame_position(&mut self, x: u32, y: u32) -> Result<(), EncodingError> {
        self.require_animated()?;
        if x >= self.width || y >= self.height {
            return Err(EncodingError::Parameter(format!(
                "frame position {x},{y} is outside the {}x{} canvas",
                self.width, self.height
            )));
        }
        self.pending.x_offset = x;
        self.pending.y_offset = y;
        Ok(())
    }

    fn next_sequence(&mut self) -> u32 {
        let sequence = self.sequence;
        self.sequence = self.sequence.wrapping_add(1);
        sequence
    }

    fn build_control(&self) -> Result<crate::FrameControl, EncodingError> {
        let width = self.pending.width.unwrap_or(self.width);
        let height = self.pending.height.unwrap_or(self.height);
        let x_offset = self.pending.x_offset;
        let y_offset = self.pending.y_offset;
        let fits_width = x_offset
            .checked_add(width)
            .is_some_and(|end| end <= self.width);
        let fits_height = y_offset
            .checked_add(height)
            .is_some_and(|end| end <= self.height);
        if !fits_width || !fits_height {
            return Err(EncodingError::Parameter(
                "frame rectangle exceeds the canvas".to_owned(),
            ));
        }
        Ok(crate::FrameControl {
            width,
            height,
            x_offset,
            y_offset,
            delay_num: self.pending.delay_num,
            delay_den: self.pending.delay_den,
            dispose_op: self.pending.dispose_op,
            blend_op: self.pending.blend_op,
        })
    }

    fn write_fctl(&mut self, control: &crate::FrameControl) -> Result<(), EncodingError> {
        let sequence = self.next_sequence();
        let mut data = [0_u8; 26];
        data[0..4].copy_from_slice(&sequence.to_be_bytes());
        data[4..8].copy_from_slice(&control.width.to_be_bytes());
        data[8..12].copy_from_slice(&control.height.to_be_bytes());
        data[12..16].copy_from_slice(&control.x_offset.to_be_bytes());
        data[16..20].copy_from_slice(&control.y_offset.to_be_bytes());
        data[20..22].copy_from_slice(&control.delay_num.to_be_bytes());
        data[22..24].copy_from_slice(&control.delay_den.to_be_bytes());
        data[24] = dispose_code(control.dispose_op);
        data[25] = blend_code(control.blend_op);
        write_chunk(&mut self.inner, *b"fcTL", &data)
    }

    fn write_fdat(&mut self, compressed: &[u8]) -> Result<(), EncodingError> {
        for chunk in compressed.chunks(DATA_CHUNK_BYTES) {
            let sequence = self.next_sequence();
            let mut data = Vec::with_capacity(chunk.len().saturating_add(4));
            data.extend_from_slice(&sequence.to_be_bytes());
            data.extend_from_slice(chunk);
            write_chunk(&mut self.inner, *b"fdAT", &data)?;
        }
        Ok(())
    }

    /// Writes one image or animation frame.
    ///
    /// # Errors
    ///
    /// Returns an error when the data length does not match the frame
    /// geometry exactly, the frame rectangle is invalid, more frames are
    /// written than declared, or the write fails. After an output error the
    /// writer is unusable.
    pub fn write_image_data(&mut self, data: &[u8]) -> Result<(), EncodingError> {
        match self.state {
            WriterState::Poisoned => {
                return Err(EncodingError::Parameter(
                    "the PNG writer failed earlier and cannot continue".to_owned(),
                ));
            }
            WriterState::Finished => {
                return Err(EncodingError::Parameter(
                    "the PNG stream is already finished".to_owned(),
                ));
            }
            WriterState::Header | WriterState::Image => {}
        }
        let first_image = self.state == WriterState::Header;
        if self.animated.is_none() && !first_image {
            return Err(EncodingError::Parameter(
                "image data was already written".to_owned(),
            ));
        }
        let animated_frame = self.animated.is_some() && (!first_image || !self.sep_def_img);
        let control = if animated_frame {
            Some(self.build_control()?)
        } else {
            None
        };
        let (frame_width, frame_height) = match control {
            Some(control) => (control.width, control.height),
            None => (self.width, self.height),
        };
        let expected = expected_data_len(frame_width, frame_height, self.color, self.depth)?;
        if data.len() != expected {
            return Err(EncodingError::Parameter(format!(
                "expected {expected} bytes of image data, got {}",
                data.len()
            )));
        }
        if let Some(control) = control {
            if first_image
                && (control.width != self.width
                    || control.height != self.height
                    || control.x_offset != 0
                    || control.y_offset != 0)
            {
                return Err(EncodingError::Parameter(
                    "the default image must cover the whole canvas".to_owned(),
                ));
            }
            let over_declared = self.animated.is_some_and(|(declared, _)| {
                declared != u32::MAX && self.animation_frames >= declared
            });
            if over_declared {
                return Err(EncodingError::Parameter(
                    "more frames written than declared".to_owned(),
                ));
            }
        }
        // Every fallible step without output side effects runs first: a
        // failure here leaves the writer usable and no partial chunk behind.
        let filtered = filter_image(
            data,
            frame_width,
            frame_height,
            self.color,
            self.depth,
            self.compression,
        )?;
        let compressed = fc_deflate::zlib_compress(&filtered, deflate_level(self.compression))?;
        // From here on an error can leave a half-written chunk in the sink.
        let written = (|| -> Result<(), EncodingError> {
            if let Some(control) = control {
                self.write_fctl(&control)?;
            }
            if first_image {
                write_idat(&mut self.inner, &compressed, DATA_CHUNK_BYTES)
            } else {
                self.write_fdat(&compressed)
            }
        })();
        if let Err(error) = written {
            self.state = WriterState::Poisoned;
            return Err(error);
        }
        if control.is_some() {
            self.animation_frames = self.animation_frames.saturating_add(1);
        }
        self.state = WriterState::Image;
        self.pending = PendingControl::default();
        Ok(())
    }

    /// Returns a streaming writer for unfiltered rows of a still image.
    ///
    /// # Errors
    ///
    /// Returns an error for animated images, after image data was already
    /// written, or when the image size overflows.
    pub fn stream_writer_with_size(
        &mut self,
        chunk_bytes: usize,
    ) -> Result<StreamWriter<'_, W>, EncodingError> {
        if self.animated.is_some() {
            return Err(EncodingError::Parameter(
                "streaming is not supported for animated PNG".to_owned(),
            ));
        }
        if self.state != WriterState::Header {
            return Err(EncodingError::Parameter(
                "image data was already written".to_owned(),
            ));
        }
        let expected = expected_data_len(self.width, self.height, self.color, self.depth)?;
        Ok(StreamWriter {
            writer: self,
            chunk_bytes: chunk_bytes.max(1),
            buffer: Vec::new(),
            expected,
        })
    }

    /// Writes `IEND` and flushes the underlying writer.
    ///
    /// # Errors
    ///
    /// Returns an error when no image data was written, the writer failed
    /// earlier, the animated frame count does not match the declared count
    /// (unless the count was deferred with `u32::MAX`), or the write fails.
    pub fn finish(mut self) -> Result<(), EncodingError> {
        match self.state {
            WriterState::Poisoned => {
                return Err(EncodingError::Parameter(
                    "the PNG writer failed earlier and cannot be finalized".to_owned(),
                ));
            }
            WriterState::Header => {
                return Err(EncodingError::Parameter(
                    "no image data was written".to_owned(),
                ));
            }
            WriterState::Finished => {
                return Err(EncodingError::Parameter(
                    "the PNG stream is already finished".to_owned(),
                ));
            }
            WriterState::Image => {}
        }
        if let Some((declared, _)) = self.animated {
            if self.animation_frames == 0 {
                return Err(EncodingError::Parameter(
                    "animated PNG has no frames".to_owned(),
                ));
            }
            if declared != u32::MAX && declared != self.animation_frames {
                return Err(EncodingError::Parameter(format!(
                    "declared {declared} frames but wrote {}",
                    self.animation_frames
                )));
            }
        }
        self.finish_inner()
    }

    /// Whether dropping the writer leaves a complete, valid PNG behind.
    fn can_finalize(&self) -> bool {
        if self.state != WriterState::Image {
            return false;
        }
        match self.animated {
            // An explicit `u32::MAX` declares a deferred count that is patched
            // into the file after the writer is dropped.
            None => true,
            Some((declared, _)) => {
                self.animation_frames > 0
                    && (declared == u32::MAX || declared == self.animation_frames)
            }
        }
    }

    fn finish_inner(&mut self) -> Result<(), EncodingError> {
        let result = write_chunk(&mut self.inner, *b"IEND", &[])
            .and_then(|()| self.inner.flush().map_err(EncodingError::Io));
        match result {
            Ok(()) => {
                self.state = WriterState::Finished;
                Ok(())
            }
            Err(error) => {
                self.state = WriterState::Poisoned;
                Err(error)
            }
        }
    }
}

impl<W: Write> Drop for Writer<W> {
    fn drop(&mut self) {
        if !self.can_finalize() {
            return;
        }
        // Destructors cannot report errors, so a caller that needs the I/O
        // result must call `finish`; dropping still completes a valid stream.
        std::mem::drop(self.finish_inner());
    }
}

/// Accepts unfiltered pixel rows in arbitrary splits and emits the filtered,
/// compressed `IDAT` stream on [`StreamWriter::finish`].
///
/// Rows are buffered whole because the caller already holds the frame's
/// pixels and the adaptive filter needs complete rows; the compressed stream
/// is then emitted in chunks of the requested size.
pub struct StreamWriter<'a, W: Write> {
    writer: &'a mut Writer<W>,
    chunk_bytes: usize,
    buffer: Vec<u8>,
    expected: usize,
}

impl<W: Write> StreamWriter<'_, W> {
    /// Filters and compresses the buffered rows, writes the `IDAT` chunks and
    /// ends the zlib stream.
    ///
    /// # Errors
    ///
    /// Returns an error when fewer or more than the expected bytes were
    /// written or compression fails.
    pub fn finish(self) -> Result<(), EncodingError> {
        if self.buffer.len() != self.expected {
            return Err(EncodingError::Parameter(format!(
                "expected {} bytes of image data, got {}",
                self.expected,
                self.buffer.len()
            )));
        }
        let filtered = filter_image(
            &self.buffer,
            self.writer.width,
            self.writer.height,
            self.writer.color,
            self.writer.depth,
            self.writer.compression,
        )?;
        let compressed =
            fc_deflate::zlib_compress(&filtered, deflate_level(self.writer.compression))?;
        if let Err(error) = write_idat(&mut self.writer.inner, &compressed, self.chunk_bytes) {
            self.writer.state = WriterState::Poisoned;
            return Err(error);
        }
        self.writer.state = WriterState::Image;
        Ok(())
    }
}

impl<W: Write> Write for StreamWriter<'_, W> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        let total = self
            .buffer
            .len()
            .checked_add(buffer.len())
            .ok_or_else(|| std::io::Error::other("PNG stream length overflow"))?;
        if total > self.expected {
            return Err(std::io::Error::other(
                "PNG stream exceeds the expected image size",
            ));
        }
        self.buffer.extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

const fn dispose_code(op: DisposeOp) -> u8 {
    match op {
        DisposeOp::None => 0,
        DisposeOp::Background => 1,
        DisposeOp::Previous => 2,
    }
}

const fn blend_code(op: BlendOp) -> u8 {
    match op {
        BlendOp::Source => 0,
        BlendOp::Over => 1,
    }
}

/// Maps the public preset onto the in-tree DEFLATE effort.
const fn deflate_level(compression: Compression) -> fc_deflate::Compression {
    match compression {
        Compression::Fastest | Compression::Fast => fc_deflate::Compression::Fast,
        Compression::Balanced => fc_deflate::Compression::Default,
        Compression::High => fc_deflate::Compression::Best,
    }
}

/// Uncompressed row length for `width` pixels.
fn expected_data_len(
    width: u32,
    height: u32,
    color: ColorType,
    depth: BitDepth,
) -> Result<usize, EncodingError> {
    let width = usize::try_from(width)
        .map_err(|_| EncodingError::Parameter("width does not fit in memory".to_owned()))?;
    let height = usize::try_from(height)
        .map_err(|_| EncodingError::Parameter("height does not fit in memory".to_owned()))?;
    crate::row_bytes(width, color.channels(), depth)
        .and_then(|row| row.checked_mul(height))
        .ok_or(EncodingError::Format(
            "image size overflows the address space",
        ))
}

/// Writes one chunk: length, type, payload and CRC-32 over type and payload.
fn write_chunk<W: Write>(writer: &mut W, kind: [u8; 4], data: &[u8]) -> Result<(), EncodingError> {
    let length = u32::try_from(data.len())
        .map_err(|_| EncodingError::Parameter("chunk is too large".to_owned()))?;
    writer.write_all(&length.to_be_bytes())?;
    writer.write_all(&kind)?;
    writer.write_all(data)?;
    let crc = fc_deflate::crc32_update(fc_deflate::crc32(&kind), data);
    writer.write_all(&crc.to_be_bytes())?;
    Ok(())
}

fn write_idat<W: Write>(
    writer: &mut W,
    compressed: &[u8],
    chunk_bytes: usize,
) -> Result<(), EncodingError> {
    for chunk in compressed.chunks(chunk_bytes.max(1)) {
        write_chunk(writer, *b"IDAT", chunk)?;
    }
    Ok(())
}

/// Filters every row and prepends its filter type.
fn filter_image(
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    depth: BitDepth,
    compression: Compression,
) -> Result<Vec<u8>, EncodingError> {
    let width = usize::try_from(width)
        .map_err(|_| EncodingError::Parameter("width does not fit in memory".to_owned()))?;
    let height = usize::try_from(height)
        .map_err(|_| EncodingError::Parameter("height does not fit in memory".to_owned()))?;
    let row = crate::row_bytes(width, color.channels(), depth)
        .ok_or(EncodingError::Format("image row overflows"))?;
    let expected = row
        .checked_mul(height)
        .ok_or(EncodingError::Format("image size overflows"))?;
    if data.len() != expected {
        return Err(EncodingError::Parameter(format!(
            "expected {expected} bytes of image data, got {}",
            data.len()
        )));
    }
    let bpp = crate::filter_bpp(color, depth);
    let adaptive = matches!(compression, Compression::Balanced | Compression::High);
    let capacity = expected
        .checked_add(height)
        .ok_or(EncodingError::Format("filtered image overflows"))?;
    let mut filtered = Vec::with_capacity(capacity);
    let mut previous = vec![0_u8; row];
    let mut candidate = Vec::new();
    let mut best = Vec::new();
    for line in data.chunks_exact(row) {
        if adaptive {
            let mut best_filter = filter::FILTERS[0];
            let mut best_score = f64::INFINITY;
            for &kind in &filter::FILTERS {
                filter::filter_row(kind, line, &previous, bpp, &mut candidate);
                let score = entropy(&candidate);
                if score < best_score {
                    best_score = score;
                    best_filter = kind;
                    std::mem::swap(&mut best, &mut candidate);
                }
            }
            filtered.push(best_filter);
            filtered.extend_from_slice(&best);
        } else {
            filter::filter_row(filter::FILTER_UP, line, &previous, bpp, &mut best);
            filtered.push(filter::FILTER_UP);
            filtered.extend_from_slice(&best);
        }
        previous.copy_from_slice(line);
    }
    Ok(filtered)
}

/// Shannon entropy of the byte histogram, in bits per byte.
fn entropy(bytes: &[u8]) -> f64 {
    let mut histogram = [0_u32; 256];
    for &byte in bytes {
        histogram[usize::from(byte)] = histogram[usize::from(byte)].saturating_add(1);
    }
    let total = f64::from(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
    let mut score = 0.0_f64;
    for count in histogram {
        if count > 0 {
            let probability = f64::from(count) / total;
            score -= probability * probability.log2();
        }
    }
    score
}
