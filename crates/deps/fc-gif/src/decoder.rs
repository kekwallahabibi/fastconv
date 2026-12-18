//! GIF block parsing, frame iteration and pixel expansion.

use std::borrow::Cow;
use std::io::{self, Read};
use std::num::NonZeroU64;

use crate::subblocks::{SubBlockReader, SubBlockState, discard_to_terminator};
use crate::{Error, Frame, check_memory_limit};

/// Default memory limit when a caller does not configure one: 512 MiB.
const DEFAULT_MEMORY_LIMIT: u64 = 512 * 1024 * 1024;

/// Loop count from a `NETSCAPE2.0` application extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Repeat {
    /// Loop forever (extension count 0).
    Infinite,
    /// Replay `n` times after the first play (extension count `n`).
    Finite(u16),
}

impl Default for Repeat {
    fn default() -> Self {
        Self::Finite(0)
    }
}

/// How the canvas is treated before the next frame is drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisposalMethod {
    /// No disposal specified.
    #[default]
    Any,
    /// Keep the frame on the canvas.
    Keep,
    /// Clear the frame rectangle to the background.
    Background,
    /// Restore the canvas to its state before the frame.
    Previous,
}

impl DisposalMethod {
    const fn from_packed(packed: u8) -> Self {
        match (packed >> 2) & 0x07 {
            1 => Self::Keep,
            2 => Self::Background,
            3 => Self::Previous,
            _ => Self::Any,
        }
    }

    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Any => 0,
            Self::Keep => 1,
            Self::Background => 2,
            Self::Previous => 3,
        }
    }
}

/// Color space produced by [`Decoder::read_into_buffer`] and [`Decoder::read_next_frame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorOutput {
    /// Expanded RGBA8 pixels (transparent pixels are `[0, 0, 0, 0]`).
    #[default]
    RGBA,
    /// Raw palette indices, one byte per pixel.
    Indexed,
}

/// Upper bound on decoder memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryLimit {
    /// Budget in bytes covering color tables plus per-frame working buffers.
    Bytes(NonZeroU64),
}

/// Builder for [`Decoder`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    color_output: ColorOutput,
    memory_limit: MemoryLimit,
    skip_frame_decoding: bool,
}

impl DecodeOptions {
    /// Creates options with RGBA output, a 512 MiB memory limit and frame
    /// decoding enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            color_output: ColorOutput::RGBA,
            memory_limit: MemoryLimit::Bytes(
                NonZeroU64::new(DEFAULT_MEMORY_LIMIT).unwrap_or(NonZeroU64::MIN),
            ),
            skip_frame_decoding: false,
        }
    }

    /// Selects the output color space.
    pub fn set_color_output(&mut self, color: ColorOutput) {
        self.color_output = color;
    }

    /// Sets the memory budget for color tables and per-frame buffers.
    pub fn set_memory_limit(&mut self, limit: MemoryLimit) {
        self.memory_limit = limit;
    }

    /// When enabled, [`Decoder::next_frame_info`] skips the image data of the
    /// frame it just reported, so metadata can be scanned without decoding.
    pub fn skip_frame_decoding(&mut self, skip: bool) {
        self.skip_frame_decoding = skip;
    }

    /// Parses the GIF header and logical screen descriptor.
    ///
    /// A zero canvas is accepted here; callers that need pixels reject it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidHeader`] for a bad signature,
    /// [`Error::Truncated`] when the header ends early, and
    /// [`Error::MemoryLimitExceeded`] when the global color table exceeds the
    /// configured limit.
    pub fn read_info<R: Read>(self, mut reader: R) -> Result<Decoder<R>, Error> {
        let mut header = [0_u8; 6];
        read_exact(&mut reader, &mut header)?;
        if &header[..3] != b"GIF" || (&header[3..] != b"87a" && &header[3..] != b"89a") {
            return Err(Error::InvalidHeader);
        }
        let mut screen = [0_u8; 7];
        read_exact(&mut reader, &mut screen)?;
        let width = u16::from_le_bytes([screen[0], screen[1]]);
        let height = u16::from_le_bytes([screen[2], screen[3]]);
        let packed = screen[4];
        let memory_limit = match self.memory_limit {
            MemoryLimit::Bytes(bytes) => bytes.get(),
        };
        let global_palette = if packed & 0x80 != 0 {
            let entries = 1_usize << (usize::from(packed & 0x07) + 1);
            let bytes = entries.checked_mul(3).ok_or(Error::InvalidPalette)?;
            check_memory_limit(memory_limit, bytes)?;
            let mut palette = vec![0_u8; bytes];
            read_exact(&mut reader, &mut palette)?;
            palette
        } else {
            Vec::new()
        };
        Ok(Decoder {
            reader,
            width,
            height,
            global_palette,
            repeat: Repeat::default(),
            memory_limit,
            color_output: self.color_output,
            skip_frame_decoding: self.skip_frame_decoding,
            gce: GraphicControl::default(),
            pending: None,
            finished: false,
        })
    }
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Metadata of one GIF image frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameInfo {
    /// Frame offset from the left canvas edge.
    pub left: u16,
    /// Frame offset from the top canvas edge.
    pub top: u16,
    /// Frame width in pixels.
    pub width: u16,
    /// Frame height in pixels.
    pub height: u16,
    /// Delay in hundredths of a second.
    pub delay: u16,
    /// Disposal method of the frame.
    pub dispose: DisposalMethod,
    /// Palette index treated as transparent.
    pub transparent: Option<u8>,
}

#[derive(Clone, Copy, Debug, Default)]
struct GraphicControl {
    delay: u16,
    dispose: DisposalMethod,
    transparent: Option<u8>,
}

struct PendingFrame {
    info: FrameInfo,
    palette: Vec<u8>,
    min_code_size: u8,
    interlaced: bool,
}

/// Streaming GIF decoder.
pub struct Decoder<R: Read> {
    reader: R,
    width: u16,
    height: u16,
    global_palette: Vec<u8>,
    repeat: Repeat,
    memory_limit: u64,
    color_output: ColorOutput,
    skip_frame_decoding: bool,
    gce: GraphicControl,
    pending: Option<PendingFrame>,
    finished: bool,
}

impl<R: Read> Decoder<R> {
    /// Logical screen width.
    #[must_use]
    pub fn width(&self) -> u16 {
        self.width
    }

    /// Logical screen height.
    #[must_use]
    pub fn height(&self) -> u16 {
        self.height
    }

    /// Loop count seen so far; callers read it after scanning all frames.
    #[must_use]
    pub fn repeat(&self) -> Repeat {
        self.repeat
    }

    /// Advances to the next image descriptor and returns its metadata.
    ///
    /// Extensions are consumed on the way (graphic control, loop count,
    /// comments and unknown blocks). A pending, not yet decoded frame is
    /// skipped first. With `skip_frame_decoding` enabled the returned frame's
    /// image data is skipped too, so metadata-only scans never run `LZW`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFrame`], [`Error::InvalidPalette`],
    /// [`Error::InvalidCode`], [`Error::MemoryLimitExceeded`],
    /// [`Error::Truncated`] or [`Error::Io`] for malformed or truncated input.
    pub fn next_frame_info(&mut self) -> Result<Option<FrameInfo>, Error> {
        if self.pending.take().is_some() {
            self.skip_image_data()?;
        }
        if self.finished {
            return Ok(None);
        }
        loop {
            let Some(block) = read_byte_optional(&mut self.reader)? else {
                self.finished = true;
                return Ok(None);
            };
            match block {
                0x21 => self.read_extension()?,
                0x2C => {
                    let info = self.read_image_descriptor()?;
                    if self.skip_frame_decoding {
                        self.skip_image_data()?;
                        self.pending = None;
                    }
                    return Ok(Some(info));
                }
                0x3B => {
                    self.finished = true;
                    return Ok(None);
                }
                _ => return Err(Error::InvalidData("unknown top-level GIF block")),
            }
        }
    }

    /// Decodes the pending frame into `buf`.
    ///
    /// `buf` must be exactly `width * height * 4` bytes for
    /// [`ColorOutput::RGBA`] or `width * height` bytes for
    /// [`ColorOutput::Indexed`], where the dimensions are the frame's, not the
    /// canvas's.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFrame`] without a pending frame or with a
    /// mismatched buffer length, [`Error::InvalidPalette`] for an index beyond
    /// the active color table, [`Error::InvalidCode`] for a malformed `LZW`
    /// stream, and [`Error::Io`]/[`Error::Truncated`] for reader failures.
    pub fn read_into_buffer(&mut self, buf: &mut [u8]) -> Result<(), Error> {
        let pixels = {
            let pending = self.pending.as_ref().ok_or(Error::InvalidFrame)?;
            pixel_count(pending.info)?
        };
        let mut indices = vec![0_u8; pixels];
        self.read_into_buffer_with_scratch(buf, &mut indices)
    }

    /// Decodes the pending frame into `buf` using caller-provided index
    /// scratch.
    ///
    /// Same as [`Self::read_into_buffer`], but the `width * height` index
    /// buffer comes from `scratch` instead of an internal allocation, so a
    /// caller with its own memory budget can charge every decoder allocation.
    ///
    /// # Errors
    ///
    /// Same as [`Self::read_into_buffer`], plus [`Error::InvalidFrame`] when
    /// `scratch` is shorter than the frame's pixel count.
    pub fn read_into_buffer_with_scratch(
        &mut self,
        buf: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<(), Error> {
        let (pixels, expected) = {
            let pending = self.pending.as_ref().ok_or(Error::InvalidFrame)?;
            let pixels = pixel_count(pending.info)?;
            let expected = match self.color_output {
                ColorOutput::RGBA => pixels.checked_mul(4).ok_or(Error::InvalidFrame)?,
                ColorOutput::Indexed => pixels,
            };
            (pixels, expected)
        };
        if buf.len() != expected {
            return Err(Error::InvalidFrame);
        }
        let indices = scratch.get_mut(..pixels).ok_or(Error::InvalidFrame)?;
        let pending = self.pending.take().ok_or(Error::InvalidFrame)?;
        self.decode_indices(&pending, indices)?;
        expand_into(&pending, indices, buf, self.color_output)
    }

    /// Allocates and returns the next fully decoded frame.
    ///
    /// If no frame is pending this first behaves like
    /// [`Self::next_frame_info`]. The buffer allocation is checked against the
    /// memory limit before it happens.
    ///
    /// # Errors
    ///
    /// Same as [`Self::next_frame_info`] and [`Self::read_into_buffer`].
    pub fn read_next_frame(&mut self) -> Result<Option<Frame<'static>>, Error> {
        if self.pending.is_none() && self.next_frame_info()?.is_none() {
            return Ok(None);
        }
        let pending = self.pending.take().ok_or(Error::InvalidFrame)?;
        let pixels = pixel_count(pending.info)?;
        let output = match self.color_output {
            ColorOutput::RGBA => pixels.checked_mul(4).ok_or(Error::InvalidFrame)?,
            ColorOutput::Indexed => pixels,
        };
        let total = pending
            .palette
            .len()
            .checked_add(output)
            .and_then(|bytes| bytes.checked_add(pixels))
            .ok_or(Error::InvalidFrame)?;
        check_memory_limit(self.memory_limit, total)?;
        let mut indices = vec![0_u8; pixels];
        self.decode_indices(&pending, &mut indices)?;
        let mut buffer = vec![0_u8; output];
        expand_into(&pending, &indices, &mut buffer, self.color_output)?;
        Ok(Some(Frame {
            left: pending.info.left,
            top: pending.info.top,
            width: pending.info.width,
            height: pending.info.height,
            delay: pending.info.delay,
            dispose: pending.info.dispose,
            transparent: pending.info.transparent,
            buffer: Cow::Owned(buffer),
            palette: Some(pending.palette),
        }))
    }

    fn read_extension(&mut self) -> Result<(), Error> {
        let label = read_byte(&mut self.reader)?;
        match label {
            0xF9 => self.read_graphic_control(),
            0xFF => self.read_application_extension(),
            _ => self.skip_sub_blocks(),
        }
    }

    fn read_graphic_control(&mut self) -> Result<(), Error> {
        let size = read_byte(&mut self.reader)?;
        if size != 4 {
            return Err(Error::InvalidData(
                "graphic control extension block size is not 4",
            ));
        }
        let mut block = [0_u8; 4];
        read_exact(&mut self.reader, &mut block)?;
        let packed = block[0];
        self.gce.delay = u16::from_le_bytes([block[1], block[2]]);
        self.gce.dispose = DisposalMethod::from_packed(packed);
        self.gce.transparent = if packed & 0x01 != 0 {
            Some(block[3])
        } else {
            None
        };
        self.skip_sub_blocks()
    }

    fn read_application_extension(&mut self) -> Result<(), Error> {
        let size = read_byte(&mut self.reader)?;
        let mut identifier = vec![0_u8; usize::from(size)];
        read_exact(&mut self.reader, &mut identifier)?;
        let loop_extension = identifier == b"NETSCAPE2.0" || identifier == b"ANIMEXTS1.0";
        let mut first_block = true;
        while let Some(length) = read_sub_block_length(&mut self.reader)? {
            let mut data = [0_u8; 255];
            read_exact(&mut self.reader, &mut data[..length])?;
            if loop_extension && first_block && length == 3 && data[0] == 1 {
                let count = u16::from_le_bytes([data[1], data[2]]);
                self.repeat = if count == 0 {
                    Repeat::Infinite
                } else {
                    Repeat::Finite(count)
                };
            }
            first_block = false;
        }
        Ok(())
    }

    fn skip_sub_blocks(&mut self) -> Result<(), Error> {
        while let Some(length) = read_sub_block_length(&mut self.reader)? {
            let mut scratch = [0_u8; 255];
            read_exact(&mut self.reader, &mut scratch[..length])?;
        }
        Ok(())
    }

    fn read_image_descriptor(&mut self) -> Result<FrameInfo, Error> {
        let mut descriptor = [0_u8; 9];
        read_exact(&mut self.reader, &mut descriptor)?;
        let left = u16::from_le_bytes([descriptor[0], descriptor[1]]);
        let top = u16::from_le_bytes([descriptor[2], descriptor[3]]);
        let width = u16::from_le_bytes([descriptor[4], descriptor[5]]);
        let height = u16::from_le_bytes([descriptor[6], descriptor[7]]);
        let packed = descriptor[8];
        let interlaced = packed & 0x40 != 0;
        let palette = if packed & 0x80 != 0 {
            let entries = 1_usize << (usize::from(packed & 0x07) + 1);
            let bytes = entries.checked_mul(3).ok_or(Error::InvalidPalette)?;
            check_memory_limit(self.memory_limit, bytes)?;
            let mut palette = vec![0_u8; bytes];
            read_exact(&mut self.reader, &mut palette)?;
            palette
        } else {
            self.global_palette.clone()
        };
        if palette.is_empty() {
            return Err(Error::InvalidPalette);
        }
        let min_code_size = match read_byte(&mut self.reader)? {
            // Some writers emit 1 for two-color images; fc-lzw needs at least 2.
            1 => 2,
            size @ 2..=8 => size,
            _ => return Err(Error::InvalidCode),
        };
        let info = FrameInfo {
            left,
            top,
            width,
            height,
            delay: self.gce.delay,
            dispose: self.gce.dispose,
            transparent: self.gce.transparent,
        };
        self.gce = GraphicControl::default();
        let pixels = usize::from(width)
            .checked_mul(usize::from(height))
            .ok_or(Error::InvalidFrame)?;
        // Metadata-only scans never allocate the pixel or index buffers, so
        // only the retained color table is charged against the limit.
        let total = if self.skip_frame_decoding {
            palette.len()
        } else {
            let output = match self.color_output {
                ColorOutput::RGBA => pixels.checked_mul(4),
                ColorOutput::Indexed => Some(pixels),
            }
            .ok_or(Error::InvalidFrame)?;
            palette
                .len()
                .checked_add(output)
                .and_then(|bytes| bytes.checked_add(pixels))
                .ok_or(Error::InvalidFrame)?
        };
        check_memory_limit(self.memory_limit, total)?;
        self.pending = Some(PendingFrame {
            info,
            palette,
            min_code_size,
            interlaced,
        });
        Ok(info)
    }

    fn skip_image_data(&mut self) -> Result<(), Error> {
        let mut state = SubBlockState::default();
        discard_to_terminator(&mut self.reader, &mut state)
    }

    fn decode_indices(&mut self, pending: &PendingFrame, indices: &mut [u8]) -> Result<(), Error> {
        let mut state = SubBlockState::default();
        {
            let sub = SubBlockReader::new(&mut self.reader, &mut state);
            let mut lzw = fc_lzw::Decoder::new(
                sub,
                pending.min_code_size,
                fc_lzw::Flavor::Gif,
                indices.len(),
            );
            let mut filled = 0_usize;
            while filled < indices.len() {
                match lzw.read(&mut indices[filled..]) {
                    Ok(0) => return Err(Error::InvalidCode),
                    Ok(read) => filled += read,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(Error::from(error)),
                }
            }
            // Exactly the expected count must be followed by the end code: a
            // further decoded byte overruns `max_output` and errors here.
            let mut extra = [0_u8; 1];
            match lzw.read(&mut extra) {
                Ok(0) => {}
                Ok(_) => return Err(Error::InvalidCode),
                Err(error) => return Err(Error::from(error)),
            }
        }
        discard_to_terminator(&mut self.reader, &mut state)
    }
}

fn pixel_count(info: FrameInfo) -> Result<usize, Error> {
    usize::from(info.width)
        .checked_mul(usize::from(info.height))
        .ok_or(Error::InvalidFrame)
}

/// Rows in the order their pixels appear in the (optionally interlaced) stream.
fn row_order(height: usize, interlaced: bool) -> impl Iterator<Item = usize> {
    const SEQUENTIAL: [(usize, usize); 1] = [(0, 1)];
    const INTERLACED: [(usize, usize); 4] = [(0, 8), (4, 8), (2, 4), (1, 2)];
    // Non-allocating on purpose: the row list is file-derived (up to 65535
    // entries) and must not escape the decoder's memory accounting.
    let passes: &'static [(usize, usize)] = if interlaced { &INTERLACED } else { &SEQUENTIAL };
    passes
        .iter()
        .flat_map(move |&(start, step)| (start..height).step_by(step))
}

fn expand_into(
    pending: &PendingFrame,
    indices: &[u8],
    out: &mut [u8],
    color: ColorOutput,
) -> Result<(), Error> {
    let width = usize::from(pending.info.width);
    let height = usize::from(pending.info.height);
    let entries = pending.palette.len() / 3;
    let transparent = pending.info.transparent;
    let mut source = indices.iter().copied();
    for row in row_order(height, pending.interlaced) {
        for column in 0..width {
            let index = source.next().ok_or(Error::InvalidFrame)?;
            let position = row.saturating_mul(width).saturating_add(column);
            match color {
                ColorOutput::RGBA => {
                    let start = position.checked_mul(4).ok_or(Error::InvalidFrame)?;
                    let pixel = out.get_mut(start..start + 4).ok_or(Error::InvalidFrame)?;
                    if transparent == Some(index) {
                        pixel.fill(0);
                    } else {
                        let base = usize::from(index)
                            .checked_mul(3)
                            .ok_or(Error::InvalidPalette)?;
                        let rgb = pending
                            .palette
                            .get(base..base + 3)
                            .ok_or(Error::InvalidPalette)?;
                        pixel[..3].copy_from_slice(rgb);
                        pixel[3] = 255;
                    }
                }
                ColorOutput::Indexed => {
                    // The transparent index is never used to look up a color,
                    // so it is not range-checked (many writers emit one past
                    // the table); every visible index is.
                    if transparent != Some(index) && usize::from(index) >= entries {
                        return Err(Error::InvalidPalette);
                    }
                    let slot = out.get_mut(position).ok_or(Error::InvalidFrame)?;
                    *slot = index;
                }
            }
        }
    }
    Ok(())
}

fn read_exact<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<(), Error> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(error) => Err(Error::from(error)),
    }
}

fn read_byte<R: Read>(reader: &mut R) -> Result<u8, Error> {
    let mut byte = [0_u8; 1];
    read_exact(reader, &mut byte)?;
    Ok(byte[0])
}

fn read_byte_optional<R: Read>(reader: &mut R) -> Result<Option<u8>, Error> {
    let mut byte = [0_u8; 1];
    loop {
        match reader.read(&mut byte) {
            Ok(0) => return Ok(None),
            Ok(_) => return Ok(Some(byte[0])),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(Error::from(error)),
        }
    }
}

/// Reads one sub-block length, consuming the terminator: `Some(n)` for a
/// payload of `n` bytes, `None` once the zero-length terminator was read.
fn read_sub_block_length<R: Read>(reader: &mut R) -> Result<Option<usize>, Error> {
    let length = read_byte(reader)?;
    if length == 0 {
        Ok(None)
    } else {
        Ok(Some(usize::from(length)))
    }
}
