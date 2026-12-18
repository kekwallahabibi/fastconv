//! `GIF89a` encoding on top of [`fc_lzw`].

use std::io::Write;

use crate::decoder::{DisposalMethod, Repeat};
use crate::subblocks::SubBlockWriter;
use crate::{Error, Frame};

/// Streaming `GIF89a` encoder.
///
/// [`Encoder::new`] writes the header and logical screen descriptor
/// immediately, [`Encoder::write_frame`] writes frames in order, and the
/// trailer is written by [`Encoder::into_inner`] or, best effort, on drop.
pub struct Encoder<W: Write> {
    writer: Option<W>,
    width: u16,
    height: u16,
    global_palette: Vec<u8>,
    global_table_len: usize,
    frames_written: u64,
    finished: bool,
}

impl<W: Write> Encoder<W> {
    /// Creates an encoder and writes the header immediately.
    ///
    /// `global_palette` is an optional list of RGB triples; empty means no
    /// global color table. Zero dimensions are rejected: consumers never pass
    /// them and an error is the no-panic choice.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFrame`] for zero dimensions,
    /// [`Error::InvalidPalette`] for a palette that is not whole RGB triples or
    /// has more than 256 entries, and [`Error::Io`] for writer failures.
    pub fn new(
        mut writer: W,
        width: u16,
        height: u16,
        global_palette: &[u8],
    ) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidFrame);
        }
        let global_table_len = palette_table_len(global_palette)?;
        let mut header =
            Vec::with_capacity(13_usize.saturating_add(global_table_len.saturating_mul(3)));
        header.extend_from_slice(b"GIF89a");
        header.extend_from_slice(&width.to_le_bytes());
        header.extend_from_slice(&height.to_le_bytes());
        if global_table_len == 0 {
            header.extend_from_slice(&[0, 0, 0]);
        } else {
            header.push(0x80 | table_size_bits(global_table_len));
            header.extend_from_slice(&[0, 0]);
            for entry in 0..global_table_len {
                match global_palette.get(entry.saturating_mul(3)..entry.saturating_mul(3) + 3) {
                    Some(rgb) => header.extend_from_slice(rgb),
                    None => header.extend_from_slice(&[0, 0, 0]),
                }
            }
        }
        writer.write_all(&header)?;
        Ok(Self {
            writer: Some(writer),
            width,
            height,
            global_palette: global_palette.to_vec(),
            global_table_len,
            frames_written: 0,
            finished: false,
        })
    }

    /// Writes the `NETSCAPE2.0` loop extension.
    ///
    /// [`Repeat::Infinite`] writes count 0; [`Repeat::Finite`] writes its count
    /// as the number of replays after the first play. A count of 0 on the wire
    /// means "loop forever", so [`Repeat::Finite(0)`](Repeat::Finite) (play
    /// once) writes no extension at all.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFrame`] once a frame has been written (the
    /// extension must precede image data) and [`Error::Io`] on writer failure.
    pub fn set_repeat(&mut self, repeat: Repeat) -> Result<(), Error> {
        if self.frames_written > 0 {
            return Err(Error::InvalidFrame);
        }
        let count = match repeat {
            Repeat::Infinite => 0,
            Repeat::Finite(0) => return Ok(()),
            Repeat::Finite(count) => count,
        };
        let writer = self.writer.as_mut().ok_or(Error::InvalidFrame)?;
        writer.write_all(&[0x21, 0xFF, 0x0B])?;
        writer.write_all(b"NETSCAPE2.0")?;
        writer.write_all(&[0x03, 0x01])?;
        writer.write_all(&count.to_le_bytes())?;
        writer.write_all(&[0x00])?;
        Ok(())
    }

    /// Writes one frame with an optional graphic control extension.
    ///
    /// The buffer must hold exactly `width * height` palette indices, the
    /// frame rectangle must fit the canvas, and the effective palette (local
    /// else global) must exist and cover every index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFrame`] for a zero-sized or out-of-canvas
    /// frame or a buffer length mismatch, [`Error::InvalidPalette`] for a
    /// missing or malformed palette or an out-of-range index,
    /// [`Error::InvalidCode`]/[`Error::Lzw`] for `LZW` setup failures, and
    /// [`Error::Io`] for writer failures.
    pub fn write_frame(&mut self, frame: &Frame<'_>) -> Result<(), Error> {
        if frame.width == 0 || frame.height == 0 {
            return Err(Error::InvalidFrame);
        }
        let pixels = usize::from(frame.width)
            .checked_mul(usize::from(frame.height))
            .ok_or(Error::InvalidFrame)?;
        if frame.buffer.len() != pixels {
            return Err(Error::InvalidFrame);
        }
        if u32::from(frame.left).saturating_add(u32::from(frame.width)) > u32::from(self.width)
            || u32::from(frame.top).saturating_add(u32::from(frame.height)) > u32::from(self.height)
        {
            return Err(Error::InvalidFrame);
        }
        let (palette, table_len, local) = if let Some(palette) = frame.palette.as_deref() {
            let table_len = palette_table_len(palette)?;
            if table_len == 0 {
                return Err(Error::InvalidPalette);
            }
            (palette.to_vec(), table_len, true)
        } else {
            if self.global_table_len == 0 {
                return Err(Error::InvalidPalette);
            }
            (self.global_palette.clone(), self.global_table_len, false)
        };
        let entries = palette.len() / 3;
        for &index in frame.buffer.iter() {
            if usize::from(index) >= entries {
                return Err(Error::InvalidPalette);
            }
        }
        let writer = self.writer.as_mut().ok_or(Error::InvalidFrame)?;
        if frame.delay > 0 || frame.dispose != DisposalMethod::Any || frame.transparent.is_some() {
            let packed = (frame.dispose.code() << 2) | u8::from(frame.transparent.is_some());
            let delay = frame.delay.to_le_bytes();
            let transparent = frame.transparent.unwrap_or(0);
            writer.write_all(&[
                0x21,
                0xF9,
                0x04,
                packed,
                delay[0],
                delay[1],
                transparent,
                0x00,
            ])?;
        }
        let mut descriptor = Vec::with_capacity(10);
        descriptor.push(0x2C);
        descriptor.extend_from_slice(&frame.left.to_le_bytes());
        descriptor.extend_from_slice(&frame.top.to_le_bytes());
        descriptor.extend_from_slice(&frame.width.to_le_bytes());
        descriptor.extend_from_slice(&frame.height.to_le_bytes());
        descriptor.push(if local {
            0x80 | table_size_bits(table_len)
        } else {
            0
        });
        writer.write_all(&descriptor)?;
        if local {
            for entry in 0..table_len {
                match palette.get(entry.saturating_mul(3)..entry.saturating_mul(3) + 3) {
                    Some(rgb) => writer.write_all(rgb)?,
                    None => writer.write_all(&[0, 0, 0])?,
                }
            }
        }
        let code_size = min_code_size(table_len);
        writer.write_all(&[code_size])?;
        let mut lzw =
            fc_lzw::Encoder::new(SubBlockWriter::new(writer), code_size, fc_lzw::Flavor::Gif)?;
        lzw.write_chunk(&frame.buffer)?;
        let sub = lzw.finish()?;
        sub.finish()?;
        self.frames_written = self.frames_written.saturating_add(1);
        Ok(())
    }

    /// Writes the trailer, flushes, and returns the underlying writer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for writer failures.
    pub fn into_inner(mut self) -> Result<W, Error> {
        self.write_trailer()?;
        self.writer.take().ok_or(Error::InvalidFrame)
    }

    fn write_trailer(&mut self) -> Result<(), Error> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let writer = self.writer.as_mut().ok_or(Error::InvalidFrame)?;
        writer.write_all(&[0x3B])?;
        writer.flush()?;
        Ok(())
    }
}

impl<W: Write> Drop for Encoder<W> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let Some(writer) = self.writer.as_mut() {
            // `Drop` cannot report errors: the trailer is best effort here and
            // `into_inner` is the fallible finish path for callers that care.
            self.finished = writer
                .write_all(&[0x3B])
                .and_then(|()| writer.flush())
                .is_ok();
        }
    }
}

/// Number of entries in the written color table: next power of two of the
/// palette entries, at least two; zero for an empty palette.
fn palette_table_len(palette: &[u8]) -> Result<usize, Error> {
    if palette.is_empty() {
        return Ok(0);
    }
    if !palette.len().is_multiple_of(3) {
        return Err(Error::InvalidPalette);
    }
    let entries = palette.len() / 3;
    if entries > 256 {
        return Err(Error::InvalidPalette);
    }
    Ok(entries.next_power_of_two().max(2))
}

fn table_size_bits(table_len: usize) -> u8 {
    u8::try_from(table_len.trailing_zeros().saturating_sub(1)).unwrap_or(0)
}

fn min_code_size(table_len: usize) -> u8 {
    u8::try_from(table_len.trailing_zeros()).unwrap_or(8).max(2)
}
