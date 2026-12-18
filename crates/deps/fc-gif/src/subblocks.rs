//! GIF data sub-block framing shared by the decoder and the encoder.

use std::io::{self, Read, Write};

/// Tracks how much of the current data sub-block has been consumed.
///
/// The state lives outside [`SubBlockReader`] so the caller can resume reading
/// (or draining) the same sub-block stream after the `LZW` decoder that
/// borrowed it has been dropped.
#[derive(Debug, Default)]
pub(crate) struct SubBlockState {
    remaining: usize,
    terminated: bool,
}

/// Presents the payload of GIF data sub-blocks as one continuous byte stream.
pub(crate) struct SubBlockReader<'a, R: Read> {
    reader: &'a mut R,
    state: &'a mut SubBlockState,
}

impl<'a, R: Read> SubBlockReader<'a, R> {
    pub(crate) fn new(reader: &'a mut R, state: &'a mut SubBlockState) -> Self {
        Self { reader, state }
    }
}

impl<R: Read> Read for SubBlockReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.state.terminated {
            return Ok(0);
        }
        if self.state.remaining == 0 {
            let mut length = [0_u8; 1];
            self.reader.read_exact(&mut length)?;
            if length[0] == 0 {
                self.state.terminated = true;
                return Ok(0);
            }
            self.state.remaining = usize::from(length[0]);
        }
        let take = buf.len().min(self.state.remaining);
        let read = self.reader.read(&mut buf[..take])?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "GIF data sub-block is truncated",
            ));
        }
        self.state.remaining = self.state.remaining.saturating_sub(read);
        Ok(read)
    }
}

/// Discards bytes from `reader` until the current sub-block stream ends.
pub(crate) fn discard_to_terminator<R: Read>(
    reader: &mut R,
    state: &mut SubBlockState,
) -> Result<(), crate::Error> {
    let mut sub = SubBlockReader::new(reader, state);
    let mut scratch = [0_u8; 128];
    loop {
        match sub.read(&mut scratch) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(crate::Error::from(error)),
        }
    }
}

/// Splits every write into GIF data sub-blocks of at most 255 bytes.
pub(crate) struct SubBlockWriter<'a, W: Write> {
    writer: &'a mut W,
    block: [u8; 255],
    len: usize,
}

impl<'a, W: Write> SubBlockWriter<'a, W> {
    pub(crate) fn new(writer: &'a mut W) -> Self {
        Self {
            writer,
            block: [0_u8; 255],
            len: 0,
        }
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let length = u8::try_from(self.len).unwrap_or(u8::MAX);
        self.writer.write_all(&[length])?;
        self.writer.write_all(&self.block[..self.len])?;
        self.len = 0;
        Ok(())
    }

    /// Writes the pending partial block and the zero-length terminator.
    pub(crate) fn finish(mut self) -> io::Result<()> {
        self.flush_block()?;
        self.writer.write_all(&[0x00])?;
        self.writer.flush()
    }
}

impl<W: Write> Write for SubBlockWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        for &byte in buf {
            self.block[self.len] = byte;
            self.len += 1;
            if self.len == self.block.len() {
                self.flush_block()?;
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_block()?;
        self.writer.flush()
    }
}
