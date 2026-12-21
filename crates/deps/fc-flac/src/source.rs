//! PCM source and fill traits plus the reusable [`FrameBuf`] block buffer.

use crate::error::{SourceError, VerifyError};

/// Target receiving decoded samples from a [`Source`].
pub trait Fill {
    /// Copies interleaved `i32` samples into the target.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the samples cannot be accepted.
    fn fill_interleaved(&mut self, samples: &[i32]) -> Result<(), SourceError>;

    /// Copies little-endian PCM bytes (each sample `bytes_per_sample`
    /// bytes wide) into the target.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the samples cannot be accepted.
    fn fill_le_bytes(&mut self, bytes: &[u8], bytes_per_sample: usize) -> Result<(), SourceError>;
}

/// A pull source of interleaved PCM frames.
pub trait Source {
    /// Number of channels in the stream.
    fn channels(&self) -> usize;

    /// Bits per sample (already validated by the caller to be in range).
    fn bits_per_sample(&self) -> usize;

    /// Sample rate in Hz; zero means unknown.
    fn sample_rate(&self) -> usize;

    /// Declared total frame count, when known. Implementations keep this
    /// value fixed for the life of the source, even as frames are read.
    fn len_hint(&self) -> Option<usize>;

    /// Reads up to `block_size` frames into `dest` and returns how many
    /// frames were filled. Returning zero marks the end of the stream.
    ///
    /// # Errors
    ///
    /// Propagates the underlying read failure as [`SourceError`].
    fn read_samples<F: Fill>(
        &mut self,
        block_size: usize,
        dest: &mut F,
    ) -> Result<usize, SourceError>;
}

/// Reusable interleaved-`i32` frame buffer for [`crate::encode_fixed_size_frame`].
///
/// Each `fill_*` call replaces the contents: the filled-frame count resets
/// and at most `capacity` whole frames are copied, dropping any tail that
/// does not complete a frame or exceeds the capacity.
#[derive(Debug, Clone)]
pub struct FrameBuf {
    channels: usize,
    capacity: usize,
    samples: Vec<i32>,
    filled_frames: usize,
}

impl FrameBuf {
    /// Allocates a buffer holding `block_size` frames of `channels`
    /// channels.
    ///
    /// # Errors
    ///
    /// Returns [`VerifyError`] when `channels` is outside 1..=8 or
    /// `block_size` is outside 16..=65535 (the range the streaming entry
    /// point accepts; the final block may still be shorter).
    pub fn with_size(channels: usize, block_size: usize) -> Result<Self, VerifyError> {
        if !(1..=8).contains(&channels) {
            return Err(VerifyError::new(
                "FrameBuf::with_size (channels)",
                format!("must be in range 1..=8, got {channels}"),
            ));
        }
        if !(16..=65_535).contains(&block_size) {
            return Err(VerifyError::new(
                "FrameBuf::with_size (block size)",
                format!("must be in range 16..=65535, got {block_size}"),
            ));
        }
        Ok(Self::with_capacity_unchecked(channels, block_size))
    }

    /// Allocates without range checks; the streaming encoder validates the
    /// stream parameters before constructing its read buffers and must
    /// accept short final blocks.
    pub(crate) fn with_capacity_unchecked(channels: usize, capacity: usize) -> Self {
        Self {
            channels,
            capacity,
            samples: vec![0; capacity.saturating_mul(channels)],
            filled_frames: 0,
        }
    }

    /// Channel count the buffer was allocated for.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Frame capacity the buffer was allocated with.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Frames filled by the most recent `fill_*` call.
    pub(crate) fn filled_frame_count(&self) -> usize {
        self.filled_frames
    }

    /// The filled interleaved samples.
    pub(crate) fn filled_samples(&self) -> &[i32] {
        &self.samples[..self.filled_frames.saturating_mul(self.channels)]
    }
}

impl Fill for FrameBuf {
    fn fill_interleaved(&mut self, samples: &[i32]) -> Result<(), SourceError> {
        let whole_frames = samples.len().checked_div(self.channels).unwrap_or(0);
        let take_frames = whole_frames.min(self.capacity);
        let take = take_frames.saturating_mul(self.channels);
        self.samples[..take].copy_from_slice(&samples[..take]);
        self.filled_frames = take_frames;
        Ok(())
    }

    fn fill_le_bytes(&mut self, bytes: &[u8], bytes_per_sample: usize) -> Result<(), SourceError> {
        if !(1..=4).contains(&bytes_per_sample) {
            return Err(SourceError::InvalidData(
                "bytes_per_sample must be in 1..=4",
            ));
        }
        let bytes_per_frame = self.channels.saturating_mul(bytes_per_sample);
        let available = bytes.len().checked_div(bytes_per_frame).unwrap_or(0);
        let take_frames = available.min(self.capacity);
        for frame in 0..take_frames {
            for channel in 0..self.channels {
                let start = (frame * self.channels + channel) * bytes_per_sample;
                let raw = &bytes[start..start + bytes_per_sample];
                let mut padded = [0_u8; 4];
                padded[..bytes_per_sample].copy_from_slice(raw);
                if bytes_per_sample < 4 && raw.last().is_some_and(|byte| byte & 0x80 != 0) {
                    for slot in &mut padded[bytes_per_sample..] {
                        *slot = 0xFF;
                    }
                }
                let value = i32::from_le_bytes(padded);
                let position = frame * self.channels + channel;
                self.samples[position] = value;
            }
        }
        self.filled_frames = take_frames;
        Ok(())
    }
}
