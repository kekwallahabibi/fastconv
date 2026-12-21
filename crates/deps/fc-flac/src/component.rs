//! `STREAMINFO` metadata, encoded frames and whole streams.

use crate::bitsink::ByteSink;
use crate::error::{Error, VerifyError};

/// Serializes a component into a [`ByteSink`].
pub trait BitRepr {
    /// Writes this component's bytes to `sink`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if the component cannot be serialized.
    fn write(&self, sink: &mut ByteSink) -> Result<(), Error>;
}

/// The 34-byte `STREAMINFO` metadata block (RFC 9639, section 8.2.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamInfo {
    sample_rate: usize,
    channels: usize,
    bits_per_sample: usize,
    min_blocksize: usize,
    max_blocksize: usize,
    min_framesize: usize,
    max_framesize: usize,
    total_samples: usize,
    md5: [u8; 16],
}

impl StreamInfo {
    /// Creates stream info with the geometry defaults: minimum block size
    /// 65535, maximum block size 0, minimum frame size `0xFFFFFF`,
    /// maximum frame size 0, zero total samples and a zero MD5.
    ///
    /// # Errors
    ///
    /// Returns [`VerifyError`] when `channels` is outside 1..=8,
    /// `bits_per_sample` is outside 8..=25, or `sample_rate` exceeds
    /// 655350 Hz (the frame-header limit; zero is allowed and means unknown).
    pub fn new(
        sample_rate: usize,
        channels: usize,
        bits_per_sample: usize,
    ) -> Result<Self, VerifyError> {
        if !(1..=8).contains(&channels) {
            return Err(VerifyError::new(
                "channels",
                format!("must be in range 1..=8, got {channels}"),
            ));
        }
        if !(8..=25).contains(&bits_per_sample) {
            return Err(VerifyError::new(
                "bits_per_sample",
                format!("must be in range 8..=25, got {bits_per_sample}"),
            ));
        }
        if sample_rate > 655_350 {
            return Err(VerifyError::new(
                "sample_rate",
                format!("must be at most 655350, got {sample_rate}"),
            ));
        }
        Ok(Self {
            sample_rate,
            channels,
            bits_per_sample,
            min_blocksize: 65_535,
            max_blocksize: 0,
            min_framesize: 0xFF_FFFF,
            max_framesize: 0,
            total_samples: 0,
            md5: [0_u8; 16],
        })
    }

    /// Sample rate in Hz; zero means unknown.
    #[must_use]
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Number of channels (1..=8).
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Bits per sample (8..=25).
    #[must_use]
    pub fn bits_per_sample(&self) -> usize {
        self.bits_per_sample
    }

    /// Total interleaved frames; zero means unknown.
    #[must_use]
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    /// Declared minimum block size.
    #[must_use]
    pub fn min_blocksize(&self) -> usize {
        self.min_blocksize
    }

    /// Declared maximum block size.
    #[must_use]
    pub fn max_blocksize(&self) -> usize {
        self.max_blocksize
    }

    /// Declared minimum frame size in bytes.
    #[must_use]
    pub fn min_framesize(&self) -> usize {
        self.min_framesize
    }

    /// Declared maximum frame size in bytes.
    #[must_use]
    pub fn max_framesize(&self) -> usize {
        self.max_framesize
    }

    /// MD5 of the unencoded PCM, or zeros when not computed.
    #[must_use]
    pub fn md5(&self) -> &[u8; 16] {
        &self.md5
    }

    /// Declares the total frame count; zero means unknown.
    pub fn set_total_samples(&mut self, total_samples: usize) {
        self.total_samples = total_samples;
    }

    /// Declares the block-size bounds.
    ///
    /// # Errors
    ///
    /// Returns [`VerifyError`] unless
    /// `1 <= min_blocksize <= max_blocksize <= 65535`.
    pub fn set_block_sizes(
        &mut self,
        min_blocksize: usize,
        max_blocksize: usize,
    ) -> Result<(), VerifyError> {
        if min_blocksize == 0
            || max_blocksize == 0
            || min_blocksize > max_blocksize
            || max_blocksize > 65_535
        {
            return Err(VerifyError::new(
                "block_sizes",
                format!(
                    "must satisfy 1 <= min_blocksize <= max_blocksize <= 65535, got ({min_blocksize}, {max_blocksize})"
                ),
            ));
        }
        self.min_blocksize = min_blocksize;
        self.max_blocksize = max_blocksize;
        Ok(())
    }

    /// Folds one encoded frame into the running statistics.
    pub(crate) fn note_frame(&mut self, block_size: usize, frame_bytes: usize) {
        self.min_blocksize = self.min_blocksize.min(block_size);
        self.max_blocksize = self.max_blocksize.max(block_size);
        self.min_framesize = self.min_framesize.min(frame_bytes);
        self.max_framesize = self.max_framesize.max(frame_bytes);
        self.total_samples = self.total_samples.saturating_add(block_size);
    }

    /// Stores the PCM MD5 computed over a finished stream.
    pub(crate) fn set_md5(&mut self, md5: [u8; 16]) {
        self.md5 = md5;
    }
}

impl BitRepr for StreamInfo {
    fn write(&self, sink: &mut ByteSink) -> Result<(), Error> {
        let to_u32 = |value: usize, mask: u32| u32::try_from(value).unwrap_or(0) & mask;
        // RFC 9639 Table 1 forbids STREAMINFO block sizes below 16 and a
        // maximum below the minimum. The running statistics can hold such
        // values (empty stream, or a final block shorter than 16 samples), so
        // the written block sizes are clamped; 0 frame sizes mean "unknown".
        let min_blocksize = self.min_blocksize.clamp(16, 65_535);
        let max_blocksize = self.max_blocksize.clamp(min_blocksize, 65_535);
        let (min_framesize, max_framesize) =
            if self.max_framesize == 0 || self.min_framesize > self.max_framesize {
                (0, 0)
            } else {
                (self.min_framesize, self.max_framesize)
            };
        sink.write_bits(to_u32(min_blocksize, 0xFFFF), 16);
        sink.write_bits(to_u32(max_blocksize, 0xFFFF), 16);
        sink.write_bits(to_u32(min_framesize, 0xFF_FFFF), 24);
        sink.write_bits(to_u32(max_framesize, 0xFF_FFFF), 24);
        sink.write_bits(to_u32(self.sample_rate, 0xF_FFFF), 20);
        // `channels - 1` and `bits_per_sample - 1` are 3 and 5 bits here,
        // for a 34-byte block in total.
        sink.write_bits(to_u32(self.channels.saturating_sub(1), 0b111), 3);
        sink.write_bits(to_u32(self.bits_per_sample.saturating_sub(1), 0b1_1111), 5);
        sink.write_bits64(
            u64::try_from(self.total_samples).unwrap_or(u64::MAX) & ((1_u64 << 36) - 1),
            36,
        );
        sink.write_bytes(&self.md5);
        sink.align_to_byte();
        Ok(())
    }
}

/// Header facts retained for an encoded frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    block_size: usize,
}

impl FrameHeader {
    /// Samples (frames) in this frame.
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }
}

/// One encoded FLAC frame, retained as its complete byte image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    header: FrameHeader,
    data: Vec<u8>,
}

impl Frame {
    /// Wraps a finished frame byte image.
    pub(crate) fn new(block_size: usize, data: Vec<u8>) -> Self {
        Self {
            header: FrameHeader { block_size },
            data,
        }
    }

    /// The frame's header facts.
    #[must_use]
    pub fn header(&self) -> &FrameHeader {
        &self.header
    }
}

impl BitRepr for Frame {
    fn write(&self, sink: &mut ByteSink) -> Result<(), Error> {
        sink.write_bytes(&self.data);
        Ok(())
    }
}

/// A whole FLAC stream: stream information plus its encoded frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stream {
    info: StreamInfo,
    frames: Vec<Frame>,
}

impl Stream {
    /// Starts an empty stream with the given info.
    pub(crate) fn new(info: StreamInfo) -> Self {
        Self {
            info,
            frames: Vec::new(),
        }
    }

    /// Appends an encoded frame. The caller updates the stream-info
    /// statistics with [`StreamInfo::note_frame`] separately.
    pub(crate) fn push_frame(&mut self, frame: Frame) {
        self.frames.push(frame);
    }

    /// The stream's `STREAMINFO` block.
    #[must_use]
    pub fn stream_info(&self) -> &StreamInfo {
        &self.info
    }

    /// Mutable access to the stream's `STREAMINFO` block.
    pub fn stream_info_mut(&mut self) -> &mut StreamInfo {
        &mut self.info
    }

    /// Number of encoded frames.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// The `index`-th encoded frame, when it exists.
    #[must_use]
    pub fn frame(&self, index: usize) -> Option<&Frame> {
        self.frames.get(index)
    }
}

impl BitRepr for Stream {
    fn write(&self, sink: &mut ByteSink) -> Result<(), Error> {
        sink.write_bytes(b"fLaC");
        // Last metadata block, type 0 (`STREAMINFO`), length 34.
        sink.write_bytes(&[0x80, 0x00, 0x00, 34]);
        self.info.write(sink)?;
        for frame in &self.frames {
            frame.write(sink)?;
        }
        Ok(())
    }
}
