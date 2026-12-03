//! Streaming audio trim and volume applied to interleaved `f32` PCM.
//!
//! Trim runs first, then volume, then the shared `[-1.0, 1.0]` clamp. The
//! processor keeps only counters and no reusable allocation, so a worker can
//! stream a whole track without per-frame heap churn.

use std::fmt;

use fastconv_domain::{TrimRange, VolumeGain};

/// Failures from the trim/volume processor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioExtraError {
    /// The sample rate or channel count was invalid.
    InvalidFormat { sample_rate: u32, channels: u16 },
    /// An interleaved block was not frame-aligned.
    UnalignedSamples { len: usize, channels: u16 },
}

impl fmt::Display for AudioExtraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat {
                sample_rate,
                channels,
            } => write!(
                f,
                "invalid audio format for trim/volume: {sample_rate} Hz, {channels} channels"
            ),
            Self::UnalignedSamples { len, channels } => write!(
                f,
                "audio block of {len} samples is not aligned to {channels} channels"
            ),
        }
    }
}

impl std::error::Error for AudioExtraError {}

/// Bounded streaming trim + volume processor.
#[derive(Debug, Clone)]
pub struct AudioTrimVolumeProcessor {
    trim: Option<TrimRange>,
    volume: VolumeGain,
    sample_rate: u32,
    channels: u16,
    origin_us: i64,
    next_frame: u64,
    kept_frames: u64,
}

impl AudioTrimVolumeProcessor {
    /// Creates a processor for one audio stream.
    ///
    /// `origin_us` is the stream's presentation timestamp relative to the
    /// shared file timeline origin, which is what `--trim` addresses.
    ///
    /// # Errors
    ///
    /// Returns [`AudioExtraError::InvalidFormat`] for zero rate/channels.
    pub fn new(
        trim: Option<TrimRange>,
        volume: VolumeGain,
        sample_rate: u32,
        channels: u16,
        origin_us: i64,
    ) -> Result<Self, AudioExtraError> {
        if sample_rate == 0 || channels == 0 {
            return Err(AudioExtraError::InvalidFormat {
                sample_rate,
                channels,
            });
        }
        Ok(Self {
            trim,
            volume,
            sample_rate,
            channels,
            origin_us,
            next_frame: 0,
            kept_frames: 0,
        })
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.trim.is_some() || !self.volume.is_unity()
    }

    #[must_use]
    pub const fn trim(&self) -> Option<TrimRange> {
        self.trim
    }

    #[must_use]
    pub const fn volume(&self) -> VolumeGain {
        self.volume
    }

    #[must_use]
    pub const fn kept_frames(&self) -> u64 {
        self.kept_frames
    }

    /// Feeds one frame-aligned interleaved block, appending kept samples.
    ///
    /// # Errors
    ///
    /// Returns [`AudioExtraError::UnalignedSamples`] for a partial frame.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the value is clamped to [-1.0, 1.0] before narrowing to f32"
    )]
    pub fn push(&mut self, pcm: &[f32], out: &mut Vec<f32>) -> Result<(), AudioExtraError> {
        let channels = usize::from(self.channels);
        if !pcm.len().is_multiple_of(channels) {
            return Err(AudioExtraError::UnalignedSamples {
                len: pcm.len(),
                channels: self.channels,
            });
        }
        let gain = self.volume.get();
        let rate = u128::from(self.sample_rate);
        for frame in pcm.chunks_exact(channels) {
            let index = self.next_frame;
            self.next_frame = self.next_frame.saturating_add(1);
            let offset_us = u128::from(index).saturating_mul(1_000_000) / rate;
            let pts_us = i64::try_from(offset_us)
                .unwrap_or(i64::MAX)
                .saturating_add(self.origin_us);
            if let Some(trim) = self.trim
                && !trim.contains(pts_us)
            {
                continue;
            }
            for sample in frame {
                let scaled = f64::from(*sample) * gain;
                // Non-finite input must not poison the encoder: silence it.
                let finite = if scaled.is_finite() { scaled } else { 0.0 };
                out.push(finite.clamp(-1.0, 1.0) as f32);
            }
            self.kept_frames = self.kept_frames.saturating_add(1);
        }
        Ok(())
    }

    /// Reports whether a trim was configured and selected at least one frame.
    #[must_use]
    pub const fn trim_produced_samples(&self) -> bool {
        self.trim.is_some() && self.kept_frames > 0
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioExtraError, AudioTrimVolumeProcessor};
    use fastconv_domain::{TrimRange, VolumeGain};

    #[allow(
        clippy::cast_precision_loss,
        reason = "test tone indices are far below the f32 exact-integer range"
    )]
    fn tone(_rate: u32, frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|index| (index as f32) / 8.0_f32 - 0.5_f32)
            .collect()
    }

    #[test]
    fn trim_selects_exact_sample_window() -> Result<(), String> {
        let trim = TrimRange::parse("1..2").map_err(|err| err.to_string())?;
        let mut processor = AudioTrimVolumeProcessor::new(
            Some(trim),
            VolumeGain::new(1.0).map_err(|err| err.to_string())?,
            4,
            1,
            0,
        )
        .map_err(|err| err.to_string())?;
        let mut out = Vec::new();
        processor
            .push(&tone(4, 8), &mut out)
            .map_err(|err| err.to_string())?;
        assert_eq!(processor.kept_frames(), 4);
        assert_eq!(out, vec![0.0, 0.125, 0.25, 0.375]);
        Ok(())
    }

    #[test]
    fn volume_scales_and_clamps_interleaved_channels() -> Result<(), String> {
        let mut processor = AudioTrimVolumeProcessor::new(
            None,
            VolumeGain::new(2.0).map_err(|err| err.to_string())?,
            48_000,
            2,
            0,
        )
        .map_err(|err| err.to_string())?;
        let mut out = Vec::new();
        processor
            .push(&[0.25, -0.25, 0.75, -0.75], &mut out)
            .map_err(|err| err.to_string())?;
        assert_eq!(out, vec![0.5, -0.5, 1.0, -1.0]);
        Ok(())
    }

    #[test]
    fn rejects_bad_formats_and_partial_frames() -> Result<(), String> {
        let gain = VolumeGain::new(1.0).map_err(|err| err.to_string())?;
        assert!(AudioTrimVolumeProcessor::new(None, gain, 0, 2, 0).is_err());
        let mut processor = AudioTrimVolumeProcessor::new(None, gain, 48_000, 2, 0)
            .map_err(|err| err.to_string())?;
        let mut out = Vec::new();
        assert!(matches!(
            processor.push(&[0.0], &mut out),
            Err(AudioExtraError::UnalignedSamples { .. })
        ));
        Ok(())
    }

    #[test]
    fn empty_trim_reports_no_output() -> Result<(), String> {
        let trim = TrimRange::parse("5..6").map_err(|err| err.to_string())?;
        let mut processor = AudioTrimVolumeProcessor::new(
            Some(trim),
            VolumeGain::new(1.0).map_err(|err| err.to_string())?,
            4,
            1,
            0,
        )
        .map_err(|err| err.to_string())?;
        let mut out = Vec::new();
        processor
            .push(&tone(4, 4), &mut out)
            .map_err(|err| err.to_string())?;
        assert!(!processor.trim_produced_samples());
        Ok(())
    }
}
