//! Public Opus decoder wrapper (CELT-only in Phases 1-3; SILK/Hybrid return `Unsupported`).

use crate::celt::CeltDecoder;
use crate::packet::{self, Bandwidth, Mode};
use crate::silk;
use crate::{Error, Result};

/// Opus decoder supporting all CELT-only configurations (8-48 kHz, mono/stereo).
///
/// SILK-only and Hybrid packets return [`Error::Unsupported`].
pub struct OpusDecoder {
    /// Output gain, in Q8 dB. Applied to every decoded sample; 0 is unity.
    /// Mirrors RFC 7845 §5.1 `OpusHead.output_gain`, set by
    /// [`OpusHead::decoder`](crate::OpusHead::decoder).
    pub gain_q8: i32,
    sample_rate: i32,
    channels: usize,
    celt: CeltDecoder,
    prev_mode: Option<Mode>,
    prev_bandwidth: Option<Bandwidth>,
    prev_frame_samples_48k: usize,
}

impl OpusDecoder {
    /// Creates a new decoder for `rate` Hz (8000, 12000, 16000, 24000, 48000)
    /// and `channels` (1 or 2).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for unsupported rates or channel counts.
    pub fn new(rate: i32, channels: usize) -> Result<Self> {
        let celt = CeltDecoder::new(rate, channels)?;
        Ok(Self {
            gain_q8: 0,
            sample_rate: rate,
            channels,
            celt,
            prev_mode: None,
            prev_bandwidth: None,
            prev_frame_samples_48k: 0,
        })
    }

    /// Configured output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Configured output channel count (1 or 2).
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes one Opus packet into interleaved `f32` PCM (`[-1.0, 1.0]`).
    ///
    /// `frame_size` is the caller's maximum capacity in samples per channel;
    /// `out.len()` must be at least `frame_size * channels`. Returns the number
    /// of samples per channel written into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `out` is too small for `frame_size`
    /// or the decoded packet duration, [`Error::InvalidPacket`] on malformed
    /// framing or corrupted CELT payload, or [`Error::Unsupported`] for
    /// SILK-only and Hybrid packets.
    pub fn decode(&mut self, data: &[u8], frame_size: usize, out: &mut [f32]) -> Result<usize> {
        let max_samples = frame_size
            .checked_mul(self.channels)
            .ok_or(Error::InvalidArgument("decoder buffer size overflow"))?;
        if out.len() < max_samples {
            return Err(Error::InvalidArgument(
                "decoder output buffer smaller than frame_size * channels",
            ));
        }

        let parsed = packet::parse(data)?;
        let mode = parsed.toc.mode();
        match mode {
            Mode::Silk => return silk::unsupported_mode("SILK-only Opus decoding not implemented"),
            Mode::Hybrid => {
                return silk::unsupported_mode("Hybrid Opus decoding not implemented");
            }
            Mode::Celt => {}
        }

        let end_band = match parsed.toc.bandwidth() {
            Bandwidth::Narrowband => 13,
            Bandwidth::Mediumband | Bandwidth::Wideband => 17,
            Bandwidth::SuperWideband => 19,
            Bandwidth::Fullband => 21,
        };
        let frame_48k = parsed.toc.frame_samples_48k();
        let factor = usize::try_from(48_000 / self.sample_rate).unwrap_or(1);
        let frame_out = frame_48k / factor;
        let total_out = frame_out
            .checked_mul(parsed.frames.len())
            .ok_or(Error::InvalidPacket("decoded packet length overflow"))?;
        if total_out > frame_size {
            return Err(Error::InvalidArgument(
                "decoder output buffer too small for packet duration",
            ));
        }

        // RFC 6716 §4.5: reset CELT state on mode change.
        if self.prev_mode.is_some_and(|prev| prev != Mode::Celt) {
            self.celt.reset();
        }
        self.celt.set_start_band(0);
        self.celt.set_end_band(end_band);
        self.celt
            .set_stream_channels(if parsed.toc.stereo { 2 } else { 1 });

        let mut written_frames = 0_usize;
        for frame in &parsed.frames {
            let offset = written_frames * self.channels;
            let needed = frame_out * self.channels;
            let produced = self.celt.decode_frame(
                Some(frame.data),
                &mut out[offset..offset + needed],
                frame_48k,
            )?;
            written_frames += produced;
        }

        if self.gain_q8 != 0 {
            #[allow(clippy::cast_precision_loss)]
            let gain = (self.gain_q8 as f32 * 6.488_141e-4).exp2();
            for s in &mut out[..written_frames * self.channels] {
                *s *= gain;
            }
        }

        self.prev_mode = Some(mode);
        self.prev_bandwidth = Some(parsed.toc.bandwidth());
        self.prev_frame_samples_48k = frame_48k;
        Ok(written_frames)
    }

    /// Generates `frame_size` samples per channel of CELT packet-loss concealment.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `frame_size` is not a valid CELT
    /// frame duration at the configured sample rate or `out` is too small.
    pub fn conceal(&mut self, frame_size: usize, out: &mut [f32]) -> Result<usize> {
        let factor = usize::try_from(48_000 / self.sample_rate).unwrap_or(1);
        let frame_48k = frame_size
            .checked_mul(factor)
            .ok_or(Error::InvalidArgument("conceal frame size overflow"))?;
        let needed = frame_size
            .checked_mul(self.channels)
            .ok_or(Error::InvalidArgument("conceal buffer size overflow"))?;
        if out.len() < needed {
            return Err(Error::InvalidArgument("conceal output buffer too small"));
        }
        let produced = self
            .celt
            .decode_frame(None, &mut out[..needed], frame_48k)?;
        if self.gain_q8 != 0 {
            #[allow(clippy::cast_precision_loss)]
            let gain = (self.gain_q8 as f32 * 6.488_141e-4).exp2();
            for s in &mut out[..produced * self.channels] {
                *s *= gain;
            }
        }
        Ok(produced)
    }
}
