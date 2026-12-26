//! Public Opus encoder wrapper emitting fullband CELT-only packets.

use crate::celt::CeltEncoder;
use crate::celt_tables::OVERLAP;
use crate::{Application, Error, MAX_PACKET_BYTES, RateControl, Result};

/// Minimum valid Opus bitrate in bits per second.
const MIN_BITRATE_BPS: i32 = 6_000;
/// Maximum valid Opus bitrate in bits per second.
const MAX_BITRATE_BPS: i32 = 510_000;

/// Opus encoder producing RFC 6716 CELT-only packets (configs 16..=31).
///
/// For [`Application::Audio`] and [`Application::Voip`], input is delayed by
/// `sample_rate / 250` (4 ms = 192 samples at 48 kHz) on top of the 2.5 ms
/// (120-sample at 48 kHz) CELT MDCT overlap, yielding the standard 312-sample
/// (6.5 ms) lookahead reported by [`crate::OpusHead::RECOMMENDED_PRE_SKIP`].
/// [`Application::RestrictedLowdelay`] omits the 4 ms buffer (120-sample delay).
pub struct OpusEncoder {
    sample_rate: i32,
    channels: usize,
    application: Application,
    /// Target bitrate in bits per second (`6_000..=510_000`).
    pub bitrate_bps: i32,
    /// Rate-control strategy (`Vbr`, `ConstrainedVbr`, or `Cbr`).
    pub rate_control: RateControl,
    /// Algorithmic complexity in `0..=10`.
    pub complexity: i32,
    delay_comp_48k: usize,
    delay_buf: Vec<f32>,
    celt: CeltEncoder,
    broken: bool,
}

impl OpusEncoder {
    /// Creates a new CELT-only Opus encoder.
    ///
    /// Supported sample rates: 8000, 12000, 16000, 24000, 48000 Hz.
    /// Supported channel counts: 1 (mono) or 2 (stereo).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for unsupported rate or channel count.
    pub fn new(sample_rate: i32, channels: usize, application: Application) -> Result<Self> {
        let celt = CeltEncoder::new(sample_rate, channels)?;
        let delay_comp_input = match application {
            Application::RestrictedLowdelay => 0,
            Application::Audio | Application::Voip => {
                usize::try_from(sample_rate / 250).unwrap_or(0)
            }
        };
        let upsample = usize::try_from(48_000 / sample_rate).unwrap_or(1);
        let delay_comp_48k = delay_comp_input * upsample;
        let delay_buf = vec![0.0_f32; delay_comp_input * channels];
        let default_bitrate = if channels == 2 { 128_000 } else { 64_000 };
        Ok(Self {
            sample_rate,
            channels,
            application,
            bitrate_bps: default_bitrate,
            rate_control: RateControl::ConstrainedVbr,
            complexity: 9,
            delay_comp_48k,
            delay_buf,
            celt,
            broken: false,
        })
    }

    /// Configured input sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Configured channel count (1 or 2).
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Configured application preset.
    #[must_use]
    pub const fn application(&self) -> Application {
        self.application
    }

    /// Total encoder algorithmic lookahead in 48 kHz samples (`OpusHead.pre_skip`).
    #[must_use]
    pub const fn lookahead_48k(&self) -> u16 {
        #[allow(clippy::cast_possible_truncation)]
        let total = (OVERLAP + self.delay_comp_48k) as u16;
        total
    }

    /// Encodes one frame of interleaved `f32` PCM into `out`.
    ///
    /// `input.len()` must equal `frame_size * channels`. Valid frame sizes are
    /// 2.5, 5, 10, or 20 ms at `sample_rate` (120, 240, 480, or 960 at 48 kHz).
    /// Returns the encoded packet length in bytes (including the 1-byte TOC).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] on invalid frame size, wrong input
    /// length, out-of-range bitrate/complexity, or undersized `out`; returns
    /// [`Error::EncodeFailed`] if range encoding overflows or a prior call
    /// latched the encoder broken.
    #[allow(
        clippy::too_many_lines,
        reason = "single validated RFC 6716 frame encode entry point"
    )]
    pub fn encode(&mut self, input: &[f32], frame_size: usize, out: &mut [u8]) -> Result<usize> {
        if self.broken {
            return Err(Error::EncodeFailed(
                "Opus encoder is broken after a previous encode error",
            ));
        }
        let expected_samples = frame_size
            .checked_mul(self.channels)
            .ok_or(Error::InvalidArgument("input frame size overflow"))?;
        if input.len() != expected_samples {
            return Err(Error::InvalidArgument(
                "input PCM length must equal frame_size * channels",
            ));
        }
        if out.len() < 3 {
            return Err(Error::InvalidArgument("output packet buffer too small"));
        }
        if !(MIN_BITRATE_BPS..=MAX_BITRATE_BPS).contains(&self.bitrate_bps) {
            return Err(Error::InvalidArgument(
                "Opus bitrate must be within 6000..=510000 bps",
            ));
        }
        if !(0..=10).contains(&self.complexity) {
            return Err(Error::InvalidArgument(
                "Opus complexity must be within 0..=10",
            ));
        }

        let upsample = usize::try_from(48_000 / self.sample_rate).unwrap_or(1);
        let frame_48k = frame_size
            .checked_mul(upsample)
            .ok_or(Error::InvalidArgument("frame duration overflow"))?;
        let (size_code, end_band, bw_base) = match (frame_48k, self.sample_rate) {
            (120, 48_000) => (0_u8, 21_usize, 28_u8),
            (240, 48_000) => (1, 21, 28),
            (480, 48_000) => (2, 21, 28),
            (960, 48_000) => (3, 21, 28),
            (120, 24_000) => (0, 19, 24),
            (240, 24_000) => (1, 19, 24),
            (480, 24_000) => (2, 19, 24),
            (960, 24_000) => (3, 19, 24),
            (120, 16_000 | 12_000) => (0, 17, 20),
            (240, 16_000 | 12_000) => (1, 17, 20),
            (480, 16_000 | 12_000) => (2, 17, 20),
            (960, 16_000 | 12_000) => (3, 17, 20),
            (120, 8_000) => (0, 13, 16),
            (240, 8_000) => (1, 13, 16),
            (480, 8_000) => (2, 13, 16),
            (960, 8_000) => (3, 13, 16),
            _ => return Err(Error::InvalidArgument("unsupported Opus frame duration")),
        };

        // Validate CBR capacity before mutating the delay line, so a failed
        // call consumes no input and can be retried with a larger buffer.
        if self.rate_control == RateControl::Cbr {
            let target = (i64::from(self.bitrate_bps) * i64::try_from(frame_48k).unwrap_or(0)
                + 4 * 48_000)
                / (8 * 48_000);
            let required = usize::try_from(target.clamp(2, 1275)).unwrap_or(1275);
            if out.len() < 2 || out.len() - 1 < required {
                return Err(Error::InvalidArgument(
                    "output buffer too small for CBR Opus frame",
                ));
            }
        }

        let delay_len = self.delay_buf.len();
        let delayed: Vec<f32> = if delay_len == 0 {
            input.to_vec()
        } else {
            let mut buf = Vec::new();
            buf.try_reserve_exact(expected_samples)
                .map_err(|_| Error::EncodeFailed("failed to allocate delay buffer"))?;
            if expected_samples <= delay_len {
                buf.extend_from_slice(&self.delay_buf[..expected_samples]);
                self.delay_buf.copy_within(expected_samples..delay_len, 0);
                self.delay_buf[delay_len - expected_samples..].copy_from_slice(input);
            } else {
                buf.extend_from_slice(&self.delay_buf);
                buf.extend_from_slice(&input[..expected_samples - delay_len]);
                self.delay_buf
                    .copy_from_slice(&input[expected_samples - delay_len..]);
            }
            buf
        };

        self.celt.set_end_band(end_band);
        self.celt.complexity = self.complexity;
        self.celt.bitrate = self.bitrate_bps;
        match self.rate_control {
            RateControl::Cbr => {
                self.celt.vbr = false;
                self.celt.constrained_vbr = false;
            }
            RateControl::ConstrainedVbr => {
                self.celt.vbr = true;
                self.celt.constrained_vbr = true;
            }
            RateControl::Vbr => {
                self.celt.vbr = true;
                self.celt.constrained_vbr = false;
            }
        }

        let max_payload = (out.len() - 1).min(MAX_PACKET_BYTES - 1).min(1275);
        let config = bw_base + size_code;
        out[0] = (config << 3) | (u8::from(self.channels == 2) << 2);

        let res = self
            .celt
            .encode_frame(&delayed, frame_size, &mut out[1..], max_payload);
        match res {
            Ok(written) => Ok(1 + written),
            Err(err) => {
                self.broken = true;
                Err(err)
            }
        }
    }
}
