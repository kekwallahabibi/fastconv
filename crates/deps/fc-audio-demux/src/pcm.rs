//! Uncompressed PCM, IEEE float, A-law, and mu-law decoder.

use crate::error::{Error, Result};
use crate::model::{AudioBuffer, AudioCodec, AudioParams};

/// Stateless PCM sample decoder for a validated track.
#[derive(Debug, Clone)]
pub struct PcmDecoder {
    codec: AudioCodec,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
}

impl PcmDecoder {
    /// Constructs a PCM decoder from validated parameters.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] for non-PCM codecs or invalid parameters.
    pub fn new(params: &AudioParams) -> Result<Self> {
        if !params.codec.is_pcm() {
            return Err(Error::unsupported("not a PCM codec"));
        }
        let sample_rate = params
            .sample_rate
            .filter(|&r| r > 0)
            .ok_or_else(|| Error::invalid("PCM track has zero sample rate"))?;
        let channels = params
            .channels
            .filter(|&c| c > 0)
            .ok_or_else(|| Error::invalid("PCM track has zero channels"))?;
        let bits = params
            .bits_per_sample
            .or_else(|| params.codec.implied_bits_per_sample())
            .unwrap_or(16);
        Ok(Self {
            codec: params.codec,
            sample_rate,
            channels,
            bits_per_sample: bits,
        })
    }

    /// Decodes one chunk of raw interleaved PCM bytes into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if the packet length is not aligned to a
    /// whole frame or exceeds buffer caps.
    #[allow(
        clippy::too_many_lines,
        reason = "flat dispatch across all PCM sample encodings"
    )]
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        if data.is_empty() {
            out.clear(self.sample_rate, self.channels);
            return Ok(());
        }
        let bps = self
            .codec
            .pcm_bytes_per_sample()
            .ok_or_else(|| Error::unsupported("unknown PCM sample width"))?;
        let frame_bytes = bps
            .checked_mul(usize::from(self.channels))
            .ok_or_else(|| Error::invalid("PCM frame size overflow"))?;
        if frame_bytes == 0 || !data.len().is_multiple_of(frame_bytes) {
            return Err(Error::invalid(format!(
                "PCM packet of {} bytes is not aligned to {frame_bytes}-byte frames",
                data.len()
            )));
        }
        let sample_count = data.len() / bps;
        match self.codec {
            AudioCodec::PcmU8 => {
                let dst = out.reset_u8(self.sample_rate, self.channels, sample_count)?;
                if (1..8).contains(&self.bits_per_sample) {
                    let mask = !0_u8 << (8 - self.bits_per_sample);
                    for (slot, &b) in dst.iter_mut().zip(data.iter()) {
                        *slot = b & mask;
                    }
                } else {
                    dst.copy_from_slice(data);
                }
            }
            AudioCodec::PcmS8 => {
                let dst = out.reset_i16(self.sample_rate, self.channels, sample_count)?;
                for (slot, &b) in dst.iter_mut().zip(data.iter()) {
                    let mut v = i16::from(b.cast_signed());
                    if (1..8).contains(&self.bits_per_sample) {
                        v &= !0_i16 << (8 - self.bits_per_sample);
                    }
                    *slot = v << 8;
                }
            }
            AudioCodec::PcmS16Le => {
                let dst = out.reset_i16(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<2>().0.iter()) {
                    let mut v = i16::from_le_bytes(chunk);
                    if (1..16).contains(&self.bits_per_sample) {
                        v &= !0_i16 << (16 - self.bits_per_sample);
                    }
                    *slot = v;
                }
            }
            AudioCodec::PcmS16Be => {
                let dst = out.reset_i16(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<2>().0.iter()) {
                    let mut v = i16::from_be_bytes(chunk);
                    if (1..16).contains(&self.bits_per_sample) {
                        v &= !0_i16 << (16 - self.bits_per_sample);
                    }
                    *slot = v;
                }
            }
            AudioCodec::PcmS24Le => {
                let dst = out.reset_i32(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<3>().0.iter()) {
                    let raw = i32::from_le_bytes([0, chunk[0], chunk[1], chunk[2]]);
                    *slot = mask_valid_bits(raw, self.bits_per_sample);
                }
            }
            AudioCodec::PcmS24Be => {
                let dst = out.reset_i32(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<3>().0.iter()) {
                    let raw = i32::from_be_bytes([chunk[0], chunk[1], chunk[2], 0]);
                    *slot = mask_valid_bits(raw, self.bits_per_sample);
                }
            }
            AudioCodec::PcmS32Le => {
                let dst = out.reset_i32(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<4>().0.iter()) {
                    *slot = mask_valid_bits(i32::from_le_bytes(chunk), self.bits_per_sample);
                }
            }
            AudioCodec::PcmS32Be => {
                let dst = out.reset_i32(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<4>().0.iter()) {
                    *slot = mask_valid_bits(i32::from_be_bytes(chunk), self.bits_per_sample);
                }
            }
            AudioCodec::PcmF32Le => {
                let dst = out.reset_f32(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<4>().0.iter()) {
                    *slot = f32::from_le_bytes(chunk);
                }
            }
            AudioCodec::PcmF32Be => {
                let dst = out.reset_f32(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<4>().0.iter()) {
                    *slot = f32::from_be_bytes(chunk);
                }
            }
            AudioCodec::PcmF64Le => {
                let dst = out.reset_f64(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<8>().0.iter()) {
                    *slot = f64::from_le_bytes(chunk);
                }
            }
            AudioCodec::PcmF64Be => {
                let dst = out.reset_f64(self.sample_rate, self.channels, sample_count)?;
                for (slot, &chunk) in dst.iter_mut().zip(data.as_chunks::<8>().0.iter()) {
                    *slot = f64::from_be_bytes(chunk);
                }
            }
            AudioCodec::PcmALaw => {
                let dst = out.reset_i16(self.sample_rate, self.channels, sample_count)?;
                for (slot, &b) in dst.iter_mut().zip(data.iter()) {
                    *slot = decode_alaw(b);
                }
            }
            AudioCodec::PcmMuLaw => {
                let dst = out.reset_i16(self.sample_rate, self.channels, sample_count)?;
                for (slot, &b) in dst.iter_mut().zip(data.iter()) {
                    *slot = decode_mulaw(b);
                }
            }
            _ => return Err(Error::unsupported("unsupported PCM codec")),
        }
        Ok(())
    }
}

#[inline]
fn mask_valid_bits(sample: i32, bits: u16) -> i32 {
    if (1..32).contains(&bits) {
        let shift = 32 - u32::from(bits);
        // Samples are MSB-aligned inside 32 bits; clear any padding LSBs.
        (sample >> shift) << shift
    } else {
        sample
    }
}

/// ITU-T G.711 A-law expansion to signed 16-bit PCM.
#[inline]
fn decode_alaw(code: u8) -> i16 {
    let val = code ^ 0x55;
    let sign = val & 0x80;
    let exp = (val >> 4) & 0x07;
    let mant = i16::from(val & 0x0F);
    let mag = if exp == 0 {
        (mant << 4) + 8
    } else {
        ((mant << 4) + 0x108) << (exp - 1)
    };
    if sign != 0 { mag } else { -mag }
}

/// ITU-T G.711 mu-law expansion to signed 16-bit PCM.
#[inline]
fn decode_mulaw(code: u8) -> i16 {
    let val = !code;
    let sign = val & 0x80;
    let exp = (val >> 4) & 0x07;
    let mant = i16::from(val & 0x0F);
    let mag = ((mant << 3) + 0x84) << exp;
    let sample = mag - 0x84;
    if sign != 0 { -sample } else { sample }
}
