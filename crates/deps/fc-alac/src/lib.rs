//! In-tree Apple Lossless (ALAC) encoder.
//!
//! Implements the encoder surface fastconv uses, from scratch: an
//! [`AlacEncoder`] driven by [`FormatDescription`] values, mirroring the
//! upstream `alac-encoder` API (`FormatDescription::{alac, pcm}`,
//! [`DEFAULT_FRAMES_PER_PACKET`], [`AlacEncoder::magic_cookie`]). Frames are
//! coded as one Single Channel Element per channel: a 4-tap adaptive FIR
//! predictor (see `predictor`) whose residuals are coded with adaptive
//! Golomb-Rice coding (see `rice`), falling back to verbatim samples when
//! Rice coding cannot represent a residual or would expand the frame.
//!
//! The 24-byte magic cookie is the `ALACSpecificConfig`: frame length,
//! compatible version 0, bit depth, Rice parameters `pb`/`mb`/`kb`, channel
//! count, max run, max frame bytes, average bitrate (left unset), and the
//! sample rate. Multi-channel element ordering follows the standard ALAC
//! channel-layout mapping so decoders that infer the layout from the channel
//! count place every element on the correct channel.

#![forbid(unsafe_code)]

mod bit_writer;
mod predictor;
mod rice;

use bit_writer::BitWriter;

/// Default number of sample frames per ALAC packet.
pub const DEFAULT_FRAMES_PER_PACKET: u32 = 4096;
/// [`DEFAULT_FRAMES_PER_PACKET`] as a `usize`, for packet arithmetic.
pub const DEFAULT_FRAME_SIZE: usize = DEFAULT_FRAMES_PER_PACKET as usize;

/// Rice parameter factor transmitted in each element header. The decoder
/// derives the effective factor as `(code * pb) >> 2`, so code 4 with the
/// cookie `pb` of 40 yields a factor of 40.
const PB_CODE: u32 = 4;
const PB_FACTOR: u32 = (PB_CODE * rice::RICE_PB) >> 2;
/// `max_run` stored in the magic cookie (the reference value).
const MAX_RUN: u16 = 511;

/// Sample format marker for [`FormatDescription::pcm`]; only `i16` (16-bit)
/// PCM is supported, matching the surface fastconv uses.
pub trait PcmFormat {
    /// Bits per sample of the format.
    const BIT_DEPTH: u8;
}

impl PcmFormat for i16 {
    const BIT_DEPTH: u8 = 16;
}

/// Stream format description: either an ALAC output format or a PCM input
/// format.
#[derive(Clone, Debug)]
pub struct FormatDescription {
    sample_rate: f64,
    frames_per_packet: u32,
    channels: u32,
    bit_depth: u8,
}

impl FormatDescription {
    /// ALAC output format with 16-bit samples.
    #[must_use]
    pub fn alac(sample_rate: f64, frames_per_packet: u32, channels: u32) -> Self {
        Self {
            sample_rate,
            frames_per_packet,
            channels,
            bit_depth: 16,
        }
    }

    /// PCM input format carrying samples of type `T`.
    #[must_use]
    pub fn pcm<T: PcmFormat>(sample_rate: f64, channels: u32) -> Self {
        Self {
            sample_rate,
            frames_per_packet: DEFAULT_FRAMES_PER_PACKET,
            channels,
            bit_depth: T::BIT_DEPTH,
        }
    }

    /// Upper bound on one encoded packet in bytes. The encoder never emits
    /// more than the verbatim form, whose size this bounds (element headers
    /// plus `bit_depth` bits per sample, with slack).
    #[must_use]
    pub fn max_packet_size(&self) -> usize {
        let frames = usize::try_from(self.frames_per_packet.max(1)).unwrap_or(usize::MAX);
        let channels = usize::try_from(self.channels.max(1)).unwrap_or(usize::MAX);
        let bits = usize::from(self.bit_depth.max(1));
        let per_element = frames.saturating_mul(bits).saturating_add(8 * 64);
        channels
            .saturating_mul(per_element)
            .div_ceil(8)
            .saturating_add(64)
    }
}

/// ALAC encoder state: the output format plus the largest packet emitted so
/// far (reported in the magic cookie).
#[derive(Clone, Debug)]
pub struct AlacEncoder {
    sample_rate: u32,
    frames_per_packet: u32,
    channels: u32,
    bit_depth: u8,
    max_frame_bytes: u32,
}

impl AlacEncoder {
    /// Creates an encoder for the ALAC format `format`.
    #[must_use]
    pub fn new(format: &FormatDescription) -> Self {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "guarded to finite positive values; the cast saturates at u32::MAX, and sample rates are integral Hz values"
        )]
        let sample_rate = if format.sample_rate.is_finite() && format.sample_rate > 0.0 {
            format.sample_rate as u32
        } else {
            0
        };
        Self {
            sample_rate,
            frames_per_packet: if format.frames_per_packet == 0 {
                DEFAULT_FRAMES_PER_PACKET
            } else {
                format.frames_per_packet
            },
            channels: format.channels.max(1),
            bit_depth: format.bit_depth,
            max_frame_bytes: 0,
        }
    }

    /// The 24-byte `ALACSpecificConfig` magic cookie for this encoder.
    #[must_use]
    pub fn magic_cookie(&self) -> Vec<u8> {
        let mut cookie = Vec::with_capacity(24);
        cookie.extend_from_slice(&self.frames_per_packet.to_be_bytes());
        cookie.push(0); // compatible version
        cookie.push(self.bit_depth);
        cookie.push(u8::try_from(rice::RICE_PB).unwrap_or(0));
        cookie.push(u8::try_from(rice::RICE_MB).unwrap_or(0));
        cookie.push(u8::try_from(rice::RICE_KB).unwrap_or(0));
        cookie.push(u8::try_from(self.channels).unwrap_or(u8::MAX));
        cookie.extend_from_slice(&MAX_RUN.to_be_bytes());
        cookie.extend_from_slice(&self.max_frame_bytes.to_be_bytes());
        cookie.extend_from_slice(&0_u32.to_be_bytes()); // average bitrate: unset
        cookie.extend_from_slice(&self.sample_rate.to_be_bytes());
        cookie
    }

    /// Encodes one packet of interleaved little-endian `i16` PCM (the layout
    /// of `input`, which must agree with this encoder's channel count) into
    /// `out`, returning the number of bytes written. A trailing partial
    /// frame in `pcm` is dropped. The result fits whenever `out` holds
    /// [`FormatDescription::max_packet_size`] bytes.
    pub fn encode(&mut self, _input: &FormatDescription, pcm: &[u8], out: &mut [u8]) -> usize {
        let channels = usize::try_from(self.channels).unwrap_or(1).max(1);
        let frames = pcm.len() / 2 / channels;
        if frames == 0 || out.is_empty() {
            return 0;
        }
        // Deinterleave into stream-element order; if the scratch allocation
        // fails, fall back to the verbatim form read straight from `pcm`.
        let order = element_order(channels);
        let packet = match deinterleave(pcm, frames, channels, &order) {
            Some(element_channels) => self.encode_packet(&element_channels, frames),
            None => self.encode_verbatim_interleaved(pcm, frames, channels, &order),
        };
        let written = packet.len().min(out.len());
        out[..written].copy_from_slice(&packet[..written]);
        if packet.len() == written {
            self.max_frame_bytes = self
                .max_frame_bytes
                .max(u32::try_from(written).unwrap_or(u32::MAX));
        }
        written
    }

    /// Builds one ALAC frame from per-element channel samples, choosing the
    /// smaller of the compressed and verbatim forms.
    fn encode_packet(&self, element_channels: &[Vec<i32>], frames: usize) -> Vec<u8> {
        let partial = u32::try_from(frames).unwrap_or(u32::MAX) != self.frames_per_packet;
        if let Some(compressed) = self.encode_compressed(element_channels, frames, partial) {
            // Verbatim size bound: headers plus bit_depth bits per sample.
            let verbatim_bits = element_channels
                .len()
                .saturating_mul(
                    frames
                        .saturating_mul(usize::from(self.bit_depth))
                        .saturating_add(55),
                )
                .saturating_add(3);
            if compressed.len().saturating_mul(8) <= verbatim_bits {
                return compressed;
            }
        }
        self.encode_verbatim(element_channels, frames, partial)
    }

    fn encode_compressed(
        &self,
        element_channels: &[Vec<i32>],
        frames: usize,
        partial: bool,
    ) -> Option<Vec<u8>> {
        let mut writer =
            BitWriter::with_capacity(Self::packet_capacity(element_channels.len(), frames));
        for (element, samples) in element_channels.iter().enumerate() {
            write_element_header(&mut writer, element, partial, frames, false);
            // Mid-side parameters: unused for single-channel elements.
            writer.write_bits(0, 8);
            writer.write_signed(0, 8);
            // Predictor channel header: mode, shift, pb code, order, coeffs.
            writer.write_bits(0, 4);
            writer.write_bits(predictor::SHIFT, 4);
            writer.write_bits(PB_CODE, 3);
            writer.write_bits(u32::try_from(predictor::ORDER).unwrap_or(0), 5);
            for &coeff in &predictor::INITIAL_COEFFS {
                writer.write_signed(coeff, 16);
            }
            let residuals = predictor::residuals(samples, u32::from(self.bit_depth))?;
            if !rice::write_residuals(
                &mut writer,
                &residuals,
                u32::from(self.bit_depth),
                PB_FACTOR,
            ) {
                return None;
            }
        }
        writer.write_bits(7, 3); // end element tag
        Some(writer.into_bytes())
    }

    fn encode_verbatim(
        &self,
        element_channels: &[Vec<i32>],
        frames: usize,
        partial: bool,
    ) -> Vec<u8> {
        let mut writer =
            BitWriter::with_capacity(Self::packet_capacity(element_channels.len(), frames));
        for (element, samples) in element_channels.iter().enumerate() {
            write_element_header(&mut writer, element, partial, frames, true);
            for &sample in samples {
                writer.write_signed(sample, u32::from(self.bit_depth));
            }
        }
        writer.write_bits(7, 3); // end element tag
        writer.into_bytes()
    }

    /// Verbatim packet from interleaved PCM without any scratch allocation,
    /// used when the deinterleave allocation fails.
    fn encode_verbatim_interleaved(
        &self,
        pcm: &[u8],
        frames: usize,
        channels: usize,
        order: &[usize],
    ) -> Vec<u8> {
        let partial = u32::try_from(frames).unwrap_or(u32::MAX) != self.frames_per_packet;
        let mut writer = BitWriter::with_capacity(Self::packet_capacity(channels, frames));
        for (element, &channel) in order.iter().enumerate() {
            write_element_header(&mut writer, element, partial, frames, true);
            for frame in 0..frames {
                let index = (frame * channels + channel) * 2;
                let sample = pcm.get(index..index + 2).map_or(0, |bytes| {
                    i32::from(i16::from_le_bytes([bytes[0], bytes[1]]))
                });
                writer.write_signed(sample, u32::from(self.bit_depth));
            }
        }
        writer.write_bits(7, 3); // end element tag
        writer.into_bytes()
    }

    /// Best-effort pre-size for one packet buffer (the verbatim size).
    fn packet_capacity(channels: usize, frames: usize) -> usize {
        frames
            .saturating_mul(channels)
            .saturating_mul(2)
            .saturating_add(256)
    }
}

/// Deinterleaves `pcm` into per-element channel buffers (stream-element
/// order). Returns `None` when a scratch allocation fails.
fn deinterleave(
    pcm: &[u8],
    frames: usize,
    channels: usize,
    order: &[usize],
) -> Option<Vec<Vec<i32>>> {
    let mut element_channels: Vec<Vec<i32>> = Vec::new();
    element_channels.try_reserve(channels).ok()?;
    for _ in 0..channels {
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(frames).ok()?;
        element_channels.push(buffer);
    }
    for frame in 0..frames {
        for (element, &channel) in order.iter().enumerate() {
            let index = (frame * channels + channel) * 2;
            let bytes = pcm.get(index..index + 2)?;
            let sample = i16::from_le_bytes([bytes[0], bytes[1]]);
            element_channels.get_mut(element)?.push(i32::from(sample));
        }
    }
    Some(element_channels)
}

/// Writes the fixed element prefix: tag, instance tag, unused bits, partial
/// flag, tail shift, compressed flag, and partial frame length.
fn write_element_header(
    writer: &mut BitWriter,
    element: usize,
    partial: bool,
    frames: usize,
    uncompressed: bool,
) {
    writer.write_bits(0, 3); // single channel element tag
    writer.write_bits(u32::try_from(element).unwrap_or(0), 4);
    writer.write_bits(0, 12); // unused header bits (must be zero)
    writer.write_bits(u32::from(partial), 1);
    writer.write_bits(0, 2); // tail shift: no separate tail bits
    writer.write_bits(u32::from(uncompressed), 1);
    if partial {
        writer.write_bits(u32::try_from(frames).unwrap_or(u32::MAX), 32);
    }
}

/// Maps stream element index to interleaved channel index for the standard
/// channel layouts inferred from the channel count.
fn element_order(channels: usize) -> Vec<usize> {
    let map: &[usize] = match channels {
        1 => &[0],
        2 => &[0, 1],
        3 => &[2, 0, 1],
        4 => &[2, 0, 1, 3],
        5 => &[2, 0, 1, 3, 4],
        6 => &[2, 0, 1, 4, 5, 3],
        7 => &[2, 0, 1, 5, 6, 4, 3],
        8 => &[2, 4, 5, 0, 1, 6, 7, 3],
        _ => &[],
    };
    if map.len() == channels {
        map.to_vec()
    } else {
        (0..channels).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_cookie_layout() {
        let fmt = FormatDescription::alac(48_000.0, DEFAULT_FRAMES_PER_PACKET, 2);
        let mut encoder = AlacEncoder::new(&fmt);
        let cookie = encoder.magic_cookie();
        assert_eq!(cookie.len(), 24);
        assert_eq!(&cookie[0..4], &4096_u32.to_be_bytes());
        assert_eq!(cookie[4], 0);
        assert_eq!(cookie[5], 16);
        assert_eq!(cookie[6], 40);
        assert_eq!(cookie[7], 10);
        assert_eq!(cookie[8], 14);
        assert_eq!(cookie[9], 2);
        assert_eq!(&cookie[20..24], &48_000_u32.to_be_bytes());

        // Encoding silence records the max frame size in the cookie.
        let input = FormatDescription::pcm::<i16>(48_000.0, 2);
        let mut out = vec![0_u8; fmt.max_packet_size()];
        let pcm = vec![0_u8; 4096 * 2 * 2];
        let written = encoder.encode(&input, &pcm, &mut out);
        assert!(written > 0 && written <= out.len());
        let cookie = encoder.magic_cookie();
        let max_bytes = u32::from_be_bytes(cookie[12..16].try_into().unwrap_or([0, 0, 0, 0]));
        assert_eq!(max_bytes, u32::try_from(written).unwrap_or(u32::MAX));
    }

    #[test]
    fn max_packet_size_covers_verbatim() {
        let fmt = FormatDescription::alac(44_100.0, 4096, 8);
        let input = FormatDescription::pcm::<i16>(44_100.0, 8);
        let mut encoder = AlacEncoder::new(&fmt);
        let mut out = vec![0_u8; fmt.max_packet_size()];
        // Alternating extremes force the verbatim fallback paths.
        let mut pcm = Vec::with_capacity(4096 * 8 * 2);
        for i in 0..4096 * 8 {
            let sample = if i % 2 == 0 { i16::MAX } else { i16::MIN };
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
        let written = encoder.encode(&input, &pcm, &mut out);
        assert!(written > 0 && written <= out.len());
    }

    #[test]
    fn empty_input_writes_nothing() {
        let fmt = FormatDescription::alac(48_000.0, 4096, 2);
        let input = FormatDescription::pcm::<i16>(48_000.0, 2);
        let mut encoder = AlacEncoder::new(&fmt);
        let mut out = vec![0_u8; 64];
        assert_eq!(encoder.encode(&input, &[], &mut out), 0);
    }
}
