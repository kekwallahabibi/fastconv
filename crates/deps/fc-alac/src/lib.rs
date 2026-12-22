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
//! sample rate. For 3-8 channels it is followed by the 24-byte
//! `ALACAudioChannelLayout` (`chan`) atom. Multi-channel element ordering
//! follows the standard ALAC channel-layout mapping so decoders that infer the
//! layout from the channel count place every element on the correct channel.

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
/// `max_run` stored in the magic cookie, matching the reference encoder and
/// the crate this replaced.
const MAX_RUN: u16 = 255;
/// Channel counts with a defined ALAC speaker layout (and element order).
const MAX_CHANNELS: u32 = 8;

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
        // Match the encoder's own coercion of a zero frame length, so a buffer
        // sized from this method always fits a packet [`AlacEncoder::encode`]
        // can produce.
        let frames_per_packet = if self.frames_per_packet == 0 {
            DEFAULT_FRAMES_PER_PACKET
        } else {
            self.frames_per_packet
        };
        let frames = usize::try_from(frames_per_packet).unwrap_or(usize::MAX);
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
        debug_assert!(
            (1..=MAX_CHANNELS).contains(&format.channels),
            "ALAC supports 1-8 channels, got {}",
            format.channels
        );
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
            channels: format.channels,
            bit_depth: format.bit_depth,
            max_frame_bytes: 0,
        }
    }

    /// The `ALACSpecificConfig` magic cookie for this encoder, followed by the
    /// 24-byte `ALACAudioChannelLayout` (`chan`) atom for 3-8 channels so
    /// decoders that honour it keep the standard speaker mapping.
    #[must_use]
    pub fn magic_cookie(&self) -> Vec<u8> {
        let mut cookie = Vec::with_capacity(if self.channels > 2 { 48 } else { 24 });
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
        if let Some(layout_tag) = channel_layout_tag(self.channels) {
            cookie.extend_from_slice(&24_u32.to_be_bytes());
            cookie.extend_from_slice(b"chan");
            cookie.extend_from_slice(&0_u32.to_be_bytes()); // version + flags
            cookie.extend_from_slice(&layout_tag.to_be_bytes());
            cookie.extend_from_slice(&0_u32.to_be_bytes()); // bitmap
            cookie.extend_from_slice(&0_u32.to_be_bytes()); // channel descriptions
        }
        cookie
    }

    /// Encodes one packet of interleaved little-endian `i16` PCM (the layout
    /// of `input`, which must agree with this encoder's channel count and bit
    /// depth) into `out`, returning the number of bytes written. A trailing
    /// partial frame in `pcm` is dropped.
    ///
    /// Returns 0 without writing anything when `pcm` is empty, when it holds
    /// more frames than this encoder's frames-per-packet (the magic cookie's
    /// frame length would no longer describe the packet), when the encoder or
    /// `input` describes an unsupported format, or when `out` cannot hold the
    /// whole packet. A packet is never truncated: callers treat 0 for a
    /// non-empty chunk as an error.
    pub fn encode(&mut self, input: &FormatDescription, pcm: &[u8], out: &mut [u8]) -> usize {
        let channels = usize::try_from(self.channels).unwrap_or(0);
        // A NaN rate fails the comparison and is rejected too.
        let rate_matches = (input.sample_rate - f64::from(self.sample_rate)).abs() <= f64::EPSILON;
        if !(1..=usize::try_from(MAX_CHANNELS).unwrap_or(0)).contains(&channels)
            || input.channels != self.channels
            || input.bit_depth != self.bit_depth
            || !rate_matches
        {
            return 0;
        }
        let frames = pcm.len() / 2 / channels;
        let packet_limit = usize::try_from(self.frames_per_packet).unwrap_or(usize::MAX);
        if frames == 0 || frames > packet_limit || out.is_empty() {
            return 0;
        }
        // Deinterleave into stream-element order; if the scratch allocation
        // fails, fall back to the verbatim form read straight from `pcm`.
        let order = element_order(channels);
        let packet = match deinterleave(pcm, frames, channels, &order) {
            Some(element_channels) => self.encode_packet(&element_channels, frames),
            None => self.encode_verbatim_interleaved(pcm, frames, channels, &order),
        };
        let Some(packet) = packet else {
            return 0;
        };
        if packet.len() > out.len() {
            return 0;
        }
        out[..packet.len()].copy_from_slice(&packet);
        self.max_frame_bytes = self
            .max_frame_bytes
            .max(u32::try_from(packet.len()).unwrap_or(u32::MAX));
        packet.len()
    }

    /// Builds one ALAC frame from per-element channel samples, choosing the
    /// smaller of the compressed and verbatim forms.
    fn encode_packet(&self, element_channels: &[Vec<i32>], frames: usize) -> Option<Vec<u8>> {
        let partial = u32::try_from(frames).unwrap_or(u32::MAX) != self.frames_per_packet;
        if let Some(compressed) = self.encode_compressed(element_channels, frames, partial) {
            // Verbatim size bound: the element header (23 bits, plus the
            // 32-bit sample count only on a partial frame), bit_depth bits per
            // sample, and the 3-bit end tag.
            let header_bits = if partial { 55 } else { 23 };
            let verbatim_bits = element_channels
                .len()
                .saturating_mul(
                    frames
                        .saturating_mul(usize::from(self.bit_depth))
                        .saturating_add(header_bits),
                )
                .saturating_add(3);
            if compressed.len().saturating_mul(8) <= verbatim_bits {
                return Some(compressed);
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
            BitWriter::with_capacity(Self::packet_capacity(element_channels.len(), frames))?;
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
        writer.into_bytes()
    }

    fn encode_verbatim(
        &self,
        element_channels: &[Vec<i32>],
        frames: usize,
        partial: bool,
    ) -> Option<Vec<u8>> {
        let mut writer =
            BitWriter::with_capacity(Self::packet_capacity(element_channels.len(), frames))?;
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
    ) -> Option<Vec<u8>> {
        let partial = u32::try_from(frames).unwrap_or(u32::MAX) != self.frames_per_packet;
        let mut writer = BitWriter::with_capacity(Self::packet_capacity(channels, frames))?;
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

/// `CoreAudio` channel-layout tag for the standard layout implied by
/// `channels`: the layout identifier in the high 16 bits and the channel count
/// in the low 16, matching the element order [`element_order`] emits.
fn channel_layout_tag(channels: u32) -> Option<u32> {
    let layout = match channels {
        3 => 113, // MPEG 3.0 B
        4 => 116, // MPEG 4.0 B
        5 => 120, // MPEG 5.0 D
        6 => 124, // MPEG 5.1 D
        7 => 142, // AAC 6.1
        8 => 127, // MPEG 7.1 B
        _ => return None,
    };
    Some((layout << 16) | channels)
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

    #[test]
    fn multichannel_cookie_appends_chan_layout() {
        for (channels, tag) in [
            (3_u32, 0x0071_0003_u32),
            (4, 0x0074_0004),
            (5, 0x0078_0005),
            (6, 0x007C_0006),
            (7, 0x008E_0007),
            (8, 0x007F_0008),
        ] {
            let fmt = FormatDescription::alac(48_000.0, DEFAULT_FRAMES_PER_PACKET, channels);
            let cookie = AlacEncoder::new(&fmt).magic_cookie();
            assert_eq!(cookie.len(), 48, "channels: {channels}");
            assert_eq!(&cookie[24..28], &24_u32.to_be_bytes());
            assert_eq!(&cookie[28..32], b"chan");
            assert_eq!(&cookie[32..36], &0_u32.to_be_bytes());
            assert_eq!(&cookie[36..40], &tag.to_be_bytes(), "channels: {channels}");
            assert_eq!(&cookie[40..48], &0_u64.to_be_bytes());
        }
    }

    #[test]
    fn max_packet_size_matches_zero_frame_coercion() {
        let zero = FormatDescription::alac(48_000.0, 0, 2);
        let default = FormatDescription::alac(48_000.0, DEFAULT_FRAMES_PER_PACKET, 2);
        assert_eq!(zero.max_packet_size(), default.max_packet_size());
    }

    #[test]
    fn encode_rejects_invalid_calls_without_writing() {
        let fmt = FormatDescription::alac(48_000.0, DEFAULT_FRAMES_PER_PACKET, 2);
        let input = FormatDescription::pcm::<i16>(48_000.0, 2);
        let mut encoder = AlacEncoder::new(&fmt);
        let mut out = vec![0_u8; fmt.max_packet_size()];
        let one_frame = vec![0_u8; 2 * 2];
        // More frames than one packet can describe.
        let too_many = vec![0_u8; 2 * 2 * (DEFAULT_FRAME_SIZE + 1)];
        assert_eq!(encoder.encode(&input, &too_many, &mut out), 0);
        // Output buffer smaller than the encoded packet.
        let mut small = [0_u8; 4];
        assert_eq!(encoder.encode(&input, &one_frame, &mut small), 0);
        // Input format disagrees with the encoder.
        let mono = FormatDescription::pcm::<i16>(48_000.0, 1);
        assert_eq!(encoder.encode(&mono, &one_frame, &mut out), 0);
        let wrong_rate = FormatDescription::pcm::<i16>(44_100.0, 2);
        assert_eq!(encoder.encode(&wrong_rate, &one_frame, &mut out), 0);
        // A valid call still encodes afterwards.
        assert!(encoder.encode(&input, &one_frame, &mut out) > 0);
    }

    #[test]
    fn picks_the_smaller_representation_for_full_elements() {
        let fmt = FormatDescription::alac(48_000.0, 5, 1);
        let input = FormatDescription::pcm::<i16>(48_000.0, 1);
        let mut encoder = AlacEncoder::new(&fmt);
        // Mono silence: the compressed form is 16 bytes, verbatim is
        // 23 + 5*16 + 3 bits = 14 bytes.
        let pcm = vec![0_u8; 5 * 2];
        let mut out = [0_u8; 14];
        assert_eq!(encoder.encode(&input, &pcm, &mut out), 14);
    }
}
