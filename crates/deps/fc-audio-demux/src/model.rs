//! Shared track, codec, packet, and decoded PCM buffer types.

use crate::error::{Error, Result};

/// Maximum single compressed packet size accepted by demuxers (64 MiB).
pub const MAX_PACKET_BYTES: usize = 64 * 1024 * 1024;
/// Maximum codec-private extradata accepted (16 MiB).
pub const MAX_EXTRA_DATA_BYTES: usize = 16 * 1024 * 1024;
/// Maximum decoded interleaved samples in a single frame buffer (64 Mi samples).
pub const MAX_FRAME_SAMPLES: usize = 64 * 1024 * 1024;

/// Audio codec identifiers for demuxed tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioCodec {
    PcmU8,
    PcmS8,
    PcmS16Le,
    PcmS16Be,
    PcmS24Le,
    PcmS24Be,
    PcmS32Le,
    PcmS32Be,
    PcmF32Le,
    PcmF32Be,
    PcmF64Le,
    PcmF64Be,
    PcmALaw,
    PcmMuLaw,
    Flac,
    Mp3,
    Aac,
    Vorbis,
    Alac,
}

impl AudioCodec {
    /// True for IEEE floating-point PCM codecs.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::PcmF32Le | Self::PcmF32Be | Self::PcmF64Le | Self::PcmF64Be
        )
    }

    /// True for any PCM codec variant.
    #[must_use]
    pub const fn is_pcm(self) -> bool {
        matches!(
            self,
            Self::PcmU8
                | Self::PcmS8
                | Self::PcmS16Le
                | Self::PcmS16Be
                | Self::PcmS24Le
                | Self::PcmS24Be
                | Self::PcmS32Le
                | Self::PcmS32Be
                | Self::PcmF32Le
                | Self::PcmF32Be
                | Self::PcmF64Le
                | Self::PcmF64Be
                | Self::PcmALaw
                | Self::PcmMuLaw
        )
    }

    /// Encoded bits per sample implied by the codec ID when applicable.
    #[must_use]
    pub const fn implied_bits_per_sample(self) -> Option<u16> {
        match self {
            Self::PcmU8 | Self::PcmS8 | Self::PcmALaw | Self::PcmMuLaw => Some(8),
            Self::PcmS16Le | Self::PcmS16Be => Some(16),
            Self::PcmS24Le | Self::PcmS24Be => Some(24),
            Self::PcmS32Le | Self::PcmS32Be | Self::PcmF32Le | Self::PcmF32Be => Some(32),
            Self::PcmF64Le | Self::PcmF64Be => Some(64),
            Self::Flac | Self::Mp3 | Self::Aac | Self::Vorbis | Self::Alac => None,
        }
    }

    /// Encoded bytes per sample for PCM codecs (`None` for compressed codecs).
    #[must_use]
    pub const fn pcm_bytes_per_sample(self) -> Option<usize> {
        match self {
            Self::PcmU8 | Self::PcmS8 | Self::PcmALaw | Self::PcmMuLaw => Some(1),
            Self::PcmS16Le | Self::PcmS16Be => Some(2),
            Self::PcmS24Le | Self::PcmS24Be => Some(3),
            Self::PcmS32Le | Self::PcmS32Be | Self::PcmF32Le | Self::PcmF32Be => Some(4),
            Self::PcmF64Le | Self::PcmF64Be => Some(8),
            Self::Flac | Self::Mp3 | Self::Aac | Self::Vorbis | Self::Alac => None,
        }
    }
}

/// Decoded sample representation reported by demuxers/codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioSampleFormat {
    U8,
    S16,
    S24,
    S32,
    F32,
    F64,
}

impl AudioSampleFormat {
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

/// Validated codec parameters for an audio track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioParams {
    pub codec: AudioCodec,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub bits_per_sample: Option<u16>,
    pub sample_format: Option<AudioSampleFormat>,
    /// Codec-specific initialization data (FLAC 34-byte STREAMINFO, Xiph-laced
    /// Vorbis headers, AAC `AudioSpecificConfig`, or 24-byte ALAC cookie).
    pub extra_data: Vec<u8>,
    pub frames_per_packet: Option<u32>,
}

impl AudioParams {
    #[must_use]
    pub fn new(codec: AudioCodec) -> Self {
        Self {
            codec,
            sample_rate: None,
            channels: None,
            bits_per_sample: None,
            sample_format: None,
            extra_data: Vec::new(),
            frames_per_packet: None,
        }
    }
}

/// One demuxed audio track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Track {
    pub id: u32,
    pub params: AudioParams,
    /// Total decoded PCM frames (samples per channel), if known accurately.
    pub num_frames: Option<u64>,
}

/// One compressed (or PCM chunk) audio packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packet {
    pub track_id: u32,
    /// Presentation timestamp in track sample frames.
    pub pts: u64,
    /// Duration in track sample frames (0 when unknown).
    pub duration: u64,
    pub data: Vec<u8>,
}

/// Backing storage for interleaved decoded PCM samples.
///
/// `I32` values are always full-scale signed 32-bit integers (e.g., 24-bit
/// PCM is left-shifted by 8 bits, 20-bit by 12 bits) so down-shifts to `i16`
/// and float normalization behave uniformly across all codecs.
#[derive(Debug, Clone)]
pub enum PcmSamples {
    U8(Vec<u8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// Reusable decoded audio buffer holding interleaved PCM samples for one packet.
#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: PcmSamples,
}

impl Default for AudioBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioBuffer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sample_rate: 0,
            channels: 0,
            samples: PcmSamples::F32(Vec::new()),
        }
    }

    /// Total interleaved sample count (`frames * channels`).
    #[must_use]
    pub fn samples_interleaved(&self) -> usize {
        match &self.samples {
            PcmSamples::U8(v) => v.len(),
            PcmSamples::I16(v) => v.len(),
            PcmSamples::I32(v) => v.len(),
            PcmSamples::F32(v) => v.len(),
            PcmSamples::F64(v) => v.len(),
        }
    }

    /// Number of decoded frames (samples per channel).
    #[must_use]
    pub fn frames(&self) -> usize {
        let ch = usize::from(self.channels);
        self.samples_interleaved().checked_div(ch).unwrap_or(0)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples_interleaved() == 0
    }

    /// Prepares the buffer to hold `count` `u8` samples, clearing old contents.
    ///
    /// # Errors
    /// Returns [`Error::LimitExceeded`] if `count` exceeds [`MAX_FRAME_SAMPLES`]
    /// or allocation fails.
    pub fn reset_u8(&mut self, sample_rate: u32, channels: u16, count: usize) -> Result<&mut [u8]> {
        check_frame_cap(count)?;
        self.sample_rate = sample_rate;
        self.channels = channels;
        if !matches!(self.samples, PcmSamples::U8(_)) {
            self.samples = PcmSamples::U8(Vec::new());
        }
        let PcmSamples::U8(v) = &mut self.samples else {
            return Err(Error::invalid("unexpected PCM buffer variant"));
        };
        v.clear();
        v.try_reserve(count)
            .map_err(|_| Error::limit("failed to reserve decoded u8 PCM buffer"))?;
        v.resize(count, 128);
        Ok(v.as_mut_slice())
    }

    /// Prepares the buffer to hold `count` `i16` samples, clearing old contents.
    ///
    /// # Errors
    /// Returns [`Error::LimitExceeded`] if `count` exceeds [`MAX_FRAME_SAMPLES`]
    /// or allocation fails.
    pub fn reset_i16(
        &mut self,
        sample_rate: u32,
        channels: u16,
        count: usize,
    ) -> Result<&mut [i16]> {
        check_frame_cap(count)?;
        self.sample_rate = sample_rate;
        self.channels = channels;
        if !matches!(self.samples, PcmSamples::I16(_)) {
            self.samples = PcmSamples::I16(Vec::new());
        }
        let PcmSamples::I16(v) = &mut self.samples else {
            return Err(Error::invalid("unexpected PCM buffer variant"));
        };
        v.clear();
        v.try_reserve(count)
            .map_err(|_| Error::limit("failed to reserve decoded i16 PCM buffer"))?;
        v.resize(count, 0);
        Ok(v.as_mut_slice())
    }

    /// Prepares the buffer to hold `count` `i32` samples, clearing old contents.
    ///
    /// # Errors
    /// Returns [`Error::LimitExceeded`] if `count` exceeds [`MAX_FRAME_SAMPLES`]
    /// or allocation fails.
    pub fn reset_i32(
        &mut self,
        sample_rate: u32,
        channels: u16,
        count: usize,
    ) -> Result<&mut [i32]> {
        check_frame_cap(count)?;
        self.sample_rate = sample_rate;
        self.channels = channels;
        if !matches!(self.samples, PcmSamples::I32(_)) {
            self.samples = PcmSamples::I32(Vec::new());
        }
        let PcmSamples::I32(v) = &mut self.samples else {
            return Err(Error::invalid("unexpected PCM buffer variant"));
        };
        v.clear();
        v.try_reserve(count)
            .map_err(|_| Error::limit("failed to reserve decoded i32 PCM buffer"))?;
        v.resize(count, 0);
        Ok(v.as_mut_slice())
    }

    /// Prepares the buffer to hold `count` `f32` samples, clearing old contents.
    ///
    /// # Errors
    /// Returns [`Error::LimitExceeded`] if `count` exceeds [`MAX_FRAME_SAMPLES`]
    /// or allocation fails.
    pub fn reset_f32(
        &mut self,
        sample_rate: u32,
        channels: u16,
        count: usize,
    ) -> Result<&mut [f32]> {
        check_frame_cap(count)?;
        self.sample_rate = sample_rate;
        self.channels = channels;
        if !matches!(self.samples, PcmSamples::F32(_)) {
            self.samples = PcmSamples::F32(Vec::new());
        }
        let PcmSamples::F32(v) = &mut self.samples else {
            return Err(Error::invalid("unexpected PCM buffer variant"));
        };
        v.clear();
        v.try_reserve(count)
            .map_err(|_| Error::limit("failed to reserve decoded f32 PCM buffer"))?;
        v.resize(count, 0.0);
        Ok(v.as_mut_slice())
    }

    /// Prepares the buffer to hold `count` `f64` samples, clearing old contents.
    ///
    /// # Errors
    /// Returns [`Error::LimitExceeded`] if `count` exceeds [`MAX_FRAME_SAMPLES`]
    /// or allocation fails.
    pub fn reset_f64(
        &mut self,
        sample_rate: u32,
        channels: u16,
        count: usize,
    ) -> Result<&mut [f64]> {
        check_frame_cap(count)?;
        self.sample_rate = sample_rate;
        self.channels = channels;
        if !matches!(self.samples, PcmSamples::F64(_)) {
            self.samples = PcmSamples::F64(Vec::new());
        }
        let PcmSamples::F64(v) = &mut self.samples else {
            return Err(Error::invalid("unexpected PCM buffer variant"));
        };
        v.clear();
        v.try_reserve(count)
            .map_err(|_| Error::limit("failed to reserve decoded f64 PCM buffer"))?;
        v.resize(count, 0.0);
        Ok(v.as_mut_slice())
    }

    /// Empties the buffer while keeping its allocated capacity.
    pub fn clear(&mut self, sample_rate: u32, channels: u16) {
        self.sample_rate = sample_rate;
        self.channels = channels;
        match &mut self.samples {
            PcmSamples::U8(v) => v.clear(),
            PcmSamples::I16(v) => v.clear(),
            PcmSamples::I32(v) => v.clear(),
            PcmSamples::F32(v) => v.clear(),
            PcmSamples::F64(v) => v.clear(),
        }
    }

    /// Copies interleaved samples into `dst`, converting to `i16`.
    pub fn copy_to_i16(&self, dst: &mut [i16]) {
        match &self.samples {
            PcmSamples::U8(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = (i16::from(s) - 128) << 8;
                }
            }
            PcmSamples::I16(v) => {
                let n = dst.len().min(v.len());
                dst[..n].copy_from_slice(&v[..n]);
            }
            PcmSamples::I32(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *out = (s >> 16) as i16;
                    }
                }
            }
            PcmSamples::F32(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = f32_to_i16(s);
                }
            }
            PcmSamples::F64(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = f64_to_i16(s);
                }
            }
        }
    }

    /// Copies interleaved samples into `dst`, converting to full-scale `i32`.
    pub fn copy_to_i32(&self, dst: &mut [i32]) {
        match &self.samples {
            PcmSamples::U8(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = (i32::from(s) - 128) << 24;
                }
            }
            PcmSamples::I16(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = i32::from(s) << 16;
                }
            }
            PcmSamples::I32(v) => {
                let n = dst.len().min(v.len());
                dst[..n].copy_from_slice(&v[..n]);
            }
            PcmSamples::F32(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = f64_to_i32(f64::from(s));
                }
            }
            PcmSamples::F64(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = f64_to_i32(s);
                }
            }
        }
    }

    /// Copies interleaved samples into `dst`, normalizing to `f32` in `[-1.0, 1.0]`.
    pub fn copy_to_f32(&self, dst: &mut [f32]) {
        match &self.samples {
            PcmSamples::U8(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = (f32::from(s) - 128.0) / 128.0;
                }
            }
            PcmSamples::I16(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    *out = f32::from(s) / 32_768.0;
                }
            }
            PcmSamples::I32(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *out = (f64::from(s) / 2_147_483_648.0) as f32;
                    }
                }
            }
            PcmSamples::F32(v) => {
                let n = dst.len().min(v.len());
                dst[..n].copy_from_slice(&v[..n]);
            }
            PcmSamples::F64(v) => {
                for (out, &s) in dst.iter_mut().zip(v.iter()) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *out = s as f32;
                    }
                }
            }
        }
    }
}

fn check_frame_cap(count: usize) -> Result<()> {
    if count > MAX_FRAME_SAMPLES {
        return Err(Error::limit(format!(
            "decoded frame of {count} samples exceeds cap {MAX_FRAME_SAMPLES}"
        )));
    }
    Ok(())
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f32_to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let scaled = (sample * 32_768.0).round().clamp(-32_768.0, 32_767.0);
    scaled as i16
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_i16(sample: f64) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let scaled = (sample * 32_768.0).round().clamp(-32_768.0, 32_767.0);
    scaled as i16
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_i32(sample: f64) -> i32 {
    if !sample.is_finite() {
        return 0;
    }
    let scaled = (sample * 2_147_483_648.0)
        .round()
        .clamp(-2_147_483_648.0, 2_147_483_647.0);
    scaled as i32
}

/// Read helper that treats `Interrupted` as retryable and rejects oversized
/// allocations up front.
pub(crate) fn read_exact_retry<R: std::io::Read + ?Sized>(
    reader: &mut R,
    buf: &mut [u8],
) -> std::io::Result<()> {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected end of file",
                ));
            }
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// Like [`read_some_retry`], but reports how many bytes were consumed before
/// an error so callers can keep the valid prefix instead of exposing the
/// zero-filled spare capacity they resized into.
pub(crate) fn read_some_retry_partial<R: std::io::Read + ?Sized>(
    reader: &mut R,
    buf: &mut [u8],
) -> (usize, Option<std::io::Error>) {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return (filled, Some(err)),
        }
    }
    (filled, None)
}

/// Reads up to `buf.len()` bytes without failing on EOF.
pub(crate) fn read_some_retry<R: std::io::Read + ?Sized>(
    reader: &mut R,
    buf: &mut [u8],
) -> std::io::Result<usize> {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

/// Maps an AAC `channelConfiguration` to a plane count (ISO/IEC 14496-3
/// Table 1.19): 1..=6 are identity, 7 is 7.1 (8 planes), 0 is PCE-defined
/// (unknown here), and 8..=15 are reserved.
#[must_use]
pub(crate) const fn aac_channel_count(config: u16) -> Option<u16> {
    match config {
        1..=6 => Some(config),
        7 => Some(8),
        _ => None,
    }
}

/// Allocates a `Vec<u8>` of exact `len` with `try_reserve_exact`, capped by `cap`.
pub(crate) fn alloc_bytes(len: usize, cap: usize, label: &str) -> Result<Vec<u8>> {
    if len > cap {
        return Err(Error::limit(format!(
            "{label} length {len} exceeds cap {cap}"
        )));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| Error::limit(format!("failed to allocate {len} bytes for {label}")))?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Returns the length of a leading `ID3v2` tag (10-byte header + syncsafe payload
/// + optional 10-byte footer), if `header` begins with a valid `ID3v2` tag.
#[must_use]
pub fn id3v2_tag_len(header: &[u8]) -> Option<u64> {
    if header.len() < 10 || &header[..3] != b"ID3" {
        return None;
    }
    if header[3] == 0xFF || header[4] == 0xFF {
        return None;
    }
    if header[6..10].iter().any(|&b| b & 0x80 != 0) {
        return None;
    }
    let payload = (u64::from(header[6]) << 21)
        | (u64::from(header[7]) << 14)
        | (u64::from(header[8]) << 7)
        | u64::from(header[9]);
    let footer = if header[5] & 0x10 != 0 { 10_u64 } else { 0_u64 };
    10_u64.checked_add(payload)?.checked_add(footer)
}

#[cfg(test)]
mod tests {
    use super::aac_channel_count;

    #[test]
    fn aac_channel_configuration_maps_to_plane_count() {
        assert_eq!(aac_channel_count(1), Some(1));
        assert_eq!(aac_channel_count(6), Some(6));
        // Configuration 7 is 7.1 surround: SCE + 3xCPE + LFE = 8 planes.
        assert_eq!(aac_channel_count(7), Some(8));
        assert_eq!(aac_channel_count(0), None);
        assert_eq!(aac_channel_count(15), None);
    }
}
