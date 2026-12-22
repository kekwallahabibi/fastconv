//! Pure-Rust AAC-LC decoder and encoder (ISO/IEC 14496-3), zero external
//! dependencies, implemented from the format specification.
//!
//! The decoder handles the GA syntax of AAC-LC: ADTS and raw-data-block
//! framing, SCE/CPE/LFE elements, long and eight-short windows with sine and
//! KBD shapes, scalefactor bands, Huffman spectral coding (codebooks 1-11
//! with escape), TNS, pulse, M/S and intensity stereo, and PNS. HE-AAC
//! extension payloads (SBR/PS) are skipped and the LC core is decoded; no
//! SBR reconstruction is performed.
//!
//! The encoder emits raw AAC-LC access units (no ADTS) at a target bitrate
//! with block switching, per-band scalefactor shaping, and a bit reservoir
//! capped by the spec's 6144 bits-per-channel frame bound.

#![forbid(unsafe_code)]

mod bits;
mod decode;
mod dsp;
mod encode;
mod huffman;
mod tables;

pub use decode::AacDecoder;
pub use encode::{AacEncoder, AacEncoderConfig, EncodedPacket};

use bits::{BitReader, BitWriter};

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// All AAC decode/encode failures. `Eof`/`Again` follow pull semantics and
/// are not failures: `Again` means more input is required before output can
/// be produced, `Eof` means the stream is finished and fully drained.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// More input is required before output can be produced.
    Again,
    /// End of stream — the codec has no more data to give.
    Eof,
    /// The input bytes were malformed for AAC-LC.
    InvalidData(String),
    /// A requested capability is not supported by this LC-only codec.
    Unsupported(String),
}

impl Error {
    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidData(msg.into())
    }

    pub(crate) fn unsupported(msg: impl Into<String>) -> Self {
        Self::Unsupported(msg.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Again => write!(f, "more input required"),
            Self::Eof => write!(f, "end of stream"),
            Self::InvalidData(msg) => write!(f, "invalid data: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

/// AAC sampling-rate table indexed by `samplingFrequencyIndex`
/// (ISO/IEC 14496-3 Table 4.6).
pub const SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

/// Map a 4-bit sampling-frequency index to a rate (0 for reserved values).
#[must_use]
pub fn sample_rate_for_index(idx: u8) -> u32 {
    SAMPLE_RATES.get(usize::from(idx)).copied().unwrap_or(0)
}

/// Map a sampling rate to its 4-bit index, or `None` if non-standard.
#[must_use]
pub fn sf_index_for_rate(rate: u32) -> Option<u8> {
    SAMPLE_RATES
        .iter()
        .position(|&r| r == rate)
        .map(|i| u8::try_from(i).unwrap_or(u8::MAX))
}

// ---------------------------------------------------------------------------
// AudioSpecificConfig (MP4 `esds` DecoderSpecificInfo)
// ---------------------------------------------------------------------------

/// Parsed first fields of an `AudioSpecificConfig` (ISO/IEC 14496-3 1.6.2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AudioSpecificConfig {
    /// Audio Object Type (2 = AAC-LC).
    pub object_type: u8,
    pub sample_rate: u32,
    /// Channel configuration (0 = PCE-defined, 1 = mono, 2 = stereo, ...).
    pub channels: u16,
}

/// Parse an `AudioSpecificConfig` from its raw bytes.
///
/// # Errors
/// `InvalidData` for a truncated config or an invalid sampling frequency.
pub fn parse_audio_specific_config(data: &[u8]) -> Result<AudioSpecificConfig> {
    let mut reader = BitReader::new(data);
    let object_type = read_object_type(&mut reader)?;
    let sf_index = reader.read_bits(4)?;
    let sample_rate = if sf_index == 0x0F {
        reader.read_bits(24)?
    } else {
        sample_rate_for_index(u8::try_from(sf_index).unwrap_or(u8::MAX))
    };
    let channels = u16::try_from(reader.read_bits(4)?).unwrap_or(u16::MAX);
    if sample_rate == 0 {
        return Err(Error::invalid("aac: invalid sampling frequency in config"));
    }
    Ok(AudioSpecificConfig {
        object_type,
        sample_rate,
        channels,
    })
}

pub(crate) fn read_object_type(reader: &mut BitReader) -> Result<u8> {
    let ot = reader.read_bits(5)?;
    if ot == 31 {
        let ext = reader.read_bits(6)?;
        u8::try_from(32 + ext).map_err(|_| Error::invalid("aac: audio object type overflow"))
    } else {
        u8::try_from(ot).map_err(|_| Error::invalid("aac: audio object type overflow"))
    }
}

/// Serialize an `AudioSpecificConfig` for AAC-LC at `sample_rate`/`channels`.
/// Inverse of [`parse_audio_specific_config`].
#[must_use]
pub fn audio_specific_config_bytes(sample_rate: u32, channels: u16) -> Vec<u8> {
    write_audio_specific_config(&AudioSpecificConfig {
        object_type: 2,
        sample_rate,
        channels,
    })
}

/// Serialize an `AudioSpecificConfig`. Inverse of [`parse_audio_specific_config`].
#[must_use]
pub fn write_audio_specific_config(cfg: &AudioSpecificConfig) -> Vec<u8> {
    let Ok(mut writer) = BitWriter::with_capacity(6) else {
        return Vec::new();
    };
    if write_asc_bits(&mut writer, *cfg).is_err() {
        return Vec::new();
    }
    writer.into_bytes()
}

fn write_asc_bits(writer: &mut BitWriter, cfg: AudioSpecificConfig) -> Result<()> {
    // 31 is the escape marker itself (the representable range is 32..=95),
    // so it has no encoding; larger values do not fit 5 + 6 bits.
    if cfg.object_type == 31 || cfg.object_type > 95 {
        return Err(Error::invalid(
            "aac: audio object type is not representable",
        ));
    }
    if cfg.channels > 15 {
        return Err(Error::invalid(
            "aac: channel configuration is not representable",
        ));
    }
    if cfg.object_type >= 32 {
        writer.write_bits(31, 5)?;
        writer.write_bits(u32::from(cfg.object_type - 32), 6)?;
    } else {
        writer.write_bits(u32::from(cfg.object_type), 5)?;
    }
    if let Some(i) = sf_index_for_rate(cfg.sample_rate) {
        writer.write_bits(u32::from(i), 4)?;
    } else {
        if cfg.sample_rate == 0 || cfg.sample_rate > 0x00FF_FFFF {
            return Err(Error::invalid("aac: sampling rate is not representable"));
        }
        writer.write_bits(0x0F, 4)?;
        writer.write_bits(cfg.sample_rate, 24)?;
    }
    writer.write_bits(u32::from(cfg.channels & 0x0F), 4)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// ADTS framing (ISO/IEC 14496-3 Annex A)
// ---------------------------------------------------------------------------

/// A parsed ADTS frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdtsHeader {
    /// Audio Object Type (profile + 1); 2 = AAC-LC.
    pub object_type: u8,
    pub sample_rate: u32,
    pub channels: u16,
    /// Total frame length including this header, in bytes.
    pub frame_length: usize,
    /// Header size in bytes (7 without CRC, 9 with).
    pub header_len: usize,
}

/// True if `data` begins with an ADTS syncword (0xFFF, layer 00).
#[must_use]
pub fn is_adts(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0xFF && (data[1] & 0xF6) == 0xF0
}

/// Parse an ADTS header from the start of `data`.
///
/// # Errors
/// `InvalidData` if `data` does not start with a valid ADTS header.
pub fn parse_adts(data: &[u8]) -> Result<AdtsHeader> {
    if !is_adts(data) || data.len() < 7 {
        return Err(Error::invalid("aac: not an ADTS frame"));
    }
    let mut reader = BitReader::new(data);
    reader.skip(12)?; // syncword
    reader.skip(1)?; // MPEG version
    reader.skip(2)?; // layer (00)
    let protection_absent = reader.read_bool()?;
    let profile = reader.read_bits(2)?;
    let sf_index = reader.read_bits(4)?;
    reader.skip(1)?; // private bit
    let channel_config = u16::try_from(reader.read_bits(3)?).unwrap_or(u16::MAX);
    reader.skip(4)?; // original / home / copyright id + start
    let frame_length = usize::try_from(reader.read_bits(13)?).unwrap_or(usize::MAX);
    let sample_rate = sample_rate_for_index(u8::try_from(sf_index).unwrap_or(u8::MAX));
    let header_len = if protection_absent { 7 } else { 9 };
    if sample_rate == 0 || frame_length < header_len {
        return Err(Error::invalid("aac: invalid ADTS header"));
    }
    Ok(AdtsHeader {
        object_type: u8::try_from(profile + 1).unwrap_or(u8::MAX),
        sample_rate,
        channels: channel_config,
        frame_length,
        header_len,
    })
}

/// `number_of_raw_data_blocks_in_frame` of an ADTS header (0 = one block).
#[must_use]
pub fn adts_raw_blocks(data: &[u8]) -> u8 {
    data.get(6).map_or(0, |b| b & 0x03)
}

/// Serialize a 7-byte ADTS header (no CRC); `frame_length` includes it.
///
/// Rates are expected to be standard AAC rates (validated by callers against
/// [`SAMPLE_RATES`]); a non-standard rate falls back to index 4 so the writer
/// stays total instead of panicking.
#[must_use]
pub fn write_adts_header(hdr: &AdtsHeader) -> Vec<u8> {
    let sf = sf_index_for_rate(hdr.sample_rate).unwrap_or(4);
    let Ok(mut writer) = BitWriter::with_capacity(7) else {
        return Vec::new();
    };
    if write_adts_bits(&mut writer, hdr, sf).is_err() {
        return Vec::new();
    }
    writer.into_bytes()
}

fn write_adts_bits(writer: &mut BitWriter, hdr: &AdtsHeader, sf: u8) -> Result<()> {
    writer.write_bits(0xFFF, 12)?;
    writer.write_bits(0, 1)?; // MPEG-4
    writer.write_bits(0, 2)?; // layer (00)
    writer.write_bool(true)?; // protection_absent -> 7-byte header
    writer.write_bits(u32::from(hdr.object_type.wrapping_sub(1) & 0x03), 2)?;
    writer.write_bits(u32::from(sf), 4)?;
    writer.write_bits(0, 1)?; // private
    writer.write_bits(u32::from(hdr.channels & 0x07), 3)?;
    writer.write_bits(0, 4)?; // original/home/copyright
    writer.write_bits(
        u32::try_from(hdr.frame_length & 0x1FFF).unwrap_or(u32::MAX),
        13,
    )?;
    writer.write_bits(0x7FF, 11)?; // buffer fullness (VBR marker)
    writer.write_bits(0, 2)?; // single raw data block
    Ok(())
}

/// One decoded frame of PCM: interleaved `f32` samples in [-1, 1], in
/// WAVE/FFmpeg channel-mask order for the standard channel configurations
/// (FL, FR, FC, LFE, BL, BR, ...), and in signalled element order for
/// PCE-defined layouts.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved samples (`samples.len() = frames * channels`).
    pub samples: Vec<f32>,
    /// The presentation timestamp passed to `decode`, if any.
    pub pts: Option<i64>,
}

impl DecodedAudio {
    /// Number of PCM frames (samples per channel).
    #[must_use]
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AdtsHeader, is_adts, parse_adts, parse_audio_specific_config, sample_rate_for_index,
        sf_index_for_rate, write_adts_header,
    };
    use crate::Result;

    #[test]
    fn asc_parses() -> Result<()> {
        let cfg = parse_audio_specific_config(&[0x12, 0x10])?;
        assert_eq!(cfg.object_type, 2);
        assert_eq!(cfg.sample_rate, 44_100);
        assert_eq!(cfg.channels, 2);
        Ok(())
    }

    #[test]
    fn adts_header_roundtrips() -> Result<()> {
        let hdr = AdtsHeader {
            object_type: 2,
            sample_rate: 48_000,
            channels: 2,
            frame_length: 100,
            header_len: 7,
        };
        let bytes = write_adts_header(&hdr);
        assert!(is_adts(&bytes));
        let parsed = parse_adts(&bytes)?;
        assert_eq!(parsed, hdr);
        Ok(())
    }

    #[test]
    fn sample_rate_table() {
        assert_eq!(sample_rate_for_index(3), 48_000);
        assert_eq!(sample_rate_for_index(15), 0);
        assert_eq!(sf_index_for_rate(44_100), Some(4));
        assert_eq!(sf_index_for_rate(12345), None);
    }

    #[test]
    fn asc_rejects_unrepresentable_object_type() {
        let bad = super::write_audio_specific_config(&super::AudioSpecificConfig {
            object_type: 31,
            sample_rate: 48_000,
            channels: 2,
        });
        assert_eq!(bad.len(), 0);
        let good = super::write_audio_specific_config(&super::AudioSpecificConfig {
            object_type: 2,
            sample_rate: 48_000,
            channels: 2,
        });
        assert_eq!(good.len(), 2);
    }
}
