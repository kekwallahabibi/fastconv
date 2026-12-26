//! Container sniffing, unified [`FormatReader`], and [`AudioDecoder`].

use std::io::{Read, Seek, SeekFrom};

use crate::aac::{AacPacketDecoder, AdtsDemuxer};
#[cfg(feature = "aiff")]
use crate::aiff::AiffDemuxer;
#[cfg(feature = "alac")]
use crate::alac::AlacDecoder;
use crate::error::{Error, Result};
use crate::flac::{FlacDecoder, FlacDemuxer};
use crate::m4a::M4aDemuxer;
use crate::model::{
    AudioBuffer, AudioCodec, AudioParams, Packet, Track, id3v2_tag_len, read_some_retry,
};
use crate::mp3::{Mp3Demuxer, Mp3PacketDecoder};
use crate::ogg::OggDemuxer;
use crate::pcm::PcmDecoder;
use crate::vorbis::VorbisDecoder;
use crate::wav::WavDemuxer;

/// Unified seekable audio reader trait bound.
pub trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

/// Unified container demuxer returned by [`open`] / [`open_with_extension`].
pub struct FormatReader {
    inner: InnerReader,
}

enum InnerReader {
    Wav(WavDemuxer<Box<dyn ReadSeek>>),
    #[cfg(feature = "aiff")]
    Aiff(AiffDemuxer<Box<dyn ReadSeek>>),
    Flac(FlacDemuxer<Box<dyn ReadSeek>>),
    Ogg(Box<OggDemuxer<Box<dyn ReadSeek>>>),
    Mp3(Mp3Demuxer<Box<dyn ReadSeek>>),
    Aac(AdtsDemuxer<Box<dyn ReadSeek>>),
    M4a(M4aDemuxer<Box<dyn ReadSeek>>),
}

impl FormatReader {
    /// Returns all discovered audio tracks.
    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        match &self.inner {
            InnerReader::Wav(r) => r.tracks(),
            #[cfg(feature = "aiff")]
            InnerReader::Aiff(r) => r.tracks(),
            InnerReader::Flac(r) => r.tracks(),
            InnerReader::Ogg(r) => r.tracks(),
            InnerReader::Mp3(r) => r.tracks(),
            InnerReader::Aac(r) => r.tracks(),
            InnerReader::M4a(r) => r.tracks(),
        }
    }

    /// Returns the first (default) audio track, if any.
    #[must_use]
    pub fn default_audio_track(&self) -> Option<&Track> {
        self.tracks().first()
    }

    /// Short container format label (for diagnostics and parity checks).
    #[must_use]
    pub const fn format_name(&self) -> &'static str {
        match &self.inner {
            InnerReader::Wav(_) => "wav",
            #[cfg(feature = "aiff")]
            InnerReader::Aiff(_) => "aiff",
            InnerReader::Flac(_) => "flac",
            InnerReader::Ogg(_) => "ogg",
            InnerReader::Mp3(_) => "mp3",
            InnerReader::Aac(_) => "aac",
            InnerReader::M4a(_) => "m4a",
        }
    }

    /// Reads the next packet from the container, or `Ok(None)` at EOF.
    ///
    /// # Errors
    /// Returns [`Error`] on malformed data or I/O failures.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        match &mut self.inner {
            InnerReader::Wav(r) => r.next_packet(),
            #[cfg(feature = "aiff")]
            InnerReader::Aiff(r) => r.next_packet(),
            InnerReader::Flac(r) => r.next_packet(),
            InnerReader::Ogg(r) => r.next_packet(),
            InnerReader::Mp3(r) => r.next_packet(),
            InnerReader::Aac(r) => r.next_packet(),
            InnerReader::M4a(r) => r.next_packet(),
        }
    }
}

/// Concrete audio decoder dispatched over all supported codecs.
pub enum AudioDecoder {
    Pcm(PcmDecoder),
    Flac(FlacDecoder),
    Mp3(Box<Mp3PacketDecoder>),
    Aac(AacPacketDecoder),
    Vorbis(Box<VorbisDecoder>),
    #[cfg(feature = "alac")]
    Alac(AlacDecoder),
}

impl AudioDecoder {
    /// Decodes one packet into `out` (overwriting previous contents).
    ///
    /// # Errors
    /// Returns [`Error`] on malformed packet data or allocation limit failures.
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        match self {
            Self::Pcm(d) => d.decode_packet(data, out),
            Self::Flac(d) => d.decode_packet(data, out),
            Self::Mp3(d) => d.decode_packet(data, out),
            Self::Aac(d) => d.decode_packet(data, out),
            Self::Vorbis(d) => d.decode_packet(data, out),
            #[cfg(feature = "alac")]
            Self::Alac(d) => d.decode_packet(data, out),
        }
    }

    /// Flushes any buffered tail samples after the last packet.
    ///
    /// # Errors
    /// Returns [`Error`] if a buffered frame fails to decode.
    pub fn flush(&mut self, out: &mut AudioBuffer) -> Result<()> {
        if let Self::Mp3(d) = self {
            d.flush(out)
        } else {
            out.clear(0, 0);
            Ok(())
        }
    }
}

/// Creates a decoder for the given validated track parameters.
///
/// # Errors
/// Returns [`Error::Unsupported`] when a codec or feature is disabled, or
/// [`Error::InvalidData`] when codec-private extradata is malformed.
pub fn make_audio_decoder(params: &AudioParams) -> Result<AudioDecoder> {
    if params.codec.is_pcm() {
        return Ok(AudioDecoder::Pcm(PcmDecoder::new(params)?));
    }
    match params.codec {
        AudioCodec::Flac => Ok(AudioDecoder::Flac(FlacDecoder::new(&params.extra_data)?)),
        AudioCodec::Mp3 => Ok(AudioDecoder::Mp3(Box::new(Mp3PacketDecoder::new(params)))),
        AudioCodec::Aac => Ok(AudioDecoder::Aac(AacPacketDecoder::new(params)?)),
        AudioCodec::Vorbis => Ok(AudioDecoder::Vorbis(Box::new(
            VorbisDecoder::from_xiph_headers(&params.extra_data)?,
        ))),
        #[cfg(feature = "alac")]
        AudioCodec::Alac => Ok(AudioDecoder::Alac(AlacDecoder::new(params)?)),
        #[cfg(not(feature = "alac"))]
        AudioCodec::Alac => Err(Error::unsupported(
            "ALAC decoding requires the 'alac' Cargo feature",
        )),
        _ => Err(Error::unsupported("unsupported audio codec")),
    }
}

/// Opens a seekable reader, detecting the container from magic bytes.
///
/// # Errors
/// Returns [`Error`] if the format is unrecognized, disabled by Cargo features,
/// or malformed.
pub fn open<R: Read + Seek + Send + 'static>(reader: R) -> Result<FormatReader> {
    open_with_extension(reader, None)
}

/// Opens a seekable reader using magic-byte detection with an optional
/// extension hint used only when leading bytes are ambiguous (e.g. raw MP3).
///
/// # Errors
/// Returns [`Error`] if the format is unrecognized, disabled by Cargo features,
/// or malformed.
#[allow(
    clippy::too_many_lines,
    reason = "container sniffing dispatch across all supported audio formats"
)]
pub fn open_with_extension<R: Read + Seek + Send + 'static>(
    mut reader: R,
    ext_hint: Option<&str>,
) -> Result<FormatReader> {
    reader.seek(SeekFrom::Start(0))?;
    let mut prefix = [0_u8; 4096];
    let filled = read_some_retry(&mut reader, &mut prefix)?;
    let head = &prefix[..filled];
    reader.seek(SeekFrom::Start(0))?;
    let boxed: Box<dyn ReadSeek> = Box::new(reader);

    if head.len() >= 12
        && (&head[..4] == b"RIFF" || &head[..4] == b"RF64")
        && &head[8..12] == b"WAVE"
    {
        return Ok(FormatReader {
            inner: InnerReader::Wav(WavDemuxer::open(boxed)?),
        });
    }
    if head.len() >= 12
        && &head[..4] == b"FORM"
        && (&head[8..12] == b"AIFF" || &head[8..12] == b"AIFC")
    {
        #[cfg(feature = "aiff")]
        {
            return Ok(FormatReader {
                inner: InnerReader::Aiff(AiffDemuxer::open(boxed)?),
            });
        }
        #[cfg(not(feature = "aiff"))]
        {
            return Err(Error::unsupported(
                "AIFF decoding requires the 'aiff' Cargo feature",
            ));
        }
    }
    if head.starts_with(b"fLaC") {
        return Ok(FormatReader {
            inner: InnerReader::Flac(FlacDemuxer::open(boxed)?),
        });
    }
    if head.starts_with(b"OggS") {
        return Ok(FormatReader {
            inner: InnerReader::Ogg(Box::new(OggDemuxer::open(boxed)?)),
        });
    }
    if head.len() >= 12 && &head[4..8] == b"ftyp" {
        return Ok(FormatReader {
            inner: InnerReader::M4a(M4aDemuxer::open(boxed)?),
        });
    }

    // Handle leading ID3v2 tags (may precede FLAC, ADTS AAC, or MP3).
    if let Some(mut tag_len) = id3v2_tag_len(head) {
        let mut r = boxed;
        let len = r.seek(SeekFrom::End(0)).unwrap_or(0);
        if len > 0 {
            // Walk up to eight consecutive leading tags before probing.
            for _ in 0..8 {
                if tag_len >= len {
                    break;
                }
                let mut hdr = [0_u8; 10];
                r.seek(SeekFrom::Start(tag_len))?;
                if read_some_retry(&mut r, &mut hdr)? < 10 {
                    break;
                }
                match id3v2_tag_len(&hdr) {
                    Some(next_len) => {
                        tag_len = tag_len
                            .checked_add(next_len)
                            .ok_or_else(|| Error::invalid("ID3v2 tag offset overflow"))?;
                    }
                    None => break,
                }
            }
        }
        if tag_len < len {
            r.seek(SeekFrom::Start(tag_len))?;
            let mut after = [0_u8; 16];
            let n = read_some_retry(&mut r, &mut after)?;
            r.seek(SeekFrom::Start(0))?;
            let slice = &after[..n];
            if slice.starts_with(b"fLaC") {
                return Ok(FormatReader {
                    inner: InnerReader::Flac(FlacDemuxer::open(r)?),
                });
            }
            if fc_aac::is_adts(slice) && fc_aac::parse_adts(slice).is_ok() {
                return Ok(FormatReader {
                    inner: InnerReader::Aac(AdtsDemuxer::open(r)?),
                });
            }
            return Ok(FormatReader {
                inner: InnerReader::Mp3(Mp3Demuxer::open(r)?),
            });
        }
        r.seek(SeekFrom::Start(0))?;
        return Ok(FormatReader {
            inner: InnerReader::Mp3(Mp3Demuxer::open(r)?),
        });
    }

    if fc_aac::is_adts(head) && fc_aac::parse_adts(head).is_ok() {
        return Ok(FormatReader {
            inner: InnerReader::Aac(AdtsDemuxer::open(boxed)?),
        });
    }
    if fc_mp3::parse_header(head).is_some()
        || ext_hint.is_some_and(|e| e.eq_ignore_ascii_case("mp3"))
    {
        return Ok(FormatReader {
            inner: InnerReader::Mp3(Mp3Demuxer::open(boxed)?),
        });
    }

    Err(Error::unsupported("unrecognized audio container format"))
}
