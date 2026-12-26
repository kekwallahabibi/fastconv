//! Dependency-free (leaf `fc-*` only) audio container demuxers and decoders.
//!
//! Covers the exact surface `fastconv` uses:
//! - Demuxers: RIFF/WAVE, AIFF/AIFF-C (`aiff` feature), native FLAC, Ogg
//!   (Vorbis & Ogg FLAC via `fc-ogg`), MPEG Layer III (ID3v2/Xing/VBRI),
//!   ADTS AAC (with optional `ID3v2`), and ISO-BMFF M4A/MP4 (via `fc-containr`).
//! - Decoders: PCM (U8, S8, S16/S24/S32/F32/F64 LE/BE, A-law, mu-law),
//!   FLAC (RFC 9639 native & raw frame), Vorbis I (reusing `fc-vorbis` MDCT
//!   and coupling), MP3 (via `fc-mp3`), AAC-LC (via `fc-aac`), and ALAC
//!   (`alac` feature).

#![forbid(unsafe_code)]

pub mod aac;
#[cfg(feature = "aiff")]
pub mod aiff;
#[cfg(feature = "alac")]
pub mod alac;
pub mod bits;
pub mod error;
pub mod flac;
pub mod m4a;
pub mod model;
pub mod mp3;
pub mod ogg;
pub mod pcm;
pub mod probe;
pub mod vorbis;
pub mod wav;

#[cfg(feature = "alac")]
pub use alac::AlacDecoder;
pub use error::{Error, Result};
pub use flac::FlacDecoder;
pub use model::{
    AudioBuffer, AudioCodec, AudioParams, AudioSampleFormat, Packet, PcmSamples, Track,
};
pub use probe::{AudioDecoder, FormatReader, make_audio_decoder, open, open_with_extension};
pub use vorbis::VorbisDecoder;
