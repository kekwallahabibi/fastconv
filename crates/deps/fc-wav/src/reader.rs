use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::marker::PhantomData;
use std::path::Path;

use crate::{Error, Sample, SampleFormat, WavSpec};

const RIFF_HEADER_BYTES: u64 = 12;
const CHUNK_HEADER_BYTES: u64 = 8;
const FMT_CORE_BYTES: u64 = 16;
const FMT_EXTENSIBLE_BYTES: u64 = 24;
const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// `KSDATAFORMAT_SUBTYPE_PCM`.
const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`.
const SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Streaming WAV reader over a seekable input.
#[derive(Debug)]
pub struct WavReader<R> {
    reader: R,
    spec: WavSpec,
    bytes_per_sample: u16,
    data_remaining: u64,
}

impl WavReader<io::BufReader<File>> {
    /// Opens a WAV file for reading.
    ///
    /// # Errors
    /// Fails when the file cannot be opened or is not a supported WAV stream.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::new(io::BufReader::new(File::open(path)?))
    }
}

impl<R: Read + Seek> WavReader<R> {
    /// Reads the WAV header from `reader` and positions it at the first sample.
    ///
    /// Unknown chunks are skipped (word-aligned), a `fmt ` chunk may carry
    /// extension bytes, and `WAVE_FORMAT_EXTENSIBLE` is resolved to its PCM or
    /// float subformat. The container width comes from `block_align`, so
    /// samples stored in wider containers (for example 24 valid bits in four
    /// bytes) are read correctly. The declared RIFF size is ignored for
    /// compatibility; chunk sizes are bounded by the real stream length.
    ///
    /// # Errors
    /// Fails when the stream cannot be read or is not a supported WAV stream.
    pub fn new(mut reader: R) -> Result<Self, Error> {
        let stream_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        if stream_len < RIFF_HEADER_BYTES {
            return Err(Error::InvalidHeader(
                "stream is shorter than the RIFF header",
            ));
        }
        let mut position = 0_u64;
        let mut riff = [0_u8; 12];
        read_exact(&mut reader, &mut riff, &mut position)?;
        if &riff[..4] != b"RIFF" {
            return Err(Error::InvalidHeader("no RIFF tag found"));
        }
        if &riff[8..] != b"WAVE" {
            return Err(Error::InvalidHeader("no WAVE tag found"));
        }
        let mut format = None;
        let mut data_len = 0_u64;
        let mut has_data = false;
        while position < stream_len {
            if position.saturating_add(CHUNK_HEADER_BYTES) > stream_len {
                return Err(Error::InvalidChunk("truncated chunk header"));
            }
            let mut header = [0_u8; 8];
            read_exact(&mut reader, &mut header, &mut position)?;
            let size = u64::from(u32::from_le_bytes([
                header[4], header[5], header[6], header[7],
            ]));
            let body_end = position.checked_add(size).ok_or(Error::TooLarge)?;
            if body_end > stream_len {
                return Err(Error::InvalidChunk(
                    "chunk extends past the end of the stream",
                ));
            }
            match &header[..4] {
                b"fmt " => parse_format(&mut reader, &mut position, size, &mut format)?,
                b"data" => {
                    if format.is_none() {
                        return Err(Error::InvalidHeader("missing fmt chunk"));
                    }
                    data_len = size;
                    has_data = true;
                    // Trailing chunks after `data` are ignored.
                    break;
                }
                _ => skip(&mut reader, size, &mut position)?,
            }
            // Chunks are word-aligned; a trailing pad byte is not sample data.
            if size % 2 == 1 && position < stream_len {
                skip(&mut reader, 1, &mut position)?;
            }
        }
        let (spec, bytes_per_sample) = format.ok_or(Error::InvalidHeader("missing fmt chunk"))?;
        if !has_data {
            return Err(Error::InvalidHeader("missing data chunk"));
        }
        let frame_bytes = u64::from(bytes_per_sample) * u64::from(spec.channels);
        if !data_len.is_multiple_of(u64::from(bytes_per_sample)) {
            return Err(Error::InvalidChunk(
                "data chunk length is not a multiple of the sample size",
            ));
        }
        if !data_len.is_multiple_of(frame_bytes) {
            return Err(Error::InvalidChunk(
                "data chunk holds an incomplete interleaved frame",
            ));
        }
        Ok(Self {
            reader,
            spec,
            bytes_per_sample,
            data_remaining: data_len,
        })
    }
}

impl<R: Read> WavReader<R> {
    /// Returns the layout parsed from the header.
    #[must_use]
    pub fn spec(&self) -> WavSpec {
        self.spec
    }

    /// Iterates over the samples of the `data` chunk.
    ///
    /// The iterator yields exactly `data` bytes worth of samples and then
    /// stops; a trailing partial sample yields one final error.
    pub fn samples<S: Sample>(&mut self) -> Samples<'_, R, S> {
        Samples {
            reader: &mut self.reader,
            spec: self.spec,
            bytes_per_sample: self.bytes_per_sample,
            remaining: &mut self.data_remaining,
            marker: PhantomData,
        }
    }
}

/// Iterator over decoded WAV samples.
pub struct Samples<'a, R, S> {
    reader: &'a mut R,
    spec: WavSpec,
    bytes_per_sample: u16,
    remaining: &'a mut u64,
    marker: PhantomData<fn() -> S>,
}

impl<R: Read, S: Sample> Iterator for Samples<'_, R, S> {
    type Item = Result<S, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let bytes_per_sample = u64::from(self.bytes_per_sample);
        if *self.remaining == 0 {
            return None;
        }
        if bytes_per_sample > *self.remaining {
            *self.remaining = 0;
            return Some(Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete sample at the end of the data chunk",
            ))));
        }
        *self.remaining -= bytes_per_sample;
        let len = usize::from(self.bytes_per_sample);
        let mut bytes = [0_u8; 4];
        if len > bytes.len() {
            return Some(Err(Error::UnsupportedBits(self.spec.bits_per_sample)));
        }
        if let Err(err) = self.reader.read_exact(&mut bytes[..len]) {
            *self.remaining = 0;
            return Some(Err(Error::Io(err)));
        }
        Some(S::from_bytes(&bytes[..len], self.spec))
    }
}

fn parse_format<R: Read + Seek>(
    reader: &mut R,
    position: &mut u64,
    size: u64,
    format: &mut Option<(WavSpec, u16)>,
) -> Result<(), Error> {
    if size < FMT_CORE_BYTES {
        return Err(Error::InvalidChunk("fmt chunk is shorter than 16 bytes"));
    }
    let mut core = [0_u8; 16];
    read_exact(reader, &mut core, position)?;
    let mut format_tag = u16::from_le_bytes([core[0], core[1]]);
    let channels = u16::from_le_bytes([core[2], core[3]]);
    let sample_rate = u32::from_le_bytes([core[4], core[5], core[6], core[7]]);
    let byte_rate = u32::from_le_bytes([core[8], core[9], core[10], core[11]]);
    let block_align = u16::from_le_bytes([core[12], core[13]]);
    let mut bits = u16::from_le_bytes([core[14], core[15]]);
    if channels == 0 {
        return Err(Error::InvalidHeader("file contains zero channels"));
    }
    if block_align % channels != 0 {
        return Err(Error::InvalidChunk(
            "block align is not a multiple of the channel count",
        ));
    }
    // The container width can exceed the valid bits (24 bits in four bytes).
    let bytes_per_sample = block_align / channels;
    if bytes_per_sample == 0 || u32::from(bits) > u32::from(bytes_per_sample) * 8 {
        return Err(Error::InvalidChunk(
            "sample bits exceed the size of one sample",
        ));
    }
    let expected_rate = u32::from(block_align)
        .checked_mul(sample_rate)
        .ok_or(Error::InvalidChunk("byte rate overflows"))?;
    if byte_rate != expected_rate {
        return Err(Error::InvalidChunk(
            "byte rate does not match the sample rate",
        ));
    }
    if bits == 0 || bits % 8 != 0 {
        return Err(Error::InvalidChunk(
            "bits per sample is not a multiple of 8",
        ));
    }
    let mut remaining = size - FMT_CORE_BYTES;
    if format_tag == WAVE_FORMAT_EXTENSIBLE {
        if remaining < FMT_EXTENSIBLE_BYTES {
            return Err(Error::InvalidChunk(
                "extensible fmt chunk is shorter than 40 bytes",
            ));
        }
        let mut extension = [0_u8; 24];
        read_exact(reader, &mut extension, position)?;
        remaining -= FMT_EXTENSIBLE_BYTES;
        let cb_size = u16::from_le_bytes([extension[0], extension[1]]);
        if cb_size != 22 {
            return Err(Error::InvalidChunk("unexpected WAVEFORMATEXTENSIBLE size"));
        }
        let valid_bits = u16::from_le_bytes([extension[2], extension[3]]);
        let mut subformat = [0_u8; 16];
        subformat.copy_from_slice(&extension[8..24]);
        format_tag = match subformat {
            SUBTYPE_PCM => WAVE_FORMAT_PCM,
            SUBTYPE_IEEE_FLOAT => WAVE_FORMAT_IEEE_FLOAT,
            _ => return Err(Error::UnsupportedFormat(WAVE_FORMAT_EXTENSIBLE)),
        };
        // A zero valid-bits field means "all container bits are valid".
        if valid_bits > 0 {
            bits = valid_bits;
        }
    }
    if remaining > 0 {
        skip(reader, remaining, position)?;
    }
    let sample_format = match format_tag {
        WAVE_FORMAT_PCM => SampleFormat::Int,
        WAVE_FORMAT_IEEE_FLOAT => SampleFormat::Float,
        other => return Err(Error::UnsupportedFormat(other)),
    };
    let parsed = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: bits,
        sample_format,
    };
    parsed.validate()?;
    *format = Some((parsed, bytes_per_sample));
    Ok(())
}

fn read_exact<R: Read>(reader: &mut R, buf: &mut [u8], position: &mut u64) -> Result<(), Error> {
    reader.read_exact(buf)?;
    let count = u64::try_from(buf.len()).map_err(|_| Error::TooLarge)?;
    *position = position.checked_add(count).ok_or(Error::TooLarge)?;
    Ok(())
}

fn skip<R: Seek>(reader: &mut R, count: u64, position: &mut u64) -> Result<(), Error> {
    let offset = i64::try_from(count).map_err(|_| Error::TooLarge)?;
    reader.seek(SeekFrom::Current(offset))?;
    *position = position.checked_add(count).ok_or(Error::TooLarge)?;
    Ok(())
}
