//! Dependency-free RIFF/WAVE reader and writer.
//!
//! `fc-wav` is fastconv's in-tree WAV reader/writer, replacing the external WAV
//! crate. It exposes the surface fastconv uses: a reader over `Read + Seek` and
//! a writer over `Write + Seek`. Sample conversion keeps the previous
//! semantics: 8-bit PCM is unsigned on disk and signed when read, integer
//! reads sign-extend to the requested width, integer writes are range checked,
//! and a sample type never silently changes format.
//!
//! The reader tracks its stream position explicitly while parsing chunks and
//! fills small stack buffers; the writer counts the bytes it emits and seeks
//! back once in [`WavWriter::finalize`] to patch the RIFF and `data` sizes.
//! Odd-sized `data` chunks are padded to RIFF word alignment. Streams with more
//! than two channels or more than 16 bits per sample use
//! `WAVE_FORMAT_EXTENSIBLE`, and the reader honors `wValidBitsPerSample` so
//! samples in a wider container (24 bits in four bytes) decode correctly.

#![forbid(unsafe_code)]

mod error;
mod reader;
mod sample;
mod writer;

pub use error::Error;
pub use reader::{Samples, WavReader};
pub use sample::Sample;
pub use writer::{I16Writer, WavWriter};

/// Layout of a WAV stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WavSpec {
    /// Number of interleaved channels.
    pub channels: u16,
    /// Sample frames per second.
    pub sample_rate: u32,
    /// Bits per sample of one channel.
    pub bits_per_sample: u16,
    /// Whether samples are integer PCM or IEEE floating point.
    pub sample_format: SampleFormat,
}

/// How samples are stored in a WAV stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// Integer PCM.
    Int,
    /// IEEE 754 floating point.
    Float,
}

impl WavSpec {
    /// Bytes occupied by one sample of one channel.
    fn bytes_per_sample(self) -> u16 {
        self.bits_per_sample / 8
    }

    /// Validates the fields shared by readers and writers.
    fn validate(self) -> Result<(), Error> {
        if self.channels == 0 {
            return Err(Error::InvalidHeader("file contains zero channels"));
        }
        if self.sample_rate == 0 {
            return Err(Error::InvalidHeader("file contains zero sample rate"));
        }
        match self.sample_format {
            SampleFormat::Int if matches!(self.bits_per_sample, 8 | 16 | 24 | 32) => {}
            SampleFormat::Float if self.bits_per_sample == 32 => {}
            _ => return Err(Error::UnsupportedBits(self.bits_per_sample)),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{Error, SampleFormat, WavReader, WavSpec, WavWriter};

    fn spec(bits: u16, format: SampleFormat) -> WavSpec {
        WavSpec {
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: bits,
            sample_format: format,
        }
    }

    fn encode(
        spec: WavSpec,
        write: impl FnOnce(&mut WavWriter<&mut Cursor<Vec<u8>>>) -> Result<(), Error>,
    ) -> Result<Vec<u8>, Error> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut cursor, spec)?;
            write(&mut writer)?;
            writer.finalize()?;
        }
        Ok(cursor.into_inner())
    }

    fn fmt_pcm(channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(
            &u32::try_from(u64::from(rate) * u64::from(block_align))
                .unwrap_or(0)
                .to_le_bytes(),
        );
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt
    }

    /// `WAVE_FORMAT_EXTENSIBLE` fmt payload with a container wider than the
    /// valid bits (for example 24 valid bits in four bytes).
    fn fmt_extensible(
        channels: u16,
        rate: u32,
        container_bits: u16,
        valid_bits: u16,
        float: bool,
    ) -> Vec<u8> {
        let block_align = channels * (container_bits / 8);
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0xFFFE_u16.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&container_bits.to_le_bytes());
        fmt.extend_from_slice(&22_u16.to_le_bytes());
        fmt.extend_from_slice(&valid_bits.to_le_bytes());
        fmt.extend_from_slice(&0_u32.to_le_bytes());
        let mut guid = [0_u8; 16];
        guid[0] = if float { 3 } else { 1 };
        guid[6] = 0x10;
        guid[8] = 0x80;
        guid[11] = 0xAA;
        guid[13] = 0x38;
        guid[14] = 0x9B;
        guid[15] = 0x71;
        fmt.extend_from_slice(&guid);
        fmt
    }

    /// Builds a RIFF/WAVE stream from raw chunks, word-aligning odd payloads.
    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (id, payload) in chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&u32::try_from(payload.len()).unwrap_or(0).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&u32::try_from(body.len() + 4).unwrap_or(0).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(&body);
        bytes
    }

    fn temp_path(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        std::env::temp_dir().join(format!("fc-wav-{label}-{nanos}.wav"))
    }

    #[test]
    fn roundtrips_integer_depths() -> Result<(), Error> {
        for (bits, samples) in [
            (8_u16, vec![-128_i32, -1, 0, 1, 127]),
            (16, vec![-32_768, -1, 0, 1, 32_767]),
            (24, vec![-8_388_608, -1, 0, 1, 8_388_607]),
            (32, vec![i32::MIN, -1, 0, 1, i32::MAX]),
        ] {
            let bytes = encode(spec(bits, SampleFormat::Int), |writer| {
                for &sample in &samples {
                    writer.write_sample(sample)?;
                }
                Ok(())
            })?;
            let mut reader = WavReader::new(Cursor::new(&bytes))?;
            let decoded: Result<Vec<i32>, Error> = reader.samples::<i32>().collect();
            assert_eq!(decoded?, samples, "{bits}-bit roundtrip");
        }
        Ok(())
    }

    #[test]
    fn eight_bit_pcm_is_unsigned_on_disk_and_signed_when_read() -> Result<(), Error> {
        let bytes = encode(spec(8, SampleFormat::Int), |writer| {
            for sample in [-128_i8, -1, 0, 1, 127] {
                writer.write_sample(sample)?;
            }
            Ok(())
        })?;
        // Five 8-bit samples are word-padded, hence the trailing zero.
        assert_eq!(&bytes[44..], &[0, 127, 128, 129, 255, 0]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<i8>, Error> = reader.samples::<i8>().collect();
        assert_eq!(decoded?, vec![-128, -1, 0, 1, 127]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let widened: Result<Vec<i16>, Error> = reader.samples::<i16>().collect();
        assert_eq!(widened?, vec![-128, -1, 0, 1, 127]);
        Ok(())
    }

    #[test]
    fn sign_extends_24_bit_samples() -> Result<(), Error> {
        let data = [0x00_u8, 0x00, 0x80, 0xff, 0xff, 0x7f];
        let bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 24)), (b"data", &data)]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<i32>, Error> = reader.samples::<i32>().collect();
        assert_eq!(decoded?, vec![-8_388_608, 8_388_607]);
        Ok(())
    }

    #[test]
    fn roundtrips_float_samples_bit_exactly() -> Result<(), Error> {
        let samples = [0.0_f32, -1.5, 0.25, f32::MAX, -0.0];
        let bytes = encode(spec(32, SampleFormat::Float), |writer| {
            for &sample in &samples {
                writer.write_sample(sample)?;
            }
            Ok(())
        })?;
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<f32>, Error> = reader.samples::<f32>().collect();
        let decoded = decoded?;
        assert_eq!(decoded.len(), samples.len());
        for (got, want) in decoded.iter().zip(&samples) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        Ok(())
    }

    #[test]
    fn skips_unknown_odd_chunks_before_fmt() -> Result<(), Error> {
        let bytes = riff(&[
            (b"JUNK", &[0xAA, 0xBB, 0xCC]),
            (b"fmt ", &fmt_pcm(1, 8_000, 16)),
            (b"data", &[1, 0, 2, 0]),
        ]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<i16>, Error> = reader.samples::<i16>().collect();
        assert_eq!(decoded?, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn accepts_fmt_chunk_with_extension_bytes() -> Result<(), Error> {
        let mut fmt = fmt_pcm(1, 8_000, 16);
        fmt.extend_from_slice(&0_u16.to_le_bytes());
        let bytes = riff(&[(b"fmt ", &fmt), (b"data", &[1, 0])]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        assert_eq!(reader.spec().bits_per_sample, 16);
        let decoded: Result<Vec<i16>, Error> = reader.samples::<i16>().collect();
        assert_eq!(decoded?, vec![1]);
        Ok(())
    }

    #[test]
    fn rejects_truncated_data_chunk() {
        let mut bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 16)), (b"data", &[1, 0])]);
        bytes.pop();
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidChunk(_))
        ));
    }

    #[test]
    fn rejects_truncated_chunk_header() {
        let mut bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 16)), (b"data", &[1, 0])]);
        bytes.truncate(12 + 8 + 16 + 3);
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidChunk(_))
        ));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 16)), (b"data", &[1, 0])]);
        bytes[0] = b'X';
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidHeader(_))
        ));
        let mut bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 16)), (b"data", &[1, 0])]);
        bytes[8] = b'X';
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidHeader(_))
        ));
    }

    #[test]
    fn rejects_unsupported_wave_format() {
        let mut fmt = fmt_pcm(1, 8_000, 8);
        fmt[0] = 6;
        let bytes = riff(&[(b"fmt ", &fmt), (b"data", &[0])]);
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::UnsupportedFormat(6))
        ));
    }

    #[test]
    fn pads_odd_data_chunks_to_word_alignment() -> Result<(), Error> {
        let bytes = encode(spec(8, SampleFormat::Int), |writer| {
            for sample in [-1_i8, 0, 1] {
                writer.write_sample(sample)?;
            }
            Ok(())
        })?;
        assert_eq!(bytes.len(), 48);
        assert_eq!(bytes.last(), Some(&0));
        let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(usize::try_from(riff_size).unwrap_or(0) + 8, bytes.len());
        let data_size = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        assert_eq!(data_size, 3);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<i8>, Error> = reader.samples::<i8>().collect();
        assert_eq!(decoded?, vec![-1, 0, 1]);
        Ok(())
    }

    #[test]
    fn i16_writer_flushes_buffered_samples() -> Result<(), Error> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut cursor, spec(16, SampleFormat::Int))?;
            {
                let mut fast = writer.get_i16_writer(4);
                for sample in [-2_i16, -1, 0, 1] {
                    fast.write_sample(sample);
                }
                fast.flush()?;
            }
            writer.finalize()?;
        }
        let mut reader = WavReader::new(Cursor::new(cursor.into_inner()))?;
        let decoded: Result<Vec<i16>, Error> = reader.samples::<i16>().collect();
        assert_eq!(decoded?, vec![-2, -1, 0, 1]);
        Ok(())
    }

    #[test]
    fn rejects_invalid_specs() {
        for spec in [
            WavSpec {
                channels: 0,
                ..spec(16, SampleFormat::Int)
            },
            WavSpec {
                sample_rate: 0,
                ..spec(16, SampleFormat::Int)
            },
            spec(12, SampleFormat::Int),
            spec(16, SampleFormat::Float),
        ] {
            assert!(
                WavWriter::new(Cursor::new(Vec::new()), spec).is_err(),
                "{spec:?}"
            );
        }
    }

    #[test]
    fn range_checks_integer_writes() -> Result<(), Error> {
        let mut cursor = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(&mut cursor, spec(8, SampleFormat::Int))?;
        writer.write_sample(-1_i16)?;
        assert!(matches!(writer.write_sample(300_i16), Err(Error::TooWide)));
        writer.finalize()?;
        Ok(())
    }

    #[test]
    fn rejects_format_mismatches() -> Result<(), Error> {
        let mut cursor = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(&mut cursor, spec(32, SampleFormat::Float))?;
        assert!(matches!(
            writer.write_sample(1_i32),
            Err(Error::InvalidSampleFormat)
        ));
        writer.finalize()?;

        let bytes = encode(spec(16, SampleFormat::Int), |writer| {
            writer.write_sample(1_i16)?;
            Ok(())
        })?;
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        assert!(matches!(
            reader.samples::<f32>().next(),
            Some(Err(Error::InvalidSampleFormat))
        ));
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        assert!(matches!(
            reader.samples::<i8>().next(),
            Some(Err(Error::TooWide))
        ));
        Ok(())
    }

    #[test]
    fn roundtrips_through_a_file() -> Result<(), Error> {
        let path = temp_path("file");
        {
            let mut writer = WavWriter::create(&path, spec(16, SampleFormat::Int))?;
            for sample in [10_i16, -10, 20, -20] {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
        }
        let mut reader = WavReader::open(&path)?;
        let decoded: Result<Vec<i16>, Error> = reader.samples::<i16>().collect();
        let decoded = decoded?;
        std::fs::remove_file(&path)?;
        assert_eq!(decoded, vec![10, -10, 20, -20]);
        Ok(())
    }

    #[test]
    fn writes_extensible_header_for_wide_or_multichannel_streams() -> Result<(), Error> {
        let bytes = encode(spec(24, SampleFormat::Int), |writer| {
            writer.write_sample(1_i32)?;
            Ok(())
        })?;
        assert_eq!(
            u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            40
        );
        assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 0xFFFE);
        assert_eq!(u16::from_le_bytes([bytes[36], bytes[37]]), 22);
        assert_eq!(u16::from_le_bytes([bytes[38], bytes[39]]), 24);
        assert_eq!(
            u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
            1
        );
        assert_eq!(
            u32::from_le_bytes([bytes[64], bytes[65], bytes[66], bytes[67]]),
            3
        );
        // Three data bytes plus the word-alignment pad.
        assert_eq!(bytes.len(), 72);

        let mut multichannel = spec(16, SampleFormat::Int);
        multichannel.channels = 3;
        let bytes = encode(multichannel, |writer| {
            for sample in [1_i16, 2, 3] {
                writer.write_sample(sample)?;
            }
            Ok(())
        })?;
        assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 0xFFFE);
        assert_eq!(
            u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
            7
        );
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<i16>, Error> = reader.samples::<i16>().collect();
        assert_eq!(decoded?, vec![1, 2, 3]);
        Ok(())
    }

    #[test]
    fn reads_valid_bits_from_an_extensible_wider_container() -> Result<(), Error> {
        // 24 valid bits stored in four bytes: only the low 24 bits count.
        let data = [0x00_u8, 0x00, 0x80, 0xFF];
        let fmt = fmt_extensible(1, 8_000, 32, 24, false);
        let bytes = riff(&[(b"fmt ", &fmt), (b"data", &data)]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        assert_eq!(reader.spec().bits_per_sample, 24);
        let decoded: Result<Vec<i32>, Error> = reader.samples::<i32>().collect();
        assert_eq!(decoded?, vec![-8_388_608]);
        Ok(())
    }

    #[test]
    fn reads_24_bit_samples_from_a_32_bit_container() -> Result<(), Error> {
        // Plain PCM: 24 valid bits in four bytes per sample.
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&8_000_u32.to_le_bytes());
        fmt.extend_from_slice(&32_000_u32.to_le_bytes());
        fmt.extend_from_slice(&4_u16.to_le_bytes());
        fmt.extend_from_slice(&24_u16.to_le_bytes());
        let data = [0xFF_u8, 0xFF, 0xFF, 0x00];
        let bytes = riff(&[(b"fmt ", &fmt), (b"data", &data)]);
        let mut reader = WavReader::new(Cursor::new(&bytes))?;
        let decoded: Result<Vec<i32>, Error> = reader.samples::<i32>().collect();
        assert_eq!(decoded?, vec![-1]);
        Ok(())
    }

    #[test]
    fn rejects_a_stream_without_a_data_chunk() {
        let bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 16))]);
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidHeader(_))
        ));
    }

    #[test]
    fn rejects_data_chunks_that_are_not_whole_frames() {
        let bytes = riff(&[
            (b"fmt ", &fmt_pcm(2, 8_000, 16)),
            (b"data", &[1, 0, 2, 0, 3, 0]),
        ]);
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidChunk(_))
        ));
        let bytes = riff(&[(b"fmt ", &fmt_pcm(1, 8_000, 16)), (b"data", &[1, 0, 2])]);
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidChunk(_))
        ));
    }

    #[test]
    fn rejects_block_align_not_divisible_by_channels() {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&2_u16.to_le_bytes());
        fmt.extend_from_slice(&8_000_u32.to_le_bytes());
        fmt.extend_from_slice(&24_000_u32.to_le_bytes());
        fmt.extend_from_slice(&3_u16.to_le_bytes());
        fmt.extend_from_slice(&8_u16.to_le_bytes());
        let bytes = riff(&[(b"fmt ", &fmt), (b"data", &[0, 0, 0, 0])]);
        assert!(matches!(
            WavReader::new(Cursor::new(&bytes)),
            Err(Error::InvalidChunk(reason)) if reason.contains("block align")
        ));
    }

    #[test]
    fn rejects_unfinished_frames_on_finalize() -> Result<(), Error> {
        let mut stereo = spec(16, SampleFormat::Int);
        stereo.channels = 2;
        let mut cursor = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(&mut cursor, stereo)?;
        for sample in [1_i16, 2, 3] {
            writer.write_sample(sample)?;
        }
        assert!(matches!(writer.finalize(), Err(Error::UnfinishedSample)));
        Ok(())
    }
}
