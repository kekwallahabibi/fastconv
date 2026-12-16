use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::{Error, Sample, SampleFormat, WavSpec};

const RIFF_SIZE_OFFSET: u64 = 4;
/// Offset of the `data` chunk size for a 16-byte `fmt ` chunk.
const PCM_DATA_SIZE_OFFSET: u64 = 40;
/// Offset of the `data` chunk size for a 40-byte `WAVE_FORMAT_EXTENSIBLE` chunk.
const EXTENSIBLE_DATA_SIZE_OFFSET: u64 = 64;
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
/// Upper bound for the `i16` staging buffer, so a bogus hint cannot request an
/// unbounded allocation.
const MAX_I16_BUFFER: usize = 1 << 21;

/// WAV writer over a seekable output.
pub struct WavWriter<W> {
    writer: W,
    spec: WavSpec,
    bytes_written: u64,
    data_size_offset: u64,
    /// Recycled byte buffer for [`WavWriter::get_i16_writer`].
    i16_scratch: Vec<u8>,
    deferred_error: Option<Error>,
}

impl WavWriter<BufWriter<File>> {
    /// Creates a WAV file and writes its header.
    ///
    /// # Errors
    /// Fails when the file cannot be created or `spec` is invalid.
    pub fn create(path: impl AsRef<Path>, spec: WavSpec) -> Result<Self, Error> {
        let file = File::create(path)?;
        Self::new(BufWriter::new(file), spec)
    }
}

impl<W: Write + Seek> WavWriter<W> {
    /// Writes a WAV header to `writer` and returns a writer positioned after it.
    ///
    /// The header is `WAVE_FORMAT_EXTENSIBLE` when the stream has more than two
    /// channels or more than 16 bits per sample, and a plain
    /// `PCMWAVEFORMAT`/`WAVEFORMATEX`-less 16-byte `fmt ` chunk otherwise.
    ///
    /// # Errors
    /// Fails when the header cannot be written or `spec` is invalid.
    pub fn new(mut writer: W, spec: WavSpec) -> Result<Self, Error> {
        spec.validate()?;
        let (header, data_size_offset) = header_bytes(spec)?;
        writer.write_all(&header)?;
        let bytes_written = u64::try_from(header.len()).map_err(|_| Error::TooLarge)?;
        Ok(Self {
            writer,
            spec,
            bytes_written,
            data_size_offset,
            i16_scratch: Vec::new(),
            deferred_error: None,
        })
    }

    /// Writes one sample in the stream's format.
    ///
    /// # Errors
    /// Fails when a buffered write failed earlier, the sample type does not
    /// match the stream format, or the value does not fit the bit depth.
    pub fn write_sample<S: Sample>(&mut self, sample: S) -> Result<(), Error> {
        if let Some(err) = self.deferred_error.take() {
            return Err(err);
        }
        sample.write_to(&mut self.writer, self.spec)?;
        self.bytes_written = self
            .bytes_written
            .checked_add(u64::from(self.spec.bits_per_sample / 8))
            .ok_or(Error::TooLarge)?;
        Ok(())
    }

    /// Returns a buffered writer for a run of `i16` samples.
    ///
    /// The hint sizes the buffer; it is clamped so a bogus hint cannot request
    /// an unbounded allocation. The buffer is recycled across calls. Errors from
    /// the buffered writes surface from [`I16Writer::flush`] or the next
    /// [`WavWriter`] call.
    pub fn get_i16_writer(&mut self, sample_count_hint: u32) -> I16Writer<'_, W> {
        let wanted = usize::try_from(sample_count_hint)
            .unwrap_or(usize::MAX)
            .saturating_mul(2)
            .min(MAX_I16_BUFFER);
        let mut bytes = std::mem::take(&mut self.i16_scratch);
        bytes.clear();
        if bytes.capacity() < wanted {
            bytes.reserve(wanted - bytes.capacity());
        }
        I16Writer {
            writer: self,
            bytes,
        }
    }

    /// Patches the RIFF and `data` sizes, pads an odd `data` chunk, and returns
    /// the underlying writer.
    ///
    /// # Errors
    /// Fails when a buffered write failed earlier, the sample count is not a
    /// whole number of interleaved frames, or the sizes do not fit the 32-bit
    /// RIFF fields.
    pub fn finalize(mut self) -> Result<W, Error> {
        if let Some(err) = self.deferred_error.take() {
            return Err(err);
        }
        let header_bytes = self.data_size_offset + 4;
        let data_bytes = self
            .bytes_written
            .checked_sub(header_bytes)
            .ok_or(Error::TooLarge)?;
        let samples = data_bytes / u64::from(self.spec.bits_per_sample / 8);
        if samples % u64::from(self.spec.channels) != 0 {
            return Err(Error::UnfinishedSample);
        }
        if data_bytes % 2 == 1 {
            self.writer.write_all(&[0])?;
            self.bytes_written += 1;
        }
        let riff_size = u32::try_from(self.bytes_written - 8).map_err(|_| Error::TooLarge)?;
        let data_size = u32::try_from(data_bytes).map_err(|_| Error::TooLarge)?;
        self.writer.seek(SeekFrom::Start(RIFF_SIZE_OFFSET))?;
        self.writer.write_all(&riff_size.to_le_bytes())?;
        self.writer.seek(SeekFrom::Start(self.data_size_offset))?;
        self.writer.write_all(&data_size.to_le_bytes())?;
        self.writer.seek(SeekFrom::Start(self.bytes_written))?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

/// Buffered writer for a run of `i16` samples.
pub struct I16Writer<'a, W: Write + Seek> {
    writer: &'a mut WavWriter<W>,
    bytes: Vec<u8>,
}

impl<W: Write + Seek> I16Writer<'_, W> {
    /// Buffers one sample; write errors surface from [`Self::flush`].
    pub fn write_sample(&mut self, sample: i16) {
        self.bytes.extend_from_slice(&sample.to_le_bytes());
    }

    /// Writes every buffered sample.
    ///
    /// # Errors
    /// Fails when the samples cannot be written to the stream.
    pub fn flush(&mut self) -> Result<(), Error> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        if let Some(err) = self.writer.deferred_error.take() {
            self.bytes.clear();
            return Err(err);
        }
        match self.write_buffered() {
            Ok(()) => Ok(()),
            Err(err) => {
                self.bytes.clear();
                Err(err)
            }
        }
    }

    fn write_buffered(&mut self) -> Result<(), Error> {
        let spec = self.writer.spec;
        if spec.sample_format == SampleFormat::Int && spec.bits_per_sample == 16 {
            // One block write for a whole 16-bit chunk: no per-sample dispatch.
            let written = u64::try_from(self.bytes.len()).map_err(|_| Error::TooLarge)?;
            self.writer.writer.write_all(&self.bytes)?;
            self.writer.bytes_written = self
                .writer
                .bytes_written
                .checked_add(written)
                .ok_or(Error::TooLarge)?;
            self.bytes.clear();
            return Ok(());
        }
        // Other layouts keep the exact per-sample conversion and range checks.
        let Self { writer, bytes } = self;
        let mut consumed = 0;
        while consumed + 2 <= bytes.len() {
            let sample = i16::from_le_bytes([bytes[consumed], bytes[consumed + 1]]);
            writer.write_sample(sample)?;
            consumed += 2;
        }
        bytes.drain(..consumed);
        Ok(())
    }
}

impl<W: Write + Seek> Drop for I16Writer<'_, W> {
    fn drop(&mut self) {
        if let Err(err) = self.flush() {
            // `Drop` cannot report errors; the next writer call surfaces this.
            if self.writer.deferred_error.is_none() {
                self.writer.deferred_error = Some(err);
            }
        }
        self.writer.i16_scratch = std::mem::take(&mut self.bytes);
    }
}

/// Builds the RIFF header and returns it with the offset of the `data` size.
fn header_bytes(spec: WavSpec) -> Result<(Vec<u8>, u64), Error> {
    let bytes_per_sample = spec.bytes_per_sample();
    let block_align = u16::try_from(u32::from(spec.channels) * u32::from(bytes_per_sample))
        .map_err(|_| Error::TooLarge)?;
    let byte_rate = u32::try_from(u64::from(spec.sample_rate) * u64::from(block_align))
        .map_err(|_| Error::TooLarge)?;
    // A plain PCMWAVEFORMAT is only valid for at most two channels and at most
    // 16 bits per sample; everything else needs WAVEFORMATEXTENSIBLE.
    let extensible = spec.channels > 2 || spec.bits_per_sample > 16;
    let mut header = Vec::with_capacity(if extensible { 68 } else { 44 });
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    let data_size_offset = if extensible {
        header.extend_from_slice(&40_u32.to_le_bytes());
        header.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        push_waveformat(&mut header, spec, byte_rate, block_align);
        // The bits field is the container size; valid bits carry the real depth.
        header.extend_from_slice(&(bytes_per_sample * 8).to_le_bytes());
        header.extend_from_slice(&22_u16.to_le_bytes());
        header.extend_from_slice(&spec.bits_per_sample.to_le_bytes());
        header.extend_from_slice(&channel_mask(spec.channels).to_le_bytes());
        let subformat = match spec.sample_format {
            SampleFormat::Int => SUBTYPE_PCM,
            SampleFormat::Float => SUBTYPE_IEEE_FLOAT,
        };
        header.extend_from_slice(&subformat);
        EXTENSIBLE_DATA_SIZE_OFFSET
    } else {
        header.extend_from_slice(&16_u32.to_le_bytes());
        let format_tag = match spec.sample_format {
            SampleFormat::Int => WAVE_FORMAT_PCM,
            SampleFormat::Float => WAVE_FORMAT_IEEE_FLOAT,
        };
        header.extend_from_slice(&format_tag.to_le_bytes());
        push_waveformat(&mut header, spec, byte_rate, block_align);
        header.extend_from_slice(&spec.bits_per_sample.to_le_bytes());
        PCM_DATA_SIZE_OFFSET
    };
    header.extend_from_slice(b"data");
    header.extend_from_slice(&0_u32.to_le_bytes());
    Ok((header, data_size_offset))
}

/// Writes the fields shared by `WAVEFORMAT` and its extended variants.
fn push_waveformat(header: &mut Vec<u8>, spec: WavSpec, byte_rate: u32, block_align: u16) {
    header.extend_from_slice(&spec.channels.to_le_bytes());
    header.extend_from_slice(&spec.sample_rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&block_align.to_le_bytes());
}

/// Default speaker assignment: one bit per channel, clamped to the 18 bits
/// reserved by the specification.
fn channel_mask(channels: u16) -> u32 {
    (0..u32::from(channels.min(18))).fold(0, |mask, bit| mask | (1 << bit))
}
