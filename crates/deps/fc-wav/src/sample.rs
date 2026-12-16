use std::io::Write;

use crate::{Error, SampleFormat, WavSpec};

/// One sample type that can be read from or written to a WAV stream.
///
/// Implemented for `i8`, `i16`, `i32` and `f32`.
/// Integer reads sign-extend to the requested width; a type narrower than the
/// stream's samples, or of the other format, is rejected.
pub trait Sample: Copy {
    /// Decodes one sample of `spec` from its little-endian bytes.
    ///
    /// `bytes` holds one whole container: `block_align / channels` bytes, which
    /// may be wider than `spec.bits_per_sample / 8`.
    ///
    /// # Errors
    /// Fails when this type is narrower than the stream's samples or does not
    /// match their format.
    fn from_bytes(bytes: &[u8], spec: WavSpec) -> Result<Self, Error>;

    /// Encodes one sample for `spec`, writing exactly its bytes to `writer`.
    ///
    /// # Errors
    /// Fails when this type does not match the stream's format, when the value
    /// does not fit the stream's bit depth, or when `writer` fails.
    fn write_to<W: Write>(self, writer: &mut W, spec: WavSpec) -> Result<(), Error>;
}

/// Decodes an integer sample from `bytes` (the container) down to `bits` valid
/// bits, sign-extending to `i32`.
fn decode_int(bytes: &[u8], bits: u16) -> Result<i32, Error> {
    match (bytes.len(), bits) {
        // 8-bit PCM is unsigned on disk with a 128 bias.
        (1, 8) => Ok(i32::from((bytes[0] ^ 0x80).cast_signed())),
        (2, 16) => Ok(i32::from(i16::from_le_bytes([bytes[0], bytes[1]]))),
        (3, 24) => Ok(sign_extend_24(
            u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16),
        )),
        (4, 24) => Ok(sign_extend_24(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ]))),
        (4, 32) => Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        (n, _) if n > 4 => Err(Error::TooWide),
        _ => Err(Error::UnsupportedBits(bits)),
    }
}

fn sign_extend_24(raw: u32) -> i32 {
    let shifted = raw.cast_signed() << 8;
    shifted >> 8
}

fn write_int<W: Write>(writer: &mut W, value: i64, bits: u16) -> Result<(), Error> {
    let half = match bits {
        8 => 128_i64,
        16 => 32_768,
        24 => 8_388_608,
        32 => 2_147_483_648,
        other => return Err(Error::UnsupportedBits(other)),
    };
    if value < -half || value >= half {
        return Err(Error::TooWide);
    }
    if bits == 8 {
        // 8-bit PCM is stored unsigned with a 128 bias.
        let signed = i8::try_from(value).map_err(|_| Error::TooWide)?;
        writer.write_all(&[signed.cast_unsigned() ^ 0x80])?;
        return Ok(());
    }
    let bytes = value.to_le_bytes();
    writer.write_all(&bytes[..usize::from(bits / 8)])?;
    Ok(())
}

impl Sample for i8 {
    fn from_bytes(bytes: &[u8], spec: WavSpec) -> Result<Self, Error> {
        match spec.sample_format {
            SampleFormat::Int => match (bytes.len(), spec.bits_per_sample) {
                (1, 8) => i8::try_from(decode_int(bytes, 8)?).map_err(|_| Error::TooWide),
                (n, _) if n > 1 => Err(Error::TooWide),
                _ => Err(Error::UnsupportedBits(spec.bits_per_sample)),
            },
            SampleFormat::Float => Err(Error::InvalidSampleFormat),
        }
    }

    fn write_to<W: Write>(self, writer: &mut W, spec: WavSpec) -> Result<(), Error> {
        match spec.sample_format {
            SampleFormat::Int => write_int(writer, i64::from(self), spec.bits_per_sample),
            SampleFormat::Float => Err(Error::InvalidSampleFormat),
        }
    }
}

impl Sample for i16 {
    fn from_bytes(bytes: &[u8], spec: WavSpec) -> Result<Self, Error> {
        match spec.sample_format {
            SampleFormat::Int => match (bytes.len(), spec.bits_per_sample) {
                (1, 8) | (2, 16) => i16::try_from(decode_int(bytes, spec.bits_per_sample)?)
                    .map_err(|_| Error::TooWide),
                (n, _) if n > 2 => Err(Error::TooWide),
                _ => Err(Error::UnsupportedBits(spec.bits_per_sample)),
            },
            SampleFormat::Float => Err(Error::InvalidSampleFormat),
        }
    }

    fn write_to<W: Write>(self, writer: &mut W, spec: WavSpec) -> Result<(), Error> {
        match spec.sample_format {
            SampleFormat::Int => write_int(writer, i64::from(self), spec.bits_per_sample),
            SampleFormat::Float => Err(Error::InvalidSampleFormat),
        }
    }
}

impl Sample for i32 {
    fn from_bytes(bytes: &[u8], spec: WavSpec) -> Result<Self, Error> {
        match spec.sample_format {
            SampleFormat::Int => decode_int(bytes, spec.bits_per_sample),
            SampleFormat::Float => Err(Error::InvalidSampleFormat),
        }
    }

    fn write_to<W: Write>(self, writer: &mut W, spec: WavSpec) -> Result<(), Error> {
        match spec.sample_format {
            SampleFormat::Int => write_int(writer, i64::from(self), spec.bits_per_sample),
            SampleFormat::Float => Err(Error::InvalidSampleFormat),
        }
    }
}

impl Sample for f32 {
    fn from_bytes(bytes: &[u8], spec: WavSpec) -> Result<Self, Error> {
        match spec.sample_format {
            SampleFormat::Float => match (bytes.len(), spec.bits_per_sample) {
                (4, 32) => Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                (n, _) if n > 4 => Err(Error::TooWide),
                _ => Err(Error::UnsupportedBits(spec.bits_per_sample)),
            },
            SampleFormat::Int => Err(Error::InvalidSampleFormat),
        }
    }

    fn write_to<W: Write>(self, writer: &mut W, spec: WavSpec) -> Result<(), Error> {
        match spec.sample_format {
            SampleFormat::Float => writer.write_all(&self.to_le_bytes()).map_err(Error::from),
            SampleFormat::Int => Err(Error::InvalidSampleFormat),
        }
    }
}
