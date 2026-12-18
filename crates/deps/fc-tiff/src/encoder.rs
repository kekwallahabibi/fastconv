//! Classic-TIFF encoding in bounded strips.
//!
//! The file layout is `header | strip bytes | IFD | external tag values`.
//! All values are written little-endian, the directory entries are sorted by
//! tag code, and values longer than the four-byte inline field are placed
//! after the directory.

use std::collections::BTreeMap;
use std::io::{Seek, SeekFrom, Write};
use std::marker::PhantomData;

use crate::Error;
use crate::compress::packbits_encode;
use crate::tags::{ExtraSamples, Predictor, Tag};

/// Compression scheme for the single strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compression {
    /// No compression (code 1).
    Uncompressed,
    /// `PackBits` (code 32773).
    PackBits,
    /// TIFF LZW (code 5).
    Lzw,
    /// zlib DEFLATE (code 8) at the given effort level.
    Deflate(DeflateLevel),
}

impl Compression {
    const fn code(self) -> u16 {
        match self {
            Self::Uncompressed => 1,
            Self::PackBits => 32773,
            Self::Lzw => 5,
            Self::Deflate(_) => 8,
        }
    }
}

/// Effort level for [`Compression::Deflate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeflateLevel {
    /// Fastest effort, matching `fc_deflate::Compression::Fast`.
    Fast,
    /// Balanced effort, matching `fc_deflate::Compression::Default`.
    Balanced,
    /// Best effort, matching `fc_deflate::Compression::Best`.
    Best,
}

/// Per-sample-type constants for the encoder's generic image writer.
pub mod colortype {
    use crate::encoder::SampleBytes;

    /// Sample layout of one pixel type.
    pub trait Colortype {
        /// In-memory sample type (`u8` or `u16` for the built-in types).
        type Native: Copy + SampleBytes;
        /// Samples per pixel.
        const SAMPLES_PER_PIXEL: usize;
        /// Bits per sample.
        const BITS_PER_SAMPLE: u16;
        /// TIFF photometric interpretation code.
        const PHOTOMETRIC: u16;
    }

    /// Grayscale with 8-bit samples (photometric 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Gray8;
    /// Grayscale with 16-bit samples (photometric 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Gray16;
    /// RGB with 8-bit samples (photometric 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RGB8;
    /// RGB with 16-bit samples (photometric 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RGB16;
    /// RGBA with 8-bit samples (photometric 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RGBA8;
    /// RGBA with 16-bit samples (photometric 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RGBA16;

    impl Colortype for Gray8 {
        type Native = u8;
        const SAMPLES_PER_PIXEL: usize = 1;
        const BITS_PER_SAMPLE: u16 = 8;
        const PHOTOMETRIC: u16 = 1;
    }

    impl Colortype for Gray16 {
        type Native = u16;
        const SAMPLES_PER_PIXEL: usize = 1;
        const BITS_PER_SAMPLE: u16 = 16;
        const PHOTOMETRIC: u16 = 1;
    }

    impl Colortype for RGB8 {
        type Native = u8;
        const SAMPLES_PER_PIXEL: usize = 3;
        const BITS_PER_SAMPLE: u16 = 8;
        const PHOTOMETRIC: u16 = 2;
    }

    impl Colortype for RGB16 {
        type Native = u16;
        const SAMPLES_PER_PIXEL: usize = 3;
        const BITS_PER_SAMPLE: u16 = 16;
        const PHOTOMETRIC: u16 = 2;
    }

    impl Colortype for RGBA8 {
        type Native = u8;
        const SAMPLES_PER_PIXEL: usize = 4;
        const BITS_PER_SAMPLE: u16 = 8;
        const PHOTOMETRIC: u16 = 2;
    }

    impl Colortype for RGBA16 {
        type Native = u16;
        const SAMPLES_PER_PIXEL: usize = 4;
        const BITS_PER_SAMPLE: u16 = 16;
        const PHOTOMETRIC: u16 = 2;
    }
}

/// Conversion from a native sample to little-endian bytes.
#[doc(hidden)]
pub trait SampleBytes: Copy {
    /// Appends the little-endian encoding of this sample.
    fn encode_le(self, out: &mut Vec<u8>);
}

impl SampleBytes for u8 {
    fn encode_le(self, out: &mut Vec<u8>) {
        out.push(self);
    }
}

impl SampleBytes for u16 {
    fn encode_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

/// Encoder strip target: keeps raw and compressed strip buffers bounded
/// instead of materializing the whole image a second time.
const TARGET_STRIP_BYTES: usize = 1 << 20;

/// Encoder for a single classic-TIFF image split into bounded strips.
#[derive(Debug)]
pub struct TiffEncoder<W: Write + Seek> {
    writer: W,
    start: u64,
    compression: Compression,
    predictor: Predictor,
    custom_tags: Vec<(Tag, Vec<u16>)>,
    wrote_image: bool,
}

/// Pending image writer returned by [`TiffEncoder::new_image`].
#[derive(Debug)]
pub struct SequentialImageEncoder<'a, W: Write + Seek, C: colortype::Colortype> {
    encoder: &'a mut TiffEncoder<W>,
    width: u32,
    height: u32,
    marker: PhantomData<C>,
}

impl<W: Write + Seek> TiffEncoder<W> {
    /// Creates an encoder and writes the classic little-endian header.
    ///
    /// The first-directory offset in the header is patched when the image is
    /// written; the writer ends positioned at the end of the file.
    ///
    /// # Errors
    /// Returns an error when the writer cannot report its position or accept
    /// the header.
    pub fn new(mut writer: W) -> Result<Self, Error> {
        let start = writer.stream_position()?;
        writer.write_all(b"II")?;
        writer.write_all(&42_u16.to_le_bytes())?;
        writer.write_all(&0_u32.to_le_bytes())?;
        Ok(Self {
            writer,
            start,
            compression: Compression::Uncompressed,
            predictor: Predictor::None,
            custom_tags: Vec::new(),
            wrote_image: false,
        })
    }

    /// Sets the strip compression.
    #[must_use]
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Sets the predictor tag and matching sample transform.
    #[must_use]
    pub fn with_predictor(mut self, predictor: Predictor) -> Self {
        self.predictor = predictor;
        self
    }

    /// Queues a `SHORT` custom tag for the pending (or next) image.
    ///
    /// # Errors
    /// Returns an error when the value list is empty or an image was already
    /// written.
    pub fn write_tag(&mut self, tag: Tag, value: &[u16]) -> Result<(), Error> {
        if self.wrote_image {
            return Err(Error::invalid("TIFF image already written"));
        }
        if value.is_empty() {
            return Err(Error::invalid("TIFF custom tag value is empty"));
        }
        if matches!(
            tag,
            Tag::ImageWidth
                | Tag::ImageLength
                | Tag::BitsPerSample
                | Tag::Compression
                | Tag::PhotometricInterpretation
                | Tag::StripOffsets
                | Tag::SamplesPerPixel
                | Tag::RowsPerStrip
                | Tag::StripByteCounts
                | Tag::PlanarConfiguration
                | Tag::Predictor
                | Tag::TileWidth
                | Tag::TileLength
                | Tag::TileOffsets
                | Tag::TileByteCounts
                | Tag::SampleFormat
                | Tag::FillOrder
        ) {
            return Err(Error::invalid(
                "TIFF custom tag would overwrite a managed tag",
            ));
        }
        self.custom_tags.push((tag, value.to_vec()));
        Ok(())
    }

    /// Writes one complete image.
    ///
    /// # Errors
    /// Returns an error for zero dimensions, a wrong sample count, an
    /// unsupported predictor, or any underlying I/O failure. Only one image
    /// may be written per encoder.
    pub fn write_image<C: colortype::Colortype>(
        &mut self,
        width: u32,
        height: u32,
        samples: &[C::Native],
    ) -> Result<(), Error> {
        let image = self.new_image::<C>(width, height)?;
        image.write_data(samples)
    }

    /// Starts the single image, optionally adding custom tags before data.
    ///
    /// # Errors
    /// Returns an error for zero dimensions or when an image was already
    /// written.
    pub fn new_image<C: colortype::Colortype>(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<SequentialImageEncoder<'_, W, C>, Error> {
        if self.wrote_image {
            return Err(Error::invalid("TIFF image already written"));
        }
        if width == 0 || height == 0 {
            return Err(Error::invalid("TIFF image dimensions are zero"));
        }
        Ok(SequentialImageEncoder {
            encoder: self,
            width,
            height,
            marker: PhantomData,
        })
    }

    fn write_one<C: colortype::Colortype>(
        &mut self,
        width: u32,
        height: u32,
        samples: &[C::Native],
    ) -> Result<(), Error> {
        if self.wrote_image {
            return Err(Error::invalid("TIFF image already written"));
        }
        self.wrote_image = true;
        if width == 0 || height == 0 {
            return Err(Error::invalid("TIFF image dimensions are zero"));
        }
        if self.predictor == Predictor::FloatingPoint {
            return Err(Error::UnsupportedPredictor(self.predictor.to_u16()));
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(C::SAMPLES_PER_PIXEL))
            .ok_or(Error::LimitExceeded)?;
        if samples.len() != expected {
            return Err(Error::invalid(
                "TIFF sample count does not match dimensions",
            ));
        }
        let width_usize = usize::try_from(width).map_err(|_| Error::LimitExceeded)?;
        let height_usize = usize::try_from(height).map_err(|_| Error::LimitExceeded)?;
        let row_samples = width_usize
            .checked_mul(C::SAMPLES_PER_PIXEL)
            .ok_or(Error::LimitExceeded)?;
        let row_bytes = row_samples
            .checked_mul(sample_bytes::<C>())
            .ok_or(Error::LimitExceeded)?;
        if row_bytes == 0 {
            return Err(Error::LimitExceeded);
        }
        let rows_per_strip = (TARGET_STRIP_BYTES / row_bytes).max(1).min(height_usize);
        let rows_per_strip_u32 = u32::try_from(rows_per_strip).map_err(|_| Error::LimitExceeded)?;
        let mut strip_offsets = Vec::new();
        let mut strip_counts = Vec::new();
        let mut row = 0_usize;
        while row < height_usize {
            let rows = rows_per_strip.min(height_usize - row);
            let first = row.checked_mul(row_samples).ok_or(Error::LimitExceeded)?;
            let strip_samples = rows.checked_mul(row_samples).ok_or(Error::LimitExceeded)?;
            let end = first
                .checked_add(strip_samples)
                .ok_or(Error::LimitExceeded)?;
            let strip = samples
                .get(first..end)
                .ok_or_else(|| Error::invalid("TIFF sample count does not match dimensions"))?;
            let mut data = Vec::with_capacity(strip_samples.saturating_mul(sample_bytes::<C>()));
            for sample in strip {
                sample.encode_le(&mut data);
            }
            if self.predictor == Predictor::Horizontal {
                apply_horizontal_predictor::<C>(&mut data, width_usize);
            }
            let compressed = compress_block(self.compression, data, row_bytes)?;
            let strip_position = self.writer.stream_position()?;
            let strip_offset = strip_position
                .checked_sub(self.start)
                .ok_or(Error::LimitExceeded)?;
            // The classic directory can only address 32-bit file offsets;
            // check before the strip bytes go out so no partial strip is
            // produced for a file that could never be described.
            let strip_end = strip_offset
                .checked_add(u64::try_from(compressed.len()).unwrap_or(u64::MAX))
                .ok_or(Error::LimitExceeded)?;
            if strip_offset > u64::from(u32::MAX) || strip_end > u64::from(u32::MAX) {
                return Err(Error::LimitExceeded);
            }
            self.writer.write_all(&compressed)?;
            strip_offsets.push(u32::try_from(strip_offset).map_err(|_| Error::LimitExceeded)?);
            strip_counts.push(u32::try_from(compressed.len()).map_err(|_| Error::LimitExceeded)?);
            row += rows;
        }
        let entries = build_entries::<C>(
            width,
            height,
            &StripDirectory {
                rows_per_strip: rows_per_strip_u32,
                offsets: strip_offsets,
                counts: strip_counts,
            },
            self.compression,
            self.predictor,
            &self.custom_tags,
        )?;
        self.write_directory_and_patch(&entries)
    }

    fn write_directory_and_patch(
        &mut self,
        entries: &BTreeMap<u16, DirectoryEntry>,
    ) -> Result<(), Error> {
        if entries.len() > usize::from(u16::MAX) {
            return Err(Error::LimitExceeded);
        }
        let mut ifd_offset = self
            .writer
            .stream_position()?
            .checked_sub(self.start)
            .ok_or(Error::LimitExceeded)?;
        if ifd_offset % 2 == 1 {
            self.writer.write_all(&[0])?;
            ifd_offset = ifd_offset.checked_add(1).ok_or(Error::LimitExceeded)?;
        }
        if ifd_offset > u64::from(u32::MAX) {
            return Err(Error::LimitExceeded);
        }
        let ifd_offset_u32 = u32::try_from(ifd_offset).map_err(|_| Error::LimitExceeded)?;
        write_directory(&mut self.writer, entries, ifd_offset)?;
        self.writer.seek(SeekFrom::Start(self.start + 4))?;
        self.writer.write_all(&ifd_offset_u32.to_le_bytes())?;
        self.writer.seek(SeekFrom::End(0))?;
        self.writer.flush()?;
        Ok(())
    }
}

impl<W: Write + Seek, C: colortype::Colortype> SequentialImageEncoder<'_, W, C> {
    /// Returns the underlying encoder, e.g. to queue custom tags.
    pub fn encoder(&mut self) -> &mut TiffEncoder<W> {
        self.encoder
    }

    /// Writes the image samples and finishes the file.
    ///
    /// # Errors
    /// Returns an error for a wrong sample count or any underlying failure.
    pub fn write_data(self, samples: &[C::Native]) -> Result<(), Error> {
        let width = self.width;
        let height = self.height;
        self.encoder.write_one::<C>(width, height, samples)
    }
}

#[derive(Debug, Clone)]
struct DirectoryEntry {
    field_type: u16,
    count: u32,
    value: Vec<u8>,
}

#[derive(Debug)]
struct StripDirectory {
    rows_per_strip: u32,
    offsets: Vec<u32>,
    counts: Vec<u32>,
}

fn sample_bytes<C: colortype::Colortype>() -> usize {
    usize::from(C::BITS_PER_SAMPLE.div_ceil(8))
}

fn build_entries<C: colortype::Colortype>(
    width: u32,
    height: u32,
    strips: &StripDirectory,
    compression: Compression,
    predictor: Predictor,
    custom_tags: &[(Tag, Vec<u16>)],
) -> Result<BTreeMap<u16, DirectoryEntry>, Error> {
    let mut entries: BTreeMap<u16, DirectoryEntry> = BTreeMap::new();
    let insert_long = |entries: &mut BTreeMap<u16, DirectoryEntry>, tag: Tag, value: u32| {
        entries.insert(
            tag.code(),
            DirectoryEntry {
                field_type: 4,
                count: 1,
                value: value.to_le_bytes().to_vec(),
            },
        );
    };
    let insert_short = |entries: &mut BTreeMap<u16, DirectoryEntry>, tag: Tag, value: u16| {
        entries.insert(
            tag.code(),
            DirectoryEntry {
                field_type: 3,
                count: 1,
                value: value.to_le_bytes().to_vec(),
            },
        );
    };
    let insert_long_values = |entries: &mut BTreeMap<u16, DirectoryEntry>,
                              tag: Tag,
                              values: &[u32]|
     -> Result<(), Error> {
        let mut value = Vec::with_capacity(values.len().saturating_mul(4));
        for item in values {
            value.extend_from_slice(&item.to_le_bytes());
        }
        entries.insert(
            tag.code(),
            DirectoryEntry {
                field_type: 4,
                count: u32::try_from(values.len()).map_err(|_| Error::LimitExceeded)?,
                value,
            },
        );
        Ok(())
    };
    insert_long(&mut entries, Tag::ImageWidth, width);
    insert_long(&mut entries, Tag::ImageLength, height);
    let bits_value: Vec<u8> = (0..C::SAMPLES_PER_PIXEL)
        .flat_map(|_| C::BITS_PER_SAMPLE.to_le_bytes())
        .collect();
    entries.insert(
        Tag::BitsPerSample.code(),
        DirectoryEntry {
            field_type: 3,
            count: u32::try_from(C::SAMPLES_PER_PIXEL).unwrap_or(u32::MAX),
            value: bits_value,
        },
    );
    insert_short(&mut entries, Tag::Compression, compression.code());
    insert_short(&mut entries, Tag::PhotometricInterpretation, C::PHOTOMETRIC);
    insert_long_values(&mut entries, Tag::StripOffsets, &strips.offsets)?;
    insert_short(
        &mut entries,
        Tag::SamplesPerPixel,
        u16::try_from(C::SAMPLES_PER_PIXEL).map_err(|_| Error::LimitExceeded)?,
    );
    insert_long(&mut entries, Tag::RowsPerStrip, strips.rows_per_strip);
    insert_long_values(&mut entries, Tag::StripByteCounts, &strips.counts)?;
    insert_short(&mut entries, Tag::PlanarConfiguration, 1);
    insert_short(&mut entries, Tag::Predictor, predictor.to_u16());
    for (tag, values) in custom_tags {
        let count = u32::try_from(values.len()).map_err(|_| Error::LimitExceeded)?;
        let mut value = Vec::with_capacity(values.len().saturating_mul(2));
        for item in values {
            value.extend_from_slice(&item.to_le_bytes());
        }
        entries.insert(
            tag.code(),
            DirectoryEntry {
                field_type: 3,
                count,
                value,
            },
        );
    }
    if C::SAMPLES_PER_PIXEL == 4 && !entries.contains_key(&Tag::ExtraSamples.code()) {
        insert_short(
            &mut entries,
            Tag::ExtraSamples,
            ExtraSamples::UnassociatedAlpha.to_u16(),
        );
    }
    Ok(entries)
}

fn write_directory<W: Write>(
    writer: &mut W,
    entries: &BTreeMap<u16, DirectoryEntry>,
    ifd_offset: u64,
) -> Result<(), Error> {
    let count = u16::try_from(entries.len()).map_err(|_| Error::LimitExceeded)?;
    writer.write_all(&count.to_le_bytes())?;
    let entries_bytes = u64::from(count)
        .checked_mul(12)
        .ok_or(Error::LimitExceeded)?;
    let external_start = ifd_offset
        .checked_add(2)
        .and_then(|value| value.checked_add(entries_bytes))
        .and_then(|value| value.checked_add(4))
        .ok_or(Error::LimitExceeded)?;
    let mut external_offset = external_start;
    let mut externals: Vec<&[u8]> = Vec::new();
    for (code, entry) in entries {
        writer.write_all(&code.to_le_bytes())?;
        writer.write_all(&entry.field_type.to_le_bytes())?;
        writer.write_all(&entry.count.to_le_bytes())?;
        if entry.value.len() <= 4 {
            let mut field = [0_u8; 4];
            field[..entry.value.len()].copy_from_slice(&entry.value);
            writer.write_all(&field)?;
        } else {
            let value_len = u64::try_from(entry.value.len()).unwrap_or(u64::MAX);
            let external_end = external_offset
                .checked_add(value_len)
                .ok_or(Error::LimitExceeded)?;
            if external_end > u64::from(u32::MAX) {
                return Err(Error::LimitExceeded);
            }
            let offset = u32::try_from(external_offset).map_err(|_| Error::LimitExceeded)?;
            writer.write_all(&offset.to_le_bytes())?;
            externals.push(&entry.value);
            external_offset = external_end;
        }
    }
    writer.write_all(&0_u32.to_le_bytes())?;
    for value in externals {
        writer.write_all(value)?;
    }
    Ok(())
}

fn compress_block(
    compression: Compression,
    data: Vec<u8>,
    row_bytes: usize,
) -> Result<Vec<u8>, Error> {
    let compressed = match compression {
        Compression::Uncompressed => data,
        Compression::PackBits => {
            let mut packed = Vec::new();
            for row in data.chunks(row_bytes) {
                packed.extend_from_slice(&packbits_encode(row));
            }
            packed
        }
        Compression::Lzw => fc_lzw::encode(&data, 8, fc_lzw::Flavor::Tiff)?,
        Compression::Deflate(level) => {
            let level = match level {
                DeflateLevel::Fast => fc_deflate::Compression::Fast,
                DeflateLevel::Balanced => fc_deflate::Compression::Default,
                DeflateLevel::Best => fc_deflate::Compression::Best,
            };
            fc_deflate::zlib_compress(&data, level)?
        }
    };
    Ok(compressed)
}

fn apply_horizontal_predictor<C: colortype::Colortype>(data: &mut [u8], width: usize) {
    let spp = C::SAMPLES_PER_PIXEL;
    if C::BITS_PER_SAMPLE == 8 {
        predictor_bytes(data, width * spp, spp);
    } else if C::BITS_PER_SAMPLE == 16 {
        predictor_u16_le(data, width * spp, spp);
    }
}

fn predictor_bytes(data: &mut [u8], samples_per_row: usize, stride: usize) {
    if samples_per_row == 0 || stride == 0 {
        return;
    }
    for row in data.chunks_mut(samples_per_row) {
        for index in (stride..row.len()).rev() {
            row[index] = row[index].wrapping_sub(row[index - stride]);
        }
    }
}

fn predictor_u16_le(data: &mut [u8], samples_per_row: usize, stride: usize) {
    if samples_per_row == 0 || stride == 0 {
        return;
    }
    let row_bytes = samples_per_row.saturating_mul(2);
    for row in data.chunks_mut(row_bytes) {
        let mut values: Vec<u16> = row
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| u16::from_le_bytes(*chunk))
            .collect();
        for index in (stride..values.len()).rev() {
            values[index] = values[index].wrapping_sub(values[index - stride]);
        }
        for (dst, value) in row.as_chunks_mut::<2>().0.iter_mut().zip(values.iter()) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
}
