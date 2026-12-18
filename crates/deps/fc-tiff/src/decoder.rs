//! TIFF decoding: header, first IFD, strips/tiles, predictors, sample types.

use std::io::{Read, Seek, SeekFrom};
use std::num::NonZeroUsize;

use crate::ifd::{ByteOrder, IfdEntry, field_type_size, parse_ifd, read_u16, read_u32, read_u64};
use crate::{ColorType, Error, MAX_DECODED_BYTES, Tag};

/// Sample representation of a decoded image buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecodingSampleType {
    /// Unsigned 8-bit samples.
    U8,
    /// Unsigned 16-bit samples.
    U16,
    /// Signed 8-bit samples.
    I8,
    /// Signed 16-bit samples.
    I16,
    /// 32-bit floating-point samples.
    F32,
}

/// Decoded samples produced by [`Decoder::read_image`].
#[derive(Debug, Clone, PartialEq)]
pub enum DecodingResult {
    /// Unsigned 8-bit samples, chunky. Sub-byte images stay packed MSB-first.
    U8(Vec<u8>),
    /// Unsigned 16-bit samples, chunky, in host byte order values.
    U16(Vec<u16>),
    /// Signed 8-bit samples, chunky.
    I8(Vec<i8>),
    /// Signed 16-bit samples, chunky.
    I16(Vec<i16>),
    /// 32-bit floating-point samples, chunky.
    F32(Vec<f32>),
}

/// Layout of the buffer [`Decoder::read_image`] produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageBufferLayout {
    /// Total buffer length in bytes.
    pub complete_len: usize,
    /// Always `1`: [`Decoder::read_image`] returns chunky samples even for
    /// planar input.
    pub planes: usize,
    /// Sample type, when the bit depth and sample format name one.
    pub sample_type: Option<DecodingSampleType>,
    /// Row stride in bytes, when rows are non-empty.
    pub row_stride: Option<NonZeroUsize>,
}

/// Integer types that can be read from an unsigned TIFF tag.
///
/// # Implementation note
/// This trait is deliberately small: tag values are converted by value, and
/// overflow of the target type is an error rather than a truncation.
#[doc(hidden)]
pub trait UnsignedTag: Copy {
    /// Converts an unsigned raw tag value.
    ///
    /// # Errors
    /// Returns an error when the value does not fit.
    fn from_unsigned(value: u64) -> Result<Self, Error>
    where
        Self: Sized;
    /// Converts a signed raw tag value.
    ///
    /// # Errors
    /// Returns an error when the value does not fit or is negative.
    fn from_signed(value: i64) -> Result<Self, Error>
    where
        Self: Sized;
}

macro_rules! unsigned_tag_impl {
    ($($target:ty),+ $(,)?) => {
        $(
            impl UnsignedTag for $target {
                fn from_unsigned(value: u64) -> Result<Self, Error> {
                    Self::try_from(value).map_err(|_| {
                        Error::invalid("TIFF tag value does not fit the requested type")
                    })
                }
                fn from_signed(value: i64) -> Result<Self, Error> {
                    Self::try_from(value).map_err(|_| {
                        Error::invalid("TIFF tag value does not fit the requested type")
                    })
                }
            }
        )+
    };
}

unsigned_tag_impl!(u8, u16, u32, u64);

#[derive(Debug, Clone, Copy)]
struct ImageInfo {
    width: u32,
    height: u32,
    spp: usize,
    bits: u8,
    sample_format: u16,
    photometric: u16,
    planar: bool,
}

/// Upper bound on strip/tile blocks materialized for one image.
///
/// Each [`Block`] is dozens of bytes, so an unbounded block list can dwarf the
/// decoded pixels (for example 16M one-row strips for a 16 MiB image). One
/// million blocks still covers an 8K image split into 16x16 tiles.
const MAX_BLOCKS: usize = 1_000_000;

/// Upper bound on values expanded from one integer tag before conversion.
const MAX_TAG_VALUES: usize = 4_000_000;

/// Upper bound on total block work for one image. Per-block caps alone let
/// many blocks alias the same file bytes; this bounds I/O and decompression.
const MAX_AGGREGATE_BLOCK_BYTES: u64 = 2 * MAX_DECODED_BYTES as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputKind {
    Packed,
    U8,
    I8,
    U16,
    I16,
    F32,
}

#[derive(Debug, Clone, Copy)]
struct BlockSpec {
    offset: u64,
    byte_count_raw: u64,
    plane: Option<usize>,
    origin_x: usize,
    origin_y: usize,
    grid_w: usize,
    grid_h: usize,
}

#[derive(Debug, Clone, Copy)]
struct Block {
    offset: u64,
    byte_count: usize,
    expected: usize,
    plane: Option<usize>,
    origin_x: usize,
    origin_y: usize,
    grid_w: usize,
    grid_h: usize,
    clip_w: usize,
    clip_h: usize,
}

/// Decoder for the first image in a TIFF stream.
#[derive(Debug)]
pub struct Decoder<R: Read + Seek> {
    reader: R,
    order: ByteOrder,
    file_len: u64,
    entries: Vec<IfdEntry>,
}

impl<R: Read + Seek> Decoder<R> {
    /// Parses the TIFF header and the first image file directory.
    ///
    /// When a tag appears more than once, the first occurrence wins.
    ///
    /// # Errors
    /// Returns an error for a bad byte-order marker or magic, a `BigTIFF`
    /// header with nonstandard offset size or reserved field, a missing or
    /// out-of-file first directory, and any directory entry whose value
    /// extent falls outside the file.
    pub fn new(mut reader: R) -> Result<Self, Error> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut prefix = [0_u8; 2];
        reader.read_exact(&mut prefix)?;
        let order = match &prefix {
            b"II" => ByteOrder::Little,
            b"MM" => ByteOrder::Big,
            _ => return Err(Error::invalid("bad TIFF byte-order marker")),
        };
        let magic = read_u16(&mut reader, order)?;
        let (big, first_ifd) = match magic {
            42 => (false, u64::from(read_u32(&mut reader, order)?)),
            43 => {
                let offset_size = read_u16(&mut reader, order)?;
                let reserved = read_u16(&mut reader, order)?;
                if offset_size != 8 || reserved != 0 {
                    return Err(Error::invalid("invalid BigTIFF header"));
                }
                (true, read_u64(&mut reader, order)?)
            }
            _ => return Err(Error::invalid("bad TIFF magic number")),
        };
        let entries = parse_ifd(&mut reader, order, big, first_ifd, file_len)?;
        Ok(Self {
            reader,
            order,
            file_len,
            entries,
        })
    }

    /// Returns the image dimensions from the width and length tags.
    ///
    /// # Errors
    /// Returns [`Error::MissingTag`] when either dimension tag is absent.
    pub fn dimensions(&mut self) -> Result<(u32, u32), Error> {
        Ok((
            self.get_tag_unsigned::<u32>(Tag::ImageWidth)?,
            self.get_tag_unsigned::<u32>(Tag::ImageLength)?,
        ))
    }

    /// Returns the color type from photometric interpretation and sample data.
    ///
    /// # Errors
    /// Returns an error when the photometric or bits-per-sample tags are
    /// malformed, disagree between samples, or name an unsupported layout.
    pub fn colortype(&mut self) -> Result<ColorType, Error> {
        let info = self.image_info()?;
        let bits = info.bits;
        // An explicitly unspecified extra channel is not alpha; treating it as
        // alpha would make probe report transparency and the pipeline scale it.
        let extra_sample = self
            .find_tag_unsigned_vec::<u16>(Tag::ExtraSamples)?
            .and_then(|values| values.first().copied());
        if extra_sample == Some(0) && matches!((info.photometric, info.spp), (0 | 1, 2) | (2, 4)) {
            return Err(Error::invalid("TIFF extra sample is not alpha"));
        }
        let color = match (info.photometric, info.spp) {
            (0 | 1, 1) => ColorType::Gray(bits),
            (0 | 1, 2) => ColorType::GrayA(bits),
            (2, 3) => ColorType::RGB(bits),
            (2, 4) => ColorType::RGBA(bits),
            (3, _) => ColorType::Palette(bits),
            (5, _) => ColorType::CMYK(bits),
            (6, _) => ColorType::YCbCr(bits),
            (8, _) => ColorType::Lab(bits),
            _ => {
                return Err(Error::invalid(format!(
                    "unsupported photometric interpretation {} with {} samples per pixel",
                    info.photometric, info.spp
                )));
            }
        };
        Ok(color)
    }

    /// Returns every value of an integer tag, or `None` when it is absent.
    ///
    /// # Errors
    /// Returns an error for non-integer tag types and for values that do not
    /// fit in `T`.
    pub fn find_tag_unsigned_vec<T: UnsignedTag>(
        &mut self,
        tag: Tag,
    ) -> Result<Option<Vec<T>>, Error> {
        let Some(entry) = self.entry(tag) else {
            return Ok(None);
        };
        let size = usize::try_from(
            field_type_size(entry.field_type)
                .ok_or_else(|| Error::invalid("unknown TIFF field type"))?,
        )
        .map_err(|_| Error::LimitExceeded)?;
        let count = entry.raw.len() / size;
        if count > MAX_TAG_VALUES {
            return Err(Error::LimitExceeded);
        }
        let mut converted = Vec::with_capacity(count);
        for chunk in entry.raw.chunks_exact(size) {
            converted.push(
                match parse_raw_value(entry.field_type, chunk, self.order)? {
                    RawValue::Unsigned(raw) => T::from_unsigned(raw)?,
                    RawValue::Signed(raw) => T::from_signed(raw)?,
                },
            );
        }
        Ok(Some(converted))
    }

    /// Returns the first value of an integer tag.
    ///
    /// # Errors
    /// Returns [`Error::MissingTag`] when the tag is absent and an error for
    /// non-integer types or values that do not fit in `T`.
    pub fn get_tag_unsigned<T: UnsignedTag>(&mut self, tag: Tag) -> Result<T, Error> {
        let Some(entry) = self.entry(tag) else {
            return Err(Error::MissingTag(tag));
        };
        let size = usize::try_from(
            field_type_size(entry.field_type)
                .ok_or_else(|| Error::invalid("unknown TIFF field type"))?,
        )
        .map_err(|_| Error::LimitExceeded)?;
        let chunk = entry
            .raw
            .get(..size)
            .ok_or_else(|| Error::invalid("TIFF tag has no values"))?;
        match parse_raw_value(entry.field_type, chunk, self.order)? {
            RawValue::Unsigned(raw) => T::from_unsigned(raw),
            RawValue::Signed(raw) => T::from_signed(raw),
        }
    }

    /// Returns the layout of the buffer [`Self::read_image`] would produce.
    ///
    /// # Errors
    /// Returns an error when the image metadata is malformed or the computed
    /// sizes overflow.
    pub fn image_buffer_layout(&mut self) -> Result<ImageBufferLayout, Error> {
        let info = self.image_info()?;
        layout_for(&info)
    }

    /// Decodes the whole image into chunky sample order.
    ///
    /// Unsigned grayscale samples with photometric interpretation 0
    /// (`WhiteIsZero`) are inverted after predictor reconstruction; only the
    /// gray channel is touched, never alpha. Signed and float samples are
    /// returned unchanged.
    ///
    /// # Errors
    /// Returns an error for unsupported compression or predictor codes,
    /// block-count and offset mismatches, decompressed blocks whose length
    /// differs from the block grid, unsupported bit depths or sample formats,
    /// and outputs past [`MAX_DECODED_BYTES`].
    pub fn read_image(&mut self) -> Result<DecodingResult, Error> {
        let info = self.image_info()?;
        if info.width == 0 || info.height == 0 {
            return Err(Error::invalid("TIFF image has zero dimensions"));
        }
        let kind = output_kind(&info)?;
        let compression = self.tag_u16_or(Tag::Compression, 1)?;
        let predictor = self.tag_u16_or(Tag::Predictor, 1)?;
        if predictor != 1 && predictor != 2 {
            return Err(Error::UnsupportedPredictor(predictor));
        }
        let fill_order = self.fill_order()?;
        check_output_cap(&info, kind)?;
        let blocks = self.build_blocks(&info)?;
        match kind {
            OutputKind::Packed => {
                self.decode_packed(&info, &blocks, compression, predictor, fill_order)
            }
            OutputKind::U8 | OutputKind::I8 => {
                self.decode_bytes(&info, &blocks, compression, predictor, kind)
            }
            OutputKind::U16 | OutputKind::I16 => {
                self.decode_u16(&info, &blocks, compression, predictor, kind)
            }
            OutputKind::F32 => self.decode_f32(&info, &blocks, compression, predictor),
        }
    }

    /// Decodes an 8-bit image directly into a caller buffer.
    ///
    /// The buffer must hold every chunky sample; planar data is deinterleaved
    /// into chunky order.
    ///
    /// # Errors
    /// Returns an error when the image is not 8-bit unsigned, when the buffer
    /// is too small, or when decoding fails as in [`Self::read_image`].
    pub fn read_image_bytes(&mut self, buf: &mut [u8]) -> Result<(), Error> {
        let info = self.image_info()?;
        if info.width == 0 || info.height == 0 {
            return Err(Error::invalid("TIFF image has zero dimensions"));
        }
        if info.bits != 8 || output_kind(&info)? != OutputKind::U8 {
            return Err(Error::invalid(
                "read_image_bytes requires 8-bit unsigned samples",
            ));
        }
        // Validate the tag even though an 8-bit sample is byte-aligned; FillOrder
        // only reorders bits inside packed sub-byte samples here.
        self.fill_order()?;
        let compression = self.tag_u16_or(Tag::Compression, 1)?;
        let predictor = self.tag_u16_or(Tag::Predictor, 1)?;
        if predictor != 1 && predictor != 2 {
            return Err(Error::UnsupportedPredictor(predictor));
        }
        check_output_cap(&info, OutputKind::U8)?;
        let blocks = self.build_blocks(&info)?;
        let total = total_samples(&info)?;
        if buf.len() < total {
            return Err(Error::invalid("TIFF output buffer is too small"));
        }
        self.decode_bytes_into(&info, &blocks, compression, predictor, &mut buf[..total])?;
        invert_white_u8(&info, &mut buf[..total]);
        Ok(())
    }

    fn entry(&self, tag: Tag) -> Option<&IfdEntry> {
        self.entries.iter().find(|entry| entry.tag == tag.code())
    }

    fn tag_u16_or(&mut self, tag: Tag, default: u16) -> Result<u16, Error> {
        match self.find_tag_unsigned_vec::<u16>(tag)? {
            Some(values) => values
                .into_iter()
                .next()
                .ok_or_else(|| Error::invalid("TIFF tag has no values")),
            None => Ok(default),
        }
    }

    fn fill_order(&mut self) -> Result<u16, Error> {
        let order = self.tag_u16_or(Tag::FillOrder, 1)?;
        if order == 1 || order == 2 {
            Ok(order)
        } else {
            Err(Error::invalid("invalid TIFF fill order"))
        }
    }

    fn bits_per_sample(&mut self, spp: usize) -> Result<u8, Error> {
        let Some(values) = self.find_tag_unsigned_vec::<u32>(Tag::BitsPerSample)? else {
            return Ok(1);
        };
        if values.is_empty() {
            return Err(Error::invalid("BitsPerSample tag has no values"));
        }
        if values.len() != 1 && values.len() != spp {
            return Err(Error::invalid(
                "BitsPerSample count does not match SamplesPerPixel",
            ));
        }
        let first = values[0];
        if values.iter().any(|value| *value != first) {
            return Err(Error::invalid("BitsPerSample entries disagree"));
        }
        u8::try_from(first).map_err(|_| Error::invalid("BitsPerSample entry exceeds u8"))
    }

    fn image_info(&mut self) -> Result<ImageInfo, Error> {
        let (width, height) = self.dimensions()?;
        let photometric = self.get_tag_unsigned::<u16>(Tag::PhotometricInterpretation)?;
        let spp_values = self.find_tag_unsigned_vec::<u32>(Tag::SamplesPerPixel)?;
        let spp_raw = match spp_values {
            Some(mut values) if !values.is_empty() => values.remove(0),
            Some(_) => return Err(Error::invalid("SamplesPerPixel tag has no values")),
            None => 1,
        };
        let spp = usize::try_from(spp_raw).map_err(|_| Error::LimitExceeded)?;
        if spp == 0 {
            return Err(Error::invalid("TIFF SamplesPerPixel is zero"));
        }
        let planar_raw = self.tag_u16_or(Tag::PlanarConfiguration, 1)?;
        let planar = match planar_raw {
            1 => false,
            2 => true,
            _ => return Err(Error::invalid("invalid TIFF planar configuration")),
        };
        Ok(ImageInfo {
            width,
            height,
            spp,
            bits: self.bits_per_sample(spp)?,
            sample_format: self.sample_format(spp)?,
            photometric,
            planar,
        })
    }

    fn sample_format(&mut self, spp: usize) -> Result<u16, Error> {
        let Some(values) = self.find_tag_unsigned_vec::<u16>(Tag::SampleFormat)? else {
            return Ok(1);
        };
        if values.is_empty() {
            return Err(Error::invalid("SampleFormat tag has no values"));
        }
        if values.len() != 1 && values.len() != spp {
            return Err(Error::invalid(
                "SampleFormat count does not match SamplesPerPixel",
            ));
        }
        let first = values[0];
        if values.iter().any(|value| *value != first) {
            return Err(Error::invalid("SampleFormat entries disagree"));
        }
        Ok(first)
    }

    fn build_blocks(&mut self, info: &ImageInfo) -> Result<Vec<Block>, Error> {
        let tiled = self.entry(Tag::TileWidth).is_some();
        let stripped = self.entry(Tag::StripOffsets).is_some();
        if tiled && stripped {
            return Err(Error::invalid("TIFF image has both tiles and strips"));
        }
        let blocks = if tiled {
            self.build_tile_blocks(info)?
        } else {
            self.build_strip_blocks(info)?
        };
        let mut decoded = 0_u64;
        let mut compressed = 0_u64;
        for block in &blocks {
            decoded = decoded
                .checked_add(u64::try_from(block.expected).map_err(|_| Error::LimitExceeded)?)
                .ok_or(Error::LimitExceeded)?;
            compressed = compressed
                .checked_add(u64::try_from(block.byte_count).map_err(|_| Error::LimitExceeded)?)
                .ok_or(Error::LimitExceeded)?;
        }
        if decoded > MAX_AGGREGATE_BLOCK_BYTES || compressed > MAX_AGGREGATE_BLOCK_BYTES {
            return Err(Error::LimitExceeded);
        }
        Ok(blocks)
    }

    fn build_strip_blocks(&mut self, info: &ImageInfo) -> Result<Vec<Block>, Error> {
        let offsets = self
            .find_tag_unsigned_vec::<u64>(Tag::StripOffsets)?
            .ok_or(Error::MissingTag(Tag::StripOffsets))?;
        let counts = self
            .find_tag_unsigned_vec::<u64>(Tag::StripByteCounts)?
            .ok_or(Error::MissingTag(Tag::StripByteCounts))?;
        let height = usize::try_from(info.height).map_err(|_| Error::LimitExceeded)?;
        let rows_raw = match self.find_tag_unsigned_vec::<u64>(Tag::RowsPerStrip)? {
            Some(mut values) if !values.is_empty() => values.remove(0),
            Some(_) => return Err(Error::invalid("RowsPerStrip tag has no values")),
            None => u64::from(info.height),
        };
        if rows_raw == 0 {
            return Err(Error::invalid("TIFF RowsPerStrip is zero"));
        }
        let rows_per_strip = usize::try_from(rows_raw.min(u64::from(info.height)))
            .map_err(|_| Error::LimitExceeded)?;
        let strips_per_plane = ceil_div(height, rows_per_strip)?;
        let planes = plane_count(info);
        let expected_count = strips_per_plane
            .checked_mul(planes)
            .ok_or(Error::LimitExceeded)?;
        if expected_count > MAX_BLOCKS {
            return Err(Error::LimitExceeded);
        }
        check_block_counts(&offsets, &counts, expected_count)?;
        let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
        let mut blocks = Vec::with_capacity(expected_count);
        for plane_index in 0..planes {
            for strip_index in 0..strips_per_plane {
                let index = plane_index
                    .checked_mul(strips_per_plane)
                    .and_then(|base| base.checked_add(strip_index))
                    .ok_or(Error::LimitExceeded)?;
                let origin_y = strip_index
                    .checked_mul(rows_per_strip)
                    .ok_or(Error::LimitExceeded)?;
                let grid_h = rows_per_strip.min(height - origin_y);
                blocks.push(
                    self.make_block(
                        info,
                        BlockSpec {
                            offset: offsets
                                .get(index)
                                .copied()
                                .ok_or(Error::invalid("strip offset missing"))?,
                            byte_count_raw: counts
                                .get(index)
                                .copied()
                                .ok_or(Error::invalid("strip byte count missing"))?,
                            plane: plane_for(info, plane_index),
                            origin_x: 0,
                            origin_y,
                            grid_w: width,
                            grid_h,
                        },
                    )?,
                );
            }
        }
        Ok(blocks)
    }

    fn build_tile_blocks(&mut self, info: &ImageInfo) -> Result<Vec<Block>, Error> {
        let tile_width_raw = self.get_tag_unsigned::<u32>(Tag::TileWidth)?;
        let tile_length_raw = self.get_tag_unsigned::<u32>(Tag::TileLength)?;
        if tile_width_raw == 0 || tile_length_raw == 0 {
            return Err(Error::invalid("TIFF tile dimensions are zero"));
        }
        let offsets = self
            .find_tag_unsigned_vec::<u64>(Tag::TileOffsets)?
            .ok_or(Error::MissingTag(Tag::TileOffsets))?;
        let counts = self
            .find_tag_unsigned_vec::<u64>(Tag::TileByteCounts)?
            .ok_or(Error::MissingTag(Tag::TileByteCounts))?;
        let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
        let height = usize::try_from(info.height).map_err(|_| Error::LimitExceeded)?;
        let tile_w = usize::try_from(tile_width_raw).map_err(|_| Error::LimitExceeded)?;
        let tile_l = usize::try_from(tile_length_raw).map_err(|_| Error::LimitExceeded)?;
        let across = ceil_div(width, tile_w)?;
        let down = ceil_div(height, tile_l)?;
        let per_plane = across.checked_mul(down).ok_or(Error::LimitExceeded)?;
        let planes = plane_count(info);
        let expected_count = per_plane.checked_mul(planes).ok_or(Error::LimitExceeded)?;
        if expected_count > MAX_BLOCKS {
            return Err(Error::LimitExceeded);
        }
        check_block_counts(&offsets, &counts, expected_count)?;
        let mut blocks = Vec::with_capacity(expected_count);
        for plane_index in 0..planes {
            for tile_y in 0..down {
                for tile_x in 0..across {
                    let index = plane_index
                        .checked_mul(per_plane)
                        .and_then(|base| base.checked_add(tile_y.checked_mul(across)?))
                        .and_then(|base| base.checked_add(tile_x))
                        .ok_or(Error::LimitExceeded)?;
                    blocks.push(
                        self.make_block(
                            info,
                            BlockSpec {
                                offset: offsets
                                    .get(index)
                                    .copied()
                                    .ok_or(Error::invalid("tile offset missing"))?,
                                byte_count_raw: counts
                                    .get(index)
                                    .copied()
                                    .ok_or(Error::invalid("tile byte count missing"))?,
                                plane: plane_for(info, plane_index),
                                origin_x: tile_x.checked_mul(tile_w).ok_or(Error::LimitExceeded)?,
                                origin_y: tile_y.checked_mul(tile_l).ok_or(Error::LimitExceeded)?,
                                grid_w: tile_w,
                                grid_h: tile_l,
                            },
                        )?,
                    );
                }
            }
        }
        Ok(blocks)
    }

    fn make_block(&self, info: &ImageInfo, spec: BlockSpec) -> Result<Block, Error> {
        let end = spec
            .offset
            .checked_add(spec.byte_count_raw)
            .ok_or(Error::LimitExceeded)?;
        if end > self.file_len {
            return Err(Error::Truncated);
        }
        let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
        let height = usize::try_from(info.height).map_err(|_| Error::LimitExceeded)?;
        // The block grid (notably tile padding) can claim far more than the
        // final image; reject here, before any decompression allocation.
        let expected = expected_block_bytes(info, spec.grid_w, spec.grid_h)?;
        if expected > MAX_DECODED_BYTES {
            return Err(Error::LimitExceeded);
        }
        let byte_count = usize::try_from(spec.byte_count_raw).map_err(|_| Error::LimitExceeded)?;
        // A compressed block can be a little larger than its raw bytes, but a
        // byte count orders of magnitude above the decoded size is a hostile
        // allocation request, not a real stream.
        let input_cap = expected
            .saturating_mul(2)
            .saturating_add(1 << 20)
            .min(MAX_DECODED_BYTES);
        if byte_count > input_cap {
            return Err(Error::LimitExceeded);
        }
        Ok(Block {
            offset: spec.offset,
            byte_count,
            expected,
            plane: spec.plane,
            origin_x: spec.origin_x,
            origin_y: spec.origin_y,
            grid_w: spec.grid_w,
            grid_h: spec.grid_h,
            clip_w: spec.grid_w.min(width.saturating_sub(spec.origin_x)),
            clip_h: spec.grid_h.min(height.saturating_sub(spec.origin_y)),
        })
    }

    fn decompress_block(&mut self, block: &Block, compression: u16) -> Result<Vec<u8>, Error> {
        let end = block
            .offset
            .checked_add(u64::try_from(block.byte_count).unwrap_or(u64::MAX))
            .ok_or(Error::LimitExceeded)?;
        if end > self.file_len {
            return Err(Error::Truncated);
        }
        let mut compressed = vec![0_u8; block.byte_count];
        self.reader.seek(SeekFrom::Start(block.offset))?;
        self.reader.read_exact(&mut compressed)?;
        crate::compress::decompress_block(compression, &compressed, block.expected)
    }

    fn decode_bytes(
        &mut self,
        info: &ImageInfo,
        blocks: &[Block],
        compression: u16,
        predictor: u16,
        kind: OutputKind,
    ) -> Result<DecodingResult, Error> {
        let total = total_samples(info)?;
        let mut output = vec![0_u8; total];
        self.decode_bytes_into(info, blocks, compression, predictor, &mut output)?;
        if kind == OutputKind::U8 {
            invert_white_u8(info, &mut output);
        }
        Ok(match kind {
            OutputKind::I8 => DecodingResult::I8(
                output
                    .iter()
                    .map(|byte| i8::from_ne_bytes([*byte]))
                    .collect(),
            ),
            _ => DecodingResult::U8(output),
        })
    }

    fn decode_bytes_into(
        &mut self,
        info: &ImageInfo,
        blocks: &[Block],
        compression: u16,
        predictor: u16,
        output: &mut [u8],
    ) -> Result<(), Error> {
        for block in blocks {
            let mut data = self.decompress_block(block, compression)?;
            if predictor == 2 {
                let row_samples = block
                    .grid_w
                    .checked_mul(block_sample_count(info, block))
                    .ok_or(Error::LimitExceeded)?;
                apply_predictor_bytes(&mut data, row_samples, block_sample_count(info, block));
            }
            place_block(output, info, block, &data)?;
        }
        Ok(())
    }

    fn decode_u16(
        &mut self,
        info: &ImageInfo,
        blocks: &[Block],
        compression: u16,
        predictor: u16,
        kind: OutputKind,
    ) -> Result<DecodingResult, Error> {
        let total = total_samples(info)?;
        let mut output = vec![0_u16; total];
        for block in blocks {
            let raw = self.decompress_block(block, compression)?;
            let mut values = Vec::with_capacity(block.expected / 2);
            for chunk in raw.as_chunks::<2>().0 {
                values.push(self.order.u16(*chunk));
            }
            if predictor == 2 {
                let row_samples = block
                    .grid_w
                    .checked_mul(block_sample_count(info, block))
                    .ok_or(Error::LimitExceeded)?;
                let mask = if kind == OutputKind::U16 {
                    sample_mask(info.bits)
                } else {
                    u16::MAX
                };
                apply_predictor_u16(
                    &mut values,
                    row_samples,
                    block_sample_count(info, block),
                    mask,
                );
            }
            place_block(&mut output, info, block, &values)?;
        }
        if kind == OutputKind::U16 && inverts_white_is_zero(info) {
            let mask = sample_mask(info.bits);
            for pixel in output.chunks_exact_mut(info.spp) {
                if let Some(gray) = pixel.first_mut() {
                    *gray = (*gray ^ mask) & mask;
                }
            }
        }
        Ok(match kind {
            OutputKind::I16 => DecodingResult::I16(
                output
                    .iter()
                    .map(|value| i16::from_ne_bytes(value.to_ne_bytes()))
                    .collect(),
            ),
            _ => DecodingResult::U16(output),
        })
    }

    fn decode_f32(
        &mut self,
        info: &ImageInfo,
        blocks: &[Block],
        compression: u16,
        predictor: u16,
    ) -> Result<DecodingResult, Error> {
        if predictor == 2 {
            return Err(Error::UnsupportedPredictor(predictor));
        }
        let total = total_samples(info)?;
        let mut output = vec![0_u32; total];
        for block in blocks {
            let raw = self.decompress_block(block, compression)?;
            let mut values = Vec::with_capacity(block.expected / 4);
            for chunk in raw.as_chunks::<4>().0 {
                values.push(self.order.u32(*chunk));
            }
            place_block(&mut output, info, block, &values)?;
        }
        Ok(DecodingResult::F32(
            output.iter().map(|bits| f32::from_bits(*bits)).collect(),
        ))
    }

    fn decode_packed(
        &mut self,
        info: &ImageInfo,
        blocks: &[Block],
        compression: u16,
        predictor: u16,
        fill_order: u16,
    ) -> Result<DecodingResult, Error> {
        let total = total_samples(info)?;
        let mut logical = vec![0_u16; total];
        for block in blocks {
            let data = self.decompress_block(block, compression)?;
            Self::place_packed_block(info, block, &data, predictor, fill_order, &mut logical)?;
        }
        if inverts_white_is_zero(info) {
            let mask = sample_mask(info.bits);
            for pixel in logical.chunks_exact_mut(info.spp) {
                if let Some(gray) = pixel.first_mut() {
                    *gray ^= mask;
                }
            }
        }
        Ok(DecodingResult::U8(pack_logical_rows(
            &logical,
            info.width,
            info.height,
            info.spp,
            info.bits,
        )?))
    }

    fn place_packed_block(
        info: &ImageInfo,
        block: &Block,
        data: &[u8],
        predictor: u16,
        fill_order: u16,
        logical: &mut [u16],
    ) -> Result<(), Error> {
        let block_spp = block_sample_count(info, block);
        let samples_per_row = block
            .grid_w
            .checked_mul(block_spp)
            .ok_or(Error::LimitExceeded)?;
        let row_bytes = packed_row_bytes(samples_per_row, info.bits)?;
        let needed_samples = block
            .clip_w
            .checked_mul(block_spp)
            .ok_or(Error::LimitExceeded)?;
        let mask = sample_mask(info.bits);
        for row in 0..block.grid_h {
            if row >= block.clip_h {
                continue;
            }
            let start = row.checked_mul(row_bytes).ok_or(Error::LimitExceeded)?;
            let end = start.checked_add(row_bytes).ok_or(Error::LimitExceeded)?;
            let packed = data
                .get(start..end)
                .ok_or(Error::invalid("packed block row out of range"))?;
            // Right padding is discarded; horizontal prediction only needs
            // earlier samples in the retained prefix.
            let mut values = unpack_row(packed, needed_samples, info.bits, fill_order)?;
            if predictor == 2 {
                for index in block_spp..values.len() {
                    let previous = values[index - block_spp];
                    values[index] = values[index].wrapping_add(previous) & mask;
                }
            }
            for column in 0..block.clip_w {
                for sample in 0..block_spp {
                    let src = column
                        .checked_mul(block_spp)
                        .and_then(|value| value.checked_add(sample))
                        .ok_or(Error::LimitExceeded)?;
                    let value = values
                        .get(src)
                        .copied()
                        .ok_or(Error::invalid("packed sample out of range"))?;
                    let dst_sample = block.plane.unwrap_or(sample);
                    let dst_index = image_index(
                        info,
                        block.origin_x + column,
                        block.origin_y + row,
                        dst_sample,
                    )?;
                    *logical
                        .get_mut(dst_index)
                        .ok_or(Error::invalid("logical sample out of range"))? = value;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum RawValue {
    Unsigned(u64),
    Signed(i64),
}

fn parse_raw_value(field_type: u16, chunk: &[u8], order: ByteOrder) -> Result<RawValue, Error> {
    let value = match field_type {
        1 | 7 => RawValue::Unsigned(u64::from(*chunk.first().ok_or(Error::Truncated)?)),
        6 => RawValue::Signed(i64::from(i8::from_ne_bytes([*chunk
            .first()
            .ok_or(Error::Truncated)?]))),
        3 => {
            let bytes: [u8; 2] = chunk.try_into().map_err(|_| Error::Truncated)?;
            RawValue::Unsigned(u64::from(order.u16(bytes)))
        }
        8 => {
            let bytes: [u8; 2] = chunk.try_into().map_err(|_| Error::Truncated)?;
            RawValue::Signed(i64::from(i16::from_ne_bytes(
                order.u16(bytes).to_ne_bytes(),
            )))
        }
        4 | 13 => {
            let bytes: [u8; 4] = chunk.try_into().map_err(|_| Error::Truncated)?;
            RawValue::Unsigned(u64::from(order.u32(bytes)))
        }
        9 => {
            let bytes: [u8; 4] = chunk.try_into().map_err(|_| Error::Truncated)?;
            RawValue::Signed(i64::from(i32::from_ne_bytes(
                order.u32(bytes).to_ne_bytes(),
            )))
        }
        16 | 18 => {
            let bytes: [u8; 8] = chunk.try_into().map_err(|_| Error::Truncated)?;
            RawValue::Unsigned(order.u64(bytes))
        }
        17 => {
            let bytes: [u8; 8] = chunk.try_into().map_err(|_| Error::Truncated)?;
            RawValue::Signed(i64::from_ne_bytes(order.u64(bytes).to_ne_bytes()))
        }
        _ => return Err(Error::invalid("TIFF tag is not an integer type")),
    };
    Ok(value)
}

fn layout_for(info: &ImageInfo) -> Result<ImageBufferLayout, Error> {
    let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
    let height = usize::try_from(info.height).map_err(|_| Error::LimitExceeded)?;
    let samples = total_samples(info)?;
    if info.bits == 0 {
        return Err(Error::invalid("TIFF BitsPerSample is zero"));
    }
    // `read_image` always returns chunky samples, even for planar input.
    let planes = 1;
    let row_samples = width.checked_mul(info.spp).ok_or(Error::LimitExceeded)?;
    let (complete_len, row_stride) = if info.bits < 8 {
        let row_bytes = packed_row_bytes(row_samples, info.bits)?;
        let complete = row_bytes.checked_mul(height).ok_or(Error::LimitExceeded)?;
        (complete, NonZeroUsize::new(row_bytes))
    } else {
        let bytes_per_sample = usize::from(info.bits.div_ceil(8));
        let complete = samples
            .checked_mul(bytes_per_sample)
            .ok_or(Error::LimitExceeded)?;
        let stride = row_samples
            .checked_mul(bytes_per_sample)
            .ok_or(Error::LimitExceeded)?;
        (complete, NonZeroUsize::new(stride))
    };
    Ok(ImageBufferLayout {
        complete_len,
        planes,
        sample_type: sample_type_of(info),
        row_stride,
    })
}

fn sample_type_of(info: &ImageInfo) -> Option<DecodingSampleType> {
    match (info.sample_format, info.bits) {
        (1, 1..=8) => Some(DecodingSampleType::U8),
        (1, 9..=16) => Some(DecodingSampleType::U16),
        (2, 8) => Some(DecodingSampleType::I8),
        (2, 9..=16) => Some(DecodingSampleType::I16),
        (3, 32) => Some(DecodingSampleType::F32),
        _ => None,
    }
}

fn sample_mask(bits: u8) -> u16 {
    if bits >= 16 {
        u16::MAX
    } else {
        (1_u16 << bits) - 1
    }
}

fn inverts_white_is_zero(info: &ImageInfo) -> bool {
    info.photometric == 0 && (info.spp == 1 || info.spp == 2)
}

fn invert_white_u8(info: &ImageInfo, output: &mut [u8]) {
    if !inverts_white_is_zero(info) {
        return;
    }
    for pixel in output.chunks_exact_mut(info.spp) {
        if let Some(gray) = pixel.first_mut() {
            *gray ^= 0xFF;
        }
    }
}

fn output_kind(info: &ImageInfo) -> Result<OutputKind, Error> {
    if info.bits == 0 {
        return Err(Error::invalid("TIFF BitsPerSample is zero"));
    }
    let kind = match (info.sample_format, info.bits) {
        (1, 1..=7) => OutputKind::Packed,
        (1, 8) => OutputKind::U8,
        (1, 9..=16) => OutputKind::U16,
        (2, 8) => OutputKind::I8,
        (2, 9..=16) => OutputKind::I16,
        (3, 32) => OutputKind::F32,
        (3, _) => return Err(Error::invalid("unsupported floating-point TIFF bit depth")),
        _ => return Err(Error::invalid("unsupported TIFF bit depth")),
    };
    Ok(kind)
}

fn check_output_cap(info: &ImageInfo, kind: OutputKind) -> Result<(), Error> {
    let samples = total_samples(info)?;
    let bytes = match kind {
        OutputKind::Packed => {
            let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
            let height = usize::try_from(info.height).map_err(|_| Error::LimitExceeded)?;
            let row = packed_row_bytes(
                width.checked_mul(info.spp).ok_or(Error::LimitExceeded)?,
                info.bits,
            )?;
            let packed = row.checked_mul(height).ok_or(Error::LimitExceeded)?;
            // The logical u16 working buffer is the binding allocation here.
            let logical = samples.checked_mul(2).ok_or(Error::LimitExceeded)?;
            packed.max(logical)
        }
        OutputKind::U8 | OutputKind::I8 => samples,
        OutputKind::U16 | OutputKind::I16 => samples.checked_mul(2).ok_or(Error::LimitExceeded)?,
        OutputKind::F32 => samples.checked_mul(4).ok_or(Error::LimitExceeded)?,
    };
    if bytes > MAX_DECODED_BYTES {
        Err(Error::LimitExceeded)
    } else {
        Ok(())
    }
}

fn total_samples(info: &ImageInfo) -> Result<usize, Error> {
    let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
    let height = usize::try_from(info.height).map_err(|_| Error::LimitExceeded)?;
    width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(info.spp))
        .ok_or(Error::LimitExceeded)
}

fn plane_count(info: &ImageInfo) -> usize {
    if info.planar { info.spp } else { 1 }
}

fn plane_for(info: &ImageInfo, plane_index: usize) -> Option<usize> {
    if info.planar { Some(plane_index) } else { None }
}

fn block_sample_count(info: &ImageInfo, block: &Block) -> usize {
    if block.plane.is_some() { 1 } else { info.spp }
}

fn expected_block_bytes(info: &ImageInfo, grid_w: usize, grid_h: usize) -> Result<usize, Error> {
    if info.bits == 0 {
        return Err(Error::invalid("TIFF BitsPerSample is zero"));
    }
    let block_spp = if info.planar { 1 } else { info.spp };
    if info.bits < 8 {
        let row_samples = grid_w.checked_mul(block_spp).ok_or(Error::LimitExceeded)?;
        let row_bytes = packed_row_bytes(row_samples, info.bits)?;
        return row_bytes.checked_mul(grid_h).ok_or(Error::LimitExceeded);
    }
    let bytes_per_sample = usize::from(info.bits.div_ceil(8));
    grid_w
        .checked_mul(grid_h)
        .and_then(|pixels| pixels.checked_mul(block_spp))
        .and_then(|samples| samples.checked_mul(bytes_per_sample))
        .ok_or(Error::LimitExceeded)
}

fn packed_row_bytes(samples_per_row: usize, bits: u8) -> Result<usize, Error> {
    let row_bits = samples_per_row
        .checked_mul(usize::from(bits))
        .ok_or(Error::LimitExceeded)?;
    Ok(row_bits.div_ceil(8))
}

fn ceil_div(value: usize, divisor: usize) -> Result<usize, Error> {
    if divisor == 0 {
        return Err(Error::invalid("TIFF geometry divisor is zero"));
    }
    Ok(value.div_ceil(divisor))
}

fn check_block_counts(offsets: &[u64], counts: &[u64], expected: usize) -> Result<(), Error> {
    if offsets.len() == expected && counts.len() == expected {
        Ok(())
    } else {
        Err(Error::invalid("TIFF block count mismatch"))
    }
}

fn image_index(info: &ImageInfo, x: usize, y: usize, sample: usize) -> Result<usize, Error> {
    let width = usize::try_from(info.width).map_err(|_| Error::LimitExceeded)?;
    y.checked_mul(width)
        .and_then(|row| row.checked_add(x))
        .and_then(|pixel| pixel.checked_mul(info.spp))
        .and_then(|base| base.checked_add(sample))
        .ok_or(Error::LimitExceeded)
}

fn place_block<T: Copy>(
    dst: &mut [T],
    info: &ImageInfo,
    block: &Block,
    src: &[T],
) -> Result<(), Error> {
    let block_spp = block_sample_count(info, block);
    for row in 0..block.clip_h {
        for column in 0..block.clip_w {
            for sample in 0..block_spp {
                let src_index = row
                    .checked_mul(block.grid_w)
                    .and_then(|base| base.checked_add(column))
                    .and_then(|pixel| pixel.checked_mul(block_spp))
                    .and_then(|base| base.checked_add(sample))
                    .ok_or(Error::LimitExceeded)?;
                let value = src
                    .get(src_index)
                    .copied()
                    .ok_or(Error::invalid("decoded block sample out of range"))?;
                let dst_index = image_index(
                    info,
                    block.origin_x + column,
                    block.origin_y + row,
                    block.plane.unwrap_or(sample),
                )?;
                *dst.get_mut(dst_index)
                    .ok_or(Error::invalid("decoded image sample out of range"))? = value;
            }
        }
    }
    Ok(())
}

fn apply_predictor_bytes(data: &mut [u8], samples_per_row: usize, stride: usize) {
    if samples_per_row == 0 || stride == 0 {
        return;
    }
    for row in data.chunks_mut(samples_per_row) {
        for index in stride..row.len() {
            row[index] = row[index].wrapping_add(row[index - stride]);
        }
    }
}

fn apply_predictor_u16(data: &mut [u16], samples_per_row: usize, stride: usize, mask: u16) {
    if samples_per_row == 0 || stride == 0 {
        return;
    }
    for row in data.chunks_mut(samples_per_row) {
        for index in stride..row.len() {
            row[index] = row[index].wrapping_add(row[index - stride]) & mask;
        }
    }
}

fn unpack_row(packed: &[u8], samples: usize, bits: u8, fill_order: u16) -> Result<Vec<u16>, Error> {
    let mut values = Vec::with_capacity(samples);
    for sample_index in 0..samples {
        let mut value = 0_u16;
        for bit_in_sample in 0..usize::from(bits) {
            let bit_position = sample_index
                .checked_mul(usize::from(bits))
                .and_then(|base| base.checked_add(bit_in_sample))
                .ok_or(Error::LimitExceeded)?;
            let mut byte = packed
                .get(bit_position / 8)
                .copied()
                .ok_or(Error::invalid("packed row sample out of range"))?;
            if fill_order == 2 {
                byte = byte.reverse_bits();
            }
            let offset_in_byte = 7 - (bit_position % 8);
            let bit = (byte >> offset_in_byte) & 1;
            let shift = usize::from(bits) - 1 - bit_in_sample;
            value |= u16::from(bit) << shift;
        }
        values.push(value);
    }
    Ok(values)
}

fn pack_logical_rows(
    logical: &[u16],
    width: u32,
    height: u32,
    spp: usize,
    bits: u8,
) -> Result<Vec<u8>, Error> {
    let width_usize = usize::try_from(width).map_err(|_| Error::LimitExceeded)?;
    let height_usize = usize::try_from(height).map_err(|_| Error::LimitExceeded)?;
    let samples_per_row = width_usize.checked_mul(spp).ok_or(Error::LimitExceeded)?;
    let row_bytes = packed_row_bytes(samples_per_row, bits)?;
    let total = row_bytes
        .checked_mul(height_usize)
        .ok_or(Error::LimitExceeded)?;
    let mut packed = vec![0_u8; total];
    for y in 0..height_usize {
        for sample_index in 0..samples_per_row {
            let src = y
                .checked_mul(samples_per_row)
                .and_then(|base| base.checked_add(sample_index))
                .ok_or(Error::LimitExceeded)?;
            let value = logical
                .get(src)
                .copied()
                .ok_or(Error::invalid("logical sample out of range"))?;
            for bit_in_sample in 0..usize::from(bits) {
                let shift_from_msb = usize::from(bits) - 1 - bit_in_sample;
                let bit = u8::try_from((value >> shift_from_msb) & 1).unwrap_or(0);
                let bit_position = sample_index
                    .checked_mul(usize::from(bits))
                    .and_then(|base| base.checked_add(bit_in_sample))
                    .ok_or(Error::LimitExceeded)?;
                let byte_index = y
                    .checked_mul(row_bytes)
                    .and_then(|base| base.checked_add(bit_position / 8))
                    .ok_or(Error::LimitExceeded)?;
                let slot = packed
                    .get_mut(byte_index)
                    .ok_or(Error::invalid("packed output out of range"))?;
                *slot |= bit << (7 - (bit_position % 8));
            }
        }
    }
    Ok(packed)
}
