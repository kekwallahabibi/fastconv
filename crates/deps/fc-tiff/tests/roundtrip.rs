//! Encoder/decoder roundtrips across colortypes, compressions and predictors.

use std::io::Cursor;

use fc_tiff::decoder::{Decoder, DecodingResult};
use fc_tiff::encoder::{Compression, DeflateLevel, TiffEncoder, colortype};
use fc_tiff::tags::{ExtraSamples, Predictor, Tag};
use fc_tiff::{ColorType, Error};

type TestResult = Result<(), Box<dyn std::error::Error>>;

trait TestSample: Copy {
    fn make(index: usize) -> Self;
    fn as_u32(self) -> u32;
}

impl TestSample for u8 {
    fn make(index: usize) -> Self {
        u8::try_from((index.wrapping_mul(37).wrapping_add(11)) % 256).unwrap_or(0)
    }

    fn as_u32(self) -> u32 {
        u32::from(self)
    }
}

impl TestSample for u16 {
    fn make(index: usize) -> Self {
        u16::try_from((index.wrapping_mul(4099).wrapping_add(513)) % 65536).unwrap_or(0)
    }

    fn as_u32(self) -> u32 {
        u32::from(self)
    }
}

fn decoded_u32(samples: &DecodingResult) -> Vec<u32> {
    match samples {
        DecodingResult::U8(values) => values.iter().map(|v| u32::from(*v)).collect(),
        DecodingResult::U16(values) => values.iter().map(|v| u32::from(*v)).collect(),
        DecodingResult::I8(values) => values
            .iter()
            .map(|v| u32::from(u8::from_ne_bytes(v.to_ne_bytes())))
            .collect(),
        DecodingResult::I16(values) => values
            .iter()
            .map(|v| u32::from(u16::from_ne_bytes(v.to_ne_bytes())))
            .collect(),
        DecodingResult::F32(values) => values.iter().map(|v| v.to_bits()).collect(),
    }
}

fn roundtrip_case<C>(
    width: u32,
    height: u32,
    compression: Compression,
    predictor: Predictor,
    expected: ColorType,
) -> TestResult
where
    C: colortype::Colortype,
    C::Native: TestSample,
{
    let count = usize::try_from(width).unwrap_or(0)
        * usize::try_from(height).unwrap_or(0)
        * C::SAMPLES_PER_PIXEL;
    let samples: Vec<C::Native> = (0..count).map(C::Native::make).collect();
    let expected_values: Vec<u32> = samples.iter().map(|s| (*s).as_u32()).collect();
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?
        .with_compression(compression)
        .with_predictor(predictor);
    encoder.write_image::<C>(width, height, &samples)?;
    let bytes = cursor.into_inner();
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.dimensions()?, (width, height));
    assert_eq!(decoder.colortype()?, expected);
    let result = decoder.read_image()?;
    assert_eq!(decoded_u32(&result), expected_values);
    Ok(())
}

#[test]
fn all_colortypes_compressions_and_predictors_roundtrip() -> TestResult {
    let compressions = [
        Compression::Uncompressed,
        Compression::PackBits,
        Compression::Lzw,
        Compression::Deflate(DeflateLevel::Fast),
        Compression::Deflate(DeflateLevel::Balanced),
        Compression::Deflate(DeflateLevel::Best),
    ];
    for compression in compressions {
        for predictor in [Predictor::None, Predictor::Horizontal] {
            roundtrip_case::<colortype::Gray8>(5, 3, compression, predictor, ColorType::Gray(8))?;
            roundtrip_case::<colortype::Gray16>(5, 3, compression, predictor, ColorType::Gray(16))?;
            roundtrip_case::<colortype::RGB8>(5, 3, compression, predictor, ColorType::RGB(8))?;
            roundtrip_case::<colortype::RGB16>(5, 3, compression, predictor, ColorType::RGB(16))?;
            roundtrip_case::<colortype::RGBA8>(5, 3, compression, predictor, ColorType::RGBA(8))?;
            roundtrip_case::<colortype::RGBA16>(5, 3, compression, predictor, ColorType::RGBA(16))?;
        }
    }
    Ok(())
}

#[test]
fn rgba_extra_samples_tag_roundtrip() -> TestResult {
    let samples: Vec<u8> = (0..16_u8).collect();
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?
        .with_compression(Compression::Deflate(DeflateLevel::Balanced))
        .with_predictor(Predictor::Horizontal);
    let mut image = encoder.new_image::<colortype::RGBA8>(2, 2)?;
    image.encoder().write_tag(
        Tag::ExtraSamples,
        &[ExtraSamples::UnassociatedAlpha.to_u16()][..],
    )?;
    image.write_data(&samples)?;
    let bytes = cursor.into_inner();
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.colortype()?, ColorType::RGBA(8));
    assert_eq!(
        decoder.get_tag_unsigned::<u16>(Tag::ExtraSamples)?,
        ExtraSamples::UnassociatedAlpha.to_u16()
    );
    assert_eq!(
        decoder.find_tag_unsigned_vec::<u16>(Tag::ExtraSamples)?,
        Some(vec![ExtraSamples::UnassociatedAlpha.to_u16()])
    );
    match decoder.read_image()? {
        DecodingResult::U8(values) => assert_eq!(values, samples),
        other => return Err(format!("unexpected result {other:?}").into()),
    }
    Ok(())
}

#[test]
fn encoder_rejects_bad_inputs_and_second_image() -> TestResult {
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?;
    assert!(matches!(
        encoder.write_image::<colortype::Gray8>(2, 2, &[1, 2, 3]),
        Err(Error::InvalidData(_))
    ));

    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?;
    assert!(encoder.write_image::<colortype::Gray8>(0, 2, &[]).is_err());
    assert!(encoder.new_image::<colortype::Gray8>(2, 0).is_err());

    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?;
    encoder.write_image::<colortype::Gray8>(1, 1, &[7])?;
    assert!(encoder.write_image::<colortype::Gray8>(1, 1, &[8]).is_err());
    assert!(encoder.write_tag(Tag::ExtraSamples, &[2]).is_err());
    Ok(())
}

#[test]
fn encoder_rejects_floating_point_predictor() -> TestResult {
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?.with_predictor(Predictor::FloatingPoint);
    assert!(matches!(
        encoder.write_image::<colortype::RGB8>(2, 1, &[0_u8; 6]),
        Err(Error::UnsupportedPredictor(3))
    ));
    Ok(())
}

#[test]
fn multi_strip_roundtrip_is_bounded_and_complete() -> TestResult {
    let width = 1024_u32;
    let height = 4096_u32;
    let samples: Vec<u8> = (0..width as usize * height as usize)
        .map(|index| u8::try_from((index.wrapping_mul(37).wrapping_add(11)) % 256).unwrap_or(0))
        .collect();
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?
        .with_compression(Compression::Deflate(DeflateLevel::Balanced))
        .with_predictor(Predictor::Horizontal);
    encoder.write_image::<colortype::Gray8>(width, height, &samples)?;
    let bytes = cursor.into_inner();
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    let offsets = decoder
        .find_tag_unsigned_vec::<u32>(Tag::StripOffsets)?
        .ok_or("missing StripOffsets")?;
    let counts = decoder
        .find_tag_unsigned_vec::<u32>(Tag::StripByteCounts)?
        .ok_or("missing StripByteCounts")?;
    assert!(offsets.len() > 1, "large image must use bounded strips");
    assert_eq!(offsets.len(), counts.len());
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    match decoder.read_image()? {
        DecodingResult::U8(pixels) => assert_eq!(pixels, samples),
        other => return Err(format!("unexpected result {other:?}").into()),
    }
    Ok(())
}

#[test]
fn directory_is_word_aligned_for_an_odd_strip() -> TestResult {
    let samples = [7_u8; 15];
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?;
    encoder.write_image::<colortype::Gray8>(5, 3, &samples)?;
    let bytes = cursor.into_inner();
    let ifd_offset = bytes
        .get(4..8)
        .ok_or("missing IFD offset")?
        .try_into()
        .map(u32::from_le_bytes)
        .map_err(|_| "bad IFD offset")?;
    assert_eq!(ifd_offset % 2, 0, "TIFF IFD must start on a word boundary");
    Ok(())
}
