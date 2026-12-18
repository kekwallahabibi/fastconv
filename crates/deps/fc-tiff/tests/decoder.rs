//! Hand-built TIFF fixtures: endianness, `BigTIFF`, tiles, planar data,
//! predictors, sub-byte packing and malformed streams.

use std::io::Cursor;

use fc_tiff::decoder::{Decoder, DecodingResult, DecodingSampleType};
use fc_tiff::encoder::{Compression, DeflateLevel, TiffEncoder, colortype};
use fc_tiff::{ColorType, Error, Tag};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
    Little,
    Big,
}

#[derive(Debug, Clone)]
struct RawEntry {
    tag: u16,
    field_type: u16,
    count: u64,
    value: Vec<u8>,
}

fn type_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        _ => 8,
    }
}

fn entry(tag: Tag, field_type: u16, value: Vec<u8>) -> RawEntry {
    let count = u64::try_from(value.len()).unwrap_or(0) / type_size(field_type);
    RawEntry {
        tag: tag.code(),
        field_type,
        count,
        value,
    }
}

fn shorts(order: Order, tag: Tag, values: &[u16]) -> RawEntry {
    let mut value = Vec::new();
    for item in values {
        match order {
            Order::Little => value.extend_from_slice(&item.to_le_bytes()),
            Order::Big => value.extend_from_slice(&item.to_be_bytes()),
        }
    }
    entry(tag, 3, value)
}

fn longs(order: Order, tag: Tag, values: &[u32]) -> RawEntry {
    let mut value = Vec::new();
    for item in values {
        match order {
            Order::Little => value.extend_from_slice(&item.to_le_bytes()),
            Order::Big => value.extend_from_slice(&item.to_be_bytes()),
        }
    }
    entry(tag, 4, value)
}

fn long8s(order: Order, tag: Tag, values: &[u64]) -> RawEntry {
    let mut value = Vec::new();
    for item in values {
        match order {
            Order::Little => value.extend_from_slice(&item.to_le_bytes()),
            Order::Big => value.extend_from_slice(&item.to_be_bytes()),
        }
    }
    entry(tag, 16, value)
}

fn push_u16(out: &mut Vec<u8>, order: Order, value: u16) {
    match order {
        Order::Little => out.extend_from_slice(&value.to_le_bytes()),
        Order::Big => out.extend_from_slice(&value.to_be_bytes()),
    }
}

fn push_u32(out: &mut Vec<u8>, order: Order, value: u32) {
    match order {
        Order::Little => out.extend_from_slice(&value.to_le_bytes()),
        Order::Big => out.extend_from_slice(&value.to_be_bytes()),
    }
}

fn push_u64(out: &mut Vec<u8>, order: Order, value: u64) {
    match order {
        Order::Little => out.extend_from_slice(&value.to_le_bytes()),
        Order::Big => out.extend_from_slice(&value.to_be_bytes()),
    }
}

fn write_header(out: &mut Vec<u8>, order: Order, big: bool, ifd_offset: usize) {
    match order {
        Order::Little => out.extend_from_slice(b"II"),
        Order::Big => out.extend_from_slice(b"MM"),
    }
    push_u16(out, order, if big { 43 } else { 42 });
    if big {
        push_u16(out, order, 8);
        push_u16(out, order, 0);
        push_u64(out, order, u64::try_from(ifd_offset).unwrap_or(0));
    } else {
        push_u32(out, order, u32::try_from(ifd_offset).unwrap_or(0));
    }
}

fn write_entry(
    out: &mut Vec<u8>,
    order: Order,
    big: bool,
    item: &RawEntry,
    external_offset: usize,
) {
    let inline = if big { 8 } else { 4 };
    push_u16(out, order, item.tag);
    push_u16(out, order, item.field_type);
    if big {
        push_u64(out, order, item.count);
    } else {
        push_u32(out, order, u32::try_from(item.count).unwrap_or(0));
    }
    if item.value.len() <= inline {
        let mut field = vec![0_u8; inline];
        field[..item.value.len()].copy_from_slice(&item.value);
        out.extend_from_slice(&field);
    } else if big {
        push_u64(out, order, u64::try_from(external_offset).unwrap_or(0));
    } else {
        push_u32(out, order, u32::try_from(external_offset).unwrap_or(0));
    }
}

fn assemble(order: Order, big: bool, blocks: &[Vec<u8>], entries_in: &[RawEntry]) -> Vec<u8> {
    let mut entries: Vec<RawEntry> = entries_in.to_vec();
    entries.sort_by_key(|item| item.tag);
    let header_len = if big { 16_usize } else { 8 };
    let count_bytes = if big { 8_usize } else { 2 };
    let entry_size = if big { 20_usize } else { 12 };
    let next_bytes = if big { 8 } else { 4 };
    let data_len: usize = blocks.iter().map(Vec::len).sum();
    let ifd_offset = header_len + data_len;
    let inline = if big { 8 } else { 4 };
    let external_start = ifd_offset + count_bytes + entries.len() * entry_size + next_bytes;
    let mut external_offsets = Vec::new();
    let mut running = external_start;
    for item in &entries {
        if item.value.len() > inline {
            external_offsets.push(running);
            running += item.value.len();
        } else {
            external_offsets.push(0);
        }
    }
    let mut bytes = Vec::new();
    write_header(&mut bytes, order, big, ifd_offset);
    debug_assert_eq!(bytes.len(), header_len);
    for block in blocks {
        bytes.extend_from_slice(block);
    }
    if big {
        push_u64(&mut bytes, order, u64::try_from(entries.len()).unwrap_or(0));
    } else {
        push_u16(&mut bytes, order, u16::try_from(entries.len()).unwrap_or(0));
    }
    for (item, external_offset) in entries.iter().zip(external_offsets.iter()) {
        write_entry(&mut bytes, order, big, item, *external_offset);
    }
    bytes.extend_from_slice(&vec![0_u8; next_bytes]);
    for item in &entries {
        if item.value.len() > inline {
            bytes.extend_from_slice(&item.value);
        }
    }
    bytes
}

#[allow(clippy::too_many_arguments)]
fn single_strip(
    order: Order,
    big: bool,
    width: u32,
    height: u32,
    bits: u16,
    spp: u16,
    photometric: u16,
    compression: u16,
    predictor: u16,
    strip: &[u8],
    extra: &[RawEntry],
) -> Vec<u8> {
    let header_len = if big { 16_u64 } else { 8 };
    let mut entries = vec![
        longs(order, Tag::ImageWidth, &[width]),
        longs(order, Tag::ImageLength, &[height]),
        shorts(order, Tag::BitsPerSample, &vec![bits; usize::from(spp)]),
        shorts(order, Tag::Compression, &[compression]),
        shorts(order, Tag::PhotometricInterpretation, &[photometric]),
        shorts(order, Tag::SamplesPerPixel, &[spp]),
        shorts(order, Tag::PlanarConfiguration, &[1]),
        shorts(order, Tag::Predictor, &[predictor]),
    ];
    if big {
        entries.push(long8s(order, Tag::StripOffsets, &[header_len]));
        entries.push(long8s(
            order,
            Tag::StripByteCounts,
            &[u64::try_from(strip.len()).unwrap_or(0)],
        ));
        entries.push(long8s(order, Tag::RowsPerStrip, &[u64::from(height)]));
    } else {
        entries.push(longs(
            order,
            Tag::StripOffsets,
            &[u32::try_from(header_len).unwrap_or(0)],
        ));
        entries.push(longs(
            order,
            Tag::StripByteCounts,
            &[u32::try_from(strip.len()).unwrap_or(0)],
        ));
        entries.push(longs(order, Tag::RowsPerStrip, &[height]));
    }
    entries.extend_from_slice(extra);
    assemble(order, big, &[strip.to_vec()], &entries)
}

fn decode_u8(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let mut decoder = Decoder::new(Cursor::new(bytes))?;
    match decoder.read_image()? {
        DecodingResult::U8(samples) => Ok(samples),
        other => Err(Error::InvalidData(format!(
            "unexpected decoding result {other:?}"
        ))),
    }
}

#[test]
fn big_endian_classic_gray8_short_inline() -> TestResult {
    let bytes = single_strip(
        Order::Big,
        false,
        3,
        2,
        8,
        1,
        1,
        1,
        1,
        &[0, 10, 20, 30, 40, 50],
        &[],
    );
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.dimensions()?, (3, 2));
    assert_eq!(decoder.colortype()?, ColorType::Gray(8));
    assert_eq!(decode_u8(&bytes)?, [0, 10, 20, 30, 40, 50]);
    Ok(())
}

#[test]
fn bigtiff_gray8_decode() -> TestResult {
    let bytes = single_strip(Order::Little, true, 2, 2, 8, 1, 1, 1, 1, &[9, 8, 7, 6], &[]);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.dimensions()?, (2, 2));
    assert_eq!(decoder.colortype()?, ColorType::Gray(8));
    assert_eq!(decode_u8(&bytes)?, [9, 8, 7, 6]);
    Ok(())
}

#[test]
fn big_endian_16bit_decode() -> TestResult {
    let strip = [0x12_u8, 0x34, 0xAB, 0xCD];
    let bytes = single_strip(Order::Big, false, 2, 1, 16, 1, 1, 1, 1, &strip, &[]);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.colortype()?, ColorType::Gray(16));
    match decoder.read_image()? {
        DecodingResult::U16(samples) => assert_eq!(samples, [0x1234_u16, 0xABCD]),
        other => return Err(format!("unexpected result {other:?}").into()),
    }
    Ok(())
}

#[test]
fn tiled_chunky_rgb8_crops_padding() -> TestResult {
    // 3x3 RGB, 2x2 tiles. Pad samples are 99 and must be cropped.
    let original: Vec<u8> = (0..27_u8).collect();
    let px = |x: usize, y: usize| -> [u8; 3] {
        let base = (y * 3 + x) * 3;
        [original[base], original[base + 1], original[base + 2]]
    };
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    for tile_y in 0..2_usize {
        for tile_x in 0..2_usize {
            let mut block = Vec::new();
            for dy in 0..2_usize {
                for dx in 0..2_usize {
                    let x = tile_x * 2 + dx;
                    let y = tile_y * 2 + dy;
                    if x < 3 && y < 3 {
                        block.extend_from_slice(&px(x, y));
                    } else {
                        block.extend_from_slice(&[99, 99, 99]);
                    }
                }
            }
            blocks.push(block);
        }
    }
    let entries = vec![
        longs(Order::Little, Tag::ImageWidth, &[3]),
        longs(Order::Little, Tag::ImageLength, &[3]),
        shorts(Order::Little, Tag::BitsPerSample, &[8, 8, 8]),
        shorts(Order::Little, Tag::Compression, &[1]),
        shorts(Order::Little, Tag::PhotometricInterpretation, &[2]),
        shorts(Order::Little, Tag::SamplesPerPixel, &[3]),
        shorts(Order::Little, Tag::PlanarConfiguration, &[1]),
        longs(Order::Little, Tag::TileWidth, &[2]),
        longs(Order::Little, Tag::TileLength, &[2]),
        longs(Order::Little, Tag::TileOffsets, &[8, 20, 32, 44]),
        longs(Order::Little, Tag::TileByteCounts, &[12, 12, 12, 12]),
    ];
    let bytes = assemble(Order::Little, false, &blocks, &entries);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.colortype()?, ColorType::RGB(8));
    assert_eq!(decode_u8(&bytes)?, original);
    Ok(())
}

#[test]
fn planar_strips_deinterleave_to_chunky() -> TestResult {
    // 2x2 RGB planar: R plane, G plane, B plane, one strip each.
    let blocks = vec![
        vec![1_u8, 2, 3, 4],
        vec![10_u8, 20, 30, 40],
        vec![100_u8, 110, 120, 130],
    ];
    let entries = vec![
        longs(Order::Little, Tag::ImageWidth, &[2]),
        longs(Order::Little, Tag::ImageLength, &[2]),
        shorts(Order::Little, Tag::BitsPerSample, &[8, 8, 8]),
        shorts(Order::Little, Tag::Compression, &[1]),
        shorts(Order::Little, Tag::PhotometricInterpretation, &[2]),
        shorts(Order::Little, Tag::SamplesPerPixel, &[3]),
        shorts(Order::Little, Tag::PlanarConfiguration, &[2]),
        longs(Order::Little, Tag::StripOffsets, &[8, 12, 16]),
        longs(Order::Little, Tag::StripByteCounts, &[4, 4, 4]),
    ];
    let bytes = assemble(Order::Little, false, &blocks, &entries);
    let expected = vec![1_u8, 10, 100, 2, 20, 110, 3, 30, 120, 4, 40, 130];
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.image_buffer_layout()?.planes, 1);
    assert_eq!(decode_u8(&bytes)?, expected);
    let mut direct = Decoder::new(Cursor::new(&bytes))?;
    let mut buf = vec![0_u8; 12];
    direct.read_image_bytes(&mut buf)?;
    assert_eq!(buf, expected);
    let mut short = Decoder::new(Cursor::new(&bytes))?;
    assert!(short.read_image_bytes(&mut [0_u8; 3]).is_err());
    Ok(())
}

#[test]
fn palette_and_cmyk_decode_raw_samples() -> TestResult {
    let palette = single_strip(Order::Little, false, 2, 1, 8, 1, 3, 1, 1, &[0, 1], &[]);
    let mut decoder = Decoder::new(Cursor::new(&palette))?;
    assert_eq!(decoder.colortype()?, ColorType::Palette(8));
    assert_eq!(decode_u8(&palette)?, [0, 1]);

    let cmyk = single_strip(
        Order::Little,
        false,
        1,
        1,
        8,
        4,
        5,
        1,
        1,
        &[10, 20, 30, 40],
        &[],
    );
    let mut decoder = Decoder::new(Cursor::new(&cmyk))?;
    assert_eq!(decoder.colortype()?, ColorType::CMYK(8));
    assert_eq!(decode_u8(&cmyk)?, [10, 20, 30, 40]);
    Ok(())
}

#[test]
fn horizontal_predictor_hand_built_strip() -> TestResult {
    // Original RGB row differs pixel-wise by stride 3.
    let differenced = [10_u8, 20, 30, 5, 5, 5, 85, 85, 85];
    let bytes = single_strip(Order::Little, false, 3, 1, 8, 3, 2, 1, 2, &differenced, &[]);
    assert_eq!(decode_u8(&bytes)?, [10, 20, 30, 15, 25, 35, 100, 110, 120]);
    Ok(())
}

#[test]
fn one_and_four_bit_packed_gray() -> TestResult {
    let one_bit = single_strip(Order::Little, false, 8, 1, 1, 1, 1, 1, 1, &[0xB2], &[]);
    let mut decoder = Decoder::new(Cursor::new(&one_bit))?;
    assert_eq!(decoder.colortype()?, ColorType::Gray(1));
    assert_eq!(decode_u8(&one_bit)?, [0xB2]);

    let four_bit = single_strip(
        Order::Little,
        false,
        4,
        2,
        4,
        1,
        1,
        1,
        1,
        &[0x12, 0x34, 0xF0, 0x87],
        &[],
    );
    let mut decoder = Decoder::new(Cursor::new(&four_bit))?;
    assert_eq!(decoder.colortype()?, ColorType::Gray(4));
    assert_eq!(decode_u8(&four_bit)?, [0x12, 0x34, 0xF0, 0x87]);

    // FillOrder 2 stores the same pixels LSB-first; output normalizes to MSB.
    let lsb = single_strip(
        Order::Little,
        false,
        8,
        1,
        1,
        1,
        1,
        1,
        1,
        &[0x4D],
        &[shorts(Order::Little, Tag::FillOrder, &[2])],
    );
    assert_eq!(decode_u8(&lsb)?, [0xB2]);

    // FillOrder 2 reverses bits within each byte, not within a 4-bit sample.
    let lsb4 = single_strip(
        Order::Little,
        false,
        2,
        1,
        4,
        1,
        1,
        1,
        1,
        &[0xC5],
        &[shorts(Order::Little, Tag::FillOrder, &[2])],
    );
    assert_eq!(decode_u8(&lsb4)?, [0xA3]);
    Ok(())
}

#[test]
fn malformed_headers_error() {
    let bytes = single_strip(Order::Little, false, 1, 1, 8, 1, 1, 1, 1, &[42], &[]);
    let mut bad_magic = bytes.clone();
    if let Some(slot) = bad_magic.get_mut(2) {
        *slot = 99;
    }
    assert!(matches!(
        Decoder::new(Cursor::new(&bad_magic)),
        Err(Error::InvalidData(_))
    ));
    assert!(matches!(
        Decoder::new(Cursor::new(b"II")),
        Err(Error::Truncated)
    ));
    assert!(Decoder::new(Cursor::new(&bytes[..4])).is_err());
    // IFD offset past EOF.
    let mut past = bytes.clone();
    if let Some(slot) = past.get_mut(4..8) {
        slot.copy_from_slice(&9999_u32.to_le_bytes());
    }
    assert!(Decoder::new(Cursor::new(&past)).is_err());
}

#[test]
fn strip_past_eof_and_block_count_mismatch_error() -> TestResult {
    // StripOffsets points far beyond the file.
    let mut entries = vec![
        longs(Order::Little, Tag::ImageWidth, &[1]),
        longs(Order::Little, Tag::ImageLength, &[1]),
        shorts(Order::Little, Tag::BitsPerSample, &[8]),
        shorts(Order::Little, Tag::Compression, &[1]),
        shorts(Order::Little, Tag::PhotometricInterpretation, &[1]),
        shorts(Order::Little, Tag::SamplesPerPixel, &[1]),
        longs(Order::Little, Tag::StripOffsets, &[9999]),
        longs(Order::Little, Tag::StripByteCounts, &[1]),
    ];
    let bytes = assemble(Order::Little, false, &[vec![7]], &entries);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert!(matches!(decoder.read_image(), Err(Error::Truncated)));

    // Two strip offsets for a single-strip image.
    entries = vec![
        longs(Order::Little, Tag::ImageWidth, &[1]),
        longs(Order::Little, Tag::ImageLength, &[1]),
        shorts(Order::Little, Tag::BitsPerSample, &[8]),
        shorts(Order::Little, Tag::Compression, &[1]),
        shorts(Order::Little, Tag::PhotometricInterpretation, &[1]),
        shorts(Order::Little, Tag::SamplesPerPixel, &[1]),
        longs(Order::Little, Tag::StripOffsets, &[8, 9]),
        longs(Order::Little, Tag::StripByteCounts, &[1, 1]),
    ];
    let bytes = assemble(Order::Little, false, &[vec![7]], &entries);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert!(decoder.read_image().is_err());
    Ok(())
}

#[test]
fn unsupported_compression_and_predictor_error() -> TestResult {
    let bad_compression = single_strip(Order::Little, false, 1, 1, 8, 1, 1, 32947, 1, &[1], &[]);
    let mut decoder = Decoder::new(Cursor::new(&bad_compression))?;
    assert!(matches!(
        decoder.read_image(),
        Err(Error::UnsupportedCompression(32947))
    ));

    let bad_predictor = single_strip(Order::Little, false, 1, 1, 8, 1, 1, 1, 99, &[1], &[]);
    let mut decoder = Decoder::new(Cursor::new(&bad_predictor))?;
    assert!(matches!(
        decoder.read_image(),
        Err(Error::UnsupportedPredictor(99))
    ));
    Ok(())
}

fn encoded_strip(compression: Compression) -> TestResult {
    // Encode a larger image, then reuse its strip in a 1x1 claim so the
    // decompressed block expands past the expected size.
    let samples: Vec<u8> = (0..12_u8).collect();
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?.with_compression(compression);
    encoder.write_image::<colortype::RGB8>(4, 1, &samples)?;
    let bytes = cursor.into_inner();
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    let offset = usize::try_from(decoder.get_tag_unsigned::<u32>(Tag::StripOffsets)?).unwrap_or(0);
    let count =
        usize::try_from(decoder.get_tag_unsigned::<u32>(Tag::StripByteCounts)?).unwrap_or(0);
    let strip = bytes
        .get(offset..offset.saturating_add(count))
        .ok_or("encoded strip out of range")?
        .to_vec();
    let code = match compression {
        Compression::Lzw => 5_u16,
        Compression::Deflate(_) => 8,
        Compression::PackBits => 32773,
        Compression::Uncompressed => 1,
    };
    let claimed = single_strip(Order::Little, false, 1, 1, 8, 1, 1, code, 1, &strip, &[]);
    let mut decoder = Decoder::new(Cursor::new(&claimed))?;
    assert!(decoder.read_image().is_err(), "expanding block must error");
    Ok(())
}

#[test]
fn lzw_and_deflate_expansion_past_expected_errors() -> TestResult {
    encoded_strip(Compression::Lzw)?;
    encoded_strip(Compression::Deflate(DeflateLevel::Balanced))?;
    Ok(())
}

#[test]
fn truncated_prefixes_error_without_panicking() -> TestResult {
    let samples = [3_u8, 1, 4, 1, 5, 9];
    let mut cursor = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut cursor)?.with_compression(Compression::PackBits);
    encoder.write_image::<colortype::Gray8>(3, 2, &samples)?;
    let bytes = cursor.into_inner();
    let mut failures = 0_usize;
    for cut in 0..bytes.len() {
        let slice = &bytes[..cut];
        let outcome = Decoder::new(Cursor::new(slice)).and_then(|mut decoder| decoder.read_image());
        if outcome.is_err() {
            failures = failures.saturating_add(1);
        }
    }
    assert!(failures > 0);
    Ok(())
}

#[test]
fn gray12_containers_use_u16_path() -> TestResult {
    // 12-bit samples are stored in 16-bit containers, little-endian.
    let strip = [0xBC_u8, 0x0A, 0x23, 0x01];
    let bytes = single_strip(Order::Little, false, 2, 1, 12, 1, 1, 1, 1, &strip, &[]);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert_eq!(decoder.colortype()?, ColorType::Gray(12));
    let layout = decoder.image_buffer_layout()?;
    assert_eq!(layout.sample_type, Some(DecodingSampleType::U16));
    assert_eq!(layout.complete_len, 4);
    assert_eq!(layout.row_stride.map(std::num::NonZeroUsize::get), Some(4));
    match decoder.read_image()? {
        DecodingResult::U16(samples) => assert_eq!(samples, [0x0ABC_u16, 0x0123]),
        other => return Err(format!("unexpected result {other:?}").into()),
    }
    Ok(())
}

#[test]
fn white_is_zero_inverts_unsigned_gray_samples() -> TestResult {
    let gray8 = single_strip(
        Order::Little,
        false,
        3,
        1,
        8,
        1,
        0,
        1,
        1,
        &[0, 128, 255],
        &[],
    );
    assert_eq!(decode_u8(&gray8)?, [255, 127, 0]);

    let strip = [0x00_u8, 0x00, 0xFF, 0xFF, 0x0F, 0x0F];
    let gray16 = single_strip(Order::Little, false, 3, 1, 16, 1, 0, 1, 1, &strip, &[]);
    let mut decoder = Decoder::new(Cursor::new(&gray16))?;
    match decoder.read_image()? {
        DecodingResult::U16(samples) => {
            assert_eq!(samples, [0xFFFF_u16, 0x0000, 0xF0F0]);
        }
        other => return Err(format!("unexpected result {other:?}").into()),
    }

    // Stored packed bits 10110010 invert per pixel to 01001101.
    let one_bit = single_strip(Order::Little, false, 8, 1, 1, 1, 0, 1, 1, &[0xB2], &[]);
    assert_eq!(decode_u8(&one_bit)?, [0x4D]);
    Ok(())
}

#[test]
fn white_is_zero_keeps_gray_alpha_unchanged() -> TestResult {
    let chunky = single_strip(
        Order::Little,
        false,
        3,
        1,
        8,
        2,
        0,
        1,
        1,
        &[0, 10, 128, 20, 255, 30],
        &[],
    );
    let mut decoder = Decoder::new(Cursor::new(&chunky))?;
    assert_eq!(decoder.colortype()?, ColorType::GrayA(8));
    assert_eq!(decode_u8(&chunky)?, [255, 10, 127, 20, 0, 30]);

    // Planar GrayA: plane 0 is gray, plane 1 is alpha.
    let blocks = vec![vec![0_u8, 128, 255], vec![10_u8, 20, 30]];
    let entries = vec![
        longs(Order::Little, Tag::ImageWidth, &[3]),
        longs(Order::Little, Tag::ImageLength, &[1]),
        shorts(Order::Little, Tag::BitsPerSample, &[8, 8]),
        shorts(Order::Little, Tag::Compression, &[1]),
        shorts(Order::Little, Tag::PhotometricInterpretation, &[0]),
        shorts(Order::Little, Tag::SamplesPerPixel, &[2]),
        shorts(Order::Little, Tag::PlanarConfiguration, &[2]),
        longs(Order::Little, Tag::StripOffsets, &[8, 11]),
        longs(Order::Little, Tag::StripByteCounts, &[3, 3]),
    ];
    let planar = assemble(Order::Little, false, &blocks, &entries);
    assert_eq!(decode_u8(&planar)?, [255, 10, 127, 20, 0, 30]);
    Ok(())
}

#[test]
fn oversized_tile_block_rejected_before_decompression() -> TestResult {
    // A 24000x24000 tile grid claims a 576 MiB decompressed block for a 1x1
    // image; the cap must fire from the grid alone, before reading the block.
    let entries = vec![
        longs(Order::Little, Tag::ImageWidth, &[1]),
        longs(Order::Little, Tag::ImageLength, &[1]),
        shorts(Order::Little, Tag::BitsPerSample, &[8]),
        shorts(Order::Little, Tag::Compression, &[32773]),
        shorts(Order::Little, Tag::PhotometricInterpretation, &[1]),
        shorts(Order::Little, Tag::SamplesPerPixel, &[1]),
        longs(Order::Little, Tag::TileWidth, &[24_000]),
        longs(Order::Little, Tag::TileLength, &[24_000]),
        longs(Order::Little, Tag::TileOffsets, &[8]),
        longs(Order::Little, Tag::TileByteCounts, &[4]),
    ];
    let bytes = assemble(Order::Little, false, &[vec![0x81, 42, 0x81, 42]], &entries);
    let mut decoder = Decoder::new(Cursor::new(&bytes))?;
    assert!(matches!(decoder.read_image(), Err(Error::LimitExceeded)));
    Ok(())
}
