//! Hand-built PNG streams: interlacing, filters, palettes, CRCs, limits.

mod support;

use std::io::Cursor;

use fc_png::{BitDepth, ColorType, DecodeOptions, Decoder, Limits, Transformations};
use support::{
    SIGNATURE, TestResult, adam7_raw, apply_filter, build_png, chunk, decode_first_frame,
    decode_first_frame_with, encode, ihdr,
};

/// Offset of a chunk's length field.
fn chunk_offset(bytes: &[u8], kind: [u8; 4]) -> Option<usize> {
    let mut position = 8_usize;
    while position.saturating_add(8) <= bytes.len() {
        let header: [u8; 4] = bytes.get(position..position + 4)?.try_into().ok()?;
        let length = usize::try_from(u32::from_be_bytes(header)).ok()?;
        if bytes.get(position + 4..position + 8)? == kind {
            return Some(position);
        }
        position = position.checked_add(12)?.checked_add(length)?;
    }
    None
}

/// Offset of a chunk's trailing CRC.
fn crc_offset(bytes: &[u8], kind: [u8; 4]) -> Option<usize> {
    let position = chunk_offset(bytes, kind)?;
    let header: [u8; 4] = bytes.get(position..position + 4)?.try_into().ok()?;
    let length = usize::try_from(u32::from_be_bytes(header)).ok()?;
    position.checked_add(8)?.checked_add(length)
}

#[test]
fn palette_expands_to_rgb_and_rgba() -> TestResult {
    let palette = [255_u8, 0, 0, 0, 255, 0, 0, 0, 255];
    // Two rows of three indices, each row prefixed by filter type None.
    let raw = [0_u8, 0, 1, 2, 0, 0, 1, 2];
    let plain = build_png(3, 2, 8, 3, 0, &[chunk(*b"PLTE", &palette)], &raw)?;
    let (indexed, ..) = decode_first_frame(&plain, Transformations::default())?;
    assert_eq!(indexed, vec![0, 1, 2, 0, 1, 2]);
    let (expanded, ..) = decode_first_frame(&plain, Transformations::EXPAND)?;
    assert_eq!(
        expanded,
        vec![
            255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255,
        ]
    );

    let with_alpha = build_png(
        3,
        2,
        8,
        3,
        0,
        &[chunk(*b"PLTE", &palette), chunk(*b"tRNS", &[10, 20])],
        &raw,
    )?;
    let (expanded, ..) = decode_first_frame(&with_alpha, Transformations::EXPAND)?;
    assert_eq!(
        expanded,
        vec![
            255, 0, 0, 10, 0, 255, 0, 20, 0, 0, 255, 255, 255, 0, 0, 10, 0, 255, 0, 20, 0, 0, 255,
            255,
        ]
    );

    let out_of_range = [0_u8, 0, 1, 3, 0, 0, 1, 2];
    let invalid = build_png(3, 2, 8, 3, 0, &[chunk(*b"PLTE", &palette)], &out_of_range)?;
    assert!(decode_first_frame(&invalid, Transformations::EXPAND).is_err());
    Ok(())
}

#[test]
fn sixteen_bit_samples_strip_to_high_byte() -> TestResult {
    let pixels = [
        0x12_u8, 0x34, 0xAB, 0xCD, 0x00, 0xFF, 0x80, 0x01, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54,
        0x32, 0x10,
    ];
    let bytes = encode(2, 1, ColorType::Rgba, BitDepth::Sixteen, &pixels)?;
    let (stripped, ..) = decode_first_frame(&bytes, Transformations::STRIP_16)?;
    assert_eq!(
        stripped,
        vec![0x12, 0xAB, 0x00, 0x80, 0xFE, 0xBA, 0x76, 0x32]
    );
    let (full, ..) = decode_first_frame(&bytes, Transformations::default())?;
    assert_eq!(full, pixels);
    Ok(())
}

#[test]
fn sub_byte_greyscale_expands_and_scales() -> TestResult {
    // 3x2 at 4 bits: rows [0,5,10] and [15,3,8].
    let raw = [0_u8, 0x05, 0xA0, 0, 0xF3, 0x80];
    let bytes = build_png(3, 2, 4, 0, 0, &[], &raw)?;
    let (unpacked, ..) = decode_first_frame(&bytes, Transformations::default())?;
    assert_eq!(unpacked, vec![0, 5, 10, 15, 3, 8]);
    let (expanded, ..) = decode_first_frame(&bytes, Transformations::EXPAND)?;
    assert_eq!(expanded, vec![0, 85, 170, 255, 51, 136]);

    // 8x1 at 1 bit: 1,0,0,1,0,1,1,0.
    let raw = [0_u8, 0x96];
    let bytes = build_png(8, 1, 1, 0, 0, &[], &raw)?;
    let (expanded, ..) = decode_first_frame(&bytes, Transformations::EXPAND)?;
    assert_eq!(expanded, vec![255, 0, 0, 255, 0, 255, 255, 0]);
    Ok(())
}

#[test]
fn sub_byte_greyscale_trns_expands_to_alpha() -> TestResult {
    // 4x1 at 1 bit: pixels 1,0,1,0 with tRNS value 1.
    let raw = [0_u8, 0b1010_0000];
    let trns = chunk(*b"tRNS", &[0, 1]);
    let bytes = build_png(4, 1, 1, 0, 0, &[trns], &raw)?;
    let (expanded, ..) = decode_first_frame(&bytes, Transformations::EXPAND)?;
    assert_eq!(expanded, vec![255, 0, 0, 255, 255, 0, 0, 255]);
    Ok(())
}

#[test]
fn greyscale_trns_expands_to_alpha() -> TestResult {
    // 2x1 at 16 bits: 0x1234 (transparent) and 0x5678.
    let raw = [0_u8, 0x12, 0x34, 0x56, 0x78];
    let trns = chunk(*b"tRNS", &[0x12, 0x34]);
    let bytes = build_png(2, 1, 16, 0, 0, &[trns], &raw)?;
    let (expanded, ..) = decode_first_frame(&bytes, Transformations::EXPAND)?;
    assert_eq!(expanded, vec![0x12, 0x34, 0, 0, 0x56, 0x78, 0xFF, 0xFF]);
    let (normalized, ..) = decode_first_frame(&bytes, Transformations::normalize_to_color8())?;
    assert_eq!(normalized, vec![0x12, 0, 0x56, 255]);
    Ok(())
}

#[test]
fn interlaced_still_decodes_pixel_exact() -> TestResult {
    let (width, height) = (5_u32, 5_u32);
    let image: Vec<u8> = (0..25_u8).map(|value| value.wrapping_mul(9)).collect();
    let raw = adam7_raw(width, height, 1, &image);
    let bytes = build_png(width, height, 8, 0, 1, &[], &raw)?;
    let (decoded, decoded_width, decoded_height) =
        decode_first_frame(&bytes, Transformations::default())?;
    assert_eq!((decoded_width, decoded_height), (width, height));
    assert_eq!(decoded, image);
    Ok(())
}

#[test]
fn all_five_filters_decode() -> TestResult {
    let (width, height) = (4_u32, 5_u32);
    let channels = 3_usize;
    let image: Vec<u8> = (0..60_u8).map(|value| value.wrapping_mul(7)).collect();
    let row_bytes = 4 * channels;
    let mut raw = Vec::new();
    let mut previous = vec![0_u8; row_bytes];
    for row in 0..5_usize {
        let start = row * row_bytes;
        let line = &image[start..start + row_bytes];
        let kind = u8::try_from(row).unwrap_or(0);
        raw.push(kind);
        raw.extend_from_slice(&apply_filter(kind, line, &previous, channels));
        previous.copy_from_slice(line);
    }
    let bytes = build_png(width, height, 8, 2, 0, &[], &raw)?;
    let (decoded, ..) = decode_first_frame(&bytes, Transformations::default())?;
    assert_eq!(decoded, image);
    Ok(())
}

#[test]
fn bad_critical_crc_is_rejected() -> TestResult {
    let bytes = encode(2, 2, ColorType::Rgb, BitDepth::Eight, &[7_u8; 12])?;
    let mut corrupt = bytes;
    let crc = crc_offset(&corrupt, *b"IHDR").ok_or("missing IHDR")?;
    corrupt[crc] ^= 0xFF;
    assert!(Decoder::new(Cursor::new(&corrupt)).read_info().is_err());
    Ok(())
}

#[test]
fn ancillary_crc_is_lenient_by_default_and_strict_on_request() -> TestResult {
    let mut bytes = SIGNATURE.to_vec();
    bytes.extend_from_slice(&ihdr(2, 1, 8, 0, 0));
    bytes.extend_from_slice(&chunk(*b"tEXt", b"key\0value"));
    let compressed = fc_deflate::zlib_compress(&[0_u8, 1, 2], fc_deflate::Compression::Default)?;
    bytes.extend_from_slice(&chunk(*b"IDAT", &compressed));
    bytes.extend_from_slice(&chunk(*b"IEND", &[]));
    let crc = crc_offset(&bytes, *b"tEXt").ok_or("missing tEXt")?;
    bytes[crc] ^= 0xFF;

    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    let mut buffer = [0_u8; 2];
    reader.next_frame(&mut buffer)?;

    let mut options = DecodeOptions::default();
    options.set_skip_ancillary_crc_failures(false);
    assert!(
        Decoder::new_with_options(Cursor::new(&bytes), options)
            .read_info()
            .is_err()
    );
    Ok(())
}

#[test]
fn bad_trns_crc_is_ignored_when_lenient() -> TestResult {
    let mut bytes = SIGNATURE.to_vec();
    bytes.extend_from_slice(&ihdr(2, 1, 8, 0, 0));
    bytes.extend_from_slice(&chunk(*b"tRNS", &[0, 1]));
    let compressed = fc_deflate::zlib_compress(&[0_u8, 1, 2], fc_deflate::Compression::Default)?;
    bytes.extend_from_slice(&chunk(*b"IDAT", &compressed));
    bytes.extend_from_slice(&chunk(*b"IEND", &[]));
    let crc = crc_offset(&bytes, *b"tRNS").ok_or("missing tRNS")?;
    bytes[crc] ^= 0xFF;
    let reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    assert!(reader.info().trns.is_none());
    Ok(())
}

#[test]
fn truncated_idat_is_rejected() -> TestResult {
    let bytes = encode(4, 4, ColorType::Rgba, BitDepth::Eight, &[3_u8; 64])?;
    let idat = chunk_offset(&bytes, *b"IDAT").ok_or("missing IDAT")?;
    let truncated = bytes.get(..idat + 10).ok_or("truncation point")?;
    let mut reader = Decoder::new(Cursor::new(truncated)).read_info()?;
    let mut buffer = [0_u8; 64];
    assert!(reader.next_frame(&mut buffer).is_err());
    Ok(())
}

#[test]
fn invalid_zlib_payload_is_rejected() -> TestResult {
    let mut bytes = SIGNATURE.to_vec();
    bytes.extend_from_slice(&ihdr(2, 2, 8, 6, 0));
    bytes.extend_from_slice(&chunk(*b"IDAT", &[0x78, 0x9C, 0xFF, 0xFF, 0xFF, 0xFF]));
    bytes.extend_from_slice(&chunk(*b"IEND", &[]));
    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    let mut buffer = [0_u8; 32];
    assert!(reader.next_frame(&mut buffer).is_err());
    Ok(())
}

#[test]
fn invalid_filter_type_is_rejected() -> TestResult {
    let raw = [7_u8, 1, 2, 3, 4];
    let bytes = build_png(1, 1, 8, 2, 0, &[], &raw)?;
    assert!(decode_first_frame(&bytes, Transformations::default()).is_err());
    Ok(())
}

#[test]
fn limits_bound_decompressed_size() -> TestResult {
    let bytes = encode(17, 5, ColorType::Rgba, BitDepth::Eight, &[1_u8; 340])?;
    let mut decoder = Decoder::new(Cursor::new(&bytes));
    decoder.set_limits(Limits { bytes: 8 });
    let mut reader = decoder.read_info()?;
    let mut buffer = vec![0_u8; reader.output_buffer_size().ok_or("buffer size")?];
    assert!(reader.next_frame(&mut buffer).is_err());
    Ok(())
}

#[test]
fn default_limits_are_unset() {
    assert_eq!(Limits::default().bytes, usize::MAX);
}

#[test]
fn oversized_trns_length_is_rejected_before_reading() {
    let mut bytes = SIGNATURE.to_vec();
    bytes.extend_from_slice(&ihdr(2, 1, 8, 0, 0));
    // tRNS header claims 2^31-1 payload bytes but carries none of them.
    bytes.extend_from_slice(&0x7FFF_FFFF_u32.to_be_bytes());
    bytes.extend_from_slice(b"tRNS");
    assert!(matches!(
        Decoder::new(Cursor::new(&bytes)).read_info(),
        Err(fc_png::DecodingError::Format(_))
    ));
}

#[test]
fn invalid_colour_depth_combination_is_rejected() -> TestResult {
    // Truecolour cannot be 4 bits deep.
    let bytes = build_png(1, 1, 4, 2, 0, &[], &[0_u8, 0])?;
    assert!(Decoder::new(Cursor::new(&bytes)).read_info().is_err());
    Ok(())
}

#[test]
fn indexed_without_palette_is_rejected() -> TestResult {
    let bytes = build_png(1, 1, 8, 3, 0, &[], &[0_u8, 0])?;
    assert!(Decoder::new(Cursor::new(&bytes)).read_info().is_err());
    Ok(())
}

#[test]
fn finish_consumes_trailing_chunks_and_checks_crc() -> TestResult {
    let bytes = encode(2, 2, ColorType::Rgb, BitDepth::Eight, &[5_u8; 12])?;
    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    let mut buffer = [0_u8; 12];
    reader.next_frame(&mut buffer)?;
    reader.finish()?;

    let mut corrupt = bytes;
    let crc = crc_offset(&corrupt, *b"IEND").ok_or("missing IEND")?;
    corrupt[crc] ^= 0xFF;
    let mut reader = Decoder::new(Cursor::new(&corrupt)).read_info()?;
    let mut buffer = [0_u8; 12];
    reader.next_frame(&mut buffer)?;
    assert!(reader.finish().is_err());
    Ok(())
}

#[test]
fn unsupported_interlace_method_is_rejected() -> TestResult {
    let bytes = build_png(1, 1, 8, 0, 2, &[], &[0_u8, 0])?;
    assert!(Decoder::new(Cursor::new(&bytes)).read_info().is_err());
    Ok(())
}

#[test]
fn decode_options_are_accepted() -> TestResult {
    let bytes = encode(1, 1, ColorType::Rgb, BitDepth::Eight, &[1, 2, 3])?;
    let mut options = DecodeOptions::default();
    options.set_skip_ancillary_crc_failures(false);
    let (decoded, ..) = decode_first_frame_with(&bytes, Transformations::default(), options)?;
    assert_eq!(decoded, vec![1, 2, 3]);
    Ok(())
}

#[test]
fn truncated_stream_errors_on_finish() -> TestResult {
    let bytes = encode(2, 2, ColorType::Rgb, BitDepth::Eight, &[9_u8; 12])?;
    let iend = chunk_offset(&bytes, *b"IEND").ok_or("missing IEND")?;
    let truncated = bytes.get(..iend).ok_or("truncation point")?;
    let mut reader = Decoder::new(Cursor::new(truncated)).read_info()?;
    assert!(reader.finish().is_err());
    Ok(())
}
