//! Raw-byte decoder fixtures: interlacing, headers, malformed streams, limits.

use std::io::{Cursor, Error as IoError};

use fc_gif::{ColorOutput, DecodeOptions, Encoder, Error, Frame, MemoryLimit, Repeat};
use std::num::NonZeroU64;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn missing() -> IoError {
    IoError::other("GIF contains no frame")
}

/// Packs codes LSB-first, each with its own bit width.
fn pack(codes: &[(u16, u8)]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut accumulator = 0_u32;
    let mut bits = 0_u8;
    for &(code, width) in codes {
        accumulator |= u32::from(code) << bits;
        bits += width;
        while bits >= 8 {
            bytes.push(u8::try_from(accumulator & 0xFF).unwrap_or(0));
            accumulator >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        bytes.push(u8::try_from(accumulator & 0xFF).unwrap_or(0));
    }
    bytes
}

fn header(width: u16, height: u16, palette: &[u8]) -> Vec<u8> {
    let mut bytes = b"GIF89a".to_vec();
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    if palette.is_empty() {
        bytes.extend_from_slice(&[0, 0, 0]);
    } else {
        let entries = palette.len() / 3;
        let bits = u8::try_from(entries.trailing_zeros().saturating_sub(1)).unwrap_or(0);
        bytes.push(0x80 | bits);
        bytes.extend_from_slice(&[0, 0]);
        bytes.extend_from_slice(palette);
    }
    bytes
}

fn descriptor(left: u16, top: u16, width: u16, height: u16, packed: u8) -> Vec<u8> {
    let mut bytes = vec![0x2C];
    bytes.extend_from_slice(&left.to_le_bytes());
    bytes.extend_from_slice(&top.to_le_bytes());
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes.push(packed);
    bytes
}

fn image_data(min_code_size: u8, codes: &[(u16, u8)]) -> Vec<u8> {
    let payload = pack(codes);
    let mut bytes = vec![min_code_size];
    for chunk in payload.chunks(255) {
        bytes.push(u8::try_from(chunk.len()).unwrap_or(255));
        bytes.extend_from_slice(chunk);
    }
    bytes.push(0);
    bytes
}

#[test]
fn interlaced_frames_deinterlace_in_pass_order() -> TestResult {
    let palette: Vec<u8> = (0..=255_u8)
        .flat_map(|value| [value, value, value])
        .collect();
    let mut bytes = header(3, 5, &palette);
    bytes.extend_from_slice(&descriptor(0, 0, 3, 5, 0x40));
    // Interlaced row order for height 5: passes 0,8 / 4,8 / 2,4 / 1,2.
    let mut codes = vec![(256_u16, 9_u8)];
    for row in [0_u16, 4, 2, 1, 3] {
        for _ in 0..3 {
            codes.push((row, 9));
        }
    }
    codes.push((257, 9));
    bytes.extend_from_slice(&image_data(8, &codes));
    bytes.push(0x3B);

    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    let frame = decoder.read_next_frame()?.ok_or_else(missing)?;
    assert_eq!((frame.width, frame.height), (3, 5));
    for row in 0..5_usize {
        for column in 0..3_usize {
            let offset = (row * 3 + column) * 4;
            let expected = u8::try_from(row).unwrap_or(0);
            assert_eq!(
                &frame.buffer[offset..offset + 4],
                &[expected, expected, expected, 255],
                "row {row}"
            );
        }
    }

    let mut options = DecodeOptions::new();
    options.set_color_output(ColorOutput::Indexed);
    let mut decoder = options.read_info(Cursor::new(&bytes))?;
    let indexed = decoder.read_next_frame()?.ok_or_else(missing)?;
    for row in 0..5_usize {
        for column in 0..3_usize {
            assert_eq!(
                indexed.buffer[row * 3 + column],
                u8::try_from(row).unwrap_or(0)
            );
        }
    }
    Ok(())
}

#[test]
fn gif87a_header_is_accepted() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 1, 1, &[0, 0, 0, 255, 255, 255])?;
    encoder.write_frame(&Frame::from_indexed_pixels(1, 1, vec![1], None))?;
    encoder.into_inner()?;
    bytes[3..6].copy_from_slice(b"87a");
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    let frame = decoder.read_next_frame()?.ok_or_else(missing)?;
    assert_eq!(&frame.buffer[..], &[255, 255, 255, 255]);
    Ok(())
}

#[test]
fn garbage_and_truncated_streams_error_without_panicking() -> TestResult {
    assert!(matches!(
        DecodeOptions::new().read_info(Cursor::new(b"NOTAGIF")),
        Err(Error::InvalidHeader)
    ));
    assert!(matches!(
        DecodeOptions::new().read_info(Cursor::new(b"GIF8")),
        Err(Error::Truncated)
    ));
    assert!(matches!(
        DecodeOptions::new().read_info(Cursor::new(b"GIF89a")),
        Err(Error::Truncated)
    ));

    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 2, 2, &[0, 0, 0, 255, 255, 255])?;
    encoder.write_frame(&Frame::from_indexed_pixels(2, 2, vec![0, 1, 1, 0], None))?;
    encoder.into_inner()?;
    // Every prefix must terminate with Ok or Err, never a panic.
    let mut failures = 0_usize;
    for cut in 0..bytes.len() {
        let outcome = DecodeOptions::new()
            .read_info(Cursor::new(&bytes[..cut]))
            .and_then(|mut decoder| {
                while decoder.next_frame_info()?.is_some() {}
                Ok(())
            });
        if outcome.is_err() {
            failures = failures.saturating_add(1);
        }
    }
    assert!(failures > 0, "truncated prefixes must report errors");
    // A cut inside the image data fails during frame decoding.
    let cut = bytes.len().saturating_sub(2);
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes[..cut]))?;
    assert!(decoder.read_next_frame().is_err());
    Ok(())
}

#[test]
fn oversized_frame_hits_memory_limit() -> TestResult {
    let mut bytes = header(65535, 65535, &[0, 0, 0, 255, 255, 255]);
    bytes.extend_from_slice(&descriptor(0, 0, 65535, 65535, 0));
    bytes.push(2);
    bytes.extend_from_slice(&[1, 0x00, 0x00]);
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert!(matches!(
        decoder.next_frame_info(),
        Err(Error::MemoryLimitExceeded)
    ));
    Ok(())
}

#[test]
fn tiny_memory_limit_errors_before_allocating() -> TestResult {
    let mut options = DecodeOptions::new();
    options.set_memory_limit(MemoryLimit::Bytes(NonZeroU64::MIN));
    assert!(matches!(
        options.read_info(Cursor::new(header(1, 1, &[0, 0, 0, 255, 255, 255]))),
        Err(Error::MemoryLimitExceeded)
    ));

    // No global table: the frame's local table is the first allocation.
    let mut bytes = header(1, 1, &[]);
    bytes.extend_from_slice(&descriptor(0, 0, 1, 1, 0x80));
    bytes.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
    let mut options = DecodeOptions::new();
    options.set_memory_limit(MemoryLimit::Bytes(NonZeroU64::MIN));
    let mut decoder = options.read_info(Cursor::new(&bytes))?;
    assert!(matches!(
        decoder.next_frame_info(),
        Err(Error::MemoryLimitExceeded)
    ));
    Ok(())
}

#[test]
fn skip_frame_decoding_counts_frames_without_decoding() -> TestResult {
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, 2, 2, &[0, 0, 0, 255, 255, 255])?;
        encoder.set_repeat(Repeat::Infinite)?;
        for index in 0..3_u8 {
            encoder.write_frame(&Frame::from_indexed_pixels(2, 2, vec![index % 2; 4], None))?;
        }
    }
    let mut options = DecodeOptions::new();
    options.skip_frame_decoding(true);
    let mut decoder = options.read_info(Cursor::new(&bytes))?;
    let mut count = 0_u32;
    while decoder.next_frame_info()?.is_some() {
        count = count.saturating_add(1);
    }
    assert_eq!(count, 3);
    assert_eq!(decoder.repeat(), Repeat::Infinite);

    let mut options = DecodeOptions::new();
    options.skip_frame_decoding(true);
    let mut decoder = options.read_info(Cursor::new(&bytes))?;
    assert!(decoder.next_frame_info()?.is_some());
    let mut buffer = [0_u8; 16];
    assert!(matches!(
        decoder.read_into_buffer(&mut buffer),
        Err(Error::InvalidFrame)
    ));
    Ok(())
}

#[test]
fn index_beyond_palette_errors() -> TestResult {
    let mut bytes = header(1, 1, &[0, 0, 0, 255, 255, 255]);
    bytes.extend_from_slice(&descriptor(0, 0, 1, 1, 0));
    bytes.extend_from_slice(&image_data(8, &[(256, 9), (5, 9), (257, 9)]));
    bytes.push(0x3B);
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert!(matches!(
        decoder.read_next_frame(),
        Err(Error::InvalidPalette)
    ));
    Ok(())
}

#[test]
fn frame_without_any_palette_errors() -> TestResult {
    let mut bytes = header(1, 1, &[]);
    bytes.extend_from_slice(&descriptor(0, 0, 1, 1, 0));
    bytes.extend_from_slice(&image_data(2, &[(4, 3), (0, 3), (5, 3)]));
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert!(matches!(
        decoder.next_frame_info(),
        Err(Error::InvalidPalette)
    ));
    Ok(())
}

#[test]
fn zero_canvas_is_accepted_at_read_info() -> TestResult {
    let mut bytes = header(0, 0, &[]);
    bytes.push(0x3B);
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert_eq!((decoder.width(), decoder.height()), (0, 0));
    assert!(decoder.next_frame_info()?.is_none());
    Ok(())
}

#[test]
fn extra_indices_after_expected_count_error() -> TestResult {
    let mut bytes = header(1, 1, &[0, 0, 0, 255, 255, 255]);
    bytes.extend_from_slice(&descriptor(0, 0, 1, 1, 0));
    bytes.extend_from_slice(&image_data(2, &[(4, 3), (0, 3), (1, 3), (5, 3)]));
    bytes.push(0x3B);
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert!(decoder.read_next_frame().is_err());
    Ok(())
}

#[test]
fn clean_eof_at_block_boundary_ends_iteration() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 1, 1, &[0, 0, 0, 255, 255, 255])?;
    encoder.write_frame(&Frame::from_indexed_pixels(1, 1, vec![0], None))?;
    encoder.into_inner()?;
    assert_eq!(bytes.pop(), Some(0x3B));
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert!(decoder.read_next_frame()?.is_some());
    assert!(decoder.next_frame_info()?.is_none());
    Ok(())
}

#[test]
fn min_code_size_one_is_treated_as_two() -> TestResult {
    let mut bytes = header(1, 1, &[0, 0, 0, 255, 255, 255]);
    bytes.extend_from_slice(&descriptor(0, 0, 1, 1, 0));
    bytes.extend_from_slice(&image_data(1, &[(4, 3), (0, 3), (5, 3)]));
    bytes.push(0x3B);
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    let frame = decoder.read_next_frame()?.ok_or_else(missing)?;
    assert_eq!(&frame.buffer[..], &[0, 0, 0, 255]);
    Ok(())
}

#[test]
fn read_into_buffer_rejects_wrong_length() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 2, 2, &[0, 0, 0, 255, 255, 255])?;
    encoder.write_frame(&Frame::from_indexed_pixels(2, 2, vec![0; 4], None))?;
    encoder.into_inner()?;
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    assert!(decoder.next_frame_info()?.is_some());
    let mut short = [0_u8; 15];
    assert!(matches!(
        decoder.read_into_buffer(&mut short),
        Err(Error::InvalidFrame)
    ));
    // The pending frame survives the rejected call, so a correctly sized
    // buffer still decodes it.
    let mut full = [0_u8; 16];
    decoder.read_into_buffer(&mut full)?;
    Ok(())
}
