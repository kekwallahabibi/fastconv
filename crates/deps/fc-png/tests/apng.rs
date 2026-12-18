//! APNG encode/decode roundtrips through the raw frame API.

mod support;

use std::io::Cursor;

use fc_png::{BitDepth, BlendOp, ColorType, Decoder, DecodingError, DisposeOp, Encoder};
use support::TestResult;

fn solid(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
    let pixels = usize::try_from(width.saturating_mul(height)).unwrap_or(0);
    let mut out = Vec::with_capacity(pixels.saturating_mul(4));
    for _ in 0..pixels {
        out.extend_from_slice(&color);
    }
    out
}

#[test]
fn apng_roundtrip_preserves_frame_metadata() -> TestResult {
    let (width, height) = (4_u32, 3_u32);
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_animated(2, 3)?;
        let mut writer = encoder.write_header()?;
        writer.set_frame_delay(1, 10)?;
        writer.set_dispose_op(DisposeOp::None)?;
        writer.set_blend_op(BlendOp::Source)?;
        writer.write_image_data(&solid(width, height, [1, 2, 3, 4]))?;
        writer.set_frame_dimension(2, 2)?;
        writer.set_frame_position(1, 1)?;
        writer.set_frame_delay(3, 100)?;
        writer.set_dispose_op(DisposeOp::Background)?;
        writer.set_blend_op(BlendOp::Over)?;
        writer.write_image_data(&solid(2, 2, [5, 6, 7, 8]))?;
        writer.finish()?;
    }
    let decoder = Decoder::new(Cursor::new(&bytes));
    let mut reader = decoder.read_info()?;
    let animation = reader
        .info()
        .animation_control()
        .copied()
        .ok_or("missing acTL")?;
    assert_eq!((animation.num_frames, animation.num_plays), (2, 3));
    let first = reader
        .info()
        .frame_control()
        .copied()
        .ok_or("missing fcTL")?;
    assert_eq!(
        (first.width, first.height, first.x_offset, first.y_offset),
        (width, height, 0, 0)
    );
    assert_eq!((first.delay_num, first.delay_den), (1, 10));
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or("output buffer size overflows")?
    ];
    let frame = reader.next_frame(&mut buffer)?;
    assert_eq!((frame.width, frame.height), (width, height));
    assert_eq!(frame.line_size, 4 * 4);
    let second = *reader.next_frame_info()?;
    assert_eq!(
        (
            second.width,
            second.height,
            second.x_offset,
            second.y_offset
        ),
        (2, 2, 1, 1)
    );
    assert_eq!((second.delay_num, second.delay_den), (3, 100));
    assert_eq!(second.dispose_op, DisposeOp::Background);
    assert_eq!(second.blend_op, BlendOp::Over);
    let frame = reader.next_frame(&mut buffer)?;
    assert_eq!((frame.width, frame.height), (2, 2));
    assert!(matches!(
        reader.next_frame_info(),
        Err(DecodingError::Parameter(_))
    ));
    reader.finish()?;
    Ok(())
}

#[test]
fn apng_separate_default_image_roundtrip() -> TestResult {
    let (width, height) = (3_u32, 3_u32);
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_animated(2, 0)?;
        encoder.set_sep_def_img(true)?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&solid(width, height, [9, 9, 9, 255]))?;
        for frame in 0..2_u8 {
            writer.set_frame_delay(1, 25)?;
            writer.write_image_data(&solid(width, height, [frame, 0, 0, 255]))?;
        }
        writer.finish()?;
    }
    let decoder = Decoder::new(Cursor::new(&bytes));
    let mut reader = decoder.read_info()?;
    assert!(reader.info().frame_control().is_none());
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or("output buffer size overflows")?
    ];
    reader.next_frame(&mut buffer)?;
    for frame in 0..2_u8 {
        let control = *reader.next_frame_info()?;
        assert_eq!((control.delay_num, control.delay_den), (1, 25));
        reader.next_frame(&mut buffer)?;
        assert_eq!(buffer[0], frame);
    }
    assert!(matches!(
        reader.next_frame_info(),
        Err(DecodingError::Parameter(_))
    ));
    Ok(())
}

#[test]
fn apng_frame_dimension_is_validated() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 2, 2);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_animated(2, 0)?;
    let mut writer = encoder.write_header()?;
    assert!(writer.set_frame_dimension(3, 2).is_err());
    assert!(writer.set_frame_position(2, 0).is_err());
    // The default image written through IDAT must cover the whole canvas.
    writer.set_frame_dimension(1, 1)?;
    assert!(writer.write_image_data(&solid(1, 1, [0, 0, 0, 0])).is_err());
    writer.set_frame_dimension(2, 2)?;
    writer.write_image_data(&solid(2, 2, [0, 0, 0, 0]))?;
    // Later fdAT frames may be smaller.
    writer.set_frame_dimension(1, 1)?;
    writer.set_frame_position(1, 1)?;
    writer.write_image_data(&solid(1, 1, [0, 0, 0, 0]))?;
    writer.finish()?;
    Ok(())
}

#[test]
fn duplicate_fctl_before_image_data_is_rejected() -> TestResult {
    let mut animation = [0_u8; 8];
    animation[0..4].copy_from_slice(&1_u32.to_be_bytes());
    let mut control = [0_u8; 26];
    control[4..8].copy_from_slice(&1_u32.to_be_bytes());
    control[8..12].copy_from_slice(&1_u32.to_be_bytes());
    let mut bytes = support::SIGNATURE.to_vec();
    bytes.extend_from_slice(&support::ihdr(1, 1, 8, 6, 0));
    bytes.extend_from_slice(&support::chunk(*b"acTL", &animation));
    bytes.extend_from_slice(&support::chunk(*b"fcTL", &control));
    control[0..4].copy_from_slice(&1_u32.to_be_bytes());
    bytes.extend_from_slice(&support::chunk(*b"fcTL", &control));
    let filtered = [0_u8, 0, 0, 0, 0];
    let compressed = fc_deflate::zlib_compress(&filtered, fc_deflate::Compression::Default)?;
    bytes.extend_from_slice(&support::chunk(*b"IDAT", &compressed));
    bytes.extend_from_slice(&support::chunk(*b"IEND", &[]));
    assert!(Decoder::new(Cursor::new(&bytes)).read_info().is_err());
    Ok(())
}

#[test]
fn truncated_animation_errors_instead_of_ending_silently() -> TestResult {
    let (width, height) = (2_u32, 2_u32);
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        // Deferred count: patched below to claim three frames.
        encoder.set_animated(u32::MAX, 0)?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&solid(width, height, [1, 2, 3, 4]))?;
        writer.write_image_data(&solid(width, height, [5, 6, 7, 8]))?;
        writer.finish()?;
    }
    // Layout: 8 signature + 25 IHDR => acTL length at 33, data at 41..49,
    // CRC at 49..53. Claim one frame more than the file contains.
    bytes[41..45].copy_from_slice(&3_u32.to_be_bytes());
    let crc = fc_deflate::crc32(&bytes[37..49]);
    bytes[49..53].copy_from_slice(&crc.to_be_bytes());
    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or("output buffer size overflows")?
    ];
    reader.next_frame(&mut buffer)?;
    reader.next_frame_info()?;
    reader.next_frame(&mut buffer)?;
    assert!(matches!(
        reader.next_frame_info(),
        Err(DecodingError::Format(_))
    ));
    Ok(())
}

#[test]
fn malformed_actl_is_ignored_like_the_replaced_png_crate() -> TestResult {
    // `num_frames = 0` is invalid; the image still decodes as a plain PNG.
    let animation = [0_u8; 8];
    let mut bytes = support::SIGNATURE.to_vec();
    bytes.extend_from_slice(&support::ihdr(1, 1, 8, 2, 0));
    bytes.extend_from_slice(&support::chunk(*b"acTL", &animation));
    let compressed = fc_deflate::zlib_compress(&[0, 1, 2, 3], fc_deflate::Compression::Default)?;
    bytes.extend_from_slice(&support::chunk(*b"IDAT", &compressed));
    bytes.extend_from_slice(&support::chunk(*b"IEND", &[]));
    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    assert!(reader.info().animation_control().is_none());
    let mut buffer = [0_u8; 3];
    reader.next_frame(&mut buffer)?;
    assert_eq!(buffer, [1, 2, 3]);
    Ok(())
}

/// Inserts `extra` right after the `occurrence`-th chunk of `kind`.
fn splice_after(bytes: &mut Vec<u8>, kind: [u8; 4], occurrence: usize, extra: &[u8]) -> TestResult {
    let mut position = 8_usize;
    let mut seen = 0_usize;
    while position.saturating_add(12) <= bytes.len() {
        let length = usize::try_from(u32::from_be_bytes(
            bytes
                .get(position..position + 4)
                .ok_or("chunk length")?
                .try_into()?,
        ))?;
        let end = position
            .checked_add(12)
            .and_then(|value| value.checked_add(length))
            .ok_or("chunk end")?;
        if bytes.get(position + 4..position + 8) == Some(&kind[..]) {
            if seen == occurrence {
                bytes.splice(end..end, extra.iter().copied());
                return Ok(());
            }
            seen += 1;
        }
        position = end;
    }
    Err("chunk not found".into())
}

#[test]
fn ancillary_chunks_between_frames_are_skipped() -> TestResult {
    let (width, height) = (2_u32, 2_u32);
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_animated(2, 0)?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&solid(width, height, [1, 2, 3, 4]))?;
        writer.write_image_data(&solid(width, height, [5, 6, 7, 8]))?;
        writer.finish()?;
    }
    // One tEXt between IDAT and the next fcTL, one between fcTL and fdAT.
    let text = support::chunk(*b"tEXt", b"key\0value");
    splice_after(&mut bytes, *b"IDAT", 0, &text)?;
    splice_after(&mut bytes, *b"fcTL", 1, &text)?;
    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or("output buffer size overflows")?
    ];
    reader.next_frame(&mut buffer)?;
    reader.next_frame_info()?;
    reader.next_frame(&mut buffer)?;
    Ok(())
}

#[test]
fn default_image_fctl_must_match_the_canvas() {
    let mut animation = [0_u8; 8];
    animation[0..4].copy_from_slice(&1_u32.to_be_bytes());
    let mut control = [0_u8; 26];
    control[4..8].copy_from_slice(&1_u32.to_be_bytes());
    control[8..12].copy_from_slice(&1_u32.to_be_bytes());
    control[12..16].copy_from_slice(&1_u32.to_be_bytes());
    let mut bytes = support::SIGNATURE.to_vec();
    bytes.extend_from_slice(&support::ihdr(2, 2, 8, 6, 0));
    bytes.extend_from_slice(&support::chunk(*b"acTL", &animation));
    bytes.extend_from_slice(&support::chunk(*b"fcTL", &control));
    assert!(Decoder::new(Cursor::new(&bytes)).read_info().is_err());
}

#[test]
fn encoder_enforces_the_declared_frame_count() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 2, 2);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_animated(1, 0)?;
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&solid(2, 2, [0, 0, 0, 0]))?;
    assert!(writer.write_image_data(&solid(2, 2, [0, 0, 0, 0])).is_err());
    writer.finish()?;
    Ok(())
}

#[test]
fn finish_rejects_an_incomplete_declared_count() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 1, 1);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_animated(2, 0)?;
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&solid(1, 1, [0, 0, 0, 0]))?;
    assert!(writer.finish().is_err());
    Ok(())
}

#[test]
fn finish_without_image_data_is_rejected() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 1, 1);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    let writer = encoder.write_header()?;
    assert!(writer.finish().is_err());
    Ok(())
}

#[test]
fn encoder_rejects_out_of_range_animation_counts() {
    let mut encoder = Encoder::new(Vec::new(), 1, 1);
    assert!(encoder.set_animated(2, 0x8000_0000).is_err());
    assert!(encoder.set_animated(0x8000_0000, 0).is_err());
    assert!(encoder.set_animated(2, 1).is_ok());
}

/// Deterministic high-entropy bytes so the compressed frame spans several
/// `fdAT` chunks.
fn noise(len: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u8::try_from(state >> 24).unwrap_or(0)
        })
        .collect()
}

#[test]
fn frame_data_is_collected_across_ancillary_chunks() -> TestResult {
    let (width, height) = (128_u32, 128_u32);
    let len = usize::try_from(width * height * 4)?;
    let first = noise(len, 1);
    let second = noise(len, 2);
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_animated(2, 0)?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&first)?;
        writer.write_image_data(&second)?;
        writer.finish()?;
    }
    // Split the second frame's fdAT sequence with an ancillary chunk.
    let text = support::chunk(*b"tEXt", b"key\0value");
    splice_after(&mut bytes, *b"fdAT", 0, &text)?;
    let mut reader = Decoder::new(Cursor::new(&bytes)).read_info()?;
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or("output buffer size overflows")?
    ];
    reader.next_frame(&mut buffer)?;
    reader.next_frame_info()?;
    reader.next_frame(&mut buffer)?;
    assert_eq!(buffer, second);
    Ok(())
}
