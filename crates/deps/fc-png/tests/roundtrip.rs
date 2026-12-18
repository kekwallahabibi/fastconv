//! Encode/decode roundtrips through the public API.

mod support;

use std::io::Write;

use fc_png::{BitDepth, ColorType, Decoder, Encoder, Transformations};
use support::{TestResult, decode_first_frame, encode};

/// Deterministic per-channel pixel pattern.
fn pattern(width: u32, height: u32, channels: usize) -> Vec<u8> {
    let pixels = usize::try_from(width.saturating_mul(height)).unwrap_or(0);
    let mut out = Vec::with_capacity(pixels.saturating_mul(channels));
    for index in 0..pixels {
        for channel in 0..channels {
            let value = index
                .saturating_mul(31)
                .saturating_add(channel.saturating_mul(67));
            out.push(u8::try_from(value % 256).unwrap_or(0));
        }
    }
    out
}

#[test]
fn eight_bit_roundtrips_are_pixel_exact() -> TestResult {
    let formats = [
        (ColorType::Grayscale, 1_usize),
        (ColorType::GrayscaleAlpha, 2),
        (ColorType::Rgb, 3),
        (ColorType::Rgba, 4),
    ];
    for (color, channels) in formats {
        for (width, height) in [(1_u32, 1_u32), (3, 2), (17, 5)] {
            let pixels = pattern(width, height, channels);
            let bytes = encode(width, height, color, BitDepth::Eight, &pixels)?;
            let (decoded, decoded_width, decoded_height) =
                decode_first_frame(&bytes, Transformations::default())?;
            assert_eq!((decoded_width, decoded_height), (width, height));
            assert_eq!(decoded, pixels, "{color:?} {width}x{height}");
        }
    }
    Ok(())
}

#[test]
fn sixteen_bit_roundtrips_are_pixel_exact() -> TestResult {
    let width = 3_u32;
    let height = 2_u32;
    let samples = usize::try_from(width * height * 4).unwrap_or(0);
    let mut pixels = Vec::with_capacity(samples * 2);
    for index in 0..samples {
        let value = u16::try_from(index.saturating_mul(4321) % 65_536).unwrap_or(0);
        pixels.extend_from_slice(&value.to_be_bytes());
    }
    let bytes = encode(width, height, ColorType::Rgba, BitDepth::Sixteen, &pixels)?;
    let (decoded, ..) = decode_first_frame(&bytes, Transformations::default())?;
    assert_eq!(decoded, pixels);
    Ok(())
}

#[test]
fn stream_writer_roundtrip_handles_split_rows() -> TestResult {
    let (width, height) = (5_u32, 3_u32);
    let pixels = pattern(width, height, 4);
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        {
            let mut stream = writer.stream_writer_with_size(7)?;
            for piece in pixels.chunks(3) {
                stream.write_all(piece)?;
            }
            stream.finish()?;
        }
        writer.finish()?;
    }
    let (decoded, ..) = decode_first_frame(&bytes, Transformations::default())?;
    assert_eq!(decoded, pixels);
    Ok(())
}

#[test]
fn write_image_data_rejects_wrong_length() -> TestResult {
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, 2, 2);
    encoder.set_color(ColorType::Rgb);
    encoder.set_depth(BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    assert!(writer.write_image_data(&[0_u8; 11]).is_err());
    writer.write_image_data(&[0_u8; 12])?;
    Ok(())
}

#[test]
fn stream_writer_rejects_short_input() -> TestResult {
    let mut bytes = Vec::new();
    {
        let mut encoder = Encoder::new(&mut bytes, 2, 2);
        encoder.set_color(ColorType::Rgb);
        encoder.set_depth(BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        let mut stream = writer.stream_writer_with_size(8)?;
        stream.write_all(&[0_u8; 6])?;
        assert!(stream.finish().is_err());
    }
    Ok(())
}

#[test]
fn output_color_type_reflects_transformations() -> TestResult {
    let width = 2_u32;
    let height = 1_u32;
    let pixels = pattern(width, height, 1);
    let bytes = encode(
        width,
        height,
        ColorType::Grayscale,
        BitDepth::Eight,
        &pixels,
    )?;
    let decoder = Decoder::new(std::io::Cursor::new(&bytes));
    let reader = decoder.read_info()?;
    assert_eq!(
        reader.output_color_type(),
        (ColorType::Grayscale, BitDepth::Eight)
    );
    Ok(())
}

#[test]
fn encoder_rejects_indexed_colour() {
    let mut encoder = Encoder::new(Vec::new(), 1, 1);
    encoder.set_color(ColorType::Indexed);
    encoder.set_depth(BitDepth::Eight);
    assert!(encoder.write_header().is_err());
}
