//! Encode/decode roundtrips for the `fc-gif` codec.

use std::borrow::Cow;
use std::io::{Cursor, Error as IoError};

use fc_gif::{ColorOutput, DecodeOptions, DisposalMethod, Encoder, Frame, MemoryLimit, Repeat};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn encode_frame(
    width: u16,
    height: u16,
    global_palette: &[u8],
    frame: &Frame<'_>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, width, height, global_palette)?;
    encoder.write_frame(frame)?;
    encoder.into_inner()?;
    Ok(bytes)
}

fn decode_frame(
    bytes: &[u8],
    color: ColorOutput,
) -> Result<Frame<'static>, Box<dyn std::error::Error>> {
    let mut options = DecodeOptions::new();
    options.set_color_output(color);
    let mut decoder = options.read_info(Cursor::new(bytes))?;
    decoder
        .read_next_frame()?
        .ok_or_else(|| IoError::other("GIF contains no frame").into())
}

fn scan_repeat(bytes: &[u8]) -> Result<Repeat, Box<dyn std::error::Error>> {
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(bytes))?;
    while decoder.next_frame_info()?.is_some() {}
    Ok(decoder.repeat())
}

fn exact_colors() -> [[u8; 3]; 16] {
    let mut colors = [[0_u8; 3]; 16];
    for (index, color) in colors.iter_mut().enumerate() {
        let value = u8::try_from(index).unwrap_or(0);
        *color = [
            value.saturating_mul(17),
            255_u8.saturating_sub(value.saturating_mul(11)),
            value ^ 0x55,
        ];
    }
    colors
}

#[test]
fn indexed_roundtrip_uses_global_palette() -> TestResult {
    let palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let indices = [0_u8, 1, 2, 3, 3, 2, 1, 0];
    let frame = Frame::from_indexed_pixels(4, 2, indices.to_vec(), None);
    let bytes = encode_frame(4, 2, &palette, &frame)?;
    let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
    assert_eq!((decoded.width, decoded.height), (4, 2));
    for (pixel, index) in decoded.buffer.as_chunks::<4>().0.iter().zip(indices) {
        let base = usize::from(index).saturating_mul(3);
        assert_eq!(&pixel[..3], &palette[base..base + 3]);
        assert_eq!(pixel[3], 255);
    }
    let indexed = decode_frame(&bytes, ColorOutput::Indexed)?;
    assert_eq!(indexed.buffer.as_ref(), indices);
    Ok(())
}

#[test]
fn palette_roundtrip_uses_local_palette() -> TestResult {
    let palette = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
    let indices = [2_u8, 0, 1, 2, 1, 0];
    let frame = Frame::from_palette_pixels(3, 2, indices.to_vec(), palette.clone(), None);
    let bytes = encode_frame(3, 2, &[], &frame)?;
    let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
    for (pixel, index) in decoded.buffer.as_chunks::<4>().0.iter().zip(indices) {
        let base = usize::from(index).saturating_mul(3);
        assert_eq!(&pixel[..3], &palette[base..base + 3]);
        assert_eq!(pixel[3], 255);
    }
    Ok(())
}

#[test]
fn grayscale_alpha_keeps_opaque_black_and_transparency() -> TestResult {
    // 2x2 (luma, alpha) pairs: opaque black, transparent black, mid gray, white.
    let pixels = [0_u8, 255, 0, 0, 128, 255, 255, 255];
    let frame = Frame::from_grayscale_with_alpha(2, 2, &pixels);
    assert_eq!(frame.transparent, Some(0));
    let bytes = encode_frame(2, 2, &[], &frame)?;
    let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
    let pixels = decoded.buffer.as_chunks::<4>().0;
    assert_eq!(pixels[0], [0, 0, 0, 255], "opaque black");
    assert_eq!(pixels[1], [0, 0, 0, 0], "transparent black");
    assert_eq!(pixels[2], [128, 128, 128, 255]);
    assert_eq!(pixels[3], [255, 255, 255, 255]);
    Ok(())
}

#[test]
fn rgb_exact_roundtrip_at_all_speeds() -> TestResult {
    let colors = exact_colors();
    let source: Vec<u8> = colors.iter().flatten().copied().collect();
    for speed in [1_i32, 10, 30] {
        let frame = Frame::from_rgb_speed(4, 4, &source, speed);
        let bytes = encode_frame(4, 4, &[], &frame)?;
        let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
        for (pixel, color) in decoded.buffer.as_chunks::<4>().0.iter().zip(colors.iter()) {
            assert_eq!(&pixel[..3], color, "speed {speed}");
            assert_eq!(pixel[3], 255);
        }
    }
    Ok(())
}

#[test]
fn rgba_exact_roundtrip_at_all_speeds() -> TestResult {
    let colors = exact_colors();
    let mut source = Vec::new();
    for (index, color) in colors.iter().enumerate() {
        let alpha = if index % 4 == 0 { 0 } else { 255 };
        source.extend_from_slice(&[color[0], color[1], color[2], alpha]);
    }
    for speed in [1_i32, 10, 30] {
        let mut pixels = source.clone();
        let frame = Frame::from_rgba_speed(4, 4, &mut pixels, speed);
        let bytes = encode_frame(4, 4, &[], &frame)?;
        let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
        for (index, pixel) in decoded.buffer.as_chunks::<4>().0.iter().enumerate() {
            if index % 4 == 0 {
                assert_eq!(*pixel, [0, 0, 0, 0], "speed {speed}");
            } else {
                assert_eq!(&pixel[..3], &colors[index], "speed {speed}");
                assert_eq!(pixel[3], 255);
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_opaque_pixel_survives_stride_sampling() -> TestResult {
    // At speed 30 the histogram samples every 4th pixel: of this 2x1 frame it
    // only sees index 0 (transparent). The opaque pixel at index 1 must still
    // get a real palette entry instead of an empty palette.
    let mut pixels = vec![0_u8, 0, 0, 0, 200, 100, 50, 255];
    let frame = Frame::from_rgba_speed(2, 1, &mut pixels, 30);
    let palette = frame.palette.as_deref().ok_or("missing palette")?;
    assert!(palette.len() >= 6, "opaque pixel needs a palette entry");
    let bytes = encode_frame(2, 1, &[], &frame)?;
    let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
    assert_eq!(&decoded.buffer[..4], &[0, 0, 0, 0]);
    assert_eq!(&decoded.buffer[4..], &[200, 100, 50, 255]);
    Ok(())
}

#[test]
fn many_colors_quantize_and_decode() -> TestResult {
    let mut source = Vec::new();
    for y in 0..32_u8 {
        for x in 0..32_u8 {
            source.extend_from_slice(&[
                x.saturating_mul(8),
                y.saturating_mul(8),
                x.saturating_add(y).saturating_mul(4),
            ]);
        }
    }
    let frame = Frame::from_rgb_speed(32, 32, &source, 10);
    let palette = frame.palette.as_deref().ok_or("missing palette")?;
    assert!(palette.len() <= 256 * 3);
    let bytes = encode_frame(32, 32, &[], &frame)?;
    let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
    assert_eq!((decoded.width, decoded.height), (32, 32));
    assert_eq!(decoded.buffer.len(), 32 * 32 * 4);
    let mut total = 0_u64;
    for (pixel, source_pixel) in decoded
        .buffer
        .as_chunks::<4>()
        .0
        .iter()
        .zip(source.as_chunks::<3>().0.iter())
    {
        for channel in 0..3 {
            total = total.saturating_add(u64::from(pixel[channel].abs_diff(source_pixel[channel])));
        }
    }
    let channels = u64::try_from(source.len()).unwrap_or(1);
    assert!(
        total < channels.saturating_mul(24),
        "mean channel error {}",
        total / channels.max(1)
    );
    Ok(())
}

#[test]
fn sub_rect_frame_keeps_rectangle_and_local_palette() -> TestResult {
    let palette = vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    let mut frame = Frame::from_palette_pixels(3, 2, vec![0, 1, 2, 2, 1, 0], palette, None);
    frame.left = 2;
    frame.top = 3;
    let bytes = encode_frame(8, 8, &[], &frame)?;
    let decoded = decode_frame(&bytes, ColorOutput::RGBA)?;
    assert_eq!(
        (decoded.left, decoded.top, decoded.width, decoded.height),
        (2, 3, 3, 2)
    );
    assert_eq!(decoded.buffer.as_chunks::<4>().0[1], [255, 0, 0, 255]);
    Ok(())
}

#[test]
fn transparent_index_disposal_and_delay_roundtrip() -> TestResult {
    let mut frame =
        Frame::from_palette_pixels(2, 1, vec![0, 1], vec![10, 20, 30, 40, 50, 60], Some(1));
    frame.delay = 7;
    frame.dispose = DisposalMethod::Previous;
    let bytes = encode_frame(2, 1, &[], &frame)?;
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    let info = decoder
        .next_frame_info()?
        .ok_or_else(|| IoError::other("missing frame info"))?;
    assert_eq!(info.delay, 7);
    assert_eq!(info.dispose, DisposalMethod::Previous);
    assert_eq!(info.transparent, Some(1));
    let mut rgba = [0_u8; 8];
    decoder.read_into_buffer(&mut rgba)?;
    assert_eq!(&rgba[..4], &[10, 20, 30, 255]);
    assert_eq!(&rgba[4..], &[0, 0, 0, 0]);
    Ok(())
}

#[test]
fn repeat_extension_roundtrips() -> TestResult {
    let cases = [
        // A count of 0 on the wire means "loop forever", so `Finite(0)` (play
        // once) writes no extension and decodes back as the default `Finite(0)`.
        (Repeat::Finite(0), Repeat::Finite(0)),
        (Repeat::Finite(3), Repeat::Finite(3)),
        (Repeat::Infinite, Repeat::Infinite),
    ];
    for (written, expected) in cases {
        let mut bytes = Vec::new();
        let mut encoder = Encoder::new(&mut bytes, 1, 1, &[0, 0, 0, 255, 255, 255])?;
        encoder.set_repeat(written)?;
        encoder.write_frame(&Frame::from_indexed_pixels(1, 1, vec![0], None))?;
        drop(encoder);
        assert_eq!(scan_repeat(&bytes)?, expected);
    }
    // No extension at all means "play once", represented as Finite(0).
    let bytes = encode_frame(
        1,
        1,
        &[0, 0, 0, 255, 255, 255],
        &Frame::from_indexed_pixels(1, 1, vec![0], None),
    )?;
    assert_eq!(scan_repeat(&bytes)?, Repeat::Finite(0));
    Ok(())
}

#[test]
fn read_into_buffer_matches_read_next_frame() -> TestResult {
    let palette = exact_colors();
    let palette: Vec<u8> = palette.iter().flatten().copied().collect();
    let indices = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2];
    let frame = Frame::from_palette_pixels(4, 3, indices.to_vec(), palette, None);
    let bytes = encode_frame(4, 3, &[], &frame)?;
    let whole = decode_frame(&bytes, ColorOutput::RGBA)?;
    let mut decoder = DecodeOptions::new().read_info(Cursor::new(&bytes))?;
    let info = decoder
        .next_frame_info()?
        .ok_or_else(|| IoError::other("missing frame info"))?;
    let mut buffer = vec![0_u8; usize::from(info.width) * usize::from(info.height) * 4];
    decoder.read_into_buffer(&mut buffer)?;
    assert_eq!(whole.buffer.as_ref(), buffer);
    Ok(())
}

#[test]
fn indexed_constructors_normalize_buffer_length() {
    let short = Frame::from_indexed_pixels(2, 2, vec![1, 2], None);
    assert_eq!(short.buffer.as_ref(), &[1, 2, 0, 0]);
    let long = Frame::from_palette_pixels(2, 2, vec![1, 2, 3, 4, 5, 6], vec![0, 0, 0], None);
    assert_eq!(long.buffer.as_ref(), &[1, 2, 3, 4]);
}

#[test]
fn rgba_speed_length_mismatch_does_not_panic() {
    for length in [0_usize, 3, 7, 64, 100] {
        let mut pixels = vec![128_u8; length];
        let frame = Frame::from_rgba_speed(4, 4, &mut pixels, 10);
        assert_eq!(frame.buffer.len(), 16);
        assert!(frame.palette.is_some());
    }
}

#[test]
fn encoder_rejects_invalid_frames() -> TestResult {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 4, 4, &[0, 0, 0, 255, 255, 255])?;
    let mismatched = Frame {
        width: 2,
        height: 2,
        buffer: Cow::Owned(vec![0; 3]),
        ..Frame::default()
    };
    assert!(matches!(
        encoder.write_frame(&mismatched),
        Err(fc_gif::Error::InvalidFrame)
    ));
    let outside = Frame {
        width: 2,
        height: 2,
        left: 3,
        buffer: Cow::Owned(vec![0; 4]),
        ..Frame::default()
    };
    assert!(matches!(
        encoder.write_frame(&outside),
        Err(fc_gif::Error::InvalidFrame)
    ));
    let bad_index = Frame::from_indexed_pixels(2, 2, vec![0, 1, 2, 0], None);
    assert!(matches!(
        encoder.write_frame(&bad_index),
        Err(fc_gif::Error::InvalidPalette)
    ));
    encoder.write_frame(&Frame::from_indexed_pixels(2, 2, vec![0, 1, 1, 0], None))?;
    assert!(matches!(
        encoder.set_repeat(Repeat::Infinite),
        Err(fc_gif::Error::InvalidFrame)
    ));
    Ok(())
}

#[test]
fn encoder_validates_palettes_and_dimensions() -> TestResult {
    let mut bytes = Vec::new();
    assert!(matches!(
        Encoder::new(&mut bytes, 0, 4, &[]),
        Err(fc_gif::Error::InvalidFrame)
    ));
    assert!(matches!(
        Encoder::new(&mut bytes, 4, 4, &[0, 0]),
        Err(fc_gif::Error::InvalidPalette)
    ));
    let oversized = vec![0_u8; 257 * 3];
    assert!(matches!(
        Encoder::new(&mut bytes, 4, 4, &oversized),
        Err(fc_gif::Error::InvalidPalette)
    ));
    let mut encoder = Encoder::new(&mut bytes, 4, 4, &[])?;
    assert!(matches!(
        encoder.write_frame(&Frame::from_indexed_pixels(1, 1, vec![0], None)),
        Err(fc_gif::Error::InvalidPalette)
    ));
    Ok(())
}

#[test]
fn memory_limit_rejects_tiny_budget() -> TestResult {
    let bytes = encode_frame(
        2,
        2,
        &[0, 0, 0, 255, 255, 255],
        &Frame::from_indexed_pixels(2, 2, vec![0; 4], None),
    )?;
    let mut options = DecodeOptions::new();
    options.set_memory_limit(MemoryLimit::Bytes(std::num::NonZeroU64::MIN));
    assert!(matches!(
        options.read_info(Cursor::new(&bytes)),
        Err(fc_gif::Error::MemoryLimitExceeded)
    ));
    Ok(())
}
