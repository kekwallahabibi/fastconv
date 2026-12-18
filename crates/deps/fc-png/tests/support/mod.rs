//! Shared helpers for hand-building and inspecting PNG byte streams.
#![allow(dead_code, reason = "each test target uses a subset of these helpers")]

use std::io::Cursor;

use fc_png::{DecodeOptions, Decoder, Transformations};

/// The eight-byte PNG signature.
pub const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Test result shorthand.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// One PNG chunk with a correct CRC.
pub fn chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let length = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&length.to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let crc = fc_deflate::crc32_update(fc_deflate::crc32(&kind), data);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

/// An `IHDR` chunk.
pub fn ihdr(width: u32, height: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&width.to_be_bytes());
    data.extend_from_slice(&height.to_be_bytes());
    data.extend_from_slice(&[depth, color, 0, 0, interlace]);
    chunk(*b"IHDR", &data)
}

/// Builds a complete PNG from header metadata, chunks before `IDAT`, and the
/// already filtered scanlines (compressed here).
pub fn build_png(
    width: u32,
    height: u32,
    depth: u8,
    color: u8,
    interlace: u8,
    before_idat: &[Vec<u8>],
    filtered: &[u8],
) -> BytesResult {
    let mut out = SIGNATURE.to_vec();
    out.extend_from_slice(&ihdr(width, height, depth, color, interlace));
    for extra in before_idat {
        out.extend_from_slice(extra);
    }
    let compressed = fc_deflate::zlib_compress(filtered, fc_deflate::Compression::Default)?;
    out.extend_from_slice(&chunk(*b"IDAT", &compressed));
    out.extend_from_slice(&chunk(*b"IEND", &[]));
    Ok(out)
}

/// Concrete build result to keep the helper usable from `?`-returning tests.
pub type BytesResult = Result<Vec<u8>, Box<dyn std::error::Error>>;

/// Decodes the first frame with the given transformations.
pub fn decode_first_frame(bytes: &[u8], transformations: Transformations) -> FrameResult {
    decode_first_frame_with(bytes, transformations, DecodeOptions::default())
}

/// Decodes the first frame with explicit decode options.
pub fn decode_first_frame_with(
    bytes: &[u8],
    transformations: Transformations,
    options: DecodeOptions,
) -> FrameResult {
    let mut decoder = Decoder::new_with_options(Cursor::new(bytes), options);
    decoder.set_transformations(transformations);
    let mut reader = decoder.read_info()?;
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or("output buffer size overflows")?
    ];
    let frame = reader.next_frame(&mut buffer)?;
    buffer.truncate(frame.buffer_size());
    Ok((buffer, frame.width, frame.height))
}

/// Decoded pixels plus dimensions.
pub type FrameResult = Result<(Vec<u8>, u32, u32), Box<dyn std::error::Error>>;

/// Encodes one still image through the public encoder.
pub fn encode(
    width: u32,
    height: u32,
    color: fc_png::ColorType,
    depth: fc_png::BitDepth,
    pixels: &[u8],
) -> BytesResult {
    let mut out = Vec::new();
    let mut encoder = fc_png::Encoder::new(&mut out, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(pixels)?;
    writer.finish()?;
    Ok(out)
}

/// Applies one scanline filter exactly as RFC 2083 defines it.
pub fn apply_filter(kind: u8, row: &[u8], prev: &[u8], bpp: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len());
    for (index, &byte) in row.iter().enumerate() {
        let left = if index >= bpp { row[index - bpp] } else { 0 };
        let above = prev[index];
        let upper_left = if index >= bpp { prev[index - bpp] } else { 0 };
        let predictor = match kind {
            0 => 0,
            1 => left,
            2 => above,
            3 => (left & above) + ((left ^ above) >> 1),
            _ => paeth(left, above, upper_left),
        };
        out.push(byte.wrapping_sub(predictor));
    }
    out
}

/// The Paeth predictor.
pub fn paeth(left: u8, above: u8, upper_left: u8) -> u8 {
    let estimate = i32::from(left) + i32::from(above) - i32::from(upper_left);
    let distance_left = (estimate - i32::from(left)).abs();
    let distance_above = (estimate - i32::from(above)).abs();
    let distance_upper_left = (estimate - i32::from(upper_left)).abs();
    if distance_left <= distance_above && distance_left <= distance_upper_left {
        left
    } else if distance_above <= distance_upper_left {
        above
    } else {
        upper_left
    }
}

/// Extracts the Adam7 passes of an image as filtered scanlines with the None
/// filter.
pub fn adam7_raw(width: u32, height: u32, channels: usize, image: &[u8]) -> Vec<u8> {
    const PASSES: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let width_usize = usize::try_from(width).unwrap_or(0);
    let height_usize = usize::try_from(height).unwrap_or(0);
    let mut raw = Vec::new();
    for (x_start, y_start, x_step, y_step) in PASSES {
        let pass_width = if width_usize <= x_start {
            0
        } else {
            (width_usize - x_start).div_ceil(x_step)
        };
        let pass_height = if height_usize <= y_start {
            0
        } else {
            (height_usize - y_start).div_ceil(y_step)
        };
        if pass_width == 0 || pass_height == 0 {
            continue;
        }
        for pass_row in 0..pass_height {
            let y = y_start + pass_row * y_step;
            raw.push(0);
            for pass_column in 0..pass_width {
                let x = x_start + pass_column * x_step;
                let start = (y * width_usize + x) * channels;
                raw.extend_from_slice(&image[start..start + channels]);
            }
        }
    }
    raw
}
