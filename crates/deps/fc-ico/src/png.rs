//! PNG-in-ICO decoding through [`fc_png`].

use std::io::Cursor;

use fc_png::{BitDepth, ColorType, Decoder, FrameInfo, Transformations};

use crate::{Error, IconImage};

/// Validates a PNG payload's header without decoding pixel data.
pub(crate) fn validate(data: &[u8], width: u32, height: u32) -> Result<(), Error> {
    let mut decoder = Decoder::new(Cursor::new(data));
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|err| Error::format(format!("invalid embedded PNG: {err}")))?;
    {
        let info = reader.info();
        if info.animation_control().is_some() {
            return Err(Error::format(
                "animated PNG (APNG) is not supported inside ICO entries",
            ));
        }
        if info.width != width || info.height != height {
            return Err(Error::format(format!(
                "embedded PNG is {}x{} but the ICO entry declares {width}x{height}",
                info.width, info.height
            )));
        }
    }
    // Walk the remaining chunks (CRCs included) so a payload decode would
    // reject is not admitted here either.
    reader
        .finish()
        .map_err(|err| Error::format(format!("invalid embedded PNG trailer: {err}")))?;
    Ok(())
}

/// Decodes a PNG payload whose `IHDR` dimensions must match the directory entry.
pub(crate) fn decode(data: &[u8], width: u32, height: u32) -> Result<IconImage, Error> {
    let mut decoder = Decoder::new(Cursor::new(data));
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|err| Error::format(format!("invalid embedded PNG: {err}")))?;
    {
        let info = reader.info();
        if info.animation_control().is_some() {
            return Err(Error::format(
                "animated PNG (APNG) is not supported inside ICO entries",
            ));
        }
        if info.width != width || info.height != height {
            return Err(Error::format(format!(
                "embedded PNG is {}x{} but the ICO entry declares {width}x{height}",
                info.width, info.height
            )));
        }
    }
    let (color_type, bit_depth) = reader.output_color_type();
    let channels = match (color_type, bit_depth) {
        (ColorType::Grayscale, BitDepth::Eight) => 1_usize,
        (ColorType::GrayscaleAlpha, BitDepth::Eight) => 2_usize,
        (ColorType::Rgb, BitDepth::Eight) => 3_usize,
        (ColorType::Rgba, BitDepth::Eight) => 4_usize,
        _ => {
            return Err(Error::format(
                "unsupported embedded PNG color type or bit depth after transformations",
            ));
        }
    };
    let buffer_size = reader
        .output_buffer_size()
        .ok_or_else(|| Error::format("embedded PNG output size exceeds addressable memory"))?;
    let width_usize = usize::try_from(width)
        .map_err(|_| Error::format("ICO width exceeds addressable memory"))?;
    let height_usize = usize::try_from(height)
        .map_err(|_| Error::format("ICO height exceeds addressable memory"))?;
    let expected_len = width_usize
        .checked_mul(channels)
        .and_then(|row| row.checked_mul(height_usize))
        .ok_or_else(|| Error::format("embedded PNG output size overflow"))?;
    if buffer_size != expected_len {
        return Err(Error::format(
            "embedded PNG output size does not match its dimensions",
        ));
    }
    let mut buffer = vec![0_u8; buffer_size];
    let frame = reader
        .next_frame(&mut buffer)
        .map_err(|err| Error::format(format!("failed to decode embedded PNG: {err}")))?;
    reader
        .finish()
        .map_err(|err| Error::format(format!("invalid embedded PNG trailer: {err}")))?;
    let rgba = to_rgba(&buffer, &frame, width, height)?;
    Ok(IconImage::from_rgba_data(width, height, rgba))
}

/// Converts 8-bit post-transform PNG samples to RGBA.
fn to_rgba(buffer: &[u8], frame: &FrameInfo, width: u32, height: u32) -> Result<Vec<u8>, Error> {
    if frame.width != width || frame.height != height {
        return Err(Error::format(
            "embedded PNG frame dimensions do not match the ICO entry",
        ));
    }
    if frame.bit_depth != BitDepth::Eight {
        return Err(Error::format(format!(
            "unsupported embedded PNG bit depth {:?}",
            frame.bit_depth
        )));
    }
    let width = usize::try_from(width)
        .map_err(|_| Error::format("ICO width exceeds addressable memory"))?;
    let height = usize::try_from(height)
        .map_err(|_| Error::format("ICO height exceeds addressable memory"))?;
    let capacity = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| Error::format("ICO canvas size overflow"))?;
    let mut rgba = Vec::with_capacity(capacity);
    match frame.color_type {
        ColorType::Grayscale => {
            for row in buffer.chunks_exact(frame.line_size) {
                for &value in row {
                    rgba.extend_from_slice(&[value, value, value, 255]);
                }
            }
        }
        ColorType::GrayscaleAlpha => {
            for row in buffer.chunks_exact(frame.line_size) {
                for &[value, alpha] in row.as_chunks::<2>().0 {
                    rgba.extend_from_slice(&[value, value, value, alpha]);
                }
            }
        }
        ColorType::Rgb => {
            for row in buffer.chunks_exact(frame.line_size) {
                for &[red, green, blue] in row.as_chunks::<3>().0 {
                    rgba.extend_from_slice(&[red, green, blue, 255]);
                }
            }
        }
        ColorType::Rgba => {
            for row in buffer.chunks_exact(frame.line_size) {
                for &[red, green, blue, alpha] in row.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[red, green, blue, alpha]);
                }
            }
        }
        ColorType::Indexed => {
            return Err(Error::format(
                "embedded PNG palette was not expanded to RGB",
            ));
        }
    }
    if rgba.len() != capacity {
        return Err(Error::format(
            "embedded PNG frame has an unexpected pixel layout",
        ));
    }
    Ok(rgba)
}
