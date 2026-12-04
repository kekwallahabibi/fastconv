//! Headless fixture helpers shared by unit tests (never compiled in release).

#![cfg(test)]

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Write a small valid RGBA PNG with a deterministic opaque/transparent split.
pub fn write_tiny_png(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = fs::File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(&mut writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut encoder = encoder.write_header()?;
    let mut pixels = Vec::with_capacity(usize::try_from(width)? * usize::try_from(height)? * 4);
    for y in 0..height {
        for x in 0..width {
            let alpha = if x < width / 2 { 255 } else { 0 };
            // `% 256` guarantees the value fits in a u8; unwrap_or_default
            // keeps the generator panic-free for any width/height.
            pixels.extend_from_slice(&[
                u8::try_from(x.wrapping_mul(17) % 256).unwrap_or_default(),
                u8::try_from(y.wrapping_mul(23) % 256).unwrap_or_default(),
                96,
                alpha,
            ]);
        }
    }
    encoder.write_image_data(&pixels)?;
    drop(encoder);
    writer.flush()?;
    Ok(())
}

/// Write a canonical 44-byte-header 16-bit mono PCM WAV.
pub fn write_tiny_wav(path: &Path, sample_rate: u32, frames: u32) -> Result<(), std::io::Error> {
    let data_bytes = frames.checked_mul(2).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "WAV size overflow")
    })?;
    let mut bytes = Vec::with_capacity(44 + usize::try_from(data_bytes).unwrap_or(0));
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36_u32.checked_add(data_bytes).unwrap_or(36)).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // PCM format tag
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.checked_mul(2).unwrap_or(0).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for frame in 0..frames {
        let sample = if (frame / 100) % 2 == 0 {
            3000_i16
        } else {
            -3000_i16
        };
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes)
}
