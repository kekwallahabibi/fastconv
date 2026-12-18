//! Shared helpers for hand-building ICO/CUR streams and BMP DIB payloads.
#![allow(dead_code, reason = "each test target uses a subset of these helpers")]

use std::io::Cursor;

use fc_ico::{IconDir, IconDirEntry};

/// Test result shorthand.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Serializes a one-entry container with explicit directory header fields.
pub fn single_entry_container(
    width: u8,
    height: u8,
    word1: u16,
    word2: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.push(width);
    bytes.push(height);
    bytes.push(0);
    bytes.push(0);
    bytes.extend_from_slice(&word1.to_le_bytes());
    bytes.extend_from_slice(&word2.to_le_bytes());
    bytes.extend_from_slice(
        &u32::try_from(payload.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&22_u32.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// Reads a container and clones its first directory entry.
pub fn first_entry(bytes: &[u8]) -> Result<IconDirEntry, Box<dyn std::error::Error>> {
    let dir = IconDir::read(Cursor::new(bytes))?;
    dir.entries()
        .first()
        .cloned()
        .ok_or_else(|| "container has no entries".into())
}

/// A 40-byte `BITMAPINFOHEADER` with the given stored fields.
pub fn dib_header(width: i32, stored_height: i32, bpp: u16, clr_used: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(40);
    header.extend_from_slice(&40_u32.to_le_bytes());
    header.extend_from_slice(&width.to_le_bytes());
    header.extend_from_slice(&stored_height.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&bpp.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(&clr_used.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header
}

/// Builds a complete BMP DIB payload. Rows are given bottom-up, exactly as
/// stored on disk; an empty mask list stores `biHeight == height`.
pub fn dib(
    width: u32,
    height: u32,
    bpp: u16,
    clr_used: u32,
    palette: &[[u8; 4]],
    xor_rows_bottom_up: &[Vec<u8>],
    mask_rows_bottom_up: &[Vec<u8>],
) -> Vec<u8> {
    let stored_height = if mask_rows_bottom_up.is_empty() {
        i32::try_from(height).unwrap_or(i32::MAX)
    } else {
        i32::try_from(height.saturating_mul(2)).unwrap_or(i32::MAX)
    };
    let mut bytes = dib_header(
        i32::try_from(width).unwrap_or(i32::MAX),
        stored_height,
        bpp,
        clr_used,
    );
    for entry in palette {
        bytes.extend_from_slice(entry);
    }
    for row in xor_rows_bottom_up {
        bytes.extend_from_slice(row);
    }
    for row in mask_rows_bottom_up {
        bytes.extend_from_slice(row);
    }
    bytes
}

/// Packs palette indices into a stride-padded 1 bpp row (MSB first).
pub fn pack_1bpp(indices: &[u8]) -> Vec<u8> {
    let mut row = vec![0_u8; indices.len().div_ceil(32) * 4];
    for (x, &index) in indices.iter().enumerate() {
        if index & 1 == 1 {
            row[x / 8] |= 1 << (7 - x % 8);
        }
    }
    row
}

/// Packs palette indices into a stride-padded 4 bpp row (high nibble first).
pub fn pack_4bpp(indices: &[u8]) -> Vec<u8> {
    let mut row = vec![0_u8; indices.len().div_ceil(8) * 4];
    for (x, &index) in indices.iter().enumerate() {
        if x.is_multiple_of(2) {
            row[x / 2] |= (index & 0x0F) << 4;
        } else {
            row[x / 2] |= index & 0x0F;
        }
    }
    row
}

/// Packs palette indices into a stride-padded 8 bpp row.
pub fn pack_8bpp(indices: &[u8]) -> Vec<u8> {
    let mut row = vec![0_u8; indices.len().div_ceil(4) * 4];
    row[..indices.len()].copy_from_slice(indices);
    row
}

/// Packs an AND-mask row: `true` sets the transparency bit (MSB first).
pub fn pack_mask(transparent: &[bool]) -> Vec<u8> {
    let mut row = vec![0_u8; transparent.len().div_ceil(32) * 4];
    for (x, &bit) in transparent.iter().enumerate() {
        if bit {
            row[x / 8] |= 1 << (7 - x % 8);
        }
    }
    row
}

/// Packs RGB pixels into a stride-padded 24 bpp BGR row.
pub fn pack_bgr24(pixels: &[[u8; 3]]) -> Vec<u8> {
    let mut row = Vec::with_capacity(pixels.len() * 3);
    for &[red, green, blue] in pixels {
        row.extend_from_slice(&[blue, green, red]);
    }
    row.resize((pixels.len() * 3).div_ceil(4) * 4, 0);
    row
}

/// Packs RGBA pixels into a 32 bpp BGRA row.
pub fn pack_bgra32(pixels: &[[u8; 4]]) -> Vec<u8> {
    let mut row = Vec::with_capacity(pixels.len() * 4);
    for &[red, green, blue, alpha] in pixels {
        row.extend_from_slice(&[blue, green, red, alpha]);
    }
    row
}

/// Encodes a PNG payload with [`fc_png`] for use inside an ICO entry.
pub fn png_bytes(
    width: u32,
    height: u32,
    color: fc_png::ColorType,
    pixels: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    {
        let mut encoder = fc_png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(color);
        encoder.set_depth(fc_png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(pixels)?;
        writer.finish()?;
    }
    Ok(bytes)
}
