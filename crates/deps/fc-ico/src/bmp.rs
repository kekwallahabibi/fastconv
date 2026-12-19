//! BMP DIB entry codec: 1/4/8/16/24/32 bpp decoding and 32 bpp encoding.
//!
//! Only uncompressed bottom-up `BITMAPINFOHEADER` (40-byte) DIBs are accepted.
//! `BI_BITFIELDS` and top-down (negative height) DIBs are rejected: the ico
//! crate this replaces ignored the compression field (misreading bitfield
//! masks as palette/bitmap data) and also rejected negative heights, so a
//! clear error is the honest behavior. A 32 bpp entry may omit the AND mask
//! bytes (legacy icons): its alpha channel is authoritative, and the mask is
//! only a fallback for images whose alpha is entirely zero.

use crate::{Error, le_u16, le_u32};

/// Parsed DIB header plus the offsets of the XOR bitmap and optional AND mask.
pub(crate) struct Header {
    width: usize,
    height: usize,
    kind: SampleKind,
    palette_entries: usize,
    has_mask: bool,
    xor_offset: usize,
    xor_stride: usize,
    mask_offset: usize,
    mask_stride: usize,
}

/// How XOR bitmap samples are stored for the accepted bit depths.
#[derive(Clone, Copy)]
enum SampleKind {
    Bgra32,
    Bgr24,
    Bgr555,
    Indexed(IndexedBits),
}

/// Sub-byte palette index packing.
#[derive(Clone, Copy)]
enum IndexedBits {
    One,
    Four,
    Eight,
}

fn truncated() -> Error {
    Error::format("truncated ICO BMP image data")
}

fn le_i32(bytes: &[u8], offset: usize) -> Option<i32> {
    let chunk = bytes.get(offset..)?.first_chunk::<4>()?;
    Some(i32::from_le_bytes(*chunk))
}

/// Validates the DIB header and computes every bitmap offset and stride.
pub(crate) fn parse_header(
    data: &[u8],
    entry_width: u32,
    entry_height: u32,
) -> Result<Header, Error> {
    if data.len() < 40 {
        return Err(Error::format("truncated ICO BMP DIB header"));
    }
    let dib_size = le_u32(data, 0).ok_or_else(truncated)?;
    if dib_size != 40 {
        return Err(Error::format(format!(
            "unsupported ICO BMP DIB header size {dib_size} (expected 40)"
        )));
    }
    let raw_width = le_i32(data, 4).ok_or_else(truncated)?;
    let raw_height = le_i32(data, 8).ok_or_else(truncated)?;
    let planes = le_u16(data, 12).ok_or_else(truncated)?;
    let bpp = le_u16(data, 14).ok_or_else(truncated)?;
    let compression = le_u32(data, 16).ok_or_else(truncated)?;
    let clr_used = le_u32(data, 32).ok_or_else(truncated)?;

    let stored_width =
        u32::try_from(raw_width).map_err(|_| Error::format("ICO BMP has a negative width"))?;
    if stored_width != entry_width {
        return Err(Error::format(format!(
            "ICO BMP width {stored_width} does not match the directory entry width {entry_width}"
        )));
    }
    let stored_height =
        u32::try_from(raw_height).map_err(|_| Error::format("ICO BMP has a negative height"))?;
    let doubled_height = entry_height
        .checked_mul(2)
        .ok_or_else(|| Error::format("ICO BMP height overflows"))?;
    let has_mask = if stored_height == entry_height {
        false
    } else if stored_height == doubled_height {
        true
    } else {
        return Err(Error::format(format!(
            "ICO BMP height {stored_height} is neither {entry_height} nor {doubled_height}"
        )));
    };
    if planes != 1 {
        return Err(Error::format(format!(
            "unsupported ICO BMP plane count {planes} (expected 1)"
        )));
    }
    if compression != 0 {
        return Err(Error::format(format!(
            "unsupported ICO BMP compression {compression} (expected uncompressed)"
        )));
    }
    let kind = match bpp {
        1 => SampleKind::Indexed(IndexedBits::One),
        4 => SampleKind::Indexed(IndexedBits::Four),
        8 => SampleKind::Indexed(IndexedBits::Eight),
        16 => SampleKind::Bgr555,
        24 => SampleKind::Bgr24,
        32 => SampleKind::Bgra32,
        other => {
            return Err(Error::format(format!(
                "unsupported ICO BMP bit depth {other}"
            )));
        }
    };

    let width = usize::try_from(entry_width)
        .map_err(|_| Error::format("ICO width exceeds addressable memory"))?;
    let height = usize::try_from(entry_height)
        .map_err(|_| Error::format("ICO height exceeds addressable memory"))?;
    let palette_entries = match kind {
        SampleKind::Indexed(_) => {
            // `biClrUsed` is advisory: indices can address at most `2^bpp`
            // entries, so a larger declared count is clamped (as Windows does)
            // instead of shifting the bitmap offset past the real data.
            let max_entries = 1_usize << usize::from(bpp);
            if clr_used == 0 {
                max_entries
            } else {
                usize::try_from(clr_used)
                    .map_err(|_| Error::format("ICO BMP palette size exceeds addressable memory"))?
                    .min(max_entries)
            }
        }
        SampleKind::Bgr24 | SampleKind::Bgr555 | SampleKind::Bgra32 => 0,
    };
    let (xor_offset, xor_stride, mask_offset, mask_stride) = compute_layout(
        data.len(),
        width,
        height,
        bpp,
        palette_entries,
        has_mask,
        matches!(kind, SampleKind::Bgra32),
    )?;

    Ok(Header {
        width,
        height,
        kind,
        palette_entries,
        has_mask: mask_stride != 0,
        xor_offset,
        xor_stride,
        mask_offset,
        mask_stride,
    })
}

/// Validates the bitmap and mask extents, returning their offsets and strides.
///
/// With `mask_optional` (32 bpp), a doubled stored height is accepted without
/// mask bytes, because the alpha channel alone is sufficient there.
fn compute_layout(
    data_len: usize,
    width: usize,
    height: usize,
    bpp: u16,
    palette_entries: usize,
    has_mask: bool,
    mask_optional: bool,
) -> Result<(usize, usize, usize, usize), Error> {
    let palette_len = palette_entries
        .checked_mul(4)
        .ok_or_else(|| Error::format("ICO BMP palette size overflows"))?;
    let xor_offset = 40_usize
        .checked_add(palette_len)
        .ok_or_else(|| Error::format("ICO BMP palette size overflows"))?;
    let row_bits = usize::from(bpp)
        .checked_mul(width)
        .ok_or_else(|| Error::format("ICO BMP row size overflows"))?;
    let xor_stride = row_bits
        .div_ceil(32)
        .checked_mul(4)
        .ok_or_else(|| Error::format("ICO BMP row size overflows"))?;
    let xor_len = xor_stride
        .checked_mul(height)
        .ok_or_else(|| Error::format("ICO BMP bitmap size overflows"))?;
    let xor_end = xor_offset
        .checked_add(xor_len)
        .ok_or_else(|| Error::format("ICO BMP bitmap size overflows"))?;
    if xor_end > data_len {
        return Err(Error::format("truncated ICO BMP XOR bitmap"));
    }
    let (mask_offset, mask_stride) = if has_mask {
        let mask_stride = width
            .div_ceil(32)
            .checked_mul(4)
            .ok_or_else(|| Error::format("ICO BMP mask row size overflows"))?;
        let mask_len = mask_stride
            .checked_mul(height)
            .ok_or_else(|| Error::format("ICO BMP mask size overflows"))?;
        let mask_end = xor_end
            .checked_add(mask_len)
            .ok_or_else(|| Error::format("ICO BMP mask size overflows"))?;
        if mask_end > data_len {
            if mask_optional && data_len == xor_end {
                (xor_end, 0)
            } else {
                return Err(Error::format("truncated ICO BMP AND mask"));
            }
        } else {
            (xor_end, mask_stride)
        }
    } else {
        (xor_end, 0)
    };
    Ok((xor_offset, xor_stride, mask_offset, mask_stride))
}

/// Reads the BGRA palette of indexed bitmaps as RGB triples.
fn read_palette(data: &[u8], header: &Header) -> Result<Vec<[u8; 3]>, Error> {
    let mut palette = Vec::with_capacity(header.palette_entries);
    if let SampleKind::Indexed(_) = header.kind {
        for index in 0..header.palette_entries {
            let start = 40 + index * 4;
            let entry = data
                .get(start..start + 4)
                .ok_or_else(|| Error::format("truncated ICO BMP palette"))?;
            palette.push([entry[2], entry[1], entry[0]]);
        }
    }
    Ok(palette)
}

fn sample_index(bits: IndexedBits, row: &[u8], x: usize) -> Option<u8> {
    match bits {
        IndexedBits::One => row.get(x / 8).map(|&byte| (byte >> (7 - x % 8)) & 1),
        IndexedBits::Four => row.get(x / 2).map(|&byte| {
            if x.is_multiple_of(2) {
                byte >> 4
            } else {
                byte & 0x0F
            }
        }),
        IndexedBits::Eight => row.get(x).copied(),
    }
}

fn bit_is_set(row: &[u8], x: usize) -> bool {
    row.get(x / 8)
        .is_some_and(|&byte| (byte >> (7 - x % 8)) & 1 == 1)
}

/// Decodes one pixel to RGBA, applying the AND mask and alpha rules.
fn rgba_at(
    kind: SampleKind,
    palette: &[[u8; 3]],
    row: &[u8],
    mask_row: Option<&[u8]>,
    x: usize,
) -> Result<[u8; 4], Error> {
    let (red, green, blue) = match kind {
        SampleKind::Bgra32 => {
            let pixel = row.get(x * 4..x * 4 + 4).ok_or_else(truncated)?;
            (pixel[2], pixel[1], pixel[0])
        }
        SampleKind::Bgr24 => {
            let pixel = row.get(x * 3..x * 3 + 3).ok_or_else(truncated)?;
            (pixel[2], pixel[1], pixel[0])
        }
        SampleKind::Bgr555 => {
            let low = *row.get(x * 2).ok_or_else(truncated)?;
            let high = *row.get(x * 2 + 1).ok_or_else(truncated)?;
            let color = u16::from_le_bytes([low, high]);
            let red = (color >> 10) & 0x1F;
            let green = (color >> 5) & 0x1F;
            let blue = color & 0x1F;
            (expand_five(red), expand_five(green), expand_five(blue))
        }
        SampleKind::Indexed(bits) => {
            let index = sample_index(bits, row, x).ok_or_else(truncated)?;
            let color = palette.get(usize::from(index)).ok_or_else(|| {
                Error::format(format!(
                    "ICO BMP palette index {index} is out of range ({} entries)",
                    palette.len()
                ))
            })?;
            (color[0], color[1], color[2])
        }
    };
    let masked = mask_row.is_some_and(|mask| bit_is_set(mask, x));
    // 32 bpp carries a real alpha channel, so the AND mask is not applied
    // here; `decode` falls back to it only when every alpha byte is zero.
    let alpha = if matches!(kind, SampleKind::Bgra32) {
        *row.get(x * 4 + 3).ok_or_else(truncated)?
    } else if masked {
        0
    } else {
        255
    };
    Ok([red, green, blue, alpha])
}

/// Expands a 5-bit channel to full 8-bit range (bit replication).
fn expand_five(value: u16) -> u8 {
    let value = u8::try_from(value & 0x1F).unwrap_or(0x1F);
    (value << 3) | (value >> 2)
}

/// Decodes a BMP DIB payload (no `BITMAPFILEHEADER`) into RGBA pixels.
pub(crate) fn decode(data: &[u8], entry_width: u32, entry_height: u32) -> Result<Vec<u8>, Error> {
    let header = parse_header(data, entry_width, entry_height)?;
    let palette = read_palette(data, &header)?;
    let mut rgba = Vec::with_capacity(header.width * header.height * 4);
    for y in 0..header.height {
        let source_y = header.height - 1 - y;
        let xor_start = header.xor_offset + source_y * header.xor_stride;
        let xor_row = data
            .get(xor_start..xor_start + header.xor_stride)
            .ok_or_else(truncated)?;
        let mask_row = if header.has_mask {
            let mask_start = header.mask_offset + source_y * header.mask_stride;
            Some(
                data.get(mask_start..mask_start + header.mask_stride)
                    .ok_or_else(truncated)?,
            )
        } else {
            None
        };
        for x in 0..header.width {
            rgba.extend_from_slice(&rgba_at(header.kind, &palette, xor_row, mask_row, x)?);
        }
    }
    // Legacy 32 bpp icons often leave the alpha channel at zero and express
    // transparency only through the AND mask. When no pixel has a nonzero
    // alpha byte, fall back to the mask (opaque where its bit is clear) so such
    // icons do not decode as a fully transparent image.
    if matches!(header.kind, SampleKind::Bgra32)
        && header.has_mask
        && !rgba.as_chunks::<4>().0.iter().any(|pixel| pixel[3] != 0)
    {
        for y in 0..header.height {
            let source_y = header.height - 1 - y;
            let mask_start = header.mask_offset + source_y * header.mask_stride;
            let mask_row = data
                .get(mask_start..mask_start + header.mask_stride)
                .ok_or_else(truncated)?;
            for x in 0..header.width {
                let alpha = if bit_is_set(mask_row, x) { 0 } else { 255 };
                let index = (y * header.width + x) * 4 + 3;
                if let Some(slot) = rgba.get_mut(index) {
                    *slot = alpha;
                }
            }
        }
    }
    Ok(rgba)
}

fn field_i32(value: usize) -> [u8; 4] {
    i32::try_from(value).unwrap_or(i32::MAX).to_le_bytes()
}

fn field_u32(value: usize) -> [u8; 4] {
    u32::try_from(value).unwrap_or(u32::MAX).to_le_bytes()
}

/// Encodes RGBA pixels as a 32 bpp BMP DIB with a bottom-up XOR bitmap and an
/// AND mask that clears fully transparent pixels.
pub(crate) fn encode(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    let xor_stride = width * 4;
    let mask_stride = width.div_ceil(32) * 4;
    let size_image = xor_stride * height + mask_stride * height;
    let mut out = Vec::with_capacity(40 + size_image);
    out.extend_from_slice(&40_u32.to_le_bytes());
    out.extend_from_slice(&field_i32(width));
    out.extend_from_slice(&field_i32(height * 2));
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&32_u16.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&field_u32(size_image));
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    for row in rgba.chunks_exact(width * 4).rev() {
        for &[red, green, blue, alpha] in row.as_chunks::<4>().0 {
            out.extend_from_slice(&[blue, green, red, alpha]);
        }
    }
    for row in rgba.chunks_exact(width * 4).rev() {
        let mut mask = vec![0_u8; mask_stride];
        for (x, &[_, _, _, alpha]) in row.as_chunks::<4>().0.iter().enumerate() {
            if alpha == 0 {
                mask[x / 8] |= 1 << (7 - x % 8);
            }
        }
        out.extend_from_slice(&mask);
    }
    out
}
