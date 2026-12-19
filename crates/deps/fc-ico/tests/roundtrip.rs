//! Encode → write → read → decode roundtrips, multi-entry ordering and cursors.

mod support;

use std::io::Cursor;

use fc_ico::{IconDir, IconDirEntry, IconImage, ResourceType};
use support::TestResult;

#[derive(Clone, Copy)]
enum Mode {
    Opaque,
    Semitransparent,
    Transparent,
}

fn pattern(size: u32, mode: Mode) -> Vec<u8> {
    let edge = usize::try_from(size).unwrap_or(0);
    let count = edge * edge;
    let mut pixels = Vec::with_capacity(count * 4);
    for i in 0..count {
        let value = u8::try_from(i % 251).unwrap_or(0);
        let alpha = if i % 3 == 0 {
            0
        } else {
            u8::try_from(i).unwrap_or(0) | 1
        };
        let pixel = match mode {
            Mode::Opaque => [value, value.wrapping_add(37), value ^ 0xFF, 255],
            Mode::Semitransparent => [value, value.wrapping_add(37), value ^ 0xFF, alpha],
            Mode::Transparent => [value, value.wrapping_add(37), value ^ 0xFF, 0],
        };
        pixels.extend_from_slice(&pixel);
    }
    pixels
}

fn le_u16(bytes: &[u8], offset: usize) -> Result<u16, Box<dyn std::error::Error>> {
    let slice: [u8; 2] = bytes
        .get(offset..offset + 2)
        .ok_or("short directory header")?
        .try_into()?;
    Ok(u16::from_le_bytes(slice))
}

fn le_u32(bytes: &[u8], offset: usize) -> Result<u32, Box<dyn std::error::Error>> {
    let slice: [u8; 4] = bytes
        .get(offset..offset + 4)
        .ok_or("short directory header")?
        .try_into()?;
    Ok(u32::from_le_bytes(slice))
}

#[test]
fn roundtrip_all_sizes_and_alpha_modes() -> TestResult {
    for size in [1_u32, 16, 32, 256] {
        for mode in [Mode::Opaque, Mode::Semitransparent, Mode::Transparent] {
            let source = pattern(size, mode);
            let image = IconImage::from_rgba_data(size, size, source.clone());
            let entry = IconDirEntry::encode(&image)?;
            let mut dir = IconDir::new(ResourceType::Icon);
            dir.add_entry(entry);
            let mut bytes = Vec::new();
            dir.write(&mut bytes)?;
            let parsed = IconDir::read(Cursor::new(&bytes))?;
            assert_eq!(parsed.resource_type(), ResourceType::Icon);
            assert_eq!(parsed.entries().len(), 1);
            let decoded = parsed.entries().first().ok_or("missing entry")?.decode()?;
            assert_eq!((decoded.width(), decoded.height()), (size, size));
            assert_eq!(decoded.rgba_data(), source.as_slice());
        }
    }
    Ok(())
}

#[test]
fn multi_entry_directory_preserves_order_and_offsets() -> TestResult {
    let small = IconDirEntry::encode(&IconImage::from_rgba_data(
        16,
        16,
        pattern(16, Mode::Opaque),
    ))?;
    let large = IconDirEntry::encode(&IconImage::from_rgba_data(
        32,
        32,
        pattern(32, Mode::Semitransparent),
    ))?;
    let mut dir = IconDir::new(ResourceType::Icon);
    dir.add_entry(small.clone());
    dir.add_entry(large.clone());
    let mut bytes = Vec::new();
    dir.write(&mut bytes)?;

    let header_len = 6 + 2 * 16;
    assert_eq!(le_u32(&bytes, 6 + 12)?, u32::try_from(header_len)?);
    assert_eq!(
        le_u32(&bytes, 6 + 16 + 12)?,
        u32::try_from(header_len + small.data().len())?
    );
    assert_eq!(le_u32(&bytes, 6 + 8)?, u32::try_from(small.data().len())?);

    let parsed = IconDir::read(Cursor::new(&bytes))?;
    assert_eq!(parsed.entries().len(), 2);
    assert_eq!(parsed.entries().first().ok_or("missing entry")?.width(), 16);
    assert_eq!(parsed.entries().get(1).ok_or("missing entry")?.width(), 32);
    assert_eq!(
        parsed.entries().first().ok_or("missing")?.data(),
        small.data()
    );
    assert_eq!(
        parsed.entries().get(1).ok_or("missing")?.data(),
        large.data()
    );
    Ok(())
}

#[test]
fn cursor_hotspot_roundtrips() -> TestResult {
    let mut image = IconImage::from_rgba_data(16, 16, pattern(16, Mode::Opaque));
    image.set_cursor_hotspot(Some((7, 9)));
    let entry = IconDirEntry::encode(&image)?;
    let mut dir = IconDir::new(ResourceType::Cursor);
    dir.add_entry(entry);
    let mut bytes = Vec::new();
    dir.write(&mut bytes)?;

    let parsed = IconDir::read(Cursor::new(&bytes))?;
    assert_eq!(parsed.resource_type(), ResourceType::Cursor);
    let entry = parsed.entries().first().ok_or("missing entry")?;
    assert_eq!(entry.bits_per_pixel(), 9);
    assert_eq!((le_u16(&bytes, 6 + 4)?, le_u16(&bytes, 6 + 6)?), (7, 9));
    let decoded = entry.decode()?;
    assert_eq!((decoded.width(), decoded.height()), (16, 16));
    Ok(())
}

#[test]
fn empty_directory_parses() -> TestResult {
    let dir = IconDir::new(ResourceType::Icon);
    let mut bytes = Vec::new();
    dir.write(&mut bytes)?;
    let parsed = IconDir::read(Cursor::new(&bytes))?;
    assert_eq!(parsed.resource_type(), ResourceType::Icon);
    assert!(parsed.entries().is_empty());
    Ok(())
}

#[test]
fn large_icons_encode_as_png() -> TestResult {
    // 256x256 of one color: the BMP DIB would be ~270 KB, PNG is tiny.
    let image = IconImage::from_rgba_data(256, 256, vec![7; 256 * 256 * 4]);
    let entry = IconDirEntry::encode(&image)?;
    assert!(entry.is_png());
    assert!(entry.data().len() < 4096);
    assert_eq!(entry.decode()?.rgba_data(), image.rgba_data());
    Ok(())
}

#[test]
fn icon_encode_uses_planes_and_bit_count_words() -> TestResult {
    let entry = IconDirEntry::encode(&IconImage::from_rgba_data(16, 16, vec![255; 16 * 16 * 4]))?;
    assert_eq!(entry.bits_per_pixel(), 32);
    assert_eq!(entry.width(), 16);
    assert_eq!(entry.height(), 16);
    assert!(!entry.is_png());
    Ok(())
}
