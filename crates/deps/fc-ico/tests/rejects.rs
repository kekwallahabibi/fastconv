//! Rejection paths for malformed containers, entries and encode inputs.

mod support;

use std::io::Cursor;

use fc_ico::{IconDir, IconDirEntry, IconImage};
use support::{
    TestResult, dib_header, first_entry, pack_8bpp, pack_mask, png_bytes, single_entry_container,
};

#[test]
fn rejects_malformed_directory_headers() {
    // Short header (< 6 bytes).
    assert!(IconDir::read(Cursor::new(&[0_u8; 5][..])).is_err());
    // Reserved field must be zero.
    assert!(IconDir::read(Cursor::new(&[1_u8, 0, 1, 0, 0, 0][..])).is_err());
    // Only icon (1) and cursor (2) resource types are accepted.
    assert!(IconDir::read(Cursor::new(&[0_u8, 0, 3, 0, 0, 0][..])).is_err());
    // Declared entries must fit in the container.
    assert!(IconDir::read(Cursor::new(&[0_u8, 0, 1, 0, 2, 0][..])).is_err());
}

#[test]
fn rejects_bad_entry_extents() {
    let payload = [0_u8; 40];

    // Entry offset points inside the 22-byte directory header.
    let mut bytes = single_entry_container(1, 1, 1, 32, &payload);
    bytes[6 + 12..6 + 16].copy_from_slice(&21_u32.to_le_bytes());
    assert!(IconDir::read(Cursor::new(&bytes)).is_err());

    // Entry offset + size extends past the container.
    let mut bytes = single_entry_container(1, 1, 1, 32, &payload);
    bytes[6 + 8..6 + 12].copy_from_slice(&100_u32.to_le_bytes());
    assert!(IconDir::read(Cursor::new(&bytes)).is_err());

    // Entry offset + size that would overflow.
    let mut bytes = single_entry_container(1, 1, 1, 32, &payload);
    bytes[6 + 8..6 + 12].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes[6 + 12..6 + 16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(IconDir::read(Cursor::new(&bytes)).is_err());
}

#[test]
fn rejects_malformed_bmp_payloads() -> TestResult {
    // biSize must be exactly 40.
    let mut payload = dib_header(1, 2, 32, 0);
    payload[0..4].copy_from_slice(&41_u32.to_le_bytes());
    assert!(
        first_entry(&single_entry_container(1, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );

    // Unsupported bit depth.
    let payload = dib_header(1, 2, 2, 0);
    assert!(
        first_entry(&single_entry_container(1, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );

    // XOR bitmap shorter than stride * height.
    let mut payload = dib_header(3, 2, 24, 0);
    payload.extend_from_slice(&[0_u8; 8]);
    assert!(
        first_entry(&single_entry_container(3, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );

    // AND mask missing although biHeight is 2 * height (24 bpp needs it).
    let mut payload = dib_header(2, 2, 24, 0);
    payload.extend_from_slice(&[0_u8; 8]);
    assert!(
        first_entry(&single_entry_container(2, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );

    // Palette index outside the palette.
    let mut payload = dib_header(3, 2, 8, 1);
    payload.extend_from_slice(&[0, 0, 0, 0]);
    payload.extend_from_slice(&pack_8bpp(&[5, 0, 0]));
    payload.extend_from_slice(&pack_mask(&[false; 3]));
    assert!(
        first_entry(&single_entry_container(3, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );

    // Truncated palette for biClrUsed entries.
    let payload = dib_header(1, 2, 8, 16);
    assert!(
        first_entry(&single_entry_container(1, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );

    // biWidth disagrees with the directory entry.
    let mut payload = dib_header(4, 2, 32, 0);
    payload.extend_from_slice(&[0_u8; 16]);
    payload.extend_from_slice(&[0_u8; 4]);
    assert!(
        first_entry(&single_entry_container(3, 1, 1, 32, &payload))?
            .decode()
            .is_err()
    );
    Ok(())
}

#[test]
fn rejects_aliased_entry_payloads() {
    // Two entries pointing at the same 64-byte payload would copy it twice
    // (128 bytes) from a container that only holds it once; the cumulative
    // budget rejects it.
    let payload = [0_u8; 64];
    let header_len = 6 + 2 * 16;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    for _ in 0..2 {
        bytes.push(1);
        bytes.push(1);
        bytes.push(0);
        bytes.push(0);
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&32_u16.to_le_bytes());
        bytes.extend_from_slice(
            &u32::try_from(payload.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        bytes.extend_from_slice(&u32::try_from(header_len).unwrap_or(u32::MAX).to_le_bytes());
    }
    bytes.extend_from_slice(&payload);
    assert!(IconDir::read(Cursor::new(&bytes)).is_err());
}

#[test]
fn rejects_malformed_png_payloads() -> TestResult {
    // IHDR dimensions disagree with the directory entry.
    let png = png_bytes(8, 8, fc_png::ColorType::Rgb, &[0_u8; 8 * 8 * 3])?;
    let entry = first_entry(&single_entry_container(16, 16, 1, 32, &png))?;
    assert!(entry.decode().is_err());

    // Signature only: no valid PNG stream follows.
    let signature = [0x89_u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let entry = first_entry(&single_entry_container(1, 1, 1, 32, &signature))?;
    assert!(entry.decode().is_err());

    // IEND carrying data is rejected by the trailer validation.
    let mut png = png_bytes(1, 1, fc_png::ColorType::Rgb, &[0_u8; 3])?;
    let len = png.len();
    png[len - 12..len - 8].copy_from_slice(&1_u32.to_le_bytes());
    let entry = first_entry(&single_entry_container(1, 1, 1, 32, &png))?;
    assert!(entry.validate().is_err());
    assert!(entry.decode().is_err());
    Ok(())
}

#[test]
fn rejects_invalid_encode_inputs() {
    assert!(IconDirEntry::encode(&IconImage::from_rgba_data(0, 16, Vec::new())).is_err());
    assert!(IconDirEntry::encode(&IconImage::from_rgba_data(16, 0, Vec::new())).is_err());
    assert!(IconDirEntry::encode(&IconImage::from_rgba_data(257, 1, vec![0; 257 * 4])).is_err());
    assert!(IconDirEntry::encode(&IconImage::from_rgba_data(4, 4, vec![0; 10])).is_err());
}
