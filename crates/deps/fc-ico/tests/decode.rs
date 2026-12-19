//! Hand-built BMP DIB (1/4/8/16/24/32 bpp) and PNG-in-ICO payload decoding.

mod support;

use fc_ico::IconImage;
use support::{
    TestResult, dib, dib_header, first_entry, pack_1bpp, pack_4bpp, pack_8bpp, pack_bgr24,
    pack_bgra32, pack_mask, png_bytes, single_entry_container,
};

fn decode_entry(
    width: u8,
    height: u8,
    payload: &[u8],
) -> Result<IconImage, Box<dyn std::error::Error>> {
    let entry = first_entry(&single_entry_container(width, height, 1, 32, payload))?;
    Ok(entry.decode()?)
}

fn assert_pixels(image: &IconImage, expected: &[[u8; 4]]) {
    let mut flat = Vec::with_capacity(expected.len() * 4);
    for pixel in expected {
        flat.extend_from_slice(pixel);
    }
    assert_eq!(image.rgba_data(), flat.as_slice());
}

/// On-disk palette entries are BGRA; decoded pixels are RGBA.
fn opaque(entry: [u8; 4]) -> [u8; 4] {
    [entry[2], entry[1], entry[0], 255]
}

fn masked(entry: [u8; 4]) -> [u8; 4] {
    [entry[2], entry[1], entry[0], 0]
}

#[test]
fn decodes_1bpp_with_palette_and_mask() -> TestResult {
    // Palette entries are BGRA: index 0 red, index 1 green.
    let palette = [[0, 0, 255, 255], [0, 255, 0, 255]];
    // Rows are stored bottom-up.
    let xor_rows = [pack_1bpp(&[0, 0, 1]), pack_1bpp(&[1, 0, 1])];
    let mask_rows = [
        pack_mask(&[false, true, false]),
        pack_mask(&[false, false, false]),
    ];
    let image = decode_entry(3, 2, &dib(3, 2, 1, 0, &palette, &xor_rows, &mask_rows))?;
    assert_eq!((image.width(), image.height()), (3, 2));
    assert_pixels(
        &image,
        &[
            [0, 255, 0, 255],
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [255, 0, 0, 255],
            [255, 0, 0, 0],
            [0, 255, 0, 255],
        ],
    );
    Ok(())
}

#[test]
fn decodes_4bpp_with_palette_and_mask() -> TestResult {
    let palette: Vec<[u8; 4]> = (0..16_u8)
        .map(|i| {
            [
                i.wrapping_mul(16),
                i.wrapping_mul(8),
                255 - i.wrapping_mul(16),
                255,
            ]
        })
        .collect();
    // High nibble first; bottom row first.
    let xor_rows = [pack_4bpp(&[15, 2, 9]), pack_4bpp(&[3, 7, 0])];
    let mask_rows = [
        pack_mask(&[false, false, true]),
        pack_mask(&[false, false, false]),
    ];
    let image = decode_entry(3, 2, &dib(3, 2, 4, 16, &palette, &xor_rows, &mask_rows))?;
    assert_pixels(
        &image,
        &[
            opaque(palette[3]),
            opaque(palette[7]),
            opaque(palette[0]),
            opaque(palette[15]),
            opaque(palette[2]),
            masked(palette[9]),
        ],
    );
    Ok(())
}

#[test]
fn decodes_8bpp_with_palette_and_mask() -> TestResult {
    let palette = [
        [10, 20, 30, 255],
        [40, 50, 60, 255],
        [70, 80, 90, 255],
        [100, 110, 120, 255],
    ];
    let xor_rows = [pack_8bpp(&[1, 1, 0]), pack_8bpp(&[2, 0, 3])];
    let mask_rows = [
        pack_mask(&[true, false, false]),
        pack_mask(&[false, false, false]),
    ];
    let image = decode_entry(3, 2, &dib(3, 2, 8, 4, &palette, &xor_rows, &mask_rows))?;
    assert_pixels(
        &image,
        &[
            opaque(palette[2]),
            opaque(palette[0]),
            opaque(palette[3]),
            masked(palette[1]),
            opaque(palette[1]),
            opaque(palette[0]),
        ],
    );
    Ok(())
}

#[test]
fn decodes_24bpp_with_mask() -> TestResult {
    let xor_rows = [
        pack_bgr24(&[[4, 8, 12], [5, 10, 15], [6, 12, 18]]),
        pack_bgr24(&[[1, 2, 3], [2, 4, 6], [3, 6, 9]]),
    ];
    let mask_rows = [
        pack_mask(&[false, true, false]),
        pack_mask(&[false, false, false]),
    ];
    let image = decode_entry(3, 2, &dib(3, 2, 24, 0, &[], &xor_rows, &mask_rows))?;
    assert_pixels(
        &image,
        &[
            [1, 2, 3, 255],
            [2, 4, 6, 255],
            [3, 6, 9, 255],
            [4, 8, 12, 255],
            [5, 10, 15, 0],
            [6, 12, 18, 255],
        ],
    );
    Ok(())
}

#[test]
fn decodes_32bpp_using_alpha_over_mask() -> TestResult {
    let xor_rows = [
        pack_bgra32(&[[10, 11, 12, 0], [13, 14, 15, 200], [16, 17, 18, 255]]),
        pack_bgra32(&[[1, 2, 3, 255], [4, 5, 6, 128], [7, 8, 9, 0]]),
    ];
    let mask_rows = [
        pack_mask(&[false, false, false]),
        pack_mask(&[false, true, false]),
    ];
    let image = decode_entry(3, 2, &dib(3, 2, 32, 0, &[], &xor_rows, &mask_rows))?;
    assert_pixels(
        &image,
        &[
            [1, 2, 3, 255],
            [4, 5, 6, 128],
            [7, 8, 9, 0],
            [10, 11, 12, 0],
            [13, 14, 15, 200],
            [16, 17, 18, 255],
        ],
    );
    Ok(())
}

#[test]
fn decodes_32bpp_zero_alpha_falls_back_to_mask() -> TestResult {
    let xor_rows = [pack_bgra32(&[[10, 11, 12, 0], [13, 14, 15, 0]])];
    let mask_rows = [pack_mask(&[false, true])];
    let image = decode_entry(2, 1, &dib(2, 1, 32, 0, &[], &xor_rows, &mask_rows))?;
    assert_pixels(&image, &[[10, 11, 12, 255], [13, 14, 15, 0]]);
    Ok(())
}

#[test]
fn decodes_32bpp_doubled_height_without_mask_bytes() -> TestResult {
    // Legacy layout: biHeight counts a mask row that was never written. The
    // alpha channel is authoritative, so the entry still decodes.
    let mut payload = dib_header(1, 2, 32, 0);
    payload.extend_from_slice(&pack_bgra32(&[[1, 2, 3, 200]]));
    let image = decode_entry(1, 1, &payload)?;
    assert_pixels(&image, &[[1, 2, 3, 200]]);
    Ok(())
}

#[test]
fn decodes_16bpp_555_with_mask() -> TestResult {
    // X1R5G5B5 little-endian: pure red then pure green.
    let xor_rows = [vec![0x00, 0x7C, 0xE0, 0x03]];
    let image = decode_entry(2, 1, &dib(2, 1, 16, 0, &[], &xor_rows, &[vec![0; 4]]))?;
    assert_pixels(&image, &[[255, 0, 0, 255], [0, 255, 0, 255]]);
    Ok(())
}

#[test]
fn clamps_palette_to_bit_depth() -> TestResult {
    // biClrUsed above 2^8 is clamped to 256, keeping the XOR offset correct.
    let palette: Vec<[u8; 4]> = (0..=255_u8).map(|i| [i, i, i, 255]).collect();
    let xor_rows = [pack_8bpp(&[7])];
    let mask_rows = [pack_mask(&[false])];
    let image = decode_entry(1, 1, &dib(1, 1, 8, 300, &palette, &xor_rows, &mask_rows))?;
    assert_pixels(&image, &[[7, 7, 7, 255]]);
    Ok(())
}

#[test]
fn decodes_32bpp_without_mask_using_alpha_bytes() -> TestResult {
    let xor_rows = [pack_bgra32(&[[1, 2, 3, 7], [4, 5, 6, 0]])];
    let image = decode_entry(2, 1, &dib(2, 1, 32, 0, &[], &xor_rows, &[]))?;
    assert_pixels(&image, &[[1, 2, 3, 7], [4, 5, 6, 0]]);
    Ok(())
}

fn assert_png_decodes(
    width: u32,
    height: u32,
    color: fc_png::ColorType,
    pixels: &[u8],
    expected: &[[u8; 4]],
) -> TestResult {
    let png = png_bytes(width, height, color, pixels)?;
    let image = decode_entry(u8::try_from(width)?, u8::try_from(height)?, &png)?;
    assert_eq!((image.width(), image.height()), (width, height));
    assert_pixels(&image, expected);
    Ok(())
}

#[test]
fn decodes_png_payloads_for_all_8bit_color_types() -> TestResult {
    assert_png_decodes(
        2,
        2,
        fc_png::ColorType::Grayscale,
        &[10, 20, 30, 40],
        &[
            [10, 10, 10, 255],
            [20, 20, 20, 255],
            [30, 30, 30, 255],
            [40, 40, 40, 255],
        ],
    )?;
    assert_png_decodes(
        2,
        2,
        fc_png::ColorType::GrayscaleAlpha,
        &[10, 1, 20, 2, 30, 3, 40, 4],
        &[
            [10, 10, 10, 1],
            [20, 20, 20, 2],
            [30, 30, 30, 3],
            [40, 40, 40, 4],
        ],
    )?;
    assert_png_decodes(
        2,
        2,
        fc_png::ColorType::Rgb,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &[
            [1, 2, 3, 255],
            [4, 5, 6, 255],
            [7, 8, 9, 255],
            [10, 11, 12, 255],
        ],
    )?;
    assert_png_decodes(
        2,
        2,
        fc_png::ColorType::Rgba,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        &[
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ],
    )?;
    Ok(())
}

#[test]
fn rejects_apng_payload() -> TestResult {
    let mut bytes = Vec::new();
    {
        let mut encoder = fc_png::Encoder::new(&mut bytes, 2, 2);
        encoder.set_color(fc_png::ColorType::Rgba);
        encoder.set_depth(fc_png::BitDepth::Eight);
        encoder.set_animated(2, 0)?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&[0_u8; 16])?;
        writer.write_image_data(&[0_u8; 16])?;
        writer.finish()?;
    }
    let entry = first_entry(&single_entry_container(2, 2, 1, 32, &bytes))?;
    assert!(entry.decode().is_err());
    Ok(())
}

#[test]
fn validate_matches_decode_admission() -> TestResult {
    // 24 bpp, doubled height, no AND mask bytes: decode rejects, so validate
    // must reject too (probe relies on it before planning a conversion).
    let mut payload = dib_header(2, 2, 24, 0);
    payload.extend_from_slice(&[0_u8; 8]);
    let entry = first_entry(&single_entry_container(2, 1, 1, 32, &payload))?;
    assert!(entry.validate().is_err());

    // A well-formed 32 bpp entry validates.
    let payload = dib(
        1,
        1,
        32,
        0,
        &[],
        &[pack_bgra32(&[[1, 2, 3, 4]])],
        &[pack_mask(&[false])],
    );
    first_entry(&single_entry_container(1, 1, 1, 32, &payload))?.validate()?;
    Ok(())
}

#[test]
fn entry_accessors_report_stored_fields() -> TestResult {
    let payload = dib(
        2,
        1,
        32,
        0,
        &[],
        &[pack_bgra32(&[[1, 2, 3, 4], [5, 6, 7, 8]])],
        &[],
    );
    let entry = first_entry(&single_entry_container(0, 0, 1, 32, &payload))?;
    // Width and height bytes of 0 mean 256 in the accessors.
    assert_eq!(entry.width(), 256);
    assert_eq!(entry.height(), 256);
    assert_eq!(entry.bits_per_pixel(), 32);
    assert!(!entry.is_png());
    assert_eq!(entry.data().len(), 48);
    Ok(())
}
