//! Regression tests for the silent wrong-colour bug tracked as
//! zune-image#496 (a YCbCr JPEG decoded as if its samples were already
//! RGB), plus progressive/restart, limit, and strictness coverage.
//!
//! Most fixtures are produced in-test with the workspace `fc-jpeg-enc`
//! dev-dependency; the progressive one is checked in because that encoder
//! writes baseline streams only.

use fc_jpeg_dec::{ColorSpace, DecoderOptions, Error, JpegDecoder};
use fc_jpeg_enc::{ColorType, Encoder, SamplingFactor};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SIZE: u16 = 16;

fn byte(value: u32) -> u8 {
    u8::try_from(value % 256).unwrap_or(0)
}

fn quadrant_pixels() -> Vec<u8> {
    let mut pixels = Vec::with_capacity(16 * 16 * 3);
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let rgb: [u8; 3] = match (x >= 8, y >= 8) {
                (false, false) => [255, 0, 0],
                (true, false) => [0, 255, 0],
                (false, true) => [0, 0, 255],
                (true, true) => [128, 128, 128],
            };
            pixels.extend_from_slice(&rgb);
        }
    }
    pixels
}

fn encode_with(
    pixels: &[u8],
    width: u16,
    height: u16,
    color: ColorType,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, 95);
    encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
    encoder.encode(pixels, width, height, color)?;
    Ok(out)
}

fn encode_quadrants() -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    encode_with(&quadrant_pixels(), SIZE, SIZE, ColorType::Rgb)
}

/// Progressive (`SOF2`) JPEG with one MCU per restart interval, pre-encoded
/// from the [`progressive_with_restart_roundtrips`] source gradient at
/// quality 95, 4:4:4 (Pillow: `progressive=True, restart_marker_blocks=1,
/// subsampling=0`). `fc-jpeg-enc` writes baseline streams only, so this
/// fixture is checked in instead of generated in-test.
const PROGRESSIVE_RESTART: &[u8] = include_bytes!("data/progressive_restart.jpg");

fn decode_rgb(bytes: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    Ok(JpegDecoder::new_with_options(bytes, options).decode()?)
}

fn pixel(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
    let base = (y * width + x) * 3;
    [
        pixels.get(base).copied().unwrap_or(0),
        pixels.get(base + 1).copied().unwrap_or(0),
        pixels.get(base + 2).copied().unwrap_or(0),
    ]
}

fn assert_close(actual: [u8; 3], expected: [u8; 3], tolerance: u8, label: &str) {
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!(
            a.abs_diff(*e) <= tolerance,
            "{label}: got {actual:?}, expected {expected:?} (+/-{tolerance})"
        );
    }
}

fn inserted_adobe(bytes: &[u8], transform: u8) -> Vec<u8> {
    // APP14: length 14, "Adobe", version 100, flags 0/0, transform byte.
    let segment: [u8; 16] = [
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        transform,
    ];
    let mut out = Vec::with_capacity(bytes.len() + segment.len());
    out.extend_from_slice(&bytes[..2]);
    out.extend_from_slice(&segment);
    out.extend_from_slice(&bytes[2..]);
    out
}

/// Locate the SOF0 segment (marker index) in an encoded fixture.
fn sof_offset(bytes: &[u8]) -> Result<usize, Box<dyn std::error::Error>> {
    bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xC0])
        .ok_or_else(|| "fixture has an SOF0 marker".into())
}

#[test]
fn jfif_ycbcr_quadrants_decode_to_expected_rgb() -> TestResult {
    let bytes = encode_quadrants()?;
    let mut decoder = JpegDecoder::new(bytes.as_slice());
    decoder.decode_headers()?;
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::YCbCr));
    let pixels = decoder.decode()?;
    assert_eq!(pixels.len(), 16 * 16 * 3);
    assert_close(pixel(&pixels, 16, 4, 4), [255, 0, 0], 10, "red quadrant");
    assert_close(pixel(&pixels, 16, 11, 4), [0, 255, 0], 10, "green quadrant");
    assert_close(pixel(&pixels, 16, 4, 11), [0, 0, 255], 10, "blue quadrant");
    assert_close(
        pixel(&pixels, 16, 11, 11),
        [128, 128, 128],
        10,
        "grey quadrant",
    );
    Ok(())
}

/// #496 regression: an Adobe APP14 marker with transform 1 (YCbCr) inserted
/// into a JFIF file must not change the decoded pixels.
#[test]
fn adobe_app14_transform1_preserves_ycbcr_pixels_496() -> TestResult {
    let bytes = encode_quadrants()?;
    let with_adobe = inserted_adobe(&bytes, 1);

    let mut plain = JpegDecoder::new(bytes.as_slice());
    plain.decode_headers()?;
    assert_eq!(plain.input_colorspace(), Some(ColorSpace::YCbCr));
    let plain_pixels = plain.decode()?;

    let mut annotated = JpegDecoder::new(with_adobe.as_slice());
    annotated.decode_headers()?;
    assert_eq!(annotated.input_colorspace(), Some(ColorSpace::YCbCr));
    let annotated_pixels = annotated.decode()?;

    assert_eq!(plain_pixels, annotated_pixels);
    assert_close(
        pixel(&annotated_pixels, 16, 4, 4),
        [255, 0, 0],
        10,
        "red quadrant",
    );
    Ok(())
}

/// #496 regression, opposite direction: component ids `R,G,B` plus an Adobe
/// transform of 0 mean the samples really are RGB and must pass through
/// unconverted (not YCbCr-converted a second time).
#[test]
fn adobe_app14_rgb_ids_pass_through_unconverted_496() -> TestResult {
    let mut bytes = encode_quadrants()?;
    let sof = sof_offset(&bytes)?;
    // SOF0 payload: len(2) prec(1) height(2) width(2) count(1), then per
    // component: id, sampling, quant table.
    assert_eq!(bytes[sof + 9], 3, "fixture has three components");
    for (index, id) in b"RGB".iter().enumerate() {
        bytes[sof + 10 + index * 3] = *id;
    }
    // The SOS header references components by the same ids; rewrite those too.
    let sos = bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .ok_or("fixture has an SOS marker")?;
    assert_eq!(bytes[sos + 4], 3, "fixture scan has three components");
    for (index, id) in b"RGB".iter().enumerate() {
        bytes[sos + 5 + index * 2] = *id;
    }
    let rgb_bytes = inserted_adobe(&bytes, 0);

    let mut decoder = JpegDecoder::new_with_options(
        rgb_bytes.as_slice(),
        DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB),
    );
    decoder.decode_headers()?;
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB));
    let pixels = decoder.decode()?;

    // The sample data is still the YCbCr encoding of pure red
    // (Y,Cb,Cr) ~= (76, 85, 255). Passthrough must surface those raw
    // values, clearly different from the YCbCr-converted [255, 0, 0].
    let red = pixel(&pixels, 16, 4, 4);
    assert_close(red, [76, 85, 255], 12, "raw RGB passthrough");
    assert!(
        red[0].abs_diff(255) > 100,
        "RGB-id samples must not be YCbCr-converted: {red:?}"
    );
    Ok(())
}

#[test]
fn progressive_with_restart_roundtrips() -> TestResult {
    let (width, height) = (32_u32, 24_u32);
    let mut source = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            source.extend_from_slice(&[
                byte(x * 7 + y * 3),
                byte(x * 2 + y * 11),
                byte(x * 5 + y * 5 + 40),
            ]);
        }
    }
    let bytes = PROGRESSIVE_RESTART;
    assert!(
        bytes.windows(2).any(|pair| pair == [0xFF, 0xC2]),
        "fixture must use SOF2 (progressive)"
    );
    let options = DecoderOptions::default()
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let pixels = JpegDecoder::new_with_options(bytes, options).decode()?;
    assert_eq!(pixels.len(), source.len());
    let mean: f64 = pixels
        .iter()
        .zip(source.iter())
        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
        .sum::<f64>()
        / f64::from(u32::try_from(pixels.len())?);
    assert!(
        mean < 4.0,
        "progressive roundtrip diverged: mean abs diff {mean}"
    );
    Ok(())
}

#[test]
fn grayscale_defaults_to_luma_and_replicates() -> TestResult {
    let mut luma = Vec::with_capacity(16 * 16);
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            luma.push(byte(x * 13 + y * 7));
        }
    }
    let bytes = encode_with(&luma, SIZE, SIZE, ColorType::Luma)?;
    let mut decoder = JpegDecoder::new(bytes.as_slice());
    decoder.decode_headers()?;
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::Luma));
    // The unset-output default is RGB (matching the previous decoder),
    // so greyscale decodes replicate into three channels.
    assert_eq!(decoder.output_buffer_size(), Some(16 * 16 * 3));
    let pixels = decoder.decode()?;
    assert_eq!(pixels.len(), 16 * 16 * 3);

    // Explicit Luma output yields the single-channel plane.
    let luma_options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);
    let plane = JpegDecoder::new_with_options(bytes.as_slice(), luma_options).decode()?;
    assert_eq!(plane.len(), 16 * 16);

    let rgb = decode_rgb(&bytes)?;
    for triple in rgb.as_chunks::<3>().0 {
        assert_eq!(triple[0], triple[1]);
        assert_eq!(triple[1], triple[2]);
    }
    Ok(())
}

#[test]
fn rgba_output_is_available_for_rgb_input() -> TestResult {
    let bytes = encode_quadrants()?;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(bytes.as_slice(), options);
    decoder.decode_headers()?;
    assert_eq!(decoder.output_buffer_size(), Some(16 * 16 * 4));
    let mut out = vec![0_u8; 16 * 16 * 4];
    decoder.decode_into(&mut out)?;
    assert!(out.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
    assert_close([out[0], out[1], out[2]], [255, 0, 0], 12, "first pixel");
    Ok(())
}

/// Rewrite a one-component SOF0 into a three-component frame whose scan
/// still codes only the first component, i.e. a JPEG that is missing scan
/// data for two components.
fn widen_frame_to_three_components(bytes: &mut Vec<u8>) -> Result<(), Box<dyn std::error::Error>> {
    let sof = bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xC0])
        .ok_or("fixture has an SOF0 marker")?;
    if bytes[sof + 9] != 1 {
        return Err("fixture must be single-component".into());
    }
    let len = u16::from_be_bytes([bytes[sof + 2], bytes[sof + 3]]);
    bytes[sof + 2..sof + 4].copy_from_slice(&(len + 6).to_be_bytes());
    bytes[sof + 9] = 3;
    // Insert two extra component specs after the existing one (distinct ids:
    // the single-component fixture uses id 1).
    bytes.splice(sof + 13..sof + 13, [2, 0x11, 0, 3, 0x11, 0]);
    Ok(())
}

#[test]
fn strict_rejects_missing_component_scan() -> TestResult {
    let luma = vec![128_u8; 16 * 16];
    let mut bytes = encode_with(&luma, SIZE, SIZE, ColorType::Luma)?;
    widen_frame_to_three_components(&mut bytes)?;
    let strict = DecoderOptions::default()
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    assert!(
        JpegDecoder::new_with_options(bytes.as_slice(), strict)
            .decode()
            .is_err(),
        "strict mode must reject a component without scan data"
    );
    // Lenient mode still reconstructs the image from what is present.
    assert_eq!(
        JpegDecoder::new(bytes.as_slice()).decode()?.len(),
        16 * 16 * 3
    );
    Ok(())
}

#[test]
fn cmyk_output_is_an_explicit_error() -> TestResult {
    let bytes = encode_quadrants()?;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::CMYK);
    let mut decoder = JpegDecoder::new_with_options(bytes.as_slice(), options);
    decoder.decode_headers()?;
    assert_eq!(decoder.output_buffer_size(), None);
    assert!(matches!(decoder.decode(), Err(Error::Unsupported(_))));
    Ok(())
}

#[test]
fn strict_rejects_truncated_lenient_recovers() -> TestResult {
    let mut bytes = encode_quadrants()?;
    bytes.truncate(bytes.len() - 24);

    let strict = DecoderOptions::default().set_strict_mode(true);
    assert!(
        JpegDecoder::new_with_options(bytes.as_slice(), strict)
            .decode()
            .is_err()
    );

    let pixels = JpegDecoder::new(bytes.as_slice()).decode()?;
    assert_eq!(pixels.len(), 16 * 16 * 3);
    Ok(())
}

#[test]
fn oversized_header_and_dimension_caps_are_limits() -> TestResult {
    let mut bytes = encode_quadrants()?;
    let sof = sof_offset(&bytes)?;
    // Patch height/width to 40000x40000: 1.6G pixels exceeds the pixel cap.
    bytes[sof + 5..sof + 7].copy_from_slice(&40_000_u16.to_be_bytes());
    bytes[sof + 7..sof + 9].copy_from_slice(&40_000_u16.to_be_bytes());
    let mut decoder = JpegDecoder::new(bytes.as_slice());
    assert!(matches!(decoder.decode_headers(), Err(Error::Limit(_))));

    let bytes = encode_quadrants()?;
    let capped = DecoderOptions::default().set_max_width(8);
    let mut decoder = JpegDecoder::new_with_options(bytes.as_slice(), capped);
    assert!(matches!(decoder.decode_headers(), Err(Error::Limit(_))));
    Ok(())
}

#[test]
fn decode_into_rejects_short_buffer() -> TestResult {
    let bytes = encode_quadrants()?;
    let mut decoder = JpegDecoder::new(bytes.as_slice());
    decoder.decode_headers()?;
    let mut short = vec![0_u8; 16 * 16 * 3 - 1];
    assert!(decoder.decode_into(&mut short).is_err());
    Ok(())
}

/// Remove every APP14 segment, to exercise the no-Adobe colour defaults.
fn removed_adobe(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if index + 4 <= bytes.len() && bytes[index..].starts_with(&[0xFF, 0xEE]) {
            let len = usize::from(u16::from_be_bytes([bytes[index + 2], bytes[index + 3]]));
            index += 2 + len;
            continue;
        }
        out.push(bytes[index]);
        index += 1;
    }
    out
}

/// Four-component JPEGs without an Adobe APP14 marker are plain CMYK
/// (the libjpeg convention), not YCCK.
#[test]
fn four_component_without_app14_defaults_to_cmyk() -> TestResult {
    let mut pixels = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            pixels.extend_from_slice(&[byte(x * 9), byte(y * 7), byte(x + y), 0]);
        }
    }
    let bytes = encode_with(&pixels, SIZE, SIZE, ColorType::Cmyk)?;
    let stripped = removed_adobe(&bytes);
    assert!(stripped.len() < bytes.len(), "fixture must carry an APP14");
    let mut decoder = JpegDecoder::new(stripped.as_slice());
    decoder.decode_headers()?;
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::CMYK));
    let rgb = decode_rgb(&stripped)?;
    assert_eq!(rgb.len(), 16 * 16 * 3);
    Ok(())
}
