//! Round-trip tests for the in-tree WebP codec: lossless exactness
//! across layouts and odd sizes, lossy bounded error, animated
//! decoding, and decoding of externally produced (libwebp)
//! fixture bytes embedded below.

use fc_webp::decoder::LoopCount;
use fc_webp::{EncodeRequest, LosslessConfig, LossyConfig, PixelLayout, WebPDecoder, oneshot};
use std::num::NonZeroU16;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn to_byte(v: usize) -> u8 {
    u8::try_from(v % 256).unwrap_or(0)
}

fn to_byte_u32(v: u32) -> u8 {
    u8::try_from(v % 256).unwrap_or(0)
}

fn pattern_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            px.push(to_byte(x * 7 + y * 3));
            px.push(to_byte(x * 2 + y * 11));
            px.push(to_byte((x ^ y) * 5));
        }
    }
    px
}

fn pattern_rgba(w: usize, h: usize) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let a = if x % 3 == 0 {
                0
            } else if x % 3 == 1 {
                128
            } else {
                255
            };
            px.push(to_byte(x * 7 + y * 3));
            px.push(to_byte(x * 2 + y * 11));
            px.push(to_byte((x ^ y) * 5));
            px.push(a);
        }
    }
    px
}

#[test]
fn lossless_rgb_roundtrip_is_exact() -> TestResult {
    for (w, h) in [(1_u32, 1_u32), (2, 2), (7, 3), (16, 16), (17, 15), (64, 48)] {
        let rgb = pattern_rgb(w as usize, h as usize);
        let encoded = EncodeRequest::lossless(
            &LosslessConfig::new().with_method(4),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .encode()?;
        let (decoded, dw, dh) = oneshot::decode_rgb(&encoded)?;
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, rgb, "lossless rgb {w}x{h}");
    }
    Ok(())
}

#[test]
fn lossless_rgba_roundtrip_is_exact() -> TestResult {
    for (w, h) in [(1_u32, 1_u32), (5, 5), (31, 17), (64, 48)] {
        let rgba = pattern_rgba(w as usize, h as usize);
        let encoded = EncodeRequest::lossless(
            &LosslessConfig::new().with_method(6),
            &rgba,
            PixelLayout::Rgba8,
            w,
            h,
        )
        .encode()?;
        let (decoded, dw, dh) = oneshot::decode_rgba(&encoded)?;
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, rgba, "lossless rgba {w}x{h}");
    }
    Ok(())
}

#[test]
fn lossless_gray_roundtrip_is_exact() -> TestResult {
    let gray: Vec<u8> = (0..255_u32).map(to_byte_u32).collect();
    let encoded =
        EncodeRequest::lossless(&LosslessConfig::new(), &gray, PixelLayout::L8, 15, 17).encode()?;
    let (decoded, w, h) = oneshot::decode_rgb(&encoded)?;
    assert_eq!((w, h), (15, 17));
    for (i, px) in decoded.as_chunks::<3>().0.iter().enumerate() {
        assert_eq!(px, &[gray[i], gray[i], gray[i]], "pixel {i}");
    }
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "test-only mean over at most a few megapixels; f64 mantissa is ample"
)]
fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / a.len().max(1) as f64
}

#[test]
fn lossy_rgb_roundtrip_is_close() -> TestResult {
    for (w, h) in [(16_u32, 16_u32), (17, 15), (64, 48), (31, 7)] {
        let rgb = pattern_rgb(w as usize, h as usize);
        for quality in [1.0_f32, 50.0, 80.0, 95.0, 100.0] {
            let encoded = EncodeRequest::lossy(
                &LossyConfig::new().with_quality(quality).with_method(4),
                &rgb,
                PixelLayout::Rgb8,
                w,
                h,
            )
            .encode()?;
            let (decoded, dw, dh) = oneshot::decode_rgb(&encoded)?;
            assert_eq!((dw, dh), (w, h));
            let mad = mean_abs_diff(&decoded, &rgb);
            let limit = if quality < 10.0 { 45.0 } else { 18.0 };
            assert!(mad < limit, "lossy {w}x{h} q{quality} mean abs diff {mad}");
        }
    }
    Ok(())
}

#[test]
fn lossy_rgba_alpha_roundtrips() -> TestResult {
    let rgba = pattern_rgba(33, 21);
    let encoded = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(85.0).with_method(4),
        &rgba,
        PixelLayout::Rgba8,
        33,
        21,
    )
    .encode()?;
    let (decoded, w, h) = oneshot::decode_rgba(&encoded)?;
    assert_eq!((w, h), (33, 21));
    let rgb_mad = {
        let a: Vec<u8> = decoded
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let b: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        mean_abs_diff(&a, &b)
    };
    assert!(rgb_mad < 18.0, "lossy rgba rgb diff {rgb_mad}");
    for (d, s) in decoded
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba.as_chunks::<4>().0.iter())
    {
        assert_eq!(d[3], s[3], "alpha must be lossless");
    }
    Ok(())
}

#[test]
fn decoder_reports_dimensions_and_alpha() -> TestResult {
    let rgba = pattern_rgba(9, 4);
    let encoded = EncodeRequest::lossless(&LosslessConfig::new(), &rgba, PixelLayout::Rgba8, 9, 4)
        .encode()?;
    let decoder = WebPDecoder::new(&encoded)?;
    assert_eq!(decoder.dimensions(), (9, 4));
    assert!(decoder.has_alpha());
    assert!(!decoder.is_animated());
    assert_eq!(decoder.output_buffer_size(), Some(9 * 4 * 4));
    Ok(())
}

#[test]
fn animated_webp_decodes_frames() -> TestResult {
    // Build a two-frame animation by hand from still encodes, the
    // same chunk surgery the pipeline encoder performs.
    let frame_a = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(90.0),
        &pattern_rgb(8, 8),
        PixelLayout::Rgb8,
        8,
        8,
    )
    .encode()?;
    let inner = extract_bitstream_chunks(&frame_a);
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(b"WEBP");
    // VP8X: animation flag, canvas 8x8.
    body.extend_from_slice(b"VP8X");
    body.extend_from_slice(&10_u32.to_le_bytes());
    body.extend_from_slice(&[0x02, 0, 0, 0, 7, 0, 0, 7, 0, 0]);
    // ANIM: opaque black background, loop forever.
    body.extend_from_slice(b"ANIM");
    body.extend_from_slice(&6_u32.to_le_bytes());
    body.extend_from_slice(&[0, 0, 0, 255, 0, 0]);
    for _ in 0..2 {
        let mut anmf: Vec<u8> = Vec::new();
        anmf.extend_from_slice(&[0, 0, 0, 0, 0, 0, 7, 0, 0, 7, 0, 0]);
        anmf.extend_from_slice(&100_u32.to_le_bytes()[..3]);
        anmf.push(0x02);
        anmf.extend_from_slice(&inner);
        chunks_push(&mut body, *b"ANMF", &anmf);
    }
    let mut file = Vec::new();
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&u32::try_from(body.len()).unwrap_or(0).to_le_bytes());
    file.extend_from_slice(&body);
    let mut decoder = WebPDecoder::new(&file)?;
    assert!(decoder.is_animated());
    assert_eq!(decoder.loop_count(), LoopCount::Forever);
    assert_eq!(decoder.dimensions(), (8, 8));
    let mut buf = vec![0_u8; decoder.output_buffer_size().unwrap_or(0)];
    let mut count = 0_u32;
    loop {
        match decoder.read_frame(&mut buf) {
            Ok(ms) => {
                assert_eq!(ms, 100);
                count += 1;
            }
            Err(err) if matches!(err.error(), fc_webp::DecodeError::NoMoreFrames) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    assert_eq!(count, 2);
    Ok(())
}

fn chunks_push(out: &mut Vec<u8>, fourcc: [u8; 4], payload: &[u8]) {
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(&u32::try_from(payload.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
}

fn extract_bitstream_chunks(file: &[u8]) -> Vec<u8> {
    let mut pos = 12_usize;
    let mut inner = Vec::new();
    while pos + 8 <= file.len() {
        let fourcc = &file[pos..pos + 4];
        let size = u32::from_le_bytes([file[pos + 4], file[pos + 5], file[pos + 6], file[pos + 7]])
            as usize;
        let end = pos + 8 + size + (size & 1);
        if fourcc == b"ALPH" || fourcc == b"VP8 " || fourcc == b"VP8L" {
            inner.extend_from_slice(&file[pos..end]);
            if fourcc != b"ALPH" {
                break;
            }
        }
        pos = end;
    }
    inner
}

#[test]
fn loop_count_times_is_reported() -> TestResult {
    let decoder = WebPDecoder::new(FF_ANIM)?;
    assert_eq!(
        decoder.loop_count(),
        LoopCount::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN))
    );
    Ok(())
}

#[test]
fn garbage_is_rejected_not_panicked() {
    assert!(matches!(
        oneshot::decode_rgb(&[0_u8; 32]),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
    assert!(matches!(
        oneshot::decode_rgb(b"RIFF\x04\x00\x00\x00WEBP"),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
    assert!(matches!(
        WebPDecoder::new(&[255_u8; 64]),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
}

// Fixture bytes produced by libwebp 1.x via the system encoder tool at capture time from the small_basic patterns.
const FF_LOSSLESS: &[u8] = &[
    82, 73, 70, 70, 104, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 92, 0, 0, 0, 47, 22, 0, 4, 0, 9,
    128, 72, 106, 127, 237, 29, 34, 250, 159, 94, 8, 100, 83, 28, 65, 187, 88, 48, 9, 35, 127, 206,
    29, 35, 209, 255, 232, 151, 36, 1, 24, 136, 166, 109, 68, 244, 254, 127, 121, 114, 114, 136,
    73, 211, 144, 159, 48, 182, 1, 0, 150, 9, 87, 59, 169, 173, 255, 127, 115, 35, 207, 201, 205,
    203, 15, 4, 67, 97, 8, 20, 6, 71, 32, 81, 208, 208, 49, 48, 177, 176, 113, 36, 176, 107, 6, 45,
];
const FF_LOSSY: &[u8] = &[
    82, 73, 70, 70, 36, 1, 0, 0, 87, 69, 66, 80, 86, 80, 56, 32, 24, 1, 0, 0, 48, 8, 0, 157, 1, 42,
    23, 0, 17, 0, 62, 109, 44, 147, 70, 164, 34, 33, 161, 48, 24, 8, 0, 128, 13, 137, 108, 0, 157,
    50, 132, 117, 7, 186, 112, 134, 109, 111, 109, 255, 93, 45, 96, 96, 170, 250, 36, 228, 128,
    126, 128, 117, 162, 254, 208, 2, 119, 218, 217, 151, 19, 23, 30, 84, 53, 124, 90, 199, 26, 31,
    65, 254, 44, 0, 0, 254, 254, 43, 241, 215, 62, 181, 19, 198, 162, 9, 214, 77, 36, 22, 9, 163,
    111, 161, 85, 126, 5, 193, 246, 31, 135, 64, 91, 107, 101, 31, 28, 44, 213, 140, 176, 117, 139,
    255, 63, 251, 241, 100, 52, 209, 210, 37, 188, 30, 53, 50, 211, 219, 247, 126, 96, 132, 198,
    176, 238, 192, 220, 21, 28, 3, 252, 154, 60, 150, 29, 134, 201, 205, 1, 194, 119, 213, 157,
    112, 187, 193, 80, 124, 204, 11, 183, 177, 77, 60, 115, 111, 106, 144, 1, 0, 67, 171, 255, 255,
    203, 14, 210, 202, 237, 44, 196, 238, 82, 187, 253, 216, 134, 162, 90, 226, 134, 117, 115, 57,
    168, 79, 254, 44, 37, 236, 240, 207, 207, 252, 191, 128, 120, 174, 225, 107, 121, 39, 161, 70,
    191, 208, 168, 132, 115, 196, 237, 32, 9, 217, 18, 152, 224, 227, 245, 38, 17, 181, 1, 201,
    167, 49, 125, 213, 78, 202, 61, 49, 47, 77, 173, 159, 81, 247, 114, 21, 255, 247, 137, 20, 159,
    9, 36, 244, 40, 214, 108, 39, 40, 20, 61, 36, 212, 192, 229, 2, 135, 205, 67, 195, 40, 216,
    116, 125, 128, 0,
];
const FF_LOSSY_ALPHA: &[u8] = &[
    82, 73, 70, 70, 118, 1, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 16, 0, 0, 0, 22, 0,
    0, 16, 0, 0, 65, 76, 80, 72, 29, 0, 0, 0, 1, 23, 32, 16, 72, 242, 55, 155, 106, 141, 136, 8, 7,
    130, 108, 155, 73, 12, 237, 146, 99, 61, 64, 68, 255, 3, 106, 254, 3, 0, 86, 80, 56, 32, 50, 1,
    0, 0, 240, 7, 0, 157, 1, 42, 23, 0, 17, 0, 62, 109, 50, 149, 71, 164, 34, 162, 33, 40, 8, 0,
    128, 13, 137, 108, 55, 0, 3, 72, 236, 20, 126, 92, 231, 135, 63, 76, 187, 137, 134, 5, 248, 15,
    48, 24, 42, 190, 142, 89, 40, 29, 41, 127, 179, 129, 3, 190, 124, 179, 199, 62, 232, 91, 6, 57,
    107, 63, 154, 241, 9, 192, 0, 254, 255, 157, 113, 160, 98, 53, 252, 40, 133, 110, 1, 73, 226,
    7, 20, 71, 210, 56, 171, 50, 162, 188, 94, 27, 228, 53, 147, 239, 112, 245, 234, 67, 245, 230,
    136, 62, 236, 67, 29, 108, 170, 226, 10, 126, 127, 244, 157, 107, 125, 255, 248, 230, 73, 254,
    4, 199, 151, 143, 63, 230, 196, 210, 201, 59, 88, 59, 119, 18, 250, 36, 56, 24, 4, 240, 153,
    213, 36, 74, 221, 4, 200, 33, 111, 101, 95, 146, 80, 230, 193, 243, 9, 210, 76, 150, 182, 187,
    43, 127, 36, 178, 107, 38, 249, 242, 127, 255, 171, 14, 210, 202, 221, 44, 197, 141, 197, 87,
    251, 177, 13, 68, 152, 123, 185, 255, 199, 252, 232, 224, 138, 28, 167, 235, 185, 79, 63, 243,
    60, 250, 226, 188, 205, 103, 201, 61, 10, 53, 254, 134, 131, 132, 184, 157, 164, 250, 236, 93,
    180, 56, 56, 254, 255, 43, 107, 255, 245, 12, 7, 255, 24, 191, 231, 127, 249, 51, 27, 30, 212,
    143, 81, 251, 156, 10, 50, 117, 234, 158, 237, 231, 49, 90, 226, 154, 63, 16, 124, 3, 154, 223,
    255, 180, 44, 50, 237, 238, 160, 109, 81, 213, 118, 255, 139, 172, 109, 189, 69, 255, 197, 201,
    78, 23, 236, 208, 95, 161, 194, 253, 154, 11, 230, 128, 0, 0,
];
const FF_LOSSLESS_ALPHA: &[u8] = &[
    82, 73, 70, 70, 172, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 159, 0, 0, 0, 47, 22, 0, 4, 16,
    205, 148, 33, 162, 255, 177, 137, 136, 254, 7, 24, 183, 109, 35, 137, 11, 191, 23, 251, 221,
    254, 91, 157, 43, 51, 211, 0, 131, 182, 145, 28, 249, 238, 190, 4, 214, 243, 135, 84, 197, 182,
    145, 36, 69, 237, 157, 197, 248, 204, 148, 127, 116, 252, 34, 147, 182, 73, 85, 205, 255, 55,
    89, 10, 219, 182, 109, 152, 213, 249, 8, 4, 250, 248, 175, 227, 73, 73, 70, 114, 82, 144, 146,
    84, 72, 149, 212, 44, 117, 210, 32, 77, 210, 34, 109, 210, 1, 12, 222, 251, 4, 22, 81, 193,
    143, 81, 17, 0, 55, 33, 84, 241, 67, 27, 113, 162, 117, 228, 152, 31, 214, 209, 39, 78, 204,
    240, 98, 54, 111, 156, 144, 74, 205, 13, 11, 213, 39, 94, 216, 193, 11, 175, 246, 196, 143,
    201, 155, 64, 225, 219, 3, 205, 231, 198, 12, 0,
];
const FF_ANIM: &[u8] = &[
    82, 73, 70, 70, 228, 7, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 18, 0, 0, 0, 31, 0,
    0, 23, 0, 0, 65, 78, 73, 77, 6, 0, 0, 0, 255, 255, 255, 255, 2, 0, 65, 78, 77, 70, 222, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 31, 0, 0, 23, 0, 0, 250, 0, 0, 0, 86, 80, 56, 32, 198, 1, 0, 0, 80, 12, 0,
    157, 1, 42, 32, 0, 24, 0, 62, 145, 56, 151, 71, 165, 163, 34, 33, 48, 8, 0, 176, 18, 9, 108, 0,
    157, 50, 132, 112, 55, 174, 240, 231, 238, 23, 4, 185, 96, 131, 1, 255, 163, 211, 31, 61, 211,
    250, 7, 235, 151, 0, 183, 245, 223, 99, 159, 211, 63, 96, 15, 42, 79, 99, 111, 220, 63, 76,
    107, 148, 188, 224, 168, 54, 111, 253, 33, 159, 166, 159, 249, 94, 98, 115, 42, 234, 204, 55,
    20, 56, 183, 66, 146, 210, 181, 115, 217, 119, 95, 61, 242, 93, 183, 238, 199, 192, 0, 254,
    244, 123, 237, 25, 244, 116, 9, 27, 39, 185, 174, 54, 31, 12, 192, 62, 162, 205, 15, 131, 196,
    166, 209, 229, 155, 221, 185, 250, 35, 98, 7, 55, 106, 30, 28, 238, 108, 202, 46, 44, 151, 164,
    229, 6, 134, 41, 192, 33, 141, 80, 27, 43, 209, 155, 131, 88, 19, 210, 247, 239, 167, 187, 11,
    241, 237, 38, 156, 217, 204, 119, 76, 188, 39, 9, 74, 11, 163, 15, 84, 162, 49, 223, 127, 241,
    49, 9, 146, 191, 63, 241, 40, 148, 82, 95, 210, 255, 187, 1, 6, 222, 108, 209, 63, 98, 191,
    132, 186, 12, 59, 147, 136, 122, 100, 233, 38, 231, 237, 11, 156, 40, 53, 27, 113, 5, 129, 9,
    239, 52, 213, 235, 6, 31, 203, 108, 7, 247, 9, 190, 88, 112, 54, 43, 112, 228, 43, 2, 191, 36,
    246, 86, 200, 140, 74, 55, 108, 31, 192, 193, 8, 52, 243, 45, 25, 251, 92, 86, 10, 50, 16, 120,
    51, 58, 165, 129, 57, 104, 205, 49, 37, 45, 105, 79, 67, 38, 69, 106, 179, 205, 164, 92, 138,
    215, 152, 82, 146, 127, 8, 91, 189, 75, 154, 65, 173, 178, 129, 48, 129, 151, 107, 62, 22, 175,
    6, 4, 79, 150, 55, 138, 116, 49, 163, 59, 50, 19, 233, 20, 224, 3, 58, 160, 100, 75, 17, 45,
    28, 74, 222, 223, 66, 196, 39, 197, 212, 234, 115, 130, 11, 251, 79, 51, 159, 248, 221, 231,
    105, 255, 217, 132, 220, 186, 148, 65, 66, 121, 133, 236, 247, 138, 246, 112, 147, 241, 207,
    121, 180, 67, 88, 27, 52, 93, 111, 31, 81, 244, 238, 57, 175, 14, 55, 126, 110, 248, 242, 93,
    255, 201, 40, 7, 42, 24, 254, 137, 97, 111, 252, 146, 128, 114, 161, 163, 41, 65, 63, 111, 182,
    33, 177, 87, 141, 144, 225, 125, 242, 25, 57, 65, 52, 88, 160, 255, 185, 89, 68, 255, 52, 113,
    179, 230, 76, 54, 255, 52, 112, 128, 0, 65, 78, 77, 70, 238, 1, 0, 0, 0, 0, 0, 0, 0, 0, 31, 0,
    0, 23, 0, 0, 250, 0, 0, 0, 86, 80, 56, 32, 214, 1, 0, 0, 240, 11, 0, 157, 1, 42, 32, 0, 24, 0,
    62, 145, 56, 151, 71, 165, 163, 34, 33, 48, 8, 0, 176, 18, 9, 108, 0, 157, 50, 132, 112, 55,
    174, 240, 231, 238, 23, 4, 185, 96, 131, 1, 229, 77, 178, 147, 234, 231, 252, 191, 245, 203,
    128, 99, 251, 55, 177, 127, 234, 7, 176, 7, 148, 231, 177, 135, 237, 167, 164, 235, 197, 15,
    191, 235, 120, 159, 229, 125, 179, 123, 140, 205, 19, 170, 104, 223, 111, 88, 223, 64, 125,
    239, 0, 83, 182, 113, 23, 6, 151, 166, 197, 201, 3, 128, 0, 254, 243, 17, 10, 192, 79, 131, 39,
    40, 216, 70, 24, 5, 161, 35, 172, 216, 108, 93, 199, 88, 117, 6, 64, 177, 128, 139, 129, 145,
    177, 120, 151, 246, 217, 194, 188, 7, 84, 194, 35, 219, 17, 150, 35, 206, 95, 248, 211, 200,
    200, 231, 168, 55, 228, 121, 213, 110, 229, 100, 26, 241, 231, 143, 184, 7, 62, 61, 157, 96,
    19, 246, 203, 164, 114, 12, 130, 190, 138, 55, 128, 92, 251, 170, 223, 231, 4, 163, 33, 143,
    249, 36, 46, 177, 42, 86, 73, 123, 166, 124, 106, 93, 186, 197, 49, 167, 113, 69, 34, 128, 151,
    104, 97, 1, 57, 191, 230, 253, 221, 93, 70, 179, 96, 237, 214, 179, 233, 161, 138, 44, 225, 69,
    210, 4, 177, 131, 218, 11, 113, 76, 178, 144, 99, 59, 121, 108, 108, 50, 252, 38, 249, 94, 163,
    190, 203, 198, 184, 75, 129, 2, 119, 19, 163, 77, 246, 158, 245, 25, 235, 233, 35, 23, 142,
    190, 90, 110, 3, 159, 214, 28, 123, 148, 236, 143, 63, 203, 62, 158, 144, 241, 205, 110, 139,
    180, 238, 106, 49, 222, 202, 121, 98, 135, 138, 179, 10, 255, 240, 149, 64, 239, 92, 49, 158,
    115, 182, 188, 239, 237, 124, 189, 214, 166, 27, 123, 220, 99, 248, 147, 175, 155, 32, 243,
    184, 238, 198, 214, 214, 232, 170, 43, 240, 127, 137, 81, 155, 66, 251, 164, 106, 133, 50, 253,
    249, 35, 246, 7, 234, 112, 151, 224, 160, 78, 162, 125, 122, 54, 25, 207, 252, 110, 77, 207,
    127, 242, 250, 63, 151, 82, 158, 166, 38, 98, 197, 136, 140, 59, 129, 56, 195, 198, 183, 237,
    216, 66, 147, 199, 137, 39, 172, 235, 114, 139, 125, 231, 129, 86, 150, 59, 112, 145, 143, 98,
    143, 249, 35, 235, 229, 66, 246, 202, 143, 31, 254, 72, 250, 249, 80, 178, 48, 82, 143, 221,
    58, 92, 98, 13, 198, 47, 91, 212, 214, 248, 89, 170, 4, 227, 223, 10, 178, 250, 108, 176, 255,
    230, 137, 68, 191, 230, 234, 143, 255, 230, 137, 36, 0, 0, 65, 78, 77, 70, 238, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 31, 0, 0, 23, 0, 0, 250, 0, 0, 0, 86, 80, 56, 32, 214, 1, 0, 0, 80, 12, 0, 157, 1,
    42, 32, 0, 24, 0, 62, 145, 56, 151, 71, 165, 163, 34, 33, 48, 8, 0, 176, 18, 9, 108, 0, 157,
    50, 132, 117, 119, 166, 240, 231, 238, 23, 4, 185, 96, 155, 51, 246, 129, 218, 3, 202, 243, 61,
    187, 249, 95, 235, 55, 1, 71, 245, 223, 64, 15, 96, 15, 216, 207, 74, 239, 99, 63, 218, 255,
    75, 122, 80, 59, 32, 234, 236, 246, 129, 237, 247, 232, 13, 248, 3, 125, 181, 252, 70, 66, 30,
    245, 206, 74, 61, 172, 57, 172, 63, 182, 120, 83, 3, 211, 217, 34, 0, 0, 254, 241, 82, 118, 91,
    24, 223, 36, 157, 152, 44, 123, 59, 15, 251, 11, 193, 254, 137, 115, 178, 48, 11, 79, 205, 64,
    140, 98, 27, 80, 118, 53, 73, 159, 212, 7, 22, 17, 170, 103, 179, 209, 239, 45, 59, 254, 158,
    67, 210, 199, 39, 6, 168, 199, 162, 244, 20, 94, 164, 163, 207, 90, 57, 246, 17, 238, 108, 63,
    46, 15, 160, 32, 216, 61, 160, 253, 199, 18, 240, 222, 172, 190, 72, 30, 11, 222, 137, 31, 229,
    212, 85, 197, 209, 150, 178, 37, 215, 252, 128, 254, 34, 209, 9, 99, 180, 212, 65, 149, 232,
    193, 86, 182, 132, 187, 48, 167, 255, 18, 227, 1, 195, 248, 159, 16, 136, 60, 205, 195, 127,
    179, 113, 13, 127, 227, 50, 160, 74, 222, 95, 46, 227, 112, 39, 174, 44, 144, 87, 204, 73, 95,
    145, 118, 168, 56, 158, 48, 204, 223, 24, 116, 9, 59, 200, 117, 147, 154, 87, 133, 113, 161,
    172, 20, 80, 248, 133, 75, 35, 25, 240, 150, 54, 186, 126, 98, 98, 226, 191, 204, 20, 100, 109,
    69, 228, 55, 244, 11, 201, 149, 101, 253, 37, 107, 61, 231, 133, 211, 221, 23, 212, 170, 244,
    253, 184, 125, 249, 153, 31, 31, 22, 68, 13, 78, 44, 220, 186, 165, 196, 187, 110, 7, 98, 235,
    102, 200, 238, 15, 14, 174, 58, 77, 210, 138, 122, 69, 41, 39, 187, 161, 33, 155, 233, 229, 2,
    18, 20, 111, 113, 141, 40, 132, 139, 239, 13, 135, 176, 9, 191, 197, 32, 15, 95, 248, 179, 181,
    51, 255, 243, 15, 110, 93, 74, 149, 188, 128, 72, 99, 148, 238, 105, 33, 171, 64, 204, 52, 205,
    157, 223, 79, 124, 51, 184, 177, 177, 178, 79, 121, 210, 32, 138, 142, 107, 15, 71, 235, 100,
    249, 36, 92, 80, 142, 22, 171, 225, 249, 36, 92, 80, 159, 103, 52, 79, 186, 66, 241, 135, 20,
    205, 195, 232, 35, 204, 145, 148, 168, 20, 3, 108, 206, 31, 251, 252, 166, 120, 230, 161, 123,
    23, 161, 184, 135, 160, 0, 65, 78, 77, 70, 230, 1, 0, 0, 0, 0, 0, 0, 0, 0, 31, 0, 0, 23, 0, 0,
    250, 0, 0, 0, 86, 80, 56, 32, 206, 1, 0, 0, 176, 12, 0, 157, 1, 42, 32, 0, 24, 0, 62, 145, 56,
    151, 71, 165, 163, 34, 33, 48, 8, 0, 176, 18, 9, 108, 0, 157, 50, 132, 117, 119, 166, 241, 66,
    238, 23, 4, 187, 162, 36, 11, 147, 63, 104, 29, 160, 60, 178, 179, 220, 255, 163, 126, 192,
    112, 11, 127, 93, 246, 64, 253, 102, 246, 0, 253, 142, 244, 174, 246, 54, 253, 187, 244, 167,
    165, 3, 178, 194, 174, 86, 122, 222, 131, 244, 51, 234, 94, 55, 219, 203, 167, 127, 123, 200,
    140, 235, 54, 124, 122, 208, 196, 160, 231, 190, 75, 181, 54, 27, 44, 0, 254, 241, 87, 30, 251,
    144, 92, 24, 5, 123, 98, 220, 77, 176, 197, 9, 44, 78, 64, 13, 45, 167, 30, 69, 81, 168, 206,
    37, 176, 35, 203, 117, 93, 168, 19, 167, 95, 160, 123, 49, 151, 237, 35, 65, 26, 48, 63, 192,
    135, 111, 227, 204, 137, 169, 19, 44, 227, 205, 146, 83, 131, 109, 177, 151, 101, 164, 174, 30,
    145, 52, 79, 101, 40, 67, 95, 242, 7, 36, 43, 176, 94, 222, 239, 98, 82, 222, 224, 224, 174,
    255, 27, 81, 118, 45, 123, 220, 216, 48, 220, 52, 79, 183, 209, 234, 141, 24, 144, 186, 159,
    252, 75, 138, 41, 76, 19, 36, 171, 205, 69, 252, 125, 96, 115, 131, 86, 128, 121, 153, 181, 56,
    98, 201, 195, 64, 103, 158, 16, 125, 155, 79, 180, 89, 186, 235, 51, 145, 213, 195, 49, 46, 6,
    119, 216, 94, 16, 74, 35, 193, 130, 108, 224, 182, 111, 43, 17, 4, 120, 50, 67, 191, 98, 31,
    215, 146, 106, 127, 199, 160, 234, 37, 59, 200, 223, 211, 66, 238, 1, 139, 177, 29, 122, 131,
    213, 195, 145, 107, 79, 152, 189, 150, 195, 36, 127, 181, 179, 247, 22, 94, 222, 37, 129, 243,
    7, 242, 12, 246, 33, 42, 113, 151, 23, 83, 240, 191, 6, 255, 226, 156, 14, 176, 116, 91, 247,
    210, 40, 178, 72, 146, 13, 206, 71, 93, 67, 255, 142, 45, 129, 87, 121, 141, 209, 180, 4, 124,
    84, 84, 176, 49, 223, 159, 248, 180, 239, 108, 127, 217, 137, 188, 186, 148, 47, 69, 249, 227,
    67, 181, 120, 234, 84, 227, 161, 80, 209, 75, 149, 133, 228, 218, 33, 176, 229, 131, 8, 120,
    174, 120, 86, 200, 52, 121, 139, 204, 79, 228, 148, 190, 42, 202, 177, 75, 112, 252, 146, 151,
    197, 89, 86, 42, 23, 223, 55, 51, 139, 138, 102, 225, 231, 211, 219, 102, 80, 238, 118, 102,
    19, 61, 99, 246, 127, 91, 246, 10, 185, 240, 68, 229, 152, 132, 32, 0, 0,
];

fn small_rgb_expected() -> Vec<u8> {
    let mut px = Vec::new();
    for y in 0..17_u32 {
        for x in 0..23_u32 {
            px.push(to_byte_u32(x * 11 + y * 7 % 256));
            px.push(to_byte_u32(x * 3 + y * 13 % 256));
            px.push(to_byte_u32(x * x + y * 5 % 256));
        }
    }
    px
}

fn small_rgba_expected() -> Vec<u8> {
    let mut px = Vec::new();
    for y in 0..17_u32 {
        for x in 0..23_u32 {
            let a = if x < 8 {
                0
            } else if x < 16 {
                200
            } else {
                255
            };
            px.push(to_byte_u32(x * 11 + y * 7 % 256));
            px.push(to_byte_u32(x * 3 + y * 13 % 256));
            px.push(to_byte_u32(x * x + y * 5 % 256));
            px.push(a);
        }
    }
    px
}

#[test]
fn decodes_libwebp_lossless_exactly() -> TestResult {
    let (rgb, w, h) = oneshot::decode_rgb(FF_LOSSLESS)?;
    assert_eq!((w, h), (23, 17));
    assert_eq!(rgb, small_rgb_expected());
    let (rgba, w, h) = oneshot::decode_rgba(FF_LOSSLESS_ALPHA)?;
    assert_eq!((w, h), (23, 17));
    // libwebp's lossless encoder normalizes fully transparent pixels
    // to transparent black before coding (verified against the external decoder's
    // own decode); partially/fully opaque bands are exact.
    let mut expected = small_rgba_expected();
    for px in expected.as_chunks_mut::<4>().0 {
        if px[3] == 0 {
            px.copy_from_slice(&[0, 0, 0, 0]);
        }
    }
    assert_eq!(rgba, expected);
    Ok(())
}

#[test]
fn decodes_libwebp_lossy_close() -> TestResult {
    let (rgb, w, h) = oneshot::decode_rgb(FF_LOSSY)?;
    assert_eq!((w, h), (23, 17));
    let mad = mean_abs_diff(&rgb, &small_rgb_expected());
    assert!(mad < 12.0, "libwebp lossy mad {mad}");
    let (rgba, w, h) = oneshot::decode_rgba(FF_LOSSY_ALPHA)?;
    assert_eq!((w, h), (23, 17));
    assert_eq!(rgba[3], 0);
    assert_eq!(rgba[(7 * 23 + 8) * 4 + 3], 200);
    assert_eq!(rgba[(7 * 23 + 22) * 4 + 3], 255);
    Ok(())
}

#[test]
fn decodes_libwebp_animation() -> TestResult {
    let mut decoder = WebPDecoder::new(FF_ANIM)?;
    assert!(decoder.is_animated());
    assert_eq!(decoder.dimensions(), (32, 24));
    assert_eq!(
        decoder.loop_count(),
        LoopCount::Times(NonZeroU16::new(2).unwrap_or(NonZeroU16::MIN))
    );
    let mut buf = vec![0_u8; decoder.output_buffer_size().unwrap_or(0)];
    let mut frames = 0_u32;
    loop {
        match decoder.read_frame(&mut buf) {
            Ok(ms) => {
                assert_eq!(ms, 250);
                frames += 1;
            }
            Err(err) if matches!(err.error(), fc_webp::DecodeError::NoMoreFrames) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    assert_eq!(frames, 4);
    Ok(())
}

#[test]
fn decodes_libwebp_palettes_across_width_bits() -> TestResult {
    let (rgb, w, h) = oneshot::decode_rgb(FF_PALETTE_2)?;
    assert_eq!((w, h), (8, 8));
    let mut expected = Vec::new();
    for y in 0..8_usize {
        for x in 0..8_usize {
            expected.extend_from_slice(&[if (x + y) % 2 == 0 { 0 } else { 255 }, 0, 0]);
        }
    }
    assert_eq!(rgb, expected, "palette size 2 (width_bits 3)");

    let (rgb, w, h) = oneshot::decode_rgb(FF_PALETTE_4)?;
    assert_eq!((w, h), (8, 8));
    let cols4: [[u8; 3]; 4] = [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]];
    let mut expected = Vec::new();
    for y in 0..8_usize {
        for x in 0..8_usize {
            expected.extend_from_slice(&cols4[((x / 2) + (y / 2) * 4) % 4]);
        }
    }
    assert_eq!(rgb, expected, "palette size 4 (width_bits 2)");

    let (rgb, w, h) = oneshot::decode_rgb(FF_PALETTE_16)?;
    assert_eq!((w, h), (8, 8));
    let mut expected = Vec::new();
    for y in 0..8_usize {
        for x in 0..8_usize {
            let i = ((x / 2) + (y / 2) * 4) % 16;
            expected.extend_from_slice(&[to_byte(i * 17), to_byte(i * 37), to_byte(i * 53)]);
        }
    }
    assert_eq!(rgb, expected, "palette size 16 (width_bits 1)");

    let (rgb, w, h) = oneshot::decode_rgb(FF_PALETTE_20)?;
    assert_eq!((w, h), (10, 8));
    let mut expected = Vec::new();
    for y in 0..8_usize {
        for x in 0..10_usize {
            let i = (x * 3 + y * 7) % 20;
            expected.extend_from_slice(&[to_byte(i * 11), to_byte(i * 23), to_byte(i * 47)]);
        }
    }
    assert_eq!(rgb, expected, "palette size 20 (width_bits 0)");
    Ok(())
}

#[test]
fn decodes_libwebp_bpred_right_edge_exactly() -> TestResult {
    let (luma, chroma_u, chroma_v, width, height) = oneshot::decode_yuv420(FF_LOSSY_BPRED)?;
    assert_eq!((width, height), (24, 24));
    let mut planes = Vec::new();
    planes.extend_from_slice(&luma);
    planes.extend_from_slice(&chroma_u);
    planes.extend_from_slice(&chroma_v);
    assert_eq!(planes.as_slice(), FF_LOSSY_BPRED_YUV);
    Ok(())
}

#[test]
fn decodes_libwebp_transparent_animation_against_canvas() -> TestResult {
    let mut decoder = WebPDecoder::new(FF_ANIM_RGBA)?;
    assert!(decoder.is_animated());
    assert!(decoder.has_alpha());
    assert_eq!(decoder.dimensions(), (16, 16));
    assert_eq!(decoder.output_buffer_size(), Some(16 * 16 * 4));
    let mut buf = vec![0_u8; 16 * 16 * 4];
    let expected = |color: [u8; 3], lo: usize, hi: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..16_usize {
            for x in 0..16_usize {
                if x >= lo && x < hi && y >= lo && y < hi {
                    out.extend_from_slice(&[color[0], color[1], color[2], 255]);
                } else {
                    out.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        out
    };
    assert_eq!(decoder.read_frame(&mut buf)?, 200);
    assert_eq!(buf, expected([255, 0, 0], 3, 13));
    assert_eq!(decoder.read_frame(&mut buf)?, 200);
    assert_eq!(buf, expected([0, 0, 255], 5, 11));
    assert!(matches!(
        decoder.read_frame(&mut buf),
        Err(fc_webp::DecodeError::NoMoreFrames)
    ));
    Ok(())
}

#[test]
fn decodes_libwebp_blended_animation_like_libwebp() -> TestResult {
    let mut decoder = WebPDecoder::new(FF_ANIM_BLEND)?;
    assert!(decoder.is_animated());
    assert!(decoder.has_alpha());
    assert_eq!(decoder.dimensions(), (8, 8));
    let mut buf = vec![0_u8; 8 * 8 * 4];
    assert_eq!(decoder.read_frame(&mut buf)?, 200);
    let mut expected0 = Vec::new();
    for _ in 0..64 {
        expected0.extend_from_slice(&[255, 0, 0, 128]);
    }
    assert_eq!(buf, expected0);
    assert_eq!(decoder.read_frame(&mut buf)?, 200);
    let mut expected1 = Vec::new();
    for _y in 0..8_usize {
        for x in 0..8_usize {
            if (2..=6).contains(&x) {
                expected1.extend_from_slice(&[84, 0, 169, 192]);
            } else {
                expected1.extend_from_slice(&[255, 0, 0, 128]);
            }
        }
    }
    assert_eq!(buf, expected1);
    assert!(matches!(
        decoder.read_frame(&mut buf),
        Err(fc_webp::DecodeError::NoMoreFrames)
    ));
    Ok(())
}

#[test]
fn constructor_respects_metadata_budget() -> TestResult {
    assert!(matches!(
        WebPDecoder::new_with_metadata_budget(FF_PALETTE_2, 16),
        Err(fc_webp::DecodeError::LimitExceeded(_))
    ));
    let _decoder = WebPDecoder::new_with_metadata_budget(FF_PALETTE_2, 1024)?;
    Ok(())
}

#[test]
fn check_memory_limit_uses_format_specific_still_peak() -> TestResult {
    let rgb = pattern_rgb(16, 16);
    let lossy = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(80.0),
        &rgb,
        PixelLayout::Rgb8,
        16,
        16,
    )
    .encode()?;
    let lossless = EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, 16, 16)
        .encode()?;
    // VP8 conversion peak = RGBA 1024 + visible YUV 384 = 1408.
    let mut lossy_decoder = WebPDecoder::new(&lossy)?;
    lossy_decoder.set_memory_limit(1_500);
    lossy_decoder.check_memory_limit()?;
    let mut out = vec![0_u8; lossy_decoder.output_buffer_size().unwrap_or(0)];
    lossy_decoder.read_image(&mut out)?;
    // VP8L keeps ARGB pixels while building RGBA: 2 x 1024 = 2048.
    let mut lossless_decoder = WebPDecoder::new(&lossless)?;
    lossless_decoder.set_memory_limit(1_500);
    assert!(matches!(
        lossless_decoder.check_memory_limit(),
        Err(fc_webp::DecodeError::LimitExceeded(_))
    ));
    Ok(())
}

#[test]
fn compressed_alpha_respects_remaining_budget() -> TestResult {
    let rgba = pattern_rgba(16, 16);
    let encoded = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(80.0),
        &rgba,
        PixelLayout::Rgba8,
        16,
        16,
    )
    .encode()?;
    let mut decoder = WebPDecoder::new(&encoded)?;
    assert!(decoder.has_alpha());
    let mut buf = vec![0_u8; decoder.output_buffer_size().unwrap_or(0)];
    // After reserving the 1024-byte RGBA output, this limit leaves 10_239
    // bytes: one less than the compressed ALPH stream's 1x1 pixel table +
    // 1x1 prefix group (1024 + 9216). The previous full-limit (11_263)
    // alpha decode would have succeeded.
    let tight = 11_263;
    decoder.set_memory_limit(tight);
    assert!(matches!(
        decoder.read_image(&mut buf),
        Err(fc_webp::DecodeError::LimitExceeded(_))
    ));

    let mut decoder = WebPDecoder::new(&encoded)?;
    decoder.set_memory_limit(1_000_000);
    decoder.read_image(&mut buf)?;
    assert_eq!(buf[3], rgba[3]);
    assert_eq!(buf[4 + 3], rgba[4 + 3]);
    assert_eq!(buf[8 + 3], rgba[8 + 3]);
    Ok(())
}

#[test]
fn rejects_oversized_animated_canvas_before_output_allocation() -> TestResult {
    // 10_000x10_000: the decoder's own canvas/frame peak passes alone
    // (400 MB), but canvas + RGBA output (800 MB) exceeds 512 MiB.
    // 65535x65535 exceeds the decoder's memory budget (17 GB canvas) and is
    // rejected before allocation.
    for (canvas, bytes) in [
        (10_000_u32, [0x0f_u8, 0x27, 0x00]),
        (65_535_u32, [0xfe_u8, 0xff, 0x00]),
    ] {
        let mut huge = FF_ANIM_RGBA.to_vec();
        // VP8X payload starts at offset 20: flags(1) reserved(3) width-1(3)
        // height-1(3).
        huge[24..27].copy_from_slice(&bytes);
        huge[27..30].copy_from_slice(&bytes);
        let decoder = WebPDecoder::new(&huge)?;
        assert_eq!(decoder.dimensions(), (canvas, canvas));
        assert!(matches!(
            oneshot::decode_rgba(&huge),
            Err(fc_webp::DecodeError::LimitExceeded(_))
        ));
    }
    Ok(())
}

#[test]
fn rejects_anmf_dimension_mismatch_and_missing_anim() -> TestResult {
    let anim_pos = FF_ANIM
        .windows(4)
        .position(|window| window == b"ANIM")
        .ok_or("ANIM chunk missing")?;
    let mut no_anim = FF_ANIM.to_vec();
    no_anim[anim_pos..anim_pos + 4].copy_from_slice(b"ANIX");
    assert!(matches!(
        WebPDecoder::new(&no_anim),
        Err(fc_webp::DecodeError::Invalid(_))
    ));

    let anmf_pos = FF_ANIM
        .windows(4)
        .position(|window| window == b"ANMF")
        .ok_or("ANMF chunk missing")?;
    let mut bad_dims = FF_ANIM.to_vec();
    // ANMF payload starts after the 8-byte chunk header; width-minus-one is
    // at payload offset 6. Shrink the frame rect to 16x24 around a 32x24 VP8.
    bad_dims[anmf_pos + 8 + 6] = 15;
    let mut decoder = WebPDecoder::new(&bad_dims)?;
    let mut buf = vec![0_u8; decoder.output_buffer_size().unwrap_or(0)];
    assert!(matches!(
        decoder.read_frame(&mut buf),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
    Ok(())
}

#[test]
fn read_frame_contract_on_still_and_short_buffer() -> TestResult {
    let rgb = pattern_rgb(8, 8);
    let still =
        EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, 8, 8).encode()?;
    let mut decoder = WebPDecoder::new(&still)?;
    let mut too_small = vec![0_u8; 8];
    assert!(matches!(
        decoder.read_image(&mut too_small),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
    assert!(matches!(
        decoder.read_frame(&mut too_small),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
    let mut frame = vec![0_u8; decoder.output_buffer_size().unwrap_or(0)];
    assert_eq!(decoder.read_frame(&mut frame)?, 0);
    assert_eq!(frame.as_slice(), rgb.as_slice());
    assert!(matches!(
        decoder.read_frame(&mut frame),
        Err(fc_webp::DecodeError::NoMoreFrames)
    ));

    // A too-small destination must not consume an animated frame.
    let mut anim = WebPDecoder::new(FF_ANIM)?;
    let mut tiny = vec![0_u8; 4];
    assert!(matches!(
        anim.read_frame(&mut tiny),
        Err(fc_webp::DecodeError::Invalid(_))
    ));
    let mut buf = vec![0_u8; anim.output_buffer_size().unwrap_or(0)];
    let mut frames = 0_u32;
    loop {
        match anim.read_frame(&mut buf) {
            Ok(ms) => {
                assert_eq!(ms, 250);
                frames += 1;
            }
            Err(err) if matches!(err.error(), fc_webp::DecodeError::NoMoreFrames) => break,
            Err(err) => return Err(Box::new(err)),
        }
    }
    assert_eq!(frames, 4);
    Ok(())
}
const FF_PALETTE_2: &[u8] = &[
    82, 73, 70, 70, 32, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 19, 0, 0, 0, 47, 7, 192, 1, 0, 15,
    16, 243, 31, 243, 31, 134, 87, 169, 70, 244, 63, 170, 0, 0,
];

const FF_PALETTE_4: &[u8] = &[
    82, 73, 70, 70, 50, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 37, 0, 0, 0, 47, 7, 192, 1, 0, 31,
    32, 16, 72, 218, 31, 122, 141, 249, 23, 16, 20, 249, 63, 218, 252, 7, 178, 165, 64, 32, 144,
    120, 230, 15, 176, 197, 10, 17, 253, 143, 28, 0,
];

const FF_PALETTE_16: &[u8] = &[
    82, 73, 70, 70, 74, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 61, 0, 0, 0, 47, 7, 192, 1, 0,
    127, 32, 16, 72, 146, 217, 31, 115, 133, 137, 152, 154, 249, 79, 108, 7, 133, 180, 181, 102,
    41, 164, 144, 66, 10, 41, 164, 144, 66, 10, 41, 76, 97, 10, 83, 152, 194, 20, 166, 240, 247,
    73, 68, 244, 63, 136, 69, 97, 30, 137, 106, 125, 96, 174, 125, 0, 0,
];

const FF_PALETTE_20: &[u8] = &[
    82, 73, 70, 70, 74, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 62, 0, 0, 0, 47, 9, 192, 1, 0,
    137, 140, 232, 127, 44, 10, 95, 248, 66, 244, 63, 12, 10, 218, 72, 145, 212, 33, 10, 57, 136,
    66, 17, 247, 88, 40, 66, 2, 34, 27, 45, 155, 237, 65, 193, 65, 52, 109, 83, 181, 168, 253, 33,
    14, 18, 148, 174, 131, 105, 175, 217, 253, 96, 125, 113, 249, 9,
];

const FF_LOSSY_BPRED: &[u8] = &[
    82, 73, 70, 70, 44, 3, 0, 0, 87, 69, 66, 80, 86, 80, 56, 32, 32, 3, 0, 0, 112, 20, 0, 157, 1,
    42, 24, 0, 24, 0, 62, 49, 20, 136, 66, 162, 33, 33, 20, 6, 168, 32, 3, 4, 182, 0, 78, 153, 66,
    64, 132, 127, 59, 187, 219, 61, 161, 18, 149, 90, 191, 80, 28, 160, 29, 0, 63, 78, 253, 14,
    127, 76, 247, 224, 61, 128, 63, 74, 253, 128, 63, 85, 125, 17, 191, 94, 190, 3, 255, 88, 255,
    224, 127, 185, 246, 114, 185, 155, 206, 251, 228, 195, 212, 62, 191, 249, 15, 162, 43, 250,
    230, 72, 23, 200, 63, 183, 105, 15, 127, 145, 243, 3, 136, 75, 248, 239, 246, 191, 203, 127,
    236, 222, 224, 95, 174, 249, 113, 252, 35, 250, 23, 247, 111, 112, 15, 225, 223, 199, 127, 187,
    255, 91, 254, 223, 255, 35, 250, 255, 255, 255, 253, 191, 102, 126, 104, 30, 197, 31, 163, 1,
    231, 88, 188, 163, 55, 155, 94, 54, 195, 172, 227, 80, 174, 182, 17, 253, 142, 49, 47, 190,
    241, 184, 0, 251, 56, 84, 54, 223, 242, 155, 7, 172, 0, 203, 159, 144, 157, 225, 236, 117, 105,
    152, 104, 147, 145, 14, 180, 232, 233, 52, 86, 221, 96, 185, 80, 197, 5, 174, 106, 151, 80, 89,
    211, 165, 15, 186, 40, 96, 4, 145, 184, 113, 14, 98, 30, 247, 91, 179, 4, 22, 109, 120, 7, 90,
    215, 121, 128, 219, 227, 25, 158, 94, 23, 186, 217, 20, 191, 117, 110, 253, 90, 154, 190, 45,
    211, 204, 219, 164, 228, 239, 4, 134, 0, 168, 119, 198, 31, 3, 90, 183, 138, 184, 224, 8, 247,
    188, 20, 224, 184, 221, 54, 71, 66, 0, 87, 175, 126, 44, 210, 215, 88, 17, 136, 231, 87, 86,
    233, 203, 93, 206, 146, 2, 245, 158, 134, 144, 61, 149, 31, 255, 252, 57, 223, 82, 19, 220, 66,
    253, 45, 155, 105, 14, 170, 34, 164, 252, 81, 13, 223, 247, 25, 11, 230, 13, 243, 74, 60, 247,
    191, 123, 116, 247, 186, 213, 169, 229, 174, 250, 111, 56, 102, 113, 58, 125, 211, 58, 170,
    189, 160, 98, 123, 222, 137, 115, 227, 110, 123, 177, 158, 144, 231, 172, 157, 77, 55, 87, 99,
    39, 97, 64, 13, 214, 11, 38, 63, 188, 216, 237, 134, 121, 184, 241, 188, 247, 195, 113, 199,
    140, 233, 29, 109, 233, 112, 31, 248, 14, 130, 212, 229, 171, 1, 157, 143, 163, 149, 44, 166,
    6, 53, 210, 250, 82, 191, 17, 144, 195, 248, 211, 76, 178, 168, 64, 222, 191, 235, 140, 164, 9,
    12, 215, 211, 164, 224, 44, 103, 108, 67, 17, 183, 61, 255, 255, 11, 159, 76, 242, 178, 26,
    248, 116, 141, 246, 238, 163, 93, 131, 229, 91, 0, 65, 204, 209, 232, 254, 28, 74, 224, 224,
    235, 108, 151, 18, 50, 213, 248, 87, 231, 249, 65, 233, 231, 71, 218, 97, 6, 249, 138, 234,
    238, 36, 208, 189, 137, 176, 27, 17, 248, 12, 179, 148, 215, 215, 40, 219, 50, 157, 230, 235,
    224, 138, 191, 21, 59, 231, 143, 105, 177, 240, 225, 120, 16, 66, 224, 138, 222, 211, 32, 207,
    255, 143, 221, 33, 16, 192, 87, 157, 35, 31, 211, 138, 203, 115, 119, 17, 179, 6, 253, 6, 196,
    192, 29, 127, 241, 171, 29, 27, 82, 111, 36, 129, 86, 139, 232, 103, 254, 91, 25, 83, 143, 80,
    25, 102, 150, 185, 252, 147, 182, 123, 232, 4, 144, 78, 37, 88, 135, 49, 237, 158, 4, 94, 13,
    74, 163, 47, 110, 245, 157, 186, 229, 25, 78, 154, 17, 24, 190, 44, 238, 98, 231, 252, 49, 144,
    12, 50, 111, 31, 60, 199, 229, 48, 51, 219, 60, 227, 117, 113, 245, 226, 131, 136, 154, 157,
    137, 248, 192, 68, 26, 154, 45, 196, 173, 36, 225, 122, 102, 52, 197, 66, 217, 157, 146, 191,
    9, 152, 196, 136, 143, 159, 250, 172, 82, 205, 124, 179, 220, 183, 232, 80, 238, 211, 79, 193,
    76, 232, 142, 45, 77, 75, 63, 207, 167, 189, 181, 7, 204, 27, 174, 123, 197, 171, 91, 58, 193,
    228, 113, 45, 15, 232, 254, 231, 255, 249, 75, 144, 128, 230, 164, 184, 253, 51, 122, 218, 252,
    178, 189, 134, 95, 237, 17, 215, 223, 204, 64, 229, 204, 252, 247, 53, 61, 135, 246, 79, 180,
    252, 165, 3, 46, 84, 11, 77, 21, 6, 109, 75, 120, 111, 43, 177, 73, 142, 41, 224, 36, 58, 30,
    229, 246, 190, 40, 160, 11, 253, 24, 21, 27, 138, 158, 173, 252, 139, 255, 116, 229, 204, 173,
    190, 237, 93, 241, 31, 108, 228, 206, 131, 61, 61, 150, 58, 128, 0,
];

const FF_LOSSY_BPRED_YUV: &[u8] = &[
    54, 171, 48, 81, 106, 156, 129, 119, 175, 167, 140, 62, 121, 44, 159, 142, 82, 119, 96, 161,
    169, 62, 153, 77, 73, 116, 189, 144, 89, 77, 121, 99, 206, 151, 218, 154, 186, 75, 168, 71, 85,
    189, 168, 135, 183, 143, 90, 89, 188, 147, 76, 93, 48, 148, 115, 109, 90, 141, 96, 208, 73,
    104, 100, 165, 162, 67, 92, 39, 170, 68, 153, 95, 209, 99, 131, 170, 142, 106, 115, 49, 118,
    161, 89, 184, 89, 161, 35, 159, 116, 63, 98, 157, 93, 160, 114, 139, 114, 193, 120, 141, 163,
    148, 195, 154, 105, 128, 168, 119, 173, 106, 169, 208, 119, 90, 129, 145, 94, 222, 204, 196,
    118, 106, 104, 110, 58, 135, 135, 105, 63, 118, 151, 133, 129, 182, 136, 142, 136, 164, 82,
    188, 65, 86, 128, 71, 124, 184, 47, 153, 142, 134, 170, 160, 161, 72, 160, 114, 98, 155, 181,
    156, 85, 160, 155, 69, 87, 104, 86, 71, 45, 162, 143, 93, 197, 126, 124, 162, 224, 98, 158,
    198, 140, 127, 43, 53, 180, 113, 50, 164, 191, 44, 125, 174, 53, 94, 173, 158, 119, 74, 202,
    161, 41, 126, 103, 135, 96, 148, 132, 84, 163, 148, 140, 160, 60, 192, 59, 139, 78, 129, 118,
    130, 201, 108, 163, 56, 34, 71, 86, 53, 88, 194, 111, 153, 168, 195, 64, 132, 142, 108, 191,
    171, 84, 111, 95, 184, 141, 122, 95, 145, 94, 49, 125, 148, 89, 176, 134, 76, 139, 98, 79, 81,
    108, 127, 182, 105, 174, 197, 149, 124, 134, 195, 73, 204, 126, 102, 145, 110, 181, 62, 81,
    142, 49, 161, 107, 125, 170, 147, 174, 144, 82, 215, 88, 164, 44, 51, 178, 110, 125, 133, 82,
    209, 125, 164, 180, 155, 175, 83, 172, 91, 74, 135, 151, 69, 126, 147, 117, 108, 176, 129, 150,
    153, 102, 148, 107, 178, 95, 65, 148, 179, 74, 86, 99, 131, 45, 64, 203, 92, 123, 96, 189, 160,
    153, 61, 193, 76, 190, 141, 122, 109, 110, 112, 170, 69, 93, 37, 150, 75, 189, 183, 120, 148,
    69, 175, 119, 59, 116, 143, 171, 186, 32, 62, 46, 195, 69, 149, 183, 25, 91, 159, 78, 62, 109,
    197, 64, 54, 45, 135, 92, 78, 100, 85, 118, 156, 109, 134, 140, 61, 194, 119, 142, 151, 89, 70,
    74, 130, 135, 156, 97, 121, 211, 123, 96, 86, 117, 89, 88, 209, 120, 140, 101, 107, 177, 116,
    102, 150, 107, 102, 131, 161, 187, 202, 188, 115, 114, 190, 130, 128, 114, 122, 176, 106, 171,
    165, 95, 101, 173, 84, 90, 158, 175, 147, 165, 137, 163, 82, 34, 209, 146, 131, 156, 157, 150,
    169, 127, 83, 132, 157, 118, 102, 195, 48, 84, 95, 38, 163, 120, 171, 89, 188, 46, 107, 100,
    107, 157, 142, 137, 120, 112, 136, 108, 179, 132, 137, 134, 183, 223, 87, 69, 190, 169, 183,
    128, 113, 192, 59, 166, 123, 111, 66, 157, 92, 140, 189, 78, 49, 196, 184, 115, 57, 51, 131,
    157, 112, 139, 168, 94, 63, 142, 89, 183, 143, 138, 153, 167, 96, 164, 137, 93, 141, 134, 126,
    116, 146, 129, 153, 71, 196, 90, 167, 179, 96, 136, 40, 53, 138, 194, 113, 108, 54, 184, 160,
    107, 57, 105, 92, 164, 157, 85, 166, 91, 86, 96, 155, 141, 106, 161, 101, 116, 122, 150, 156,
    94, 119, 150, 114, 150, 125, 123, 153, 100, 113, 109, 122, 161, 117, 139, 142, 118, 148, 124,
    125, 124, 132, 107, 115, 134, 103, 121, 86, 132, 126, 145, 113, 107, 118, 114, 125, 147, 94,
    138, 147, 140, 151, 125, 135, 125, 126, 122, 81, 159, 171, 107, 119, 110, 116, 132, 112, 111,
    133, 106, 141, 150, 122, 144, 124, 129, 150, 99, 118, 100, 155, 116, 114, 150, 115, 147, 104,
    128, 110, 163, 111, 148, 120, 165, 91, 128, 113, 116, 143, 166, 133, 105, 170, 148, 138, 121,
    157, 126, 141, 129, 128, 139, 145, 119, 92, 138, 108, 123, 112, 100, 154, 86, 151, 124, 114,
    107, 144, 145, 147, 126, 91, 134, 113, 125, 148, 150, 116, 168, 101, 149, 82, 145, 121, 178,
    155, 143, 118, 116, 107, 119, 158, 129, 140, 109, 138, 139, 121, 151, 143, 126, 115, 104, 141,
    92, 152, 119, 100, 119, 152, 114, 131, 122, 169, 123, 82, 148, 133, 126, 124, 121, 105, 111,
    155, 157, 102, 136, 134, 108, 151, 153, 111, 87, 133, 142, 135, 120, 98, 159, 126, 98, 133,
    150, 121, 142, 160, 123, 137, 110, 125, 107, 117, 159, 111, 125, 134, 130, 152, 125, 152, 144,
    162, 139, 132, 162, 133, 126, 84, 147, 135, 133, 137, 139, 103, 126, 151, 94, 124, 132, 94,
    128, 111, 108, 117, 91, 145, 116, 104, 110, 141, 147, 115, 88, 140, 134, 82, 152, 130, 100,
    146, 113, 68, 107, 90, 106, 119, 148, 146, 82, 118, 128, 133, 116, 143, 157, 103, 126, 106,
    152, 165, 103, 88, 109, 155, 120, 94, 129, 113, 126, 128, 122, 138, 126, 121, 153, 109,
];

const FF_ANIM_RGBA: &[u8] = &[
    82, 73, 70, 70, 148, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 18, 0, 0, 0, 15, 0,
    0, 15, 0, 0, 65, 78, 73, 77, 6, 0, 0, 0, 255, 255, 255, 255, 0, 0, 65, 78, 77, 70, 50, 0, 0, 0,
    1, 0, 0, 1, 0, 0, 10, 0, 0, 10, 0, 0, 200, 0, 0, 3, 86, 80, 56, 76, 25, 0, 0, 0, 47, 10, 128,
    2, 16, 15, 16, 243, 31, 243, 31, 12, 33, 1, 161, 249, 127, 88, 54, 33, 162, 255, 1, 121, 0, 0,
    65, 78, 77, 70, 46, 0, 0, 0, 2, 0, 0, 2, 0, 0, 6, 0, 0, 6, 0, 0, 200, 0, 0, 0, 86, 80, 56, 76,
    22, 0, 0, 0, 47, 6, 128, 1, 16, 15, 16, 49, 255, 243, 31, 12, 129, 64, 18, 249, 244, 67, 68,
    244, 63, 52,
];

const FF_ANIM_BLEND: &[u8] = &[
    82, 73, 70, 70, 132, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 88, 10, 0, 0, 0, 18, 0, 0, 0, 7, 0,
    0, 7, 0, 0, 65, 78, 73, 77, 6, 0, 0, 0, 255, 255, 255, 255, 0, 0, 65, 78, 77, 70, 40, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 7, 0, 0, 7, 0, 0, 200, 0, 0, 2, 86, 80, 56, 76, 15, 0, 0, 0, 47, 7, 192, 1,
    16, 7, 16, 253, 143, 2, 6, 34, 162, 255, 1, 0, 65, 78, 77, 70, 40, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    4, 0, 0, 7, 0, 0, 200, 0, 0, 0, 86, 80, 56, 76, 15, 0, 0, 0, 47, 4, 192, 1, 16, 7, 16, 209,
    255, 2, 6, 34, 162, 255, 1, 0,
];
