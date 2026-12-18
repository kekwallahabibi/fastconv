//! PNG decoding plus a visual sanity check that rejects blank screenshots.
//!
//! A screenshot that decodes but shows a solid black/white or fully
//! transparent frame is exactly what a crashed or unrendered GUI produces, so
//! the gate measures distinct quantized color buckets, luma spread/stddev and
//! opacity instead of trusting the file size.

use std::collections::BTreeSet;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use crate::json::{JsonValue, ToJson};

/// Hard cap on decoded pixels so a hostile/corrupt header cannot allocate.
/// 16M covers 4K (8.3M) with headroom while keeping the decode buffer plus
/// the RGBA copy well under 128 MiB.
const MAX_PIXELS: u64 = 16_000_000;
/// Default artifact floor: anything smaller cannot be a usable GUI window.
pub(crate) const MIN_WIDTH: u32 = 600;
pub(crate) const MIN_HEIGHT: u32 = 400;

/// Measured properties of one decoded frame.
#[derive(Clone, Debug)]
pub(crate) struct PixelStats {
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Distinct RGB colors after quantizing each channel to 4 bits.
    pub(crate) distinct_color_buckets: u32,
    pub(crate) luma_stddev: f64,
    pub(crate) luma_range: f64,
    /// Fraction of pixels with a non-zero alpha channel.
    pub(crate) non_transparent_ratio: f64,
    /// Fraction of pixels that are actually visible (alpha at least 128).
    /// Coverage uses this; `non_transparent_ratio` is kept for reporting.
    pub(crate) visible_ratio: f64,
}

struct DecodedImage {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

/// Decode any PNG into tightly packed RGBA8.
fn decode_png(bytes: &[u8]) -> Result<DecodedImage, String> {
    let mut decoder = fc_png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(fc_png::Transformations::normalize_to_color8());
    let mut reader = decoder
        .read_info()
        .map_err(|err| format!("failed to read PNG header: {err}"))?;
    let info = reader.info();
    let width = info.width;
    let height = info.height;
    let pixels = u64::from(width) * u64::from(height);
    if width == 0 || height == 0 {
        return Err(format!("PNG has empty dimensions {width}x{height}"));
    }
    if pixels > MAX_PIXELS {
        return Err(format!(
            "PNG dimensions {width}x{height} exceed the {MAX_PIXELS}-pixel decode cap"
        ));
    }
    let mut buffer = vec![
        0_u8;
        reader
            .output_buffer_size()
            .ok_or_else(|| "PNG output buffer size overflows".to_owned())?
    ];
    let frame = reader
        .next_frame(&mut buffer)
        .map_err(|err| format!("failed to decode PNG pixels: {err}"))?;
    // `next_frame` stops at the image data: a PNG truncated after it (for
    // example missing the IEND chunk) still decodes to identical pixels, so
    // consume the rest of the stream to prove the file is complete.
    reader.finish().map_err(|err| {
        format!("PNG stream is incomplete or corrupt after the image data: {err}")
    })?;
    let color = frame.color_type;
    let channels = match color {
        fc_png::ColorType::Grayscale => 1,
        fc_png::ColorType::GrayscaleAlpha => 2,
        fc_png::ColorType::Rgb => 3,
        fc_png::ColorType::Rgba => 4,
        fc_png::ColorType::Indexed => {
            return Err("PNG palette was not expanded by the decoder".to_owned());
        }
    };
    let row_bytes = usize::try_from(frame.width)
        .ok()
        .and_then(|width| width.checked_mul(channels))
        .ok_or_else(|| "PNG row size overflows".to_owned())?;
    if frame.line_size < row_bytes {
        return Err(format!(
            "PNG line size {} is smaller than {row_bytes} bytes",
            frame.line_size
        ));
    }
    let height_usize =
        usize::try_from(frame.height).map_err(|err| format!("PNG height is too large: {err}"))?;
    let mut rgba = Vec::with_capacity(row_bytes.saturating_mul(height_usize));
    for row in 0..height_usize {
        let start = row
            .checked_mul(frame.line_size)
            .ok_or_else(|| "PNG row offset overflows".to_owned())?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| "PNG row end overflows".to_owned())?;
        let line = buffer
            .get(start..end)
            .ok_or_else(|| "PNG decoder returned a short buffer".to_owned())?;
        for pixel in line.chunks_exact(channels) {
            match color {
                fc_png::ColorType::Grayscale => {
                    rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], 255]);
                }
                fc_png::ColorType::GrayscaleAlpha => {
                    rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]);
                }
                fc_png::ColorType::Rgb => {
                    rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
                }
                fc_png::ColorType::Rgba => rgba.extend_from_slice(pixel),
                fc_png::ColorType::Indexed => {
                    return Err("PNG palette was not expanded by the decoder".to_owned());
                }
            }
        }
    }
    Ok(DecodedImage {
        width,
        height,
        rgba,
    })
}

fn luma(red: u8, green: u8, blue: u8) -> f64 {
    0.2126 * f64::from(red) + 0.7152 * f64::from(green) + 0.0722 * f64::from(blue)
}

/// Measure one RGBA8 frame. `rgba` must be exactly `width * height * 4` bytes.
pub(crate) fn analyze_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<PixelStats, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "image dimensions overflow".to_owned())?;
    if rgba.len() != expected {
        return Err(format!(
            "expected {expected} RGBA bytes for {width}x{height}, got {}",
            rgba.len()
        ));
    }

    let mut buckets = BTreeSet::new();
    let mut opaque: u32 = 0;
    let mut visible: u32 = 0;
    let mut luma_sum = 0.0_f64;
    let mut luma_square_sum = 0.0_f64;
    let mut luma_min = f64::MAX;
    let mut luma_max = f64::MIN;

    for pixel in rgba.as_chunks::<4>().0 {
        let (red, green, blue, alpha) = (pixel[0], pixel[1], pixel[2], pixel[3]);
        if alpha > 0 {
            opaque += 1;
        }
        // Mostly transparent pixels carry no visible content, so a rainbow
        // hidden behind alpha=0 must not make an otherwise blank frame look
        // rich or high-contrast.
        if alpha < 128 {
            continue;
        }
        visible += 1;
        let bucket =
            (u16::from(red >> 4) << 8) | (u16::from(green >> 4) << 4) | u16::from(blue >> 4);
        buckets.insert(bucket);
        let value = luma(red, green, blue);
        luma_sum += value;
        luma_square_sum += value * value;
        luma_min = luma_min.min(value);
        luma_max = luma_max.max(value);
    }

    let pixel_count = width.saturating_mul(height);
    if pixel_count == 0 {
        return Err("image has zero pixels".to_owned());
    }
    let count = f64::from(pixel_count);
    let (luma_range, luma_stddev) = if visible == 0 {
        (0.0, 0.0)
    } else {
        let visible_count = f64::from(visible);
        let mean = luma_sum / visible_count;
        let variance = (luma_square_sum / visible_count - mean * mean).max(0.0);
        (luma_max - luma_min, variance.sqrt())
    };

    Ok(PixelStats {
        width,
        height,
        distinct_color_buckets: u32::try_from(buckets.len())
            .map_err(|err| format!("bucket count overflow: {err}"))?,
        luma_stddev,
        luma_range,
        non_transparent_ratio: f64::from(opaque) / count,
        visible_ratio: f64::from(visible) / count,
    })
}

/// Reject frames that are too small or visually blank.
pub(crate) fn check_plausible(
    stats: &PixelStats,
    min_width: u32,
    min_height: u32,
) -> Result<(), String> {
    if stats.width < min_width || stats.height < min_height {
        return Err(format!(
            "image is {}x{}, expected at least {min_width}x{min_height}",
            stats.width, stats.height
        ));
    }
    if stats.distinct_color_buckets < 8 {
        return Err(format!(
            "image looks blank: only {} distinct color buckets",
            stats.distinct_color_buckets
        ));
    }
    if stats.luma_stddev < 2.0 {
        return Err(format!(
            "image looks uniform: luma stddev {:.3} < 2.0",
            stats.luma_stddev
        ));
    }
    if stats.luma_range < 16.0 {
        return Err(format!(
            "image has almost no contrast: luma range {:.1} < 16",
            stats.luma_range
        ));
    }
    // Count only pixels that are actually visible: a nearly transparent
    // background (alpha 1) must not satisfy coverage just because it is
    // non-zero, while the color and contrast checks already ignore it.
    if stats.visible_ratio < 0.5 {
        return Err(format!(
            "image is mostly transparent: only {:.3} of pixels are visible (alpha >= 128)",
            stats.visible_ratio
        ));
    }
    Ok(())
}

pub(crate) fn check_png_bytes(
    bytes: &[u8],
    min_width: u32,
    min_height: u32,
) -> Result<PixelStats, String> {
    let image = decode_png(bytes)?;
    let stats = analyze_rgba(image.width, image.height, &image.rgba)?;
    check_plausible(&stats, min_width, min_height)?;
    Ok(stats)
}

pub(crate) fn check_png_file(
    path: &Path,
    min_width: u32,
    min_height: u32,
) -> Result<PixelStats, String> {
    let bytes = fs::read(path)
        .map_err(|err| format!("failed to read screenshot '{}': {err}", path.display()))?;
    check_png_bytes(&bytes, min_width, min_height).map_err(|err| {
        format!(
            "screenshot '{}' failed the visual check: {err}",
            path.display()
        )
    })
}

impl ToJson for PixelStats {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("width", self.width.to_json()?),
            ("height", self.height.to_json()?),
            (
                "distinct_color_buckets",
                self.distinct_color_buckets.to_json()?,
            ),
            ("luma_stddev", self.luma_stddev.to_json()?),
            ("luma_range", self.luma_range.to_json()?),
            (
                "non_transparent_ratio",
                self.non_transparent_ratio.to_json()?,
            ),
            ("visible_ratio", self.visible_ratio.to_json()?),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::{PixelStats, analyze_rgba, check_plausible, check_png_bytes};
    use std::io::Cursor;

    fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Result<Vec<u8>, String> {
        let pixels = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or_else(|| "dimensions overflow".to_owned())?;
        let mut data = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            data.extend_from_slice(&rgba);
        }
        Ok(data)
    }

    fn gradient(width: u32, height: u32) -> Result<Vec<u8>, String> {
        let mut data = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let red = u8::try_from((x * 255) / width.max(1)).map_err(|err| err.to_string())?;
                let green =
                    u8::try_from((y * 255) / height.max(1)).map_err(|err| err.to_string())?;
                let blue = u8::try_from((x + y) % 256).map_err(|err| err.to_string())?;
                data.extend_from_slice(&[red, green, blue, 255]);
            }
        }
        Ok(data)
    }

    fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        {
            let mut encoder = fc_png::Encoder::new(Cursor::new(&mut out), width, height);
            encoder.set_color(fc_png::ColorType::Rgba);
            encoder.set_depth(fc_png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|err| format!("failed to write PNG header: {err}"))?;
            writer
                .write_image_data(rgba)
                .map_err(|err| format!("failed to write PNG data: {err}"))?;
        }
        Ok(out)
    }

    fn stats_of(width: u32, height: u32, rgba: [u8; 4]) -> Result<PixelStats, String> {
        let data = solid(width, height, rgba)?;
        analyze_rgba(width, height, &data)
    }

    #[test]
    fn solid_black_frame_is_rejected() -> Result<(), String> {
        let stats = stats_of(800, 600, [0, 0, 0, 255])?;
        assert!(check_plausible(&stats, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn solid_white_frame_is_rejected() -> Result<(), String> {
        let stats = stats_of(800, 600, [255, 255, 255, 255])?;
        assert!(check_plausible(&stats, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn transparent_frame_is_rejected() -> Result<(), String> {
        let stats = stats_of(800, 600, [0, 0, 0, 0])?;
        assert!(check_plausible(&stats, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn transparent_rainbow_over_opaque_black_is_rejected() -> Result<(), String> {
        let (width, height) = (800_u32, 600_u32);
        let pixels = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or_else(|| "dimensions overflow".to_owned())?;
        // Just over half the frame is opaque solid black; the rest is a fully
        // transparent rainbow that would pass every richness gate if counted.
        let opaque = pixels / 2 + 1;
        let mut data = Vec::with_capacity(pixels * 4);
        for index in 0..pixels {
            if index < opaque {
                data.extend_from_slice(&[0, 0, 0, 255]);
            } else {
                let red = u8::try_from(index % 256).map_err(|err| err.to_string())?;
                let green = u8::try_from((index / 3) % 256).map_err(|err| err.to_string())?;
                let blue = u8::try_from((index / 7) % 256).map_err(|err| err.to_string())?;
                data.extend_from_slice(&[red, green, blue, 0]);
            }
        }
        let stats = analyze_rgba(width, height, &data)?;
        assert_eq!(stats.distinct_color_buckets, 1);
        assert_eq!(stats.luma_stddev, 0.0);
        assert!(stats.non_transparent_ratio > 0.5);
        assert!(check_plausible(&stats, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn nearly_transparent_background_does_not_count_as_coverage() -> Result<(), String> {
        let (width, height) = (800_u32, 600_u32);
        let pixels = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or_else(|| "dimensions overflow".to_owned())?;
        // Alpha 1 everywhere: non-zero, but not visible.
        let mut data = vec![0_u8; pixels * 4];
        for pixel in data.as_chunks_mut::<4>().0 {
            pixel[3] = 1;
        }
        // Eight opaque, high-contrast pixels satisfy the color and contrast
        // checks on their own.
        for (index, level) in [0_u8, 32, 64, 96, 128, 160, 192, 224].iter().enumerate() {
            let start = index * 4;
            data[start..start + 4].copy_from_slice(&[*level, *level, *level, 255]);
        }
        let stats = analyze_rgba(width, height, &data)?;
        assert!(stats.non_transparent_ratio > 0.99);
        assert!(stats.visible_ratio < 0.01);
        assert!(check_plausible(&stats, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn too_small_frame_is_rejected() -> Result<(), String> {
        let data = gradient(320, 200)?;
        let stats = analyze_rgba(320, 200, &data)?;
        assert!(check_plausible(&stats, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn rich_gradient_passes() -> Result<(), String> {
        let data = gradient(800, 600)?;
        let stats = analyze_rgba(800, 600, &data)?;
        check_plausible(&stats, 600, 400)?;
        assert!(stats.distinct_color_buckets > 100);
        Ok(())
    }

    #[test]
    fn encoded_png_round_trips_through_the_checker() -> Result<(), String> {
        let data = gradient(640, 480)?;
        let encoded = encode_png(640, 480, &data)?;
        let stats = check_png_bytes(&encoded, 600, 400)?;
        assert_eq!(stats.width, 640);
        assert_eq!(stats.height, 480);
        Ok(())
    }

    #[test]
    fn malformed_png_fails_without_panicking() {
        let error = check_png_bytes(b"not a png", 600, 400).err();
        assert!(error.is_some());
    }

    #[test]
    fn truncated_png_fails_without_panicking() -> Result<(), String> {
        let data = gradient(640, 480)?;
        let encoded = encode_png(640, 480, &data)?;
        let truncated = &encoded[..encoded.len() / 2];
        assert!(check_png_bytes(truncated, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn png_missing_only_the_iend_crc_is_rejected() -> Result<(), String> {
        let data = gradient(640, 480)?;
        let encoded = encode_png(640, 480, &data)?;
        // The pixels still decode; only the final IEND CRC is gone.
        let shortened = &encoded[..encoded.len() - 4];
        assert!(check_png_bytes(shortened, 600, 400).is_err());
        Ok(())
    }

    #[test]
    fn wrong_buffer_length_is_an_error() {
        assert!(analyze_rgba(10, 10, &[0, 0, 0, 255]).is_err());
    }
}
