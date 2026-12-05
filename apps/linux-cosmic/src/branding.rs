//! Embedded fastconv brand assets.
//!
//! Both PNGs ship inside the binary. Decoding happens exactly once per process:
//! the header logo is a 1167x1827 raster, so re-decoding it in `view()` would
//! allocate megabytes on every frame. Headless tests prove the embedded bytes
//! always decode to a valid RGBA8 buffer.

use std::io::Cursor;
use std::sync::OnceLock;

use iced::widget::image;
use iced::window;

/// Full-resolution logo shown in the header bar.
const LOGO_PNG: &[u8] = include_bytes!("../assets/fastconv.png");
/// 128x128 square, aspect-preserving window/taskbar icon.
const ICON_PNG: &[u8] = include_bytes!("../assets/fastconv-icon.png");

/// Decoded RGBA8 raster with its exact pixel dimensions.
#[derive(Debug)]
struct Raster {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Raster {
    const fn width(&self) -> u32 {
        self.width
    }

    const fn height(&self) -> u32 {
        self.height
    }

    fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    fn into_handle(self) -> image::Handle {
        image::Handle::from_rgba(self.width, self.height, self.rgba)
    }
}

/// Decode a PNG into tightly packed, non-premultiplied RGBA8.
fn decode(png_bytes: &[u8]) -> Result<Raster, String> {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|err| err.to_string())?;
    let capacity = reader
        .output_buffer_size()
        .ok_or_else(|| "embedded PNG is too large".to_owned())?;
    let mut buffer = vec![0_u8; capacity];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|err| err.to_string())?;
    buffer.truncate(info.buffer_size());
    if info.bit_depth != png::BitDepth::Eight {
        return Err(format!("unsupported bit depth {:?}", info.bit_depth));
    }
    let rgba = match info.color_type {
        png::ColorType::Rgba => buffer,
        png::ColorType::Rgb => buffer
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2], 0xff])
            .collect(),
        png::ColorType::Grayscale => buffer
            .iter()
            .flat_map(|&gray| [gray, gray, gray, 0xff])
            .collect(),
        png::ColorType::GrayscaleAlpha => buffer
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[0], pixel[0], pixel[1]])
            .collect(),
        png::ColorType::Indexed => return Err("indexed PNG was not expanded".to_owned()),
    };
    Ok(Raster {
        width: info.width,
        height: info.height,
        rgba,
    })
}

static LOGO_HANDLE: OnceLock<Option<image::Handle>> = OnceLock::new();
static ICON_RASTER: OnceLock<Option<Raster>> = OnceLock::new();

/// Cached iced handle for the header logo.
///
/// `None` only if the embedded bytes are corrupt; the caller then keeps the
/// vector app mark, and the branding tests make that branch unreachable.
#[must_use]
pub fn logo() -> Option<image::Handle> {
    LOGO_HANDLE
        .get_or_init(|| decode(LOGO_PNG).ok().map(Raster::into_handle))
        .clone()
}

/// Window/taskbar icon built from the 128x128 badge, if it decodes.
#[must_use]
pub fn window_icon() -> Option<window::Icon> {
    let raster = ICON_RASTER.get_or_init(|| decode(ICON_PNG).ok()).as_ref()?;
    window::icon::from_rgba(raster.rgba().to_vec(), raster.width(), raster.height()).ok()
}

#[cfg(test)]
mod tests {
    use super::{ICON_PNG, LOGO_PNG, Raster, decode};

    const ICON_SIDE: u32 = 128;

    fn opaque_bounds(raster: &Raster) -> (u32, u32, u32, u32) {
        let mut min_x = raster.width();
        let mut min_y = raster.height();
        let mut max_x = 0;
        let mut max_y = 0;
        for (index, pixel) in raster.rgba().as_chunks::<4>().0.iter().enumerate() {
            if pixel[3] == 0 {
                continue;
            }
            let x = u32::try_from(index).map_or(0, |i| i % raster.width());
            let y = u32::try_from(index).map_or(0, |i| i / raster.width());
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        (min_x, min_y, max_x, max_y)
    }

    #[test]
    fn embedded_logo_decodes_to_rgba8() -> Result<(), String> {
        let raster = decode(LOGO_PNG)?;
        assert_eq!(raster.width(), 1167);
        assert_eq!(raster.height(), 1827);
        let expected = 1167_usize * 1827 * 4;
        assert_eq!(raster.rgba().len(), expected);
        let opaque = raster
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 0)
            .count();
        assert!(opaque > 0, "logo must contain visible pixels");
        Ok(())
    }

    #[test]
    fn embedded_icon_is_a_padded_square_badge() -> Result<(), String> {
        let raster = decode(ICON_PNG)?;
        assert_eq!(raster.width(), ICON_SIDE);
        assert_eq!(raster.height(), ICON_SIDE);
        assert_eq!(raster.rgba().len(), 128 * 128 * 4);
        let opaque = raster
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 0)
            .count();
        assert!(opaque > 0, "icon must contain visible pixels");

        let (min_x, min_y, max_x, max_y) = opaque_bounds(&raster);
        assert!(
            min_y <= 1 && max_y >= ICON_SIDE - 2,
            "logo fills the height"
        );
        assert!(min_x > 0, "transparent padding on the left");
        assert!(max_x < ICON_SIDE - 1, "transparent padding on the right");
        let left = min_x;
        let right = ICON_SIDE - 1 - max_x;
        assert!(
            left.abs_diff(right) <= 1,
            "content must be horizontally centered ({left} vs {right})"
        );
        Ok(())
    }

    #[test]
    fn iced_accepts_the_embedded_assets() {
        assert!(super::logo().is_some());
        assert!(super::window_icon().is_some());
    }
}
