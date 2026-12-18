//! Embedded fastconv brand assets.
//!
//! Both PNGs ship inside the binary. Decoding happens exactly once per process:
//! the header logo is a 256x256 raster, so re-decoding it in `view()` would
//! allocate on every frame. Headless tests prove the embedded bytes always
//! decode to a valid RGBA8 buffer.

use std::io::Cursor;
use std::sync::OnceLock;

use iced::widget::image;
use iced::window;

/// Reverse-DNS application ID shared by the Wayland window and the installed
/// `.desktop` entry. Compositors match the taskbar icon by this ID; a winit
/// window icon alone is X11-only.
pub const APP_ID: &str = "com.fastconv.Fastconv";

/// Full-resolution logo shown in the header bar.
const LOGO_PNG: &[u8] = include_bytes!("../assets/fastconv.png");
/// 128x128 square, aspect-preserving window/taskbar icon.
const ICON_PNG: &[u8] = include_bytes!("../assets/fastconv-icon.png");

/// Decoded RGBA8 raster with its exact pixel dimensions.
#[derive(Clone, Debug)]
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
    let mut decoder = fc_png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(fc_png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|err| err.to_string())?;
    let capacity = reader
        .output_buffer_size()
        .ok_or_else(|| "embedded PNG is too large".to_owned())?;
    let mut buffer = vec![0_u8; capacity];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|err| err.to_string())?;
    buffer.truncate(info.buffer_size());
    if info.bit_depth != fc_png::BitDepth::Eight {
        return Err(format!("unsupported bit depth {:?}", info.bit_depth));
    }
    let rgba = match info.color_type {
        fc_png::ColorType::Rgba => buffer,
        fc_png::ColorType::Rgb => buffer
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2], 0xff])
            .collect(),
        fc_png::ColorType::Grayscale => buffer
            .iter()
            .flat_map(|&gray| [gray, gray, gray, 0xff])
            .collect(),
        fc_png::ColorType::GrayscaleAlpha => buffer
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[0], pixel[0], pixel[1]])
            .collect(),
        fc_png::ColorType::Indexed => return Err("indexed PNG was not expanded".to_owned()),
    };
    Ok(Raster {
        width: info.width,
        height: info.height,
        rgba,
    })
}

static LOGO_DECODE: OnceLock<Result<Raster, String>> = OnceLock::new();
static ICON_DECODE: OnceLock<Result<Raster, String>> = OnceLock::new();

/// Decode once, keeping the failure so it is reported instead of swallowed.
///
/// The init closure runs exactly once, so a corrupt embedded asset emits one
/// diagnostic for the lifetime of the process and the fallback stays silent
/// from then on.
fn cached_raster(
    png_bytes: &'static [u8],
    cache: &'static OnceLock<Result<Raster, String>>,
) -> Option<&'static Raster> {
    cache
        .get_or_init(|| {
            let decoded = decode(png_bytes);
            if let Err(err) = &decoded {
                eprintln!("fastconv: embedded branding asset failed to decode: {err}");
            }
            decoded
        })
        .as_ref()
        .ok()
}

/// Cached iced handle for the header logo.
///
/// `None` only if the embedded bytes are corrupt; the caller then keeps the
/// vector app mark, and the branding tests make that branch unreachable.
#[must_use]
pub fn logo() -> Option<image::Handle> {
    cached_raster(LOGO_PNG, &LOGO_DECODE)
        .cloned()
        .map(Raster::into_handle)
}

/// Window/taskbar icon built from the 128x128 badge, if it decodes.
#[must_use]
pub fn window_icon() -> Option<window::Icon> {
    let raster = cached_raster(ICON_PNG, &ICON_DECODE)?;
    window::icon::from_rgba(raster.rgba().to_vec(), raster.width(), raster.height()).ok()
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::{ICON_PNG, LOGO_PNG, Raster, cached_raster, decode};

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
        assert_eq!(raster.width(), 256);
        assert_eq!(raster.height(), 256);
        let expected = 256_usize * 256 * 4;
        assert_eq!(raster.rgba().len(), expected);
        let opaque = raster
            .rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 0)
            .count();
        assert!(opaque > 0, "logo must contain visible pixels");

        // The header logo is the bare mark on a transparent canvas: visible
        // content must stay inside the bitmap and be centered on both axes.
        let (min_x, min_y, max_x, max_y) = opaque_bounds(&raster);
        assert!(
            min_x > 0 && min_y > 0,
            "transparent margin on the top/left ({min_x}, {min_y})"
        );
        assert!(
            max_x < 255 && max_y < 255,
            "transparent margin on the bottom/right ({max_x}, {max_y})"
        );
        let (left, right) = (min_x, 255 - max_x);
        let (top, bottom) = (min_y, 255 - max_y);
        assert!(
            left.abs_diff(right) <= 1,
            "content must be horizontally centered ({left} vs {right})"
        );
        assert!(
            top.abs_diff(bottom) <= 1,
            "content must be vertically centered ({top} vs {bottom})"
        );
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
        assert_eq!(super::APP_ID, "com.fastconv.Fastconv");
    }

    #[test]
    fn desktop_entry_matches_the_application_id() {
        let entry = include_str!("../assets/com.fastconv.Fastconv.desktop");
        assert!(entry.contains("Icon=com.fastconv.Fastconv"));
        // iced gives X11 the same id as WM_CLASS instance and class; the entry
        // must name that class or the taskbar shows a duplicate launcher.
        assert!(entry.contains("StartupWMClass=com.fastconv.Fastconv"));
    }

    #[test]
    fn decode_failures_are_cached_not_discarded() {
        static BAD: OnceLock<Result<Raster, String>> = OnceLock::new();
        assert!(cached_raster(b"not a png", &BAD).is_none());
        let err = BAD.get().and_then(|result| result.as_ref().err());
        assert!(err.is_some_and(|message| !message.is_empty()));
        // A later call cannot replace a cached failure with a "success".
        assert!(cached_raster(b"still not a png", &BAD).is_none());
        assert_eq!(
            err.map(String::as_str),
            BAD.get().and_then(|r| r.as_ref().err()).map(String::as_str)
        );
    }
}
