//! The frame container shared by the encoder, decoder and constructors.

use std::borrow::Cow;

use crate::decoder::DisposalMethod;

/// One GIF image frame.
#[derive(Clone, Debug, Default)]
pub struct Frame<'a> {
    /// Frame offset from the left canvas edge.
    pub left: u16,
    /// Frame offset from the top canvas edge.
    pub top: u16,
    /// Frame width in pixels.
    pub width: u16,
    /// Frame height in pixels.
    pub height: u16,
    /// Delay in hundredths of a second.
    pub delay: u16,
    /// Disposal method applied before the next frame is drawn.
    pub dispose: DisposalMethod,
    /// Palette index treated as transparent.
    pub transparent: Option<u8>,
    /// Pixel data: palette indices for encoding; RGBA or indices after decoding.
    pub buffer: Cow<'a, [u8]>,
    /// Optional local color table as RGB triples.
    pub palette: Option<Vec<u8>>,
}

impl Frame<'_> {
    /// Builds a frame from indexed pixels that use the encoder's global palette.
    ///
    /// The buffer is truncated or zero-padded to exactly `width * height`
    /// bytes, so the constructor never panics on a length mismatch.
    #[must_use]
    pub fn from_indexed_pixels(
        width: u16,
        height: u16,
        buffer: Vec<u8>,
        transparent: Option<u8>,
    ) -> Frame<'static> {
        Frame {
            width,
            height,
            buffer: Cow::Owned(normalize_indices(buffer, width, height)),
            transparent,
            ..Frame::default()
        }
    }

    /// Builds a frame from indexed pixels with a local palette.
    ///
    /// The buffer is truncated or zero-padded to exactly `width * height`
    /// bytes; the palette is stored as given and validated by the encoder.
    #[must_use]
    pub fn from_palette_pixels(
        width: u16,
        height: u16,
        buffer: Vec<u8>,
        palette: Vec<u8>,
        transparent: Option<u8>,
    ) -> Frame<'static> {
        Frame {
            width,
            height,
            buffer: Cow::Owned(normalize_indices(buffer, width, height)),
            palette: Some(palette),
            transparent,
            ..Frame::default()
        }
    }
}

fn normalize_indices(mut buffer: Vec<u8>, width: u16, height: u16) -> Vec<u8> {
    let expected = usize::from(width).saturating_mul(usize::from(height));
    buffer.truncate(expected);
    buffer.resize(expected, 0);
    buffer
}
