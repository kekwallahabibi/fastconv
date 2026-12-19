//! In-tree ICO/CUR directory and image codec.
//!
//! Implements the `ico` surface fastconv uses from scratch: `ICONDIR` /
//! `ICONDIRENTRY` parsing and serialization, BMP DIB (1/4/8/24/32 bpp) and PNG
//! entry decoding, and 32 bpp BMP DIB encoding with an AND mask. Embedded PNG
//! payloads go through [`fc_png`]; everything else is handled here.
//!
//! [`IconDir::read`] parses a whole container from a capped read (32 MiB), so
//! every offset and length is validated against one buffer before any entry is
//! decoded. Directory dimensions follow the classic ICO convention: a stored
//! byte of 0 means 256, and a payload whose real size disagrees with the
//! directory is rejected (sizes above 256 are intentionally out of scope).

#![forbid(unsafe_code)]

mod bmp;
mod png;

use std::fmt;
use std::io::{Read, Write};

/// Largest ICO/CUR container [`IconDir::read`] accepts: 32 MiB.
const MAX_RESOURCE_BYTES: usize = 32 * 1024 * 1024;

/// Signature that marks a directory entry as a PNG payload.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Errors produced while reading, decoding, encoding or writing ICO/CUR data.
#[derive(Debug)]
pub enum Error {
    /// Underlying I/O failure while reading or writing a resource.
    Io(std::io::Error),
    /// Malformed or unsupported ICO/CUR data.
    Format(String),
}

impl Error {
    fn format(message: impl Into<String>) -> Self {
        Self::Format(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::Format(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Format(_) => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::Io(source)
    }
}

/// Reads a little-endian `u16` at `offset`, or `None` when the slice is short.
fn le_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let chunk = bytes.get(offset..)?.first_chunk::<2>()?;
    Some(u16::from_le_bytes(*chunk))
}

/// Reads a little-endian `u32` at `offset`, or `None` when the slice is short.
fn le_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let chunk = bytes.get(offset..)?.first_chunk::<4>()?;
    Some(u32::from_le_bytes(*chunk))
}

/// Whether an [`IconDir`] describes an icon (`ICO`) or a cursor (`CUR`) resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceType {
    /// `ICO` icon resource.
    Icon,
    /// `CUR` cursor resource.
    Cursor,
}

/// Decoded RGBA image, either produced by a caller or by [`IconDirEntry::decode`].
#[derive(Debug, Clone)]
pub struct IconImage {
    width: u32,
    height: u32,
    rgba_data: Vec<u8>,
    cursor_hotspot: Option<(u16, u16)>,
}

impl IconImage {
    /// Wraps already validated RGBA pixels. No length check is done here;
    /// [`IconDirEntry::encode`] validates dimensions and buffer length.
    #[must_use]
    pub fn from_rgba_data(width: u32, height: u32, rgba_data: Vec<u8>) -> Self {
        Self {
            width,
            height,
            rgba_data,
            cursor_hotspot: None,
        }
    }

    /// Image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// RGBA pixels, four bytes per pixel in row-major order.
    #[must_use]
    pub fn rgba_data(&self) -> &[u8] {
        &self.rgba_data
    }

    /// Sets the cursor hotspot stored in the directory entry when this image is
    /// encoded for a `CUR` resource.
    pub fn set_cursor_hotspot(&mut self, hotspot: Option<(u16, u16)>) {
        self.cursor_hotspot = hotspot;
    }
}

/// One `ICONDIRENTRY` plus its image payload bytes.
#[derive(Debug, Clone)]
pub struct IconDirEntry {
    width: u8,
    height: u8,
    color_count: u8,
    reserved: u8,
    /// Planes for icon resources; hotspot X for cursor resources.
    word1: u16,
    /// Bit count for icon resources; hotspot Y for cursor resources.
    word2: u16,
    data: Vec<u8>,
}

impl IconDirEntry {
    /// Encodes `icon` as a directory entry, choosing PNG for large images or
    /// non-binary alpha and a 32 bpp BMP DIB (XOR bitmap plus AND mask)
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] when a dimension is outside `1..=256`,
    /// `icon`'s RGBA buffer length does not match `width * height * 4`, or the
    /// PNG encoder fails.
    pub fn encode(icon: &IconImage) -> Result<Self, Error> {
        // Same heuristic as the replaced `ico` crate: PNG pays off for large
        // images and for alpha that a 1-bit AND mask cannot express.
        let area = u64::from(icon.width).saturating_mul(u64::from(icon.height));
        if area > 64 * 64 || has_nonbinary_alpha(&icon.rgba_data) {
            Self::encode_png(icon)
        } else {
            Self::encode_bmp(icon)
        }
    }

    fn encode_bmp(icon: &IconImage) -> Result<Self, Error> {
        let (width_byte, height_byte, width, height) = validate_encode_input(icon)?;
        let (word1, word2) = encode_words(icon);
        Ok(Self {
            width: width_byte,
            height: height_byte,
            color_count: 0,
            reserved: 0,
            word1,
            word2,
            data: bmp::encode(width, height, &icon.rgba_data),
        })
    }

    fn encode_png(icon: &IconImage) -> Result<Self, Error> {
        let (width_byte, height_byte, _, _) = validate_encode_input(icon)?;
        let (word1, word2) = encode_words(icon);
        let mut data = Vec::new();
        {
            let mut encoder = fc_png::Encoder::new(&mut data, icon.width, icon.height);
            encoder.set_color(fc_png::ColorType::Rgba);
            encoder.set_depth(fc_png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|err| Error::format(format!("failed to encode ICO PNG entry: {err}")))?;
            writer
                .write_image_data(&icon.rgba_data)
                .map_err(|err| Error::format(format!("failed to encode ICO PNG entry: {err}")))?;
            writer
                .finish()
                .map_err(|err| Error::format(format!("failed to encode ICO PNG entry: {err}")))?;
        }
        Ok(Self {
            width: width_byte,
            height: height_byte,
            color_count: 0,
            reserved: 0,
            word1,
            word2,
            data,
        })
    }

    /// Width in pixels; a stored byte of 0 means 256.
    #[must_use]
    pub fn width(&self) -> u32 {
        dimension(self.width)
    }

    /// Height in pixels; a stored byte of 0 means 256.
    #[must_use]
    pub fn height(&self) -> u32 {
        dimension(self.height)
    }

    /// The second directory word: bit count for icons, hotspot Y for cursors.
    #[must_use]
    pub fn bits_per_pixel(&self) -> u32 {
        u32::from(self.word2)
    }

    /// Raw payload bytes of this entry.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Whether the payload starts with the PNG signature.
    #[must_use]
    pub fn is_png(&self) -> bool {
        self.data.starts_with(&PNG_SIGNATURE)
    }

    /// Validates the payload structure without decoding pixel data.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for malformed BMP DIB or PNG payloads,
    /// including payloads whose dimensions disagree with the directory entry,
    /// so callers can reject an entry before building a conversion plan.
    pub fn validate(&self) -> Result<(), Error> {
        let width = self.width();
        let height = self.height();
        if self.is_png() {
            png::validate(&self.data, width, height)
        } else {
            bmp::parse_header(&self.data, width, height).map(|_| ())
        }
    }

    /// Decodes the payload into an RGBA image.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for malformed BMP DIB or PNG payloads,
    /// including payloads whose dimensions disagree with the directory entry.
    pub fn decode(&self) -> Result<IconImage, Error> {
        let width = self.width();
        let height = self.height();
        if self.is_png() {
            png::decode(&self.data, width, height)
        } else {
            let rgba = bmp::decode(&self.data, width, height)?;
            Ok(IconImage::from_rgba_data(width, height, rgba))
        }
    }
}

/// An `ICONDIR`: resource type plus its entries.
#[derive(Debug, Clone)]
pub struct IconDir {
    resource_type: ResourceType,
    entries: Vec<IconDirEntry>,
}

impl IconDir {
    /// Reads a whole ICO/CUR container from `source`.
    ///
    /// The read is capped at 32 MiB; larger inputs are rejected instead of
    /// being buffered.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for read failures and [`Error::Format`] for a bad
    /// header, an unsupported resource type, or entries whose offsets or sizes
    /// fall outside the container.
    pub fn read<R: Read>(source: R) -> Result<Self, Error> {
        let limit = u64::try_from(MAX_RESOURCE_BYTES).unwrap_or(u64::MAX);
        let mut bytes = Vec::new();
        source
            .take(limit.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_RESOURCE_BYTES {
            return Err(Error::format(format!(
                "ICO container exceeds the {MAX_RESOURCE_BYTES} byte limit"
            )));
        }

        let reserved =
            le_u16(&bytes, 0).ok_or_else(|| Error::format("truncated ICO directory header"))?;
        if reserved != 0 {
            return Err(Error::format(format!(
                "ICO reserved field is {reserved}, expected 0"
            )));
        }
        let type_code =
            le_u16(&bytes, 2).ok_or_else(|| Error::format("truncated ICO directory header"))?;
        let resource_type = match type_code {
            1 => ResourceType::Icon,
            2 => ResourceType::Cursor,
            other => {
                return Err(Error::format(format!(
                    "unsupported ICO resource type {other}"
                )));
            }
        };
        let count = usize::from(
            le_u16(&bytes, 4).ok_or_else(|| Error::format("truncated ICO directory header"))?,
        );
        let header_len = 6_usize
            .checked_add(
                16_usize
                    .checked_mul(count)
                    .ok_or_else(|| Error::format("ICO entry count overflows"))?,
            )
            .ok_or_else(|| Error::format("ICO entry count overflows"))?;
        if bytes.len() < header_len {
            return Err(Error::format(format!(
                "ICO directory declares {count} entries but only {} bytes are present",
                bytes.len()
            )));
        }

        let mut entries = Vec::with_capacity(count);
        // Entries may legally alias bytes, but copying every payload must not
        // exceed what the container itself holds: otherwise 65,535 entries
        // pointing at one large payload turn a 32 MiB file into terabytes of
        // allocations. Disjoint payloads always fit in `bytes.len()`.
        let mut payload_budget = bytes.len();
        for index in 0..count {
            entries.push(parse_entry(
                &bytes,
                6 + 16 * index,
                header_len,
                &mut payload_budget,
            )?);
        }

        Ok(Self {
            resource_type,
            entries,
        })
    }

    /// Creates an empty directory of the given resource type.
    #[must_use]
    pub fn new(resource_type: ResourceType) -> Self {
        Self {
            resource_type,
            entries: Vec::new(),
        }
    }

    /// The resource type stored in the directory header.
    #[must_use]
    pub fn resource_type(&self) -> ResourceType {
        self.resource_type
    }

    /// Entries in directory order.
    #[must_use]
    pub fn entries(&self) -> &[IconDirEntry] {
        &self.entries
    }

    /// Appends an entry.
    pub fn add_entry(&mut self, entry: IconDirEntry) {
        self.entries.push(entry);
    }

    /// Serializes the directory and all entry payloads to `writer`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for write failures and [`Error::Format`] when the
    /// entry count, an entry size or an entry offset does not fit its header
    /// field.
    pub fn write<W: Write>(&self, mut writer: W) -> Result<(), Error> {
        let count = u16::try_from(self.entries.len())
            .map_err(|_| Error::format("too many ICO entries to serialize"))?;
        let type_code = match self.resource_type {
            ResourceType::Icon => 1_u16,
            ResourceType::Cursor => 2_u16,
        };
        let headers_len = 6_usize
            .checked_add(
                16_usize
                    .checked_mul(self.entries.len())
                    .ok_or_else(|| Error::format("ICO directory size overflows"))?,
            )
            .ok_or_else(|| Error::format("ICO directory size overflows"))?;
        // Validate every payload size and offset before writing anything, so a
        // failure leaves the writer untouched.
        let mut offsets = Vec::with_capacity(self.entries.len());
        let mut sizes = Vec::with_capacity(self.entries.len());
        let mut cursor = headers_len;
        for entry in &self.entries {
            let offset =
                u32::try_from(cursor).map_err(|_| Error::format("ICO entry offset exceeds u32"))?;
            let size = u32::try_from(entry.data.len())
                .map_err(|_| Error::format("ICO entry payload exceeds u32"))?;
            offsets.push(offset);
            sizes.push(size);
            cursor = cursor
                .checked_add(entry.data.len())
                .ok_or_else(|| Error::format("ICO entry offset overflows"))?;
        }

        writer.write_all(&0_u16.to_le_bytes())?;
        writer.write_all(&type_code.to_le_bytes())?;
        writer.write_all(&count.to_le_bytes())?;
        for (entry, (offset, size)) in self.entries.iter().zip(offsets.iter().zip(&sizes)) {
            writer.write_all(&[entry.width, entry.height, entry.color_count, entry.reserved])?;
            writer.write_all(&entry.word1.to_le_bytes())?;
            writer.write_all(&entry.word2.to_le_bytes())?;
            writer.write_all(&size.to_le_bytes())?;
            writer.write_all(&offset.to_le_bytes())?;
        }
        for entry in &self.entries {
            writer.write_all(&entry.data)?;
        }
        Ok(())
    }
}

/// Parses one 16-byte directory entry and bounds its payload against `bytes`.
///
/// `payload_budget` is the number of payload bytes that may still be copied;
/// it is decremented by each entry so aliased ranges cannot amplify memory.
fn parse_entry(
    bytes: &[u8],
    base: usize,
    header_len: usize,
    payload_budget: &mut usize,
) -> Result<IconDirEntry, Error> {
    let width = *bytes
        .get(base)
        .ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let height = *bytes
        .get(base + 1)
        .ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let color_count = *bytes
        .get(base + 2)
        .ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let reserved = *bytes
        .get(base + 3)
        .ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let word1 =
        le_u16(bytes, base + 4).ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let word2 =
        le_u16(bytes, base + 6).ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let size =
        le_u32(bytes, base + 8).ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let offset =
        le_u32(bytes, base + 12).ok_or_else(|| Error::format("truncated ICO directory entry"))?;
    let offset = usize::try_from(offset)
        .map_err(|_| Error::format("ICO entry offset exceeds addressable memory"))?;
    let size = usize::try_from(size)
        .map_err(|_| Error::format("ICO entry size exceeds addressable memory"))?;
    if offset < header_len {
        return Err(Error::format(format!(
            "ICO entry offset {offset} points inside the {header_len} byte directory header"
        )));
    }
    let end = offset
        .checked_add(size)
        .ok_or_else(|| Error::format("ICO entry offset + size overflows"))?;
    if size > *payload_budget {
        return Err(Error::format(format!(
            "ICO entry payloads exceed the {} byte container",
            bytes.len()
        )));
    }
    let data = bytes
        .get(offset..end)
        .ok_or_else(|| {
            Error::format(format!(
                "ICO entry at offset {offset} with size {size} extends past the {} byte container",
                bytes.len()
            ))
        })?
        .to_vec();
    *payload_budget -= size;
    Ok(IconDirEntry {
        width,
        height,
        color_count,
        reserved,
        word1,
        word2,
        data,
    })
}

/// Validates an image for encoding and returns its directory bytes plus
/// addressable dimensions.
fn validate_encode_input(icon: &IconImage) -> Result<(u8, u8, usize, usize), Error> {
    let width_byte = encode_dimension(icon.width)?;
    let height_byte = encode_dimension(icon.height)?;
    let width = usize::try_from(icon.width)
        .map_err(|_| Error::format("ICO width exceeds addressable memory"))?;
    let height = usize::try_from(icon.height)
        .map_err(|_| Error::format("ICO height exceeds addressable memory"))?;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| Error::format("ICO canvas size overflow"))?;
    if icon.rgba_data.len() != expected {
        return Err(Error::format(format!(
            "ICO RGBA buffer has {} bytes, expected {expected}",
            icon.rgba_data.len()
        )));
    }
    Ok((width_byte, height_byte, width, height))
}

/// Directory words for an encoded entry: cursor hotspot, or planes/bit count.
fn encode_words(icon: &IconImage) -> (u16, u16) {
    match icon.cursor_hotspot {
        Some((hotspot_x, hotspot_y)) => (hotspot_x, hotspot_y),
        None => (1, 32),
    }
}

/// Whether any alpha sample is neither fully opaque nor fully transparent.
fn has_nonbinary_alpha(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .any(|&[_, _, _, alpha]| alpha != 0 && alpha != 255)
}

/// Converts a validated 1..=256 dimension into its directory byte (256 ⇒ 0).
fn encode_dimension(value: u32) -> Result<u8, Error> {
    if value == 256 {
        Ok(0)
    } else if value == 0 {
        Err(Error::format("ICO dimensions must be 1..=256, got 0"))
    } else {
        u8::try_from(value)
            .map_err(|_| Error::format(format!("ICO dimensions must be 1..=256, got {value}")))
    }
}

/// Converts a directory dimension byte into pixels (0 ⇒ 256).
fn dimension(value: u8) -> u32 {
    if value == 0 { 256 } else { u32::from(value) }
}
