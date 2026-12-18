//! First-IFD parsing for classic TIFF and `BigTIFF`.
//!
//! The whole directory extent is read into one validated buffer first, so
//! reading external tag values through the seekable reader cannot disturb
//! sequential entry parsing. Every entry value is validated against the file
//! length before it is read.

use std::io::{Read, Seek, SeekFrom};

use crate::Error;

/// Byte order declared by the two-byte header prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ByteOrder {
    Little,
    Big,
}

impl ByteOrder {
    pub(crate) fn u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    pub(crate) fn u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }

    pub(crate) fn u64(self, bytes: [u8; 8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes(bytes),
            Self::Big => u64::from_be_bytes(bytes),
        }
    }
}

/// One parsed IFD entry: the raw value bytes exactly as stored in the file.
#[derive(Debug)]
pub(crate) struct IfdEntry {
    pub tag: u16,
    /// Field type code (1..=13, 16, 17, 18).
    pub field_type: u16,
    /// Value bytes in file byte order, validated inside the file bounds.
    pub raw: Vec<u8>,
}

/// Hard cap on one tag's raw bytes, far above any legitimate offset array.
const MAX_TAG_BYTES: u64 = 64 * 1024 * 1024;
/// Hard cap on the sum of all tag values in one directory.
///
/// Per-tag caps alone let a small file alias the same extent from thousands of
/// entries; this bounds the retained directory metadata as a whole.
const MAX_TOTAL_TAG_BYTES: u64 = 64 * 1024 * 1024;
/// Hard cap on the directory extent itself.
const MAX_IFD_BYTES: u64 = 16 * 1024 * 1024;
/// Hard cap on entry count. Classic TIFF stores the count in a `SHORT`
/// (65,535); the same bound is generous for `BigTIFF` and keeps entry
/// bookkeeping bounded.
const MAX_IFD_ENTRIES: u64 = 65_535;

/// Bytes occupied by one value of a field type, if the type is known.
pub(crate) const fn field_type_size(field_type: u16) -> Option<u64> {
    match field_type {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 | 13 => Some(4),
        5 | 10 | 12 | 16 | 17 | 18 => Some(8),
        _ => None,
    }
}

/// Parses the IFD at `offset`, validating all extents against `file_len`.
///
/// # Errors
/// Returns [`Error::Truncated`] when the directory runs past the end of the
/// file and [`Error::InvalidData`] for unknown field types or out-of-file
/// value offsets.
pub(crate) fn parse_ifd<R: Read + Seek>(
    reader: &mut R,
    order: ByteOrder,
    big: bool,
    offset: u64,
    file_len: u64,
) -> Result<Vec<IfdEntry>, Error> {
    if offset == 0 {
        return Err(Error::invalid("TIFF header names no image file directory"));
    }
    let (count_bytes, entry_bytes, next_bytes): (u64, u64, u64) =
        if big { (8, 20, 8) } else { (2, 12, 4) };
    let available = file_len.checked_sub(offset).ok_or(Error::Truncated)?;
    if available < count_bytes {
        return Err(Error::Truncated);
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut count_field =
        vec![0_u8; usize::try_from(count_bytes).map_err(|_| Error::LimitExceeded)?];
    reader.read_exact(&mut count_field)?;
    let count = if big {
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(&count_field);
        order.u64(bytes)
    } else {
        let mut bytes = [0_u8; 2];
        bytes.copy_from_slice(&count_field);
        u64::from(order.u16(bytes))
    };
    let entries_bytes = count.checked_mul(entry_bytes).ok_or(Error::LimitExceeded)?;
    if count > MAX_IFD_ENTRIES {
        return Err(Error::LimitExceeded);
    }
    let needed = entries_bytes
        .checked_add(count_bytes)
        .and_then(|total| total.checked_add(next_bytes))
        .ok_or(Error::LimitExceeded)?;
    if needed > available {
        return Err(Error::Truncated);
    }
    if needed > MAX_IFD_BYTES {
        return Err(Error::LimitExceeded);
    }
    let rest_len = usize::try_from(entries_bytes).map_err(|_| Error::LimitExceeded)?;
    let mut blob = vec![0_u8; rest_len];
    reader.read_exact(&mut blob)?;
    let entry_size = usize::try_from(entry_bytes).map_err(|_| Error::LimitExceeded)?;
    let mut entries = Vec::new();
    let mut total_tag_bytes = 0_u64;
    for index in 0_usize..usize::try_from(count).map_err(|_| Error::LimitExceeded)? {
        let start = index.checked_mul(entry_size).ok_or(Error::LimitExceeded)?;
        let slice = blob
            .get(start..start.saturating_add(entry_size))
            .ok_or(Error::Truncated)?;
        if let Some(entry) = parse_entry(reader, order, big, slice, file_len)? {
            let raw_len = u64::try_from(entry.raw.len()).map_err(|_| Error::LimitExceeded)?;
            total_tag_bytes = total_tag_bytes
                .checked_add(raw_len)
                .ok_or(Error::LimitExceeded)?;
            if total_tag_bytes > MAX_TOTAL_TAG_BYTES {
                return Err(Error::LimitExceeded);
            }
            entries.push(entry);
        }
    }
    Ok(entries)
}

fn parse_entry<R: Read + Seek>(
    reader: &mut R,
    order: ByteOrder,
    big: bool,
    slice: &[u8],
    file_len: u64,
) -> Result<Option<IfdEntry>, Error> {
    let tag_bytes: [u8; 2] = slice
        .get(0..2)
        .ok_or(Error::Truncated)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    let type_bytes: [u8; 2] = slice
        .get(2..4)
        .ok_or(Error::Truncated)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    let tag = order.u16(tag_bytes);
    let field_type = order.u16(type_bytes);
    let Some(size_of) = field_type_size(field_type) else {
        // TIFF 6.0: an entry with an unknown field type is skipped, not fatal.
        return Ok(None);
    };
    let (count, value_field): (u64, &[u8]) = if big {
        let count_bytes: [u8; 8] = slice
            .get(4..12)
            .ok_or(Error::Truncated)?
            .try_into()
            .map_err(|_| Error::Truncated)?;
        let field = slice.get(12..20).ok_or(Error::Truncated)?;
        (order.u64(count_bytes), field)
    } else {
        let count_bytes: [u8; 4] = slice
            .get(4..8)
            .ok_or(Error::Truncated)?
            .try_into()
            .map_err(|_| Error::Truncated)?;
        let field = slice.get(8..12).ok_or(Error::Truncated)?;
        (u64::from(order.u32(count_bytes)), field)
    };
    let byte_len = count.checked_mul(size_of).ok_or(Error::LimitExceeded)?;
    if byte_len > MAX_TAG_BYTES {
        return Err(Error::LimitExceeded);
    }
    let raw = if byte_len <= u64::try_from(value_field.len()).unwrap_or(u64::MAX) {
        let len = usize::try_from(byte_len).map_err(|_| Error::LimitExceeded)?;
        value_field
            .get(..len)
            .ok_or_else(|| Error::invalid("inline TIFF value truncated"))
            .map(<[u8]>::to_vec)?
    } else {
        let value_offset = if big {
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(value_field);
            order.u64(bytes)
        } else {
            let mut bytes = [0_u8; 4];
            bytes.copy_from_slice(value_field);
            u64::from(order.u32(bytes))
        };
        let end = value_offset
            .checked_add(byte_len)
            .ok_or(Error::LimitExceeded)?;
        if end > file_len {
            return Err(Error::Truncated);
        }
        let len = usize::try_from(byte_len).map_err(|_| Error::LimitExceeded)?;
        let mut raw = vec![0_u8; len];
        reader.seek(SeekFrom::Start(value_offset))?;
        reader.read_exact(&mut raw)?;
        raw
    };
    Ok(Some(IfdEntry {
        tag,
        field_type,
        raw,
    }))
}

pub(crate) fn read_u16<R: Read>(reader: &mut R, order: ByteOrder) -> Result<u16, Error> {
    let mut bytes = [0_u8; 2];
    reader.read_exact(&mut bytes)?;
    Ok(order.u16(bytes))
}

pub(crate) fn read_u32<R: Read>(reader: &mut R, order: ByteOrder) -> Result<u32, Error> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(order.u32(bytes))
}

pub(crate) fn read_u64<R: Read>(reader: &mut R, order: ByteOrder) -> Result<u64, Error> {
    let mut bytes = [0_u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(order.u64(bytes))
}
