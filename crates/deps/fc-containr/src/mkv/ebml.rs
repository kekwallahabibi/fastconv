//! EBML element header decoding (reader and slice forms) and writing.

/// Decodes an EBML ID VINT from the start of `bytes`.
///
/// Returns `(id value, bytes consumed)`. The ID value is the big-endian
/// integer of the consumed bytes (marker bits included), matching the
/// canonical constant forms (`0xE0`, `0x4286`, `0x1549A966`).
pub(crate) fn decode_id(bytes: &[u8]) -> Option<(u32, usize)> {
    let first = *bytes.first()?;
    if first == 0 {
        return None;
    }
    let width = (first.leading_zeros() as usize) + 1;
    if width > 4 || bytes.len() < width {
        return None;
    }
    let mut value: u32 = 0;
    for &byte in &bytes[..width] {
        value = (value << 8) | u32::from(byte);
    }
    Some((value, width))
}

/// Decodes an EBML size VINT (`data size` with the marker bit stripped).
///
/// Returns `(size, bytes consumed)` where `size == None` means the
/// all-ones *unknown size* sentinel.
pub(crate) fn decode_size(bytes: &[u8]) -> Option<(Option<u64>, usize)> {
    let first = *bytes.first()?;
    if first == 0 {
        return None;
    }
    let width = (first.leading_zeros() as usize) + 1;
    if width > 8 || bytes.len() < width {
        return None;
    }
    let mut raw: u64 = 0;
    for &byte in &bytes[..width] {
        raw = (raw << 8) | u64::from(byte);
    }
    let value_bits = 7 * width;
    let mask: u64 = if value_bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << value_bits) - 1
    };
    let value = raw & mask;
    if value == mask {
        Some((None, width))
    } else {
        Some((Some(value), width))
    }
}

/// Decodes a plain VINT *value* (track numbers in block headers): marker
/// bit stripped, all-ones is a literal value here (not unknown size).
pub(crate) fn decode_vint_value(bytes: &[u8]) -> Option<(u64, usize)> {
    let first = *bytes.first()?;
    if first == 0 {
        return None;
    }
    let width = (first.leading_zeros() as usize) + 1;
    if width > 8 || bytes.len() < width {
        return None;
    }
    let mut raw: u64 = 0;
    for &byte in &bytes[..width] {
        raw = (raw << 8) | u64::from(byte);
    }
    let value_bits = 7 * width;
    let mask: u64 = if value_bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << value_bits) - 1
    };
    Some((raw & mask, width))
}

/// Decodes a signed EBML VINT (lacing deltas): the unsigned value biased by
/// `(1 << (7*width - 1)) - 1`.
pub(crate) fn decode_vint_signed(bytes: &[u8]) -> Option<(i64, usize)> {
    let (value, width) = decode_vint_value(bytes)?;
    let bias = (1_i128 << (7 * width - 1)) - 1;
    let signed = i128::from(value).checked_sub(bias)?;
    Some((i64::try_from(signed).ok()?, width))
}

/// Cursor over an in-memory EBML body yielding `(id, body)` elements.
/// Unknown-size elements yield the remainder of the body. Iteration stops
/// at the first malformed element header.
pub(crate) struct SliceCursor<'a> {
    rest: &'a [u8],
}

impl<'a> SliceCursor<'a> {
    pub(crate) fn new(body: &'a [u8]) -> Self {
        Self { rest: body }
    }
}

impl<'a> Iterator for SliceCursor<'a> {
    type Item = (u32, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let (id, id_len) = decode_id(self.rest)?;
        let (size, size_len) = decode_size(self.rest.get(id_len..)?)?;
        let start = id_len.checked_add(size_len)?;
        let body_slice = self.rest.get(start..)?;
        let (body, consumed) = match size {
            Some(size) => {
                let size_usize = usize::try_from(size).ok()?;
                let body = body_slice.get(..size_usize)?;
                (body, start.checked_add(size_usize)?)
            }
            None => (body_slice, self.rest.len()),
        };
        self.rest = self.rest.get(consumed..).unwrap_or(&[]);
        Some((id, body))
    }
}

/// Writes an EBML element ID in its minimal-width form.
pub(crate) fn write_id(out: &mut Vec<u8>, id: u32) {
    let bytes = id.to_be_bytes();
    let skip = bytes.iter().take_while(|&&byte| byte == 0).count();
    out.extend_from_slice(&bytes[skip..]);
}

/// Byte length `needed` uses as an EBML size VINT when written minimally
/// (never the all-ones unknown sentinel for real sizes).
pub(crate) fn size_width(size: u64) -> usize {
    let mut width = 1_usize;
    while width < 8 && size >= (1_u64 << (7 * width)) - 1 {
        width += 1;
    }
    width
}

/// Writes a data-size VINT for a known `size`.
pub(crate) fn write_size(out: &mut Vec<u8>, size: u64) {
    let width = size_width(size);
    // Big-endian encoding: the marker bit sits above the 7*width value bits.
    let encoded = u128::from(size) | (1_u128 << (7 * width));
    for shift in (0..width).rev() {
        let byte = u8::try_from((encoded >> (8 * shift)) & 0xFF).unwrap_or(0);
        out.push(byte);
    }
}

/// Writes the 8-byte unknown-size VINT (`0x01FF...`).
pub(crate) fn write_unknown_size(out: &mut Vec<u8>) {
    out.push(0x01);
    out.extend_from_slice(&[0xFF; 7]);
}

/// Encodes a VINT *value* (track numbers) minimally into `out`.
pub(crate) fn write_vint_value(out: &mut Vec<u8>, value: u64) {
    let mut width = 1_usize;
    while width < 8 && value >= (1_u64 << (7 * width)) - 1 {
        width += 1;
    }
    let encoded = u128::from(value) | (1_u128 << (7 * width));
    for shift in (0..width).rev() {
        out.push(u8::try_from((encoded >> (8 * shift)) & 0xFF).unwrap_or(0));
    }
}

/// Appends a complete element (`id` + size + `body`) to `out`.
pub(crate) fn push_element(out: &mut Vec<u8>, id: u32, body: &[u8]) {
    write_id(out, id);
    write_size(out, body.len() as u64);
    out.extend_from_slice(body);
}

/// Builds a complete element as a fresh buffer.
pub(crate) fn element_bytes(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len().saturating_add(12));
    push_element(&mut out, id, body);
    out
}

/// Encodes an unsigned-integer element body (minimal big-endian; zero is a
/// single `0x00`).
pub(crate) fn uint_body(value: u64) -> Vec<u8> {
    if value == 0 {
        return vec![0];
    }
    let bytes = value.to_be_bytes();
    let skip = bytes.iter().take_while(|&&byte| byte == 0).count();
    bytes[skip..].to_vec()
}

/// Appends an unsigned-integer element.
pub(crate) fn push_uint(out: &mut Vec<u8>, id: u32, value: u64) {
    push_element(out, id, &uint_body(value));
}

/// Appends a UTF-8 string element.
pub(crate) fn push_string(out: &mut Vec<u8>, id: u32, value: &str) {
    push_element(out, id, value.as_bytes());
}

/// Appends a binary element.
pub(crate) fn push_binary(out: &mut Vec<u8>, id: u32, value: &[u8]) {
    push_element(out, id, value);
}

/// Appends a float64 element (big-endian IEEE-754).
pub(crate) fn push_float64(out: &mut Vec<u8>, id: u32, value: f64) {
    push_element(out, id, &value.to_be_bytes());
}

/// Reads an unsigned integer element body (empty body reads as 0 in some
/// writers' encoding — treated as malformed here by returning `None` only
/// for bodies longer than 8 bytes).
pub(crate) fn body_uint(body: &[u8]) -> Option<u64> {
    if body.is_empty() {
        return Some(0);
    }
    if body.len() > 8 {
        return None;
    }
    let mut value: u64 = 0;
    for &byte in body {
        value = (value << 8) | u64::from(byte);
    }
    Some(value)
}

/// Reads a signed integer element body (big-endian two's complement).
pub(crate) fn body_sint(body: &[u8]) -> Option<i64> {
    if body.is_empty() {
        return Some(0);
    }
    if body.len() > 8 {
        return None;
    }
    let mut value: i64 = if body[0] & 0x80 != 0 { -1 } else { 0 };
    for &byte in body {
        value = (value << 8) | i64::from(byte);
    }
    Some(value)
}

/// Reads a float element body (4- or 8-byte big-endian IEEE-754).
pub(crate) fn body_float(body: &[u8]) -> Option<f64> {
    match body.len() {
        4 => {
            let raw: [u8; 4] = body.try_into().ok()?;
            Some(f64::from(f32::from_be_bytes(raw)))
        }
        8 => {
            let raw: [u8; 8] = body.try_into().ok()?;
            Some(f64::from_bits(u64::from_be_bytes(raw)))
        }
        _ => None,
    }
}
