//! ISO-BMFF box iteration and writing helpers over in-memory slices.

/// One box inside an iterated body slice.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxRef<'a> {
    /// Box type.
    pub kind: [u8; 4],
    /// Box body (after the size/type header, incl. large-size field).
    pub body: &'a [u8],
    /// Total box size including header.
    pub total_size: u64,
}

/// Iterates child boxes of a body slice, stopping at the first malformed
/// or truncated box instead of guessing past it.
pub(crate) struct BoxIter<'a> {
    rest: &'a [u8],
}

impl<'a> BoxIter<'a> {
    /// Creates an iterator over the child boxes of `body`.
    pub(crate) fn new(body: &'a [u8]) -> Self {
        Self { rest: body }
    }
}

impl<'a> Iterator for BoxIter<'a> {
    type Item = BoxRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.len() < 8 {
            return None;
        }
        let size32 = u32::from_be_bytes(self.rest[..4].try_into().ok()?);
        let kind: [u8; 4] = self.rest[4..8].try_into().ok()?;
        let (total, header) = if size32 == 1 {
            if self.rest.len() < 16 {
                return None;
            }
            let large = u64::from_be_bytes(self.rest[8..16].try_into().ok()?);
            (large, 16_u64)
        } else if size32 == 0 {
            (u64::try_from(self.rest.len()).ok()?, 8_u64)
        } else {
            (u64::from(size32), 8_u64)
        };
        if total < header {
            return None;
        }
        let total_usize = usize::try_from(total).ok()?;
        if total_usize > self.rest.len() {
            return None;
        }
        let header_usize = usize::try_from(header).ok()?;
        let body = &self.rest[header_usize..total_usize];
        self.rest = &self.rest[total_usize..];
        Some(BoxRef {
            kind,
            body,
            total_size: total,
        })
    }
}

/// Finds the first child box of `kind` in `body`.
pub(crate) fn find_child(body: &[u8], kind: [u8; 4]) -> Option<&[u8]> {
    BoxIter::new(body)
        .find(|entry| entry.kind == kind)
        .map(|entry| entry.body)
}

/// Builds a plain box (`size` + type + body), using the 64-bit large-size
/// form when the body does not fit the 32-bit size field.
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "box types are passed as byte-string literals at call sites"
)]
pub(crate) fn box_bytes(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len().saturating_add(16));
    let total = body.len().saturating_add(8);
    if total < u32::MAX as usize {
        out.extend_from_slice(&u32::try_from(total).unwrap_or(u32::MAX).to_be_bytes());
        out.extend_from_slice(kind);
    } else {
        // 64-bit size form: the header is `size(4) + type(4) + largesize(8)`,
        // so the declared size must cover 16 header bytes, not 8. Using
        // `total` here would make a reader treat the last 8 payload bytes as
        // the next box.
        let large = body.len().saturating_add(16);
        out.extend_from_slice(&1_u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&u64::try_from(large).unwrap_or(u64::MAX).to_be_bytes());
    }
    out.extend_from_slice(body);
    out
}

/// Builds a full box with an explicit version/flags word prepended.
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "box types are passed as byte-string literals at call sites"
)]
pub(crate) fn full_box(kind: &[u8; 4], version_flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(body.len().saturating_add(4));
    inner.extend_from_slice(&version_flags.to_be_bytes());
    inner.extend_from_slice(body);
    box_bytes(kind, &inner)
}

/// Appends a plain box to `out`.
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "box types are passed as byte-string literals at call sites"
)]
pub(crate) fn push_box(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&box_bytes(kind, body));
}

/// Appends a full box to `out`.
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "box types are passed as byte-string literals at call sites"
)]
pub(crate) fn push_full_box(out: &mut Vec<u8>, kind: &[u8; 4], version_flags: u32, body: &[u8]) {
    out.extend_from_slice(&full_box(kind, version_flags, body));
}

/// Reads a big-endian `u16` at `offset`.
pub(crate) fn be_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    bytes
        .get(offset..offset.checked_add(2)?)
        .map(|slice| u16::from_be_bytes(slice.try_into().unwrap_or([0; 2])))
}

/// Reads a big-endian `u32` at `offset`.
pub(crate) fn be_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    bytes
        .get(offset..offset.checked_add(4)?)
        .map(|slice| u32::from_be_bytes(slice.try_into().unwrap_or([0; 4])))
}

/// Reads a big-endian `u64` at `offset`.
pub(crate) fn be_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    bytes
        .get(offset..offset.checked_add(8)?)
        .map(|slice| u64::from_be_bytes(slice.try_into().unwrap_or([0; 8])))
}
