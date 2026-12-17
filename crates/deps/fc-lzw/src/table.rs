//! The decoder-side LZW dictionary.
//!
//! Every entry is stored as `prefix` (the code it extends), `suffix` (the last
//! byte it adds) and `length` (the byte length of the entry). The tables are
//! fixed at 4096 entries, the largest a 12-bit code can address, so a stream
//! can never make the decoder allocate.

use crate::MAX_CODE_SIZE;

/// Number of codes addressable by a 12-bit code.
pub(crate) const MAX_CODES: usize = 1 << MAX_CODE_SIZE;

/// Prefix/suffix/length dictionary shared by both decoder paths.
#[derive(Debug)]
pub(crate) struct CodeTable {
    prefix: [u16; MAX_CODES],
    suffix: [u8; MAX_CODES],
    length: [u16; MAX_CODES],
    next_free: u16,
    width: u8,
    min: u8,
    early_change: bool,
}

impl CodeTable {
    /// `min` must already be validated to `2..=8`.
    pub(crate) fn new(min: u8, early_change: bool) -> Self {
        let mut table = Self {
            prefix: [0; MAX_CODES],
            suffix: [0; MAX_CODES],
            length: [0; MAX_CODES],
            next_free: (1u16 << min) + 2,
            width: min + 1,
            min,
            early_change,
        };
        // Root entries are one byte long and never change.
        for length in &mut table.length[..1usize << min] {
            *length = 1;
        }
        table
    }

    /// Restores the state that a Clear code establishes.
    pub(crate) fn reset(&mut self) {
        self.next_free = self.clear() + 2;
        self.width = self.min + 1;
    }

    pub(crate) fn clear(&self) -> u16 {
        1u16 << self.min
    }

    pub(crate) fn eoi(&self) -> u16 {
        self.clear() + 1
    }

    pub(crate) fn width(&self) -> u8 {
        self.width
    }

    pub(crate) fn next_free(&self) -> u16 {
        self.next_free
    }

    pub(crate) fn is_root(&self, code: u16) -> bool {
        code < self.clear()
    }

    pub(crate) fn prefix(&self, code: u16) -> u16 {
        self.prefix[usize::from(code)]
    }

    pub(crate) fn suffix(&self, code: u16) -> u8 {
        self.suffix[usize::from(code)]
    }

    pub(crate) fn length(&self, code: u16) -> u16 {
        self.length[usize::from(code)]
    }

    /// Adds `prefix` extended by `suffix` as the next code, if there is room.
    pub(crate) fn add(&mut self, prefix: u16, suffix: u8) {
        let entry = usize::from(self.next_free);
        if entry < MAX_CODES {
            self.prefix[entry] = prefix;
            self.suffix[entry] = suffix;
            self.length[entry] = self.length[usize::from(prefix)] + 1;
            self.next_free += 1;
        }
    }

    /// Applies the flavor's width growth after an entry was read.
    pub(crate) fn grow(&mut self) {
        if self.width >= MAX_CODE_SIZE {
            return;
        }
        let base = 1u16 << self.width;
        let limit = if self.early_change { base - 1 } else { base };
        if self.next_free == limit {
            self.width += 1;
        }
    }
}
