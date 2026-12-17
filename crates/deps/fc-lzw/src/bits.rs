//! Bit packing for the two LZW bit orders.
//!
//! GIF packs codes least-significant-bit first inside every byte, TIFF packs
//! them most-significant-bit first. Both writers zero-pad the final partial
//! byte and both readers treat a code that is not fully present as absent.

use std::io::{self, Read};

use crate::MAX_CODE_SIZE;

/// Upper bound for one buffered run of codes; 12 bits are the widest code.
const MAX_CODE_BITS: u8 = MAX_CODE_SIZE;

/// Packs codes of up to 12 bits into bytes.
#[derive(Debug)]
pub(crate) struct BitWriter {
    acc: u32,
    nbits: u8,
    msb_first: bool,
}

impl BitWriter {
    pub(crate) const fn new(msb_first: bool) -> Self {
        Self {
            acc: 0,
            nbits: 0,
            msb_first,
        }
    }

    /// Appends the `width` low bits of `code`; complete bytes go to `out`.
    pub(crate) fn write(&mut self, code: u16, width: u8, out: &mut Vec<u8>) {
        debug_assert!((3..=MAX_CODE_BITS).contains(&width));
        if self.msb_first {
            self.acc = (self.acc << width) | u32::from(code);
            self.nbits += width;
            while self.nbits >= 8 {
                let shift = self.nbits - 8;
                // The low byte of the shifted accumulator is exactly the next
                // eight stream bits.
                out.push((self.acc >> shift).to_le_bytes()[0]);
                self.acc &= (1u32 << shift) - 1;
                self.nbits -= 8;
            }
        } else {
            self.acc |= u32::from(code) << self.nbits;
            self.nbits += width;
            while self.nbits >= 8 {
                out.push(self.acc.to_le_bytes()[0]);
                self.acc >>= 8;
                self.nbits -= 8;
            }
        }
    }

    /// Zero-pads and appends the final partial byte, if any.
    pub(crate) fn finish(&mut self, out: &mut Vec<u8>) {
        if self.nbits > 0 {
            if self.msb_first {
                out.push((self.acc << (8 - self.nbits)).to_le_bytes()[0]);
            } else {
                out.push(self.acc.to_le_bytes()[0]);
            }
        }
        self.acc = 0;
        self.nbits = 0;
    }
}

/// Reads codes of up to 12 bits from a byte slice.
#[derive(Debug)]
pub(crate) struct SliceBits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u32,
    nbits: u8,
    msb_first: bool,
}

impl<'a> SliceBits<'a> {
    pub(crate) const fn new(data: &'a [u8], msb_first: bool) -> Self {
        Self {
            data,
            pos: 0,
            acc: 0,
            nbits: 0,
            msb_first,
        }
    }

    /// Returns the next code, or `None` when fewer than `width` bits remain.
    pub(crate) fn read(&mut self, width: u8) -> Option<u16> {
        while self.nbits < width {
            let byte = *self.data.get(self.pos)?;
            self.pos += 1;
            if self.msb_first {
                self.acc = (self.acc << 8) | u32::from(byte);
            } else {
                self.acc |= u32::from(byte) << self.nbits;
            }
            self.nbits += 8;
        }
        let raw = if self.msb_first {
            self.acc >> (self.nbits - width)
        } else {
            self.acc
        };
        let value = raw & ((1u32 << width) - 1);
        self.nbits -= width;
        if self.msb_first {
            self.acc &= (1u32 << self.nbits) - 1;
        } else {
            self.acc >>= width;
        }
        u16::try_from(value).ok()
    }
}

/// Reads codes of up to 12 bits from any [`Read`], buffering input bytes.
#[derive(Debug)]
pub(crate) struct StreamBits<R> {
    reader: R,
    buf: [u8; 512],
    pos: usize,
    len: usize,
    acc: u32,
    nbits: u8,
    msb_first: bool,
}

impl<R: Read> StreamBits<R> {
    pub(crate) const fn new(reader: R, msb_first: bool) -> Self {
        Self {
            reader,
            buf: [0; 512],
            pos: 0,
            len: 0,
            acc: 0,
            nbits: 0,
            msb_first,
        }
    }

    fn next_byte(&mut self) -> io::Result<Option<u8>> {
        if self.pos == self.len {
            loop {
                match self.reader.read(&mut self.buf) {
                    Ok(0) => return Ok(None),
                    Ok(read) => {
                        self.len = read;
                        self.pos = 0;
                        break;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
        }
        let byte = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(byte))
    }

    /// Returns the next code, or `None` when the reader ends mid-code.
    pub(crate) fn read(&mut self, width: u8) -> io::Result<Option<u16>> {
        while self.nbits < width {
            let Some(byte) = self.next_byte()? else {
                return Ok(None);
            };
            if self.msb_first {
                self.acc = (self.acc << 8) | u32::from(byte);
            } else {
                self.acc |= u32::from(byte) << self.nbits;
            }
            self.nbits += 8;
        }
        let raw = if self.msb_first {
            self.acc >> (self.nbits - width)
        } else {
            self.acc
        };
        let value = raw & ((1u32 << width) - 1);
        self.nbits -= width;
        if self.msb_first {
            self.acc &= (1u32 << self.nbits) - 1;
        } else {
            self.acc >>= width;
        }
        Ok(u16::try_from(value).ok())
    }
}
