//! Dependency-free Ogg (RFC 3533) page framing.
//!
//! `fc-ogg` is fastconv's in-tree replacement for the external `ogg` crate. It
//! exposes only the surface fastconv uses: a [`PacketWriter`] that laces packets
//! into pages, and a [`reading::PacketReader`] that resynchronizes on the
//! `OggS` capture pattern and reassembles packets across continuation pages.
//!
//! The page layout is the RFC 3533 one: a 27-byte header (capture pattern,
//! version, header-type flags, granule position, stream serial, page sequence,
//! CRC-32 and segment count), a lacing table of up to 255 entries and a body of
//! at most 65 025 bytes. The CRC is the Ogg variant: non-reflected, polynomial
//! `0x04C1_1DB7`, initial value 0 and no final XOR.
//!
//! The writer accumulates packets into the current page and emits it when the
//! next segment would not fit, or when the caller asks for a page or stream
//! end. The reader scans byte by byte for the capture pattern, using a small
//! pushback buffer to re-examine the tail of a failed match, and caps one
//! assembled packet at [`MAX_PACKET_BYTES`] before growing its buffer.

#![forbid(unsafe_code)]

mod crc;
mod reader;
mod writer;

pub use reader::{Packet, StreamRead};
pub use writer::{PacketWriteEndInfo, PacketWriter};

/// Reading half of the API, mirroring `ogg::reading`.
pub mod reading {
    pub use crate::reader::PacketReader;
}

/// Upper bound on one assembled packet. A page body is at most 65 025 bytes,
/// so a larger packet spans many pages; the reader rejects one that grows past
/// this limit instead of trusting the segment sums of an untrusted stream.
pub const MAX_PACKET_BYTES: usize = 16 * 1024 * 1024;

/// Four-byte page capture pattern (RFC 3533).
pub(crate) const MAGIC: [u8; 4] = *b"OggS";
/// The only defined Ogg stream version.
pub(crate) const VERSION: u8 = 0;
/// Fixed header bytes before the lacing table: capture pattern, version,
/// header-type flags, granule position, serial, sequence, CRC and count.
pub(crate) const HEADER_BYTES: usize = 27;
/// One lacing value per segment; the segment count itself is a `u8`.
pub(crate) const MAX_SEGMENTS: usize = 255;
/// Header-type flag: the first packet continues from the previous page.
pub(crate) const FLAG_CONTINUED: u8 = 0x01;
/// Header-type flag: first page of a logical bitstream.
pub(crate) const FLAG_BOS: u8 = 0x02;
/// Header-type flag: last page of a logical bitstream.
pub(crate) const FLAG_EOS: u8 = 0x04;
