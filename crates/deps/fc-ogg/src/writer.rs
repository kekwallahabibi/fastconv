//! Ogg page framing writer.
//!
//! Packets are laced into the open page until a page cannot hold the next
//! segment, or the caller ends the page or stream. A page is emitted whole:
//! header, lacing table and body are written in order, with the CRC computed
//! over all three parts before the header is written.

use std::collections::HashMap;
use std::io::{self, Write};

use crate::{FLAG_BOS, FLAG_CONTINUED, FLAG_EOS, HEADER_BYTES, MAGIC, MAX_SEGMENTS, VERSION, crc};

/// How the packet passed to [`PacketWriter::write_packet`] terminates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketWriteEndInfo {
    /// The packet ends normally; the page stays open for more packets.
    NormalPacket,
    /// Emit the page after this packet.
    EndPage,
    /// Emit the page after this packet and flag the stream end.
    EndStream,
}

/// Per-stream bookkeeping: page numbering and whether the BOS/EOS pages were
/// sent.
#[derive(Default)]
struct StreamPages {
    next_sequence: u32,
    bos_written: bool,
    eos_written: bool,
}

/// Laces packets into Ogg pages and writes them to `W`.
///
/// The writer owns the current page: its lacing table, body and the granule of
/// the last packet completed on it. Pages are flushed when full, when the
/// caller requests it, or before a packet of a different stream serial.
pub struct PacketWriter<W: Write> {
    writer: W,
    streams: HashMap<u32, StreamPages>,
    /// Serial of the page being accumulated.
    serial: u32,
    segments: Vec<u8>,
    body: Vec<u8>,
    /// Granule of the last packet completed on the open page, if any.
    granule: Option<u64>,
    /// Whether the open page starts with a continued packet.
    continued: bool,
    /// Whether an I/O error left the output in an unknown state.
    failed: bool,
}

impl<W: Write> PacketWriter<W> {
    /// Creates a writer over `writer` with no open page.
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            streams: HashMap::new(),
            serial: 0,
            segments: Vec::with_capacity(MAX_SEGMENTS),
            body: Vec::new(),
            granule: None,
            continued: false,
            failed: false,
        }
    }

    /// Laces `data` into the current page as one packet of `stream_serial`.
    ///
    /// `granule` is the stream position after this packet, stored as the page
    /// granule once the packet completes. `end` decides whether the page is
    /// emitted now and whether it carries the end-of-stream flag.
    ///
    /// # Errors
    ///
    /// Propagates any error from the underlying writer. After such an error the
    /// writer is unusable: part of a page may already have been written, so the
    /// caller must discard the output written so far and restart with a fresh
    /// writer over clean output. Further calls return
    /// [`io::ErrorKind::InvalidInput`].
    pub fn write_packet(
        &mut self,
        data: &[u8],
        stream_serial: u32,
        end: PacketWriteEndInfo,
        granule: u64,
    ) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Ogg writer is unusable after a failed page write",
            ));
        }
        if self
            .streams
            .get(&stream_serial)
            .is_some_and(|pages| pages.eos_written)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot write to an ended Ogg stream",
            ));
        }
        // Pages belong to one stream; a packet for another serial closes the
        // open page at its packet boundary first. Switching serials while a
        // packet is split across pages would abandon its tail, so reject it.
        if self.serial != stream_serial {
            if self.segments.last() == Some(&255) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cannot interleave Ogg streams in the middle of a packet",
                ));
            }
            if !self.segments.is_empty() {
                self.flush_page(false)?;
            }
            self.serial = stream_serial;
        }

        // Lacing: `len / 255` full segments then `len % 255`, so a length that
        // is a multiple of 255 still ends with a zero segment marking the end.
        let full_segments = data.len() / 255;
        let tail = data.len() % 255;
        let total_segments = full_segments + 1;
        let mut laced = 0_usize;
        let mut body_offset = 0_usize;
        while laced < total_segments {
            let free = MAX_SEGMENTS - self.segments.len();
            let take = (total_segments - laced).min(free);
            let chunk_start = body_offset;
            for _ in 0..take {
                let lace = if laced < full_segments { 255 } else { tail };
                self.segments.push(u8::try_from(lace).unwrap_or(255));
                body_offset += lace;
                laced += 1;
            }
            self.body.extend_from_slice(&data[chunk_start..body_offset]);
            if laced < total_segments {
                // The page is full in the middle of this packet: emit it with
                // the continuation flag carried to the next page.
                self.flush_page(false)?;
            }
        }
        self.granule = Some(granule);

        match end {
            PacketWriteEndInfo::NormalPacket => Ok(()),
            PacketWriteEndInfo::EndPage => self.flush_page(false),
            PacketWriteEndInfo::EndStream => self.flush_page(true),
        }
    }

    /// Returns the underlying writer.
    ///
    /// Nothing is flushed here beyond the pages already written: finish the
    /// stream with [`PacketWriteEndInfo::EndStream`], then flush the returned
    /// writer as the caller requires.
    #[must_use]
    pub fn into_inner(self) -> W {
        self.writer
    }

    /// Body bytes laced into the open page but not yet written (0 when no
    /// page is open). Lets a caller keep its own paging heuristics in sync
    /// with the automatic flushes [`write_packet`](Self::write_packet)
    /// performs when a page fills up.
    #[must_use]
    pub fn pending_body_bytes(&self) -> usize {
        self.body.len()
    }

    /// Segments laced into the open page (0 when no page is open). Unlike
    /// [`pending_body_bytes`](Self::pending_body_bytes) this is non-zero for
    /// an open page that only holds a zero-length tail segment.
    #[must_use]
    pub fn pending_segments(&self) -> usize {
        self.segments.len()
    }

    /// Emits the open page, if any, and resets its state.
    fn flush_page(&mut self, eos: bool) -> io::Result<()> {
        if self.segments.is_empty() {
            return Ok(());
        }
        let pages = self.streams.entry(self.serial).or_default();
        let mut flags = 0_u8;
        if self.continued {
            flags |= FLAG_CONTINUED;
        }
        let bos = !pages.bos_written;
        if bos {
            flags |= FLAG_BOS;
        }
        if eos {
            flags |= FLAG_EOS;
        }
        let sequence = pages.next_sequence;
        let granule = self.granule.unwrap_or(u64::MAX);

        let mut header = [0_u8; HEADER_BYTES];
        header[..MAGIC.len()].copy_from_slice(&MAGIC);
        header[4] = VERSION;
        header[5] = flags;
        header[6..14].copy_from_slice(&granule.to_le_bytes());
        header[14..18].copy_from_slice(&self.serial.to_le_bytes());
        header[18..22].copy_from_slice(&sequence.to_le_bytes());
        // The CRC field stays zero while the checksum is computed over the page.
        header[26] = u8::try_from(self.segments.len()).unwrap_or(u8::MAX);

        let mut checksum = crc::update(0, &header);
        checksum = crc::update(checksum, &self.segments);
        checksum = crc::update(checksum, &self.body);
        header[22..26].copy_from_slice(&checksum.to_le_bytes());

        // A write may have emitted part of the page, so the output can no
        // longer be trusted: mark the writer unusable before returning.
        if let Err(error) = self.writer.write_all(&header) {
            self.failed = true;
            return Err(error);
        }
        if let Err(error) = self.writer.write_all(&self.segments) {
            self.failed = true;
            return Err(error);
        }
        if let Err(error) = self.writer.write_all(&self.body) {
            self.failed = true;
            return Err(error);
        }

        // Commit the stream state only once the page reached the writer, so a
        // failed write cannot skip a sequence number or lose the BOS flag.
        let pages = self.streams.entry(self.serial).or_default();
        pages.bos_written |= bos;
        pages.next_sequence = sequence.wrapping_add(1);
        pages.eos_written |= eos;

        // A page whose last segment is 255 ends inside a packet, so the next
        // page for this stream must carry the continuation flag.
        self.continued = self.segments.last() == Some(&255);
        self.segments.clear();
        self.body.clear();
        self.granule = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::ops::Range;

    use super::{PacketWriteEndInfo, PacketWriter};
    use crate::{FLAG_BOS, FLAG_CONTINUED, FLAG_EOS, HEADER_BYTES, crc, reading::PacketReader};

    fn encode(
        write: impl FnOnce(&mut PacketWriter<Vec<u8>>) -> io::Result<()>,
    ) -> io::Result<Vec<u8>> {
        let mut writer = PacketWriter::new(Vec::new());
        write(&mut writer)?;
        Ok(writer.into_inner())
    }

    fn page_ranges(bytes: &[u8]) -> Vec<Range<usize>> {
        let mut ranges = Vec::new();
        let mut start = 0_usize;
        while start + HEADER_BYTES <= bytes.len() {
            let count = usize::from(bytes[start + HEADER_BYTES - 1]);
            let table_end = start + HEADER_BYTES + count;
            if table_end > bytes.len() {
                break;
            }
            let body_len: usize = bytes[start + HEADER_BYTES..table_end]
                .iter()
                .map(|&lace| usize::from(lace))
                .sum();
            let end = table_end + body_len;
            if end > bytes.len() {
                break;
            }
            ranges.push(start..end);
            start = end;
        }
        ranges
    }

    fn u32_at(bytes: &[u8], offset: usize) -> u32 {
        bytes
            .get(offset..offset + 4)
            .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
            .map_or(0, u32::from_le_bytes)
    }

    fn u64_at(bytes: &[u8], offset: usize) -> u64 {
        bytes
            .get(offset..offset + 8)
            .and_then(|slice| <[u8; 8]>::try_from(slice).ok())
            .map_or(0, u64::from_le_bytes)
    }

    /// Recomputes the page CRC after zeroing the stored field.
    fn page_crc(page: &[u8]) -> u32 {
        let mut copy = page.to_vec();
        if copy.len() >= 26 {
            copy[22..26].fill(0);
        }
        crc::checksum(&copy)
    }

    #[test]
    fn ogg_empty_packet_is_one_zero_segment() -> io::Result<()> {
        let bytes = encode(|writer| writer.write_packet(&[], 9, PacketWriteEndInfo::EndPage, 0))?;
        assert_eq!(&bytes[..4], b"OggS");
        assert_eq!(bytes[4], 0, "version");
        assert_eq!(bytes[5], FLAG_BOS);
        assert_eq!(u64_at(&bytes, 6), 0, "granule");
        assert_eq!(u32_at(&bytes, 14), 9, "serial");
        assert_eq!(u32_at(&bytes, 18), 0, "sequence");
        assert_eq!(u32_at(&bytes, 22), page_crc(&bytes), "CRC");
        assert_eq!(bytes[26], 1, "segment count");
        assert_eq!(bytes[27], 0, "empty packet lacing");
        assert_eq!(bytes.len(), 28);
        Ok(())
    }

    #[test]
    fn ogg_laces_255_and_510_byte_packets() -> io::Result<()> {
        let bytes = encode(|writer| {
            writer.write_packet(&[1; 255], 1, PacketWriteEndInfo::NormalPacket, 10)?;
            writer.write_packet(&[2; 510], 1, PacketWriteEndInfo::EndPage, 20)
        })?;
        let ranges = page_ranges(&bytes);
        assert_eq!(ranges.len(), 1, "both packets fit one page");
        assert_eq!(bytes[26], 5);
        assert_eq!(&bytes[27..32], &[255, 0, 255, 255, 0]);
        assert_eq!(
            u64_at(&bytes, 6),
            20,
            "granule of the last completed packet"
        );
        Ok(())
    }

    #[test]
    fn ogg_spans_pages_with_continuation_and_minus_one_granule() -> io::Result<()> {
        let data = vec![0xAB_u8; 70_000];
        let bytes =
            encode(|writer| writer.write_packet(&data, 3, PacketWriteEndInfo::EndStream, 4242))?;
        let ranges = page_ranges(&bytes);
        assert_eq!(ranges.len(), 2);
        let first = &bytes[ranges[0].clone()];
        let second = &bytes[ranges[1].clone()];

        assert_eq!(first[5], FLAG_BOS, "BOS, no continuation on the first page");
        assert_eq!(u64_at(first, 6), u64::MAX, "page ends mid-packet");
        assert_eq!(first[26], 255);
        assert!(
            first[27..27 + 255].iter().all(|&lace| lace == 255),
            "a full page of a long packet is all 255 laces"
        );

        assert_eq!(second[5], FLAG_CONTINUED | FLAG_EOS);
        assert_eq!(u64_at(second, 6), 4242);
        let segments: usize = second[27..27 + usize::from(second[26])]
            .iter()
            .map(|&lace| usize::from(lace))
            .sum();
        assert_eq!(segments + 255 * 255, data.len());
        assert_eq!(second[second.len() - 1], 0xAB);
        Ok(())
    }

    #[test]
    fn ogg_starts_a_new_page_after_255_segments() -> io::Result<()> {
        let bytes = encode(|writer| {
            for index in 0..300_u64 {
                writer.write_packet(&[7], 1, PacketWriteEndInfo::NormalPacket, index)?;
            }
            writer.write_packet(&[7], 1, PacketWriteEndInfo::EndPage, 300)
        })?;
        let ranges = page_ranges(&bytes);
        assert_eq!(ranges.len(), 2);
        assert_eq!(bytes[ranges[0].clone()][26], 255);
        assert_eq!(bytes[ranges[1].clone()][26], 46);
        assert_eq!(
            bytes[ranges[1].clone()][5] & FLAG_CONTINUED,
            0,
            "first page ended at a packet boundary"
        );
        assert_eq!(
            u64_at(&bytes[ranges[0].clone()], 6),
            254,
            "granule of the last packet completed on page one"
        );
        assert_eq!(u64_at(&bytes[ranges[1].clone()], 6), 300);
        Ok(())
    }

    #[test]
    fn ogg_flags_bos_and_eos_once_per_stream() -> io::Result<()> {
        let bytes = encode(|writer| {
            for packet in 0..3_u32 {
                writer.write_packet(
                    &[1, 2, 3],
                    5,
                    PacketWriteEndInfo::EndPage,
                    u64::from(packet),
                )?;
            }
            writer.write_packet(&[4], 6, PacketWriteEndInfo::EndStream, 0)
        })?;
        let ranges = page_ranges(&bytes);
        assert_eq!(ranges.len(), 4);
        let flags: Vec<u8> = ranges.iter().map(|range| bytes[range.clone()][5]).collect();
        assert_eq!(flags, vec![FLAG_BOS, 0, 0, FLAG_BOS | FLAG_EOS]);
        let sequences: Vec<u32> = ranges
            .iter()
            .map(|range| u32_at(&bytes[range.clone()], 18))
            .collect();
        assert_eq!(sequences, vec![0, 1, 2, 0], "sequence is per stream serial");
        Ok(())
    }

    #[test]
    fn ogg_rejects_interleaving_mid_packet() -> io::Result<()> {
        // No public sequence leaves a page ending mid-packet (the tail lace
        // always follows a split), so stage that state directly.
        let mut writer = PacketWriter::new(Vec::new());
        writer.write_packet(&[1], 1, PacketWriteEndInfo::NormalPacket, 0)?;
        writer.segments.push(255);
        assert!(matches!(
            writer.write_packet(&[2], 2, PacketWriteEndInfo::EndPage, 0),
            Err(error) if error.kind() == io::ErrorKind::InvalidInput
        ));
        Ok(())
    }

    #[test]
    fn ogg_rejects_writes_after_end_of_stream() -> io::Result<()> {
        let mut writer = PacketWriter::new(Vec::new());
        writer.write_packet(&[1], 1, PacketWriteEndInfo::EndStream, 0)?;
        assert!(matches!(
            writer.write_packet(&[2], 1, PacketWriteEndInfo::EndPage, 0),
            Err(error) if error.kind() == io::ErrorKind::InvalidInput
        ));
        Ok(())
    }

    #[test]
    fn ogg_rejects_writes_after_a_failed_page() {
        /// Accepts `accept` bytes, then fails every write.
        struct Flaky {
            bytes: Vec<u8>,
            accept: usize,
        }
        impl io::Write for Flaky {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                if self.accept == 0 {
                    return Err(io::Error::other("disk full"));
                }
                let take = data.len().min(self.accept);
                self.bytes.extend_from_slice(&data[..take]);
                self.accept -= take;
                Ok(take)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        // The header fits, the segment table write fails: part of the page is
        // already in the sink.
        let mut writer = PacketWriter::new(Flaky {
            bytes: Vec::new(),
            accept: HEADER_BYTES,
        });
        assert!(
            writer
                .write_packet(&[1], 1, PacketWriteEndInfo::EndPage, 0)
                .is_err()
        );
        assert_eq!(writer.writer.bytes.len(), HEADER_BYTES, "header written");
        // The writer must refuse further packets and write nothing more.
        writer.writer.accept = usize::MAX;
        assert!(matches!(
            writer.write_packet(&[2], 1, PacketWriteEndInfo::EndPage, 0),
            Err(error) if error.kind() == io::ErrorKind::InvalidInput
        ));
        assert_eq!(writer.writer.bytes.len(), HEADER_BYTES, "no more output");
    }

    #[test]
    fn ogg_roundtrips_packets_through_the_reader() -> io::Result<()> {
        let long = vec![0x5A_u8; 70_000];
        let bytes = encode(|writer| {
            writer.write_packet(b"identification", 11, PacketWriteEndInfo::EndPage, 0)?;
            writer.write_packet(&[], 11, PacketWriteEndInfo::NormalPacket, 0)?;
            writer.write_packet(&[0xFF; 300], 11, PacketWriteEndInfo::NormalPacket, 7)?;
            writer.write_packet(&long, 11, PacketWriteEndInfo::EndStream, 9000)
        })?;
        let mut reader = PacketReader::new(bytes.as_slice());
        let mut packets = Vec::new();
        while let Some(packet) = reader.read_packet()? {
            packets.push(packet);
        }
        assert_eq!(packets.len(), 4);
        assert_eq!(packets[0].data.as_slice(), b"identification");
        assert!(packets[0].first_in_stream());
        assert_eq!(packets[1].data.as_slice(), b"");
        assert_eq!(packets[2].data.len(), 300);
        assert_eq!(packets[3].data, long);
        assert_eq!(packets[3].absgp_page(), 9000);
        assert!(packets[3].last_in_stream());
        Ok(())
    }

    #[test]
    fn ogg_propagates_the_page_granule_to_every_completed_packet() -> io::Result<()> {
        let bytes = encode(|writer| {
            writer.write_packet(&[1], 1, PacketWriteEndInfo::NormalPacket, 100)?;
            writer.write_packet(&[2], 1, PacketWriteEndInfo::EndPage, 200)
        })?;
        let mut reader = PacketReader::new(bytes.as_slice());
        let first = reader.read_packet()?.map(|packet| packet.absgp_page());
        let second = reader.read_packet()?.map(|packet| packet.absgp_page());
        assert_eq!(first, Some(200));
        assert_eq!(second, Some(200));
        Ok(())
    }
}
