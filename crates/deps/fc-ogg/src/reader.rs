//! Ogg page parsing and packet assembly.
//!
//! The reader scans byte by byte for the capture pattern, keeping a small
//! pushback buffer so the tail of a failed match is examined again instead of
//! being lost. Each complete page is CRC-checked, then its lacing table is
//! walked to complete packets; a packet whose last segment is 255 stays
//! pending across the following pages.

use std::collections::{HashMap, VecDeque};
use std::io::{self, ErrorKind, Read};

use crate::{
    FLAG_BOS, FLAG_CONTINUED, FLAG_EOS, HEADER_BYTES, MAGIC, MAX_PACKET_BYTES, MAX_SEGMENTS,
    VERSION, crc,
};

/// Read buffer in front of the caller's reader, so a byte scan is still IO
/// efficient even over an unbuffered `File`.
const READ_CHUNK: usize = 8 * 1024;

/// Upper bound on logical streams open at once. Interleaved streams are
/// demultiplexed, but an untrusted input must not grow one state entry per
/// claimed serial without limit.
const MAX_STREAMS: usize = 64;

fn invalid(reason: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, reason)
}

/// One Ogg packet, assembled from one or more pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// Packet payload bytes.
    pub data: Vec<u8>,
    first_in_stream: bool,
    last_in_page: bool,
    last_in_stream: bool,
    absgp_page: u64,
    stream_serial: u32,
}

impl Packet {
    /// Whether this is the first packet of the stream's first page.
    #[must_use]
    pub fn first_in_stream(&self) -> bool {
        self.first_in_stream
    }

    /// Whether this packet ends exactly at the end of its page.
    #[must_use]
    pub fn last_in_page(&self) -> bool {
        self.last_in_page
    }

    /// Whether this packet ends the logical bitstream (EOS page, last packet).
    #[must_use]
    pub fn last_in_stream(&self) -> bool {
        self.last_in_stream
    }

    /// Granule position of the page on which this packet completed.
    #[must_use]
    pub fn absgp_page(&self) -> u64 {
        self.absgp_page
    }

    /// Serial of the logical bitstream this packet belongs to.
    #[must_use]
    pub fn stream_serial(&self) -> u32 {
        self.stream_serial
    }
}

/// Buffered byte source with a small pushback buffer.
struct ByteInput<R> {
    reader: R,
    buffer: [u8; READ_CHUNK],
    start: usize,
    end: usize,
    pushback: VecDeque<u8>,
}

impl<R: Read> ByteInput<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            buffer: [0; READ_CHUNK],
            start: 0,
            end: 0,
            pushback: VecDeque::new(),
        }
    }

    /// Next byte, or `None` at end of input.
    fn read_byte(&mut self) -> io::Result<Option<u8>> {
        if let Some(byte) = self.pushback.pop_front() {
            return Ok(Some(byte));
        }
        if self.start == self.end {
            self.end = read_chunk(&mut self.reader, &mut self.buffer)?;
            self.start = 0;
            if self.end == 0 {
                return Ok(None);
            }
        }
        let byte = self.buffer[self.start];
        self.start += 1;
        Ok(Some(byte))
    }

    /// Pushes bytes back so they are read again, in order, before new input.
    fn unread(&mut self, bytes: &[u8]) {
        for &byte in bytes.iter().rev() {
            self.pushback.push_front(byte);
        }
    }

    /// Fills `out` completely. Returns `false` if the input ended first.
    fn read_exact(&mut self, out: &mut [u8]) -> io::Result<bool> {
        let mut filled = 0_usize;
        while filled < out.len() {
            while filled < out.len() {
                let Some(byte) = self.pushback.pop_front() else {
                    break;
                };
                out[filled] = byte;
                filled += 1;
            }
            if filled == out.len() {
                return Ok(true);
            }
            if self.start == self.end {
                self.end = read_chunk(&mut self.reader, &mut self.buffer)?;
                self.start = 0;
                if self.end == 0 {
                    return Ok(false);
                }
            }
            let take = (self.end - self.start).min(out.len() - filled);
            out[filled..filled + take].copy_from_slice(&self.buffer[self.start..self.start + take]);
            self.start += take;
            filled += take;
        }
        Ok(true)
    }

    /// Scans forward to the capture pattern.
    ///
    /// Garbage is skipped. Returns `false` on end of input before a full
    /// pattern. A trailing prefix of the pattern that sits right after a page
    /// boundary is a page cut short and yields `InvalidData`; the same prefix
    /// at the end of skipped trailing garbage is treated as a clean end. The
    /// window advances one byte at a time; on a mismatch the three look-ahead
    /// bytes go back to the pushback buffer so a pattern overlapping the failed
    /// match is still found.
    fn scan_for_magic(&mut self) -> io::Result<bool> {
        let mut window = [0_u8; MAGIC.len()];
        let mut filled = 0_usize;
        let mut skipped = 0_usize;
        loop {
            while filled < window.len() {
                let Some(byte) = self.read_byte()? else {
                    let tail = &window[..filled];
                    let matched = (1..=tail.len().min(MAGIC.len()))
                        .rev()
                        .find(|&len| tail[tail.len() - len..] == MAGIC[..len])
                        .unwrap_or(0);
                    let at_boundary = skipped == 0 && matched == tail.len();
                    return if matched > 0 && at_boundary {
                        Err(invalid("truncated Ogg capture pattern"))
                    } else {
                        Ok(false)
                    };
                };
                window[filled] = byte;
                filled += 1;
            }
            if window == MAGIC {
                return Ok(true);
            }
            self.unread(&window[1..]);
            skipped += 1;
            filled = 0;
        }
    }
}

fn read_chunk<R: Read>(reader: &mut R, buffer: &mut [u8]) -> io::Result<usize> {
    loop {
        match reader.read(buffer) {
            Ok(count) => return Ok(count),
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// One parsed page, used while appending its packets.
struct Page {
    header_type: u8,
    granule: u64,
    serial: u32,
    segments: Vec<u8>,
    body: Vec<u8>,
}

/// Reassembly state of one logical bitstream. RFC 3533 interleaves the pages
/// of several logical streams, so continuation and lifecycle state is per
/// serial rather than global.
#[derive(Default)]
struct StreamState {
    /// Bytes of the packet currently being assembled on this stream.
    pending: Vec<u8>,
    /// Whether the pending packet started on a BOS page.
    first_in_stream: bool,
    /// Whether a packet is currently being assembled.
    assembling: bool,
    /// Whether the stream's first (BOS) page has been seen.
    seen_bos: bool,
    /// Sequence number expected on the stream's next page.
    next_sequence: Option<u32>,
}

/// Result of reading one packet for a selected logical bitstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamRead {
    /// Next packet belonging to the selected stream.
    Packet(Packet),
    /// The selected stream closed with an EOS page (including zero-segment EOS).
    EndOfStream,
    /// Physical EOF was reached before any EOS page for the selected stream.
    UnexpectedEof,
}

/// Streaming Ogg packet reader over any [`Read`] source.
pub struct PacketReader<R: Read> {
    input: ByteInput<R>,
    /// Packets completed by the pages read so far, in stream order.
    queue: VecDeque<Packet>,
    /// Per-serial reassembly state, dropped when a stream ends.
    streams: HashMap<u32, StreamState>,
    /// Serial closed by the most recently parsed EOS page, if any.
    last_page_eos_serial: Option<u32>,
    /// Bytes held across every pending packet buffer.
    pending_total: usize,
}

impl<R: Read> PacketReader<R> {
    /// Creates a reader over `reader`.
    pub fn new(reader: R) -> Self {
        Self {
            input: ByteInput::new(reader),
            queue: VecDeque::new(),
            streams: HashMap::new(),
            last_page_eos_serial: None,
            pending_total: 0,
        }
    }

    /// Reads the next packet belonging to `serial`, stopping immediately on a
    /// zero-segment EOS page for `serial` without scanning past it.
    ///
    /// # Errors
    ///
    /// Propagates the same page-validation and IO errors as [`Self::read_packet`].
    pub fn read_stream_packet(&mut self, serial: u32) -> io::Result<StreamRead> {
        loop {
            while let Some(packet) = self.queue.pop_front() {
                if packet.stream_serial() == serial {
                    return Ok(StreamRead::Packet(packet));
                }
            }
            if !self.read_page()? {
                if self.streams.values().any(|stream| stream.assembling) {
                    return Err(invalid("Ogg stream ended in the middle of a packet"));
                }
                return Ok(StreamRead::UnexpectedEof);
            }
            if self.last_page_eos_serial == Some(serial) && self.queue.is_empty() {
                return Ok(StreamRead::EndOfStream);
            }
        }
    }

    /// Returns the next packet, or `None` at a clean end between pages.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] for a malformed page, a CRC
    /// mismatch, a page outside the stream structure, a truncated page or a
    /// packet that grows past [`MAX_PACKET_BYTES`], and propagates IO errors
    /// from the reader.
    pub fn read_packet(&mut self) -> io::Result<Option<Packet>> {
        loop {
            if let Some(packet) = self.queue.pop_front() {
                return Ok(Some(packet));
            }
            if !self.read_page()? {
                if self.streams.values().any(|stream| stream.assembling) {
                    return Err(invalid("Ogg stream ended in the middle of a packet"));
                }
                return Ok(None);
            }
        }
    }

    /// Reads and validates one page, queuing the packets it completes.
    /// Returns `false` if the input ended before the next capture pattern.
    fn read_page(&mut self) -> io::Result<bool> {
        self.last_page_eos_serial = None;
        if !self.input.scan_for_magic()? {
            return Ok(false);
        }
        // Fixed header after the capture pattern: version, flags, granule,
        // serial, sequence, CRC, segment count.
        let mut header = [0_u8; HEADER_BYTES - MAGIC.len()];
        if !self.input.read_exact(&mut header)? {
            return Err(invalid("truncated Ogg page header"));
        }
        if header[0] != VERSION {
            return Err(invalid("unsupported Ogg version"));
        }
        let header_type = header[1];
        let granule = u64::from_le_bytes(page_field(&header[2..10])?);
        let serial = u32::from_le_bytes(page_field(&header[10..14])?);
        let sequence = u32::from_le_bytes(page_field(&header[14..18])?);
        let stored_crc = u32::from_le_bytes(page_field(&header[18..22])?);
        let segment_count = usize::from(header[22]);

        let mut segments = vec![0_u8; segment_count];
        if !self.input.read_exact(&mut segments)? {
            return Err(invalid("truncated Ogg segment table"));
        }
        // Lacing bounds the body: at most 255 segments of 255 bytes.
        let body_len = segments
            .iter()
            .try_fold(0_usize, |sum, &lace| sum.checked_add(usize::from(lace)))
            .ok_or_else(|| invalid("Ogg page body length overflow"))?;
        if body_len > MAX_SEGMENTS * MAX_SEGMENTS {
            return Err(invalid("Ogg page body exceeds the lacing bound"));
        }
        let mut body = vec![0_u8; body_len];
        if !self.input.read_exact(&mut body)? {
            return Err(invalid("truncated Ogg page body"));
        }

        // The CRC covers the whole page with the CRC field zeroed.
        let mut zeroed = header;
        zeroed[18..22].fill(0);
        let mut computed = crc::update(0, &MAGIC);
        computed = crc::update(computed, &zeroed);
        computed = crc::update(computed, &segments);
        computed = crc::update(computed, &body);
        if computed != stored_crc {
            return Err(invalid("Ogg page CRC mismatch"));
        }

        // Per-serial structure (RFC 3533 §4-6): BOS opens a stream, EOS closes
        // it, sequence numbers are consecutive, and the continuation flag must
        // agree with the pending packet of the same stream.
        let bos = header_type & FLAG_BOS != 0;
        let continued = header_type & FLAG_CONTINUED != 0;
        let eos = header_type & FLAG_EOS != 0;
        if !self.streams.contains_key(&serial) && self.streams.len() >= MAX_STREAMS {
            return Err(invalid("too many concurrent Ogg logical streams"));
        }
        {
            let state = self.streams.entry(serial).or_default();
            if bos {
                if state.seen_bos {
                    return Err(invalid("duplicate Ogg BOS page"));
                }
            } else if !state.seen_bos {
                return Err(invalid("Ogg stream does not start with a BOS page"));
            }
            if let Some(expected) = state.next_sequence
                && sequence != expected
            {
                return Err(invalid("Ogg page sequence number gap"));
            }
            if continued != state.assembling {
                return Err(invalid(if continued {
                    "Ogg page continues a packet that is not pending"
                } else {
                    "Ogg packet continuation is missing its flag"
                }));
            }
            // Reject an EOS page that leaves a packet unfinished before any of
            // its packets are queued, so a rejected page yields no packets.
            if eos && (segments.last() == Some(&255) || (segments.is_empty() && state.assembling)) {
                return Err(invalid("Ogg stream ends in the middle of a packet"));
            }
            state.next_sequence = Some(sequence.wrapping_add(1));
            state.seen_bos |= bos;
        }

        self.append_segments(&Page {
            header_type,
            granule,
            serial,
            segments,
            body,
        })?;

        if eos {
            // A finished stream frees its state; a later BOS page with the
            // same serial starts a chained link. Record the page's serial so
            // read_stream_packet can stop immediately on a zero-segment EOS.
            self.streams.remove(&serial);
            self.last_page_eos_serial = Some(serial);
        }
        Ok(true)
    }

    /// Walks a page's lacing table, appending body bytes to the pending packet
    /// of the page's stream and queuing every packet that completes.
    fn append_segments(&mut self, page: &Page) -> io::Result<()> {
        let mut offset = 0_usize;
        let state = self.streams.entry(page.serial).or_default();
        for (index, &lace) in page.segments.iter().enumerate() {
            if !state.assembling {
                state.assembling = true;
                state.first_in_stream = page.header_type & FLAG_BOS != 0 && index == 0;
            }
            let length = usize::from(lace);
            let total = checked_pending_total(self.pending_total, length)?;
            let end = offset
                .checked_add(length)
                .ok_or_else(|| invalid("Ogg page body offset overflow"))?;
            let chunk = page
                .body
                .get(offset..end)
                .ok_or_else(|| invalid("Ogg page lacing exceeds its body"))?;
            state.pending.try_reserve(length).map_err(|_| {
                io::Error::new(
                    ErrorKind::OutOfMemory,
                    "Ogg packet buffer allocation failed",
                )
            })?;
            state.pending.extend_from_slice(chunk);
            self.pending_total = total;
            offset = end;

            if lace < 255 {
                // Segment shorter than 255 completes the packet.
                let last_in_page = index + 1 == page.segments.len();
                let data = std::mem::take(&mut state.pending);
                self.pending_total -= data.len();
                self.queue.push_back(Packet {
                    data,
                    first_in_stream: state.first_in_stream,
                    last_in_page,
                    last_in_stream: last_in_page && page.header_type & FLAG_EOS != 0,
                    absgp_page: page.granule,
                    stream_serial: page.serial,
                });
                state.assembling = false;
            }
        }
        if offset != page.body.len() {
            return Err(invalid("Ogg page lacing does not match its body length"));
        }
        Ok(())
    }
}

/// Adds one segment to the in-flight packet bytes, enforcing the cap before any
/// buffer growth.
fn checked_pending_total(current: usize, segment: usize) -> io::Result<usize> {
    let total = current
        .checked_add(segment)
        .ok_or_else(|| invalid("Ogg packet length overflow"))?;
    if total > MAX_PACKET_BYTES {
        return Err(invalid(
            "Ogg in-flight packet data exceeds MAX_PACKET_BYTES",
        ));
    }
    Ok(total)
}

fn page_field<const N: usize>(bytes: &[u8]) -> io::Result<[u8; N]> {
    <[u8; N]>::try_from(bytes).map_err(|_| invalid("truncated Ogg page field"))
}

#[cfg(test)]
mod tests {
    use std::io::{self, Cursor};

    use super::{Packet, PacketReader, checked_pending_total};
    use crate::{FLAG_BOS, FLAG_CONTINUED, FLAG_EOS, MAX_PACKET_BYTES, crc};

    fn page(
        flags: u8,
        granule: u64,
        serial: u32,
        sequence: u32,
        segments: &[u8],
        body: &[u8],
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"OggS");
        bytes.push(0);
        bytes.push(flags);
        bytes.extend_from_slice(&granule.to_le_bytes());
        bytes.extend_from_slice(&serial.to_le_bytes());
        bytes.extend_from_slice(&sequence.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        bytes.push(u8::try_from(segments.len()).unwrap_or(0));
        bytes.extend_from_slice(segments);
        bytes.extend_from_slice(body);
        let checksum = crc::checksum(&bytes);
        bytes[22..26].copy_from_slice(&checksum.to_le_bytes());
        bytes
    }

    fn read_all(bytes: &[u8]) -> io::Result<Vec<Packet>> {
        let mut reader = PacketReader::new(Cursor::new(bytes));
        let mut packets = Vec::new();
        while let Some(packet) = reader.read_packet()? {
            packets.push(packet);
        }
        Ok(packets)
    }

    fn expect_invalid(bytes: &[u8]) {
        let mut reader = PacketReader::new(Cursor::new(bytes));
        // Drain complete packets: the malformed structure may follow an intact
        // page, so only the terminal result proves the rejection.
        let result = loop {
            match reader.read_packet() {
                Ok(Some(_)) => {}
                other => break other,
            }
        };
        assert!(matches!(
            result,
            Err(error) if error.kind() == io::ErrorKind::InvalidData
        ));
    }

    #[test]
    fn ogg_reads_packets_with_page_metadata() -> io::Result<()> {
        let bytes = page(FLAG_BOS, 0, 7, 0, &[3, 2], b"abcde");
        let packets = read_all(&bytes)?;
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data.as_slice(), b"abc");
        assert!(packets[0].first_in_stream());
        assert!(!packets[0].last_in_page());
        assert_eq!(packets[0].stream_serial(), 7);
        assert_eq!(packets[0].absgp_page(), 0);
        assert_eq!(packets[1].data.as_slice(), b"de");
        assert!(!packets[1].first_in_stream());
        assert!(packets[1].last_in_page());
        Ok(())
    }

    #[test]
    fn ogg_reads_an_empty_packet() -> io::Result<()> {
        let packets = read_all(&page(FLAG_BOS, 0, 1, 0, &[0], b""))?;
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.as_slice(), b"");
        assert!(packets[0].last_in_page());
        Ok(())
    }

    #[test]
    fn ogg_assembles_a_packet_across_continuation_pages() -> io::Result<()> {
        let mut bytes = page(FLAG_BOS, 0, 5, 0, &[255], &[0xAA; 255]);
        bytes.extend(page(
            FLAG_CONTINUED | FLAG_EOS,
            999,
            5,
            1,
            &[3, 1],
            &[0xBB, 0xCC, 0xDD, 0xEE],
        ));
        let packets = read_all(&bytes)?;
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data.len(), 258);
        assert_eq!(packets[0].data[0], 0xAA);
        assert_eq!(packets[0].data[255], 0xBB);
        assert!(packets[0].first_in_stream());
        assert!(!packets[0].last_in_page());
        assert!(!packets[0].last_in_stream());
        assert_eq!(
            packets[0].absgp_page(),
            999,
            "granule of the completing page"
        );
        assert_eq!(packets[1].data.as_slice(), &[0xEE]);
        assert!(!packets[1].first_in_stream());
        assert!(packets[1].last_in_page());
        assert!(packets[1].last_in_stream());
        Ok(())
    }

    #[test]
    fn ogg_propagates_a_page_granule_to_every_completed_packet() -> io::Result<()> {
        let packets = read_all(&page(FLAG_BOS, 1234, 1, 0, &[1, 1], b"ab"))?;
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].absgp_page(), 1234);
        assert_eq!(packets[1].absgp_page(), 1234);
        Ok(())
    }

    #[test]
    fn ogg_resyncs_after_a_garbage_prefix() -> io::Result<()> {
        let mut bytes = b"not an ogg page Og".to_vec();
        bytes.extend(page(FLAG_BOS, 0, 1, 0, &[1], b"x"));
        let packets = read_all(&bytes)?;
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.as_slice(), b"x");
        Ok(())
    }

    #[test]
    fn ogg_clean_eof_yields_none() -> io::Result<()> {
        for bytes in [Vec::new(), b"garbage without any page".to_vec()] {
            let mut reader = PacketReader::new(Cursor::new(bytes));
            assert!(reader.read_packet()?.is_none());
        }
        Ok(())
    }

    #[test]
    fn ogg_rejects_a_partial_capture_at_eof() {
        // A trailing prefix of the magic right after a page boundary is a page
        // cut short, not garbage.
        for bytes in [b"Ogg".to_vec(), b"Og".to_vec()] {
            expect_invalid(&bytes);
        }
        // The same prefix at the end of skipped trailing garbage is a clean
        // end, as `ogg` treated trailing metadata.
        for bytes in [b"garbage Og".to_vec(), b"tag bytes O".to_vec()] {
            let mut reader = PacketReader::new(Cursor::new(bytes));
            assert!(reader.read_packet().is_ok_and(|packet| packet.is_none()));
        }
    }

    #[test]
    fn ogg_rejects_a_corrupt_page_crc() {
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[1], b"x");
        bytes[28] ^= 0xFF;
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_rejects_a_truncated_page() {
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[4], b"abcd");
        bytes.truncate(bytes.len() - 1);
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_rejects_a_truncated_header() {
        expect_invalid(b"OggS\x00\x00");
    }

    #[test]
    fn ogg_rejects_a_nonzero_version() {
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[1], b"x");
        bytes[4] = 1;
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_rejects_a_continuation_for_an_unopened_stream() {
        // Serial 2 was never opened with a BOS page, so its continuation flag
        // has no pending packet to continue.
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[255], &[0; 255]);
        bytes.extend(page(FLAG_CONTINUED, 0, 2, 1, &[1], b"x"));
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_rejects_continuation_flag_mismatches() {
        // Continuation flag without a pending packet.
        expect_invalid(&page(FLAG_CONTINUED, 0, 1, 0, &[1], b"x"));
        // Pending packet without the continuation flag.
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[255], &[0; 255]);
        bytes.extend(page(0, 0, 1, 1, &[1], b"x"));
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_enforces_the_pending_cap_before_growth() {
        assert!(checked_pending_total(MAX_PACKET_BYTES - 1, 1).is_ok());
        assert!(checked_pending_total(MAX_PACKET_BYTES, 1).is_err());
        assert!(checked_pending_total(usize::MAX, 1).is_err());
    }

    #[test]
    fn ogg_demuxes_interleaved_streams() -> io::Result<()> {
        // Stream 1 has a packet spanning pages; stream 2 is interleaved between
        // them. RFC 3533 allows this, so 1's continuation must not be rejected
        // or corrupted by 2's pages.
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[255], &[0xAA; 255]);
        bytes.extend(page(FLAG_BOS, 0, 2, 0, &[1], b"b"));
        bytes.extend(page(FLAG_CONTINUED | FLAG_EOS, 42, 1, 1, &[1], b"a"));
        let packets = read_all(&bytes)?;
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data.as_slice(), b"b");
        assert_eq!(packets[0].stream_serial(), 2);
        assert_eq!(packets[1].data.len(), 256);
        assert_eq!(packets[1].data[255], b'a');
        assert_eq!(packets[1].stream_serial(), 1);
        assert_eq!(packets[1].absgp_page(), 42);
        assert!(packets[1].last_in_stream());
        Ok(())
    }

    #[test]
    fn ogg_rejects_a_page_sequence_gap() {
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[1], b"a");
        bytes.extend(page(0, 0, 1, 2, &[1], b"b"));
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_rejects_structural_flag_violations() {
        // The first page of a stream must carry BOS.
        expect_invalid(&page(0, 0, 1, 0, &[1], b"x"));
        // A second BOS page on an open stream is a duplicate.
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[1], b"x");
        bytes.extend(page(FLAG_BOS, 0, 1, 1, &[1], b"y"));
        expect_invalid(&bytes);
        // A page after EOS without a fresh BOS is not part of any stream.
        let mut bytes = page(FLAG_BOS | FLAG_EOS, 0, 1, 0, &[1], b"x");
        bytes.extend(page(0, 0, 1, 1, &[1], b"y"));
        expect_invalid(&bytes);
        // EOS may not land in the middle of a packet.
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[255], &[0; 255]);
        bytes.extend(page(FLAG_CONTINUED | FLAG_EOS, 0, 1, 1, &[255], &[0; 255]));
        expect_invalid(&bytes);
        // A zero-segment page must still agree with the pending packet.
        let mut bytes = page(FLAG_BOS, 0, 1, 0, &[1], b"x");
        bytes.extend(page(FLAG_CONTINUED, 0, 1, 1, &[], b""));
        expect_invalid(&bytes);
    }

    #[test]
    fn ogg_records_zero_segment_eos_page() -> io::Result<()> {
        let mut bytes = page(FLAG_BOS, 0, 9, 0, &[1], b"x");
        bytes.extend(page(FLAG_EOS, 480, 9, 1, &[], b""));
        // Trailing corrupt OggS page must never be scanned after serial 9 EOS.
        bytes.extend_from_slice(b"OggS\x00\x00bad-trailing-page");
        let mut reader = PacketReader::new(Cursor::new(bytes));
        assert!(matches!(
            reader.read_stream_packet(9)?,
            super::StreamRead::Packet(pkt) if pkt.data.as_slice() == b"x" && !pkt.last_in_stream()
        ));
        assert_eq!(
            reader.read_stream_packet(9)?,
            super::StreamRead::EndOfStream
        );
        Ok(())
    }

    #[test]
    fn ogg_stream_packet_reports_unexpected_eof_without_eos() -> io::Result<()> {
        let bytes = page(FLAG_BOS, 0, 9, 0, &[1], b"x");
        let mut reader = PacketReader::new(Cursor::new(bytes));
        assert!(matches!(
            reader.read_stream_packet(9)?,
            super::StreamRead::Packet(pkt) if pkt.data.as_slice() == b"x"
        ));
        assert_eq!(
            reader.read_stream_packet(9)?,
            super::StreamRead::UnexpectedEof
        );
        Ok(())
    }
}
