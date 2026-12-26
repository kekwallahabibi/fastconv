//! RFC 7845 Ogg Opus reader and writer layered on `fc-ogg`.

use std::io::{self, Read, Write};

use fc_ogg::reading::PacketReader;
use fc_ogg::{PacketWriteEndInfo, PacketWriter, StreamRead};

use crate::{Error, MAX_PACKET_BYTES, OpusHead, OpusTags, Result, packet};

/// Default target body size in bytes before flushing an Ogg Opus audio page.
const DEFAULT_PAGE_TARGET_BYTES: usize = 4096;

/// One Opus packet read from an Ogg bitstream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OggPacket {
    /// Raw Opus packet bytes.
    pub data: Vec<u8>,
    /// Granule position (in 48 kHz samples) of the page on which this packet completed.
    pub page_granule: i64,
    /// Whether this packet ends its Ogg page.
    pub last_in_page: bool,
    /// Whether this packet ends the logical Ogg Opus stream (EOS).
    pub last_in_stream: bool,
}

/// Reader for an RFC 7845 Ogg Opus logical stream.
pub struct OggOpusReader<R: Read> {
    inner: PacketReader<R>,
    head: OpusHead,
    tags: OpusTags,
    serial: u32,
    eos: bool,
    failed: bool,
}

impl<R: Read> OggOpusReader<R> {
    /// Opens an Ogg Opus stream, validating its `OpusHead` and `OpusTags` headers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] on underlying read errors or [`Error::InvalidData`] /
    /// [`Error::InvalidPacket`] if the headers are missing or malformed.
    pub fn new(reader: R) -> Result<Self> {
        let mut inner = PacketReader::new(reader);
        let first = inner
            .read_packet()
            .map_err(Error::Io)?
            .ok_or(Error::InvalidData("missing OpusHead identification header"))?;
        if !first.first_in_stream() {
            return Err(Error::InvalidData("OpusHead packet must be BOS"));
        }
        if first.last_in_stream() {
            return Err(Error::InvalidData("OpusHead packet must not be EOS"));
        }
        let head = OpusHead::parse(&first.data)?;
        let serial = first.stream_serial();

        let second = loop {
            let pkt = inner
                .read_packet()
                .map_err(Error::Io)?
                .ok_or(Error::InvalidData("missing OpusTags comment header"))?;
            if pkt.stream_serial() == serial {
                break pkt;
            }
        };
        if second.first_in_stream() {
            return Err(Error::InvalidData(
                "OpusTags must not start a new BOS stream",
            ));
        }
        if !second.last_in_page() {
            return Err(Error::InvalidData("OpusTags must finish its page"));
        }
        let tags = OpusTags::parse(&second.data)?;

        Ok(Self {
            inner,
            head,
            tags,
            serial,
            eos: second.last_in_stream(),
            failed: false,
        })
    }

    /// Parsed `OpusHead` identification header.
    #[must_use]
    pub const fn head(&self) -> &OpusHead {
        &self.head
    }

    /// Parsed `OpusTags` comment header.
    #[must_use]
    pub const fn tags(&self) -> &OpusTags {
        &self.tags
    }

    /// Logical bitstream serial number of the Opus stream.
    #[must_use]
    pub const fn serial(&self) -> u32 {
        self.serial
    }

    /// Returns an iterator over the stream's audio packets, stopping at EOS.
    pub const fn packets(&mut self) -> Packets<'_, R> {
        Packets { reader: self }
    }

    fn next_packet(&mut self) -> Result<Option<OggPacket>> {
        if self.eos || self.failed {
            return Ok(None);
        }
        loop {
            let pkt = match self.inner.read_stream_packet(self.serial) {
                Ok(StreamRead::Packet(pkt)) => pkt,
                Ok(StreamRead::EndOfStream) => {
                    self.eos = true;
                    return Ok(None);
                }
                Ok(StreamRead::UnexpectedEof) => {
                    // EOF before any EOS page is a truncated stream, not a
                    // successful shorter decode (R-CODEC-05).
                    self.failed = true;
                    return Err(Error::InvalidData("Ogg Opus stream ended before EOS"));
                }
                Err(err) => {
                    self.failed = true;
                    return Err(Error::Io(err));
                }
            };
            let last_in_stream = pkt.last_in_stream();
            if last_in_stream {
                self.eos = true;
            }
            // Muxers emit a zero-length segment on a bare EOS page; forwarding
            // it would fail packet parsing downstream. Skip it (EOS above is
            // still honored).
            if pkt.data.is_empty() {
                if last_in_stream {
                    return Ok(None);
                }
                continue;
            }
            return Ok(Some(OggPacket {
                page_granule: pkt.absgp_page().cast_signed(),
                last_in_page: pkt.last_in_page(),
                last_in_stream,
                data: pkt.data,
            }));
        }
    }
}

/// Iterator over audio packets yielded by [`OggOpusReader::packets`].
pub struct Packets<'a, R: Read> {
    reader: &'a mut OggOpusReader<R>,
}

impl<R: Read> Iterator for Packets<'_, R> {
    type Item = Result<OggPacket>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.reader.eos || self.reader.failed {
            return None;
        }
        match self.reader.next_packet() {
            Ok(Some(pkt)) => Some(Ok(pkt)),
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        }
    }
}

/// Writer for an RFC 7845 Ogg Opus logical stream.
///
/// Poisons itself on any write error so subsequent calls never replay bytes or
/// emit bogus EOS pages (`R-CODEC-03`).
pub struct OggOpusWriter<W: Write> {
    writer: PacketWriter<W>,
    serial: u32,
    page_target: usize,
    granule: i64,
    pending: Option<(Vec<u8>, u64)>,
    finished: bool,
    broken: bool,
}

impl<W: Write> OggOpusWriter<W> {
    /// Creates a new Ogg Opus writer with default tags and serial `0`.
    ///
    /// # Errors
    ///
    /// Propagates any error while emitting the `OpusHead` or `OpusTags` pages.
    pub fn new(writer: W, head: OpusHead) -> Result<Self> {
        Self::with_serial(writer, head, OpusTags::new(), 0)
    }

    /// Creates a new Ogg Opus writer with explicit `tags` and `serial`.
    ///
    /// # Errors
    ///
    /// Propagates any error while emitting the `OpusHead` or `OpusTags` pages.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "matches opus-pure OggOpusWriter::with_serial public API signature"
    )]
    pub fn with_serial(writer: W, head: OpusHead, tags: OpusTags, serial: u32) -> Result<Self> {
        let mut pw = PacketWriter::new(writer);
        let head_bytes = head.to_bytes();
        let tags_bytes = tags.to_bytes();
        pw.write_packet(&head_bytes, serial, PacketWriteEndInfo::EndPage, 0)
            .map_err(Error::Io)?;
        pw.write_packet(&tags_bytes, serial, PacketWriteEndInfo::EndPage, 0)
            .map_err(Error::Io)?;
        Ok(Self {
            writer: pw,
            serial,
            page_target: DEFAULT_PAGE_TARGET_BYTES,
            granule: 0,
            pending: None,
            finished: false,
            broken: false,
        })
    }

    /// Sets the target page body byte threshold for flushing audio pages.
    pub fn set_page_target(&mut self, target: usize) {
        self.page_target = target.max(1);
    }

    /// Cumulative granule position (48 kHz samples) including buffered audio.
    #[must_use]
    pub const fn granule(&self) -> i64 {
        self.granule
    }

    fn flush_pending(&mut self, end_stream: bool, next_len: usize) -> Result<()> {
        let Some((bytes, g)) = self.pending.take() else {
            return Ok(());
        };
        let end = if end_stream {
            PacketWriteEndInfo::EndStream
        } else {
            let pending_bytes = self.writer.pending_body_bytes();
            let projected = pending_bytes.saturating_add(bytes.len());
            if projected >= self.page_target
                || self.page_target <= 1
                || pending_bytes
                    .saturating_add(bytes.len())
                    .saturating_add(next_len)
                    > self.page_target
                    && projected > 0
            {
                PacketWriteEndInfo::EndPage
            } else {
                PacketWriteEndInfo::NormalPacket
            }
        };
        if let Err(err) = self.writer.write_packet(&bytes, self.serial, end, g) {
            self.broken = true;
            return Err(Error::Io(err));
        }
        Ok(())
    }

    /// Writes one Opus packet, deriving its duration in 48 kHz samples from TOC.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if the packet header is invalid,
    /// [`Error::EncodeFailed`] if the writer is poisoned/finished, or
    /// [`Error::Io`] on sink failure.
    pub fn write_packet(&mut self, data: &[u8]) -> Result<()> {
        let dur_usize = packet::samples_48k(data)?;
        let dur = u32::try_from(dur_usize)
            .map_err(|_| Error::InvalidPacket("Opus packet duration exceeds u32"))?;
        self.write_packet_with_duration(data, dur)
    }

    /// Writes one Opus packet with an explicit granule increment (used for the final packet).
    ///
    /// # Errors
    ///
    /// Returns [`Error::EncodeFailed`] if the writer is poisoned/finished,
    /// [`Error::InvalidArgument`] on granule overflow, or [`Error::Io`] on sink failure.
    pub fn write_packet_with_duration(&mut self, data: &[u8], duration: u32) -> Result<()> {
        if self.broken {
            return Err(Error::EncodeFailed(
                "Ogg Opus writer is poisoned after a prior write error",
            ));
        }
        if self.finished {
            return Err(Error::EncodeFailed("Ogg Opus writer is already finished"));
        }
        if data.is_empty() || data.len() > MAX_PACKET_BYTES {
            return Err(Error::InvalidArgument("Opus packet length out of range"));
        }
        let next_granule = self
            .granule
            .checked_add(i64::from(duration))
            .ok_or(Error::InvalidArgument("Ogg Opus granule position overflow"))?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(data.len())
            .map_err(|_| Error::EncodeFailed("failed to buffer Ogg Opus packet"))?;
        owned.extend_from_slice(data);

        self.flush_pending(false, owned.len())?;
        self.granule = next_granule;
        self.pending = Some((owned, next_granule.cast_unsigned()));
        Ok(())
    }

    /// Flushes the final packet with the EOS flag and returns the inner writer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EncodeFailed`] if the writer is poisoned, or if no audio
    /// packet was written; propagates any [`Error::Io`] from the sink.
    pub fn finish(mut self) -> Result<W> {
        if self.broken {
            return Err(Error::EncodeFailed(
                "Ogg Opus writer is poisoned after a prior write error",
            ));
        }
        if self.pending.is_none() {
            self.broken = true;
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot finalize Ogg Opus stream without audio packets",
            )));
        }
        self.flush_pending(true, 0)?;
        self.finished = true;
        let mut writer = self.writer.into_inner();
        writer.flush().map_err(Error::Io)?;
        Ok(writer)
    }
}
