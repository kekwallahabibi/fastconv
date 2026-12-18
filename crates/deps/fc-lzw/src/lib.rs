//! Dependency-free LZW compression and decompression for GIF and TIFF streams.
//!
//! The crate implements the two closely related LZW dialects from scratch:
//!
//! - [`Flavor::Gif`] follows `GIF89a` Appendix F: codes are packed
//!   least-significant-bit first, the root dictionary holds `1 << min_code_size`
//!   single-symbol entries, and the code width grows when the next free code
//!   reaches `1 << width`.
//! - [`Flavor::Tiff`] follows TIFF 6.0 section 13: codes are packed
//!   most-significant-bit first and the width grows one code early (the
//!   historic TIFF "early change" rule, at `(1 << width) - 1`).
//!
//! Both dialects share the same dictionary structure: the Clear code is
//! `1 << min_code_size`, the end-of-information (EOI) code is Clear + 1, the
//! first assignable code is EOI + 1 and codes are at most [`MAX_CODE_SIZE`]
//! (12) bits wide.
//!
//! # Alphabet
//!
//! A code stream can only carry symbols of its root alphabet, so every input
//! byte must be lower than `1 << min_code_size`. [`encode`] reports
//! [`Error::InvalidCode`] for a byte outside the alphabet. TIFF streams use
//! `min_code_size == 8`, where every byte is valid; GIF streams with a smaller
//! minimum code size are limited to the corresponding palette indices.
//!
//! # Strictness
//!
//! Slice [`decode`] is strict: it requires the stream to end with an EOI code
//! and otherwise returns [`Error::Truncated`]. Bits after EOI are ignored. The
//! streaming [`Decoder`] reports a missing EOI as an
//! [`std::io::ErrorKind::InvalidData`] error after handing out everything it
//! decoded so far.
//!
//! # Limits
//!
//! Decoding is bounded by the caller's `max_output`: the decoder never grows
//! its output past that cap and never allocates from untrusted lengths, so a
//! corrupt stream errors instead of exhausting memory.

#![forbid(unsafe_code)]

mod bits;
mod table;

use std::fmt;
use std::io::{self, Read, Write};

use bits::{BitWriter, SliceBits, StreamBits};
use table::{CodeTable, MAX_CODES};

/// Largest LZW code width in bits; the dictionary holds `1 << 12` codes.
pub const MAX_CODE_SIZE: u8 = 12;

/// Default output cap for [`decode`] callers: 64 MiB.
pub const DEFAULT_MAX_OUTPUT: usize = 64 * 1024 * 1024;

/// The two LZW dialects this crate speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// `GIF89a` Appendix F: LSB-first codes, width grows at `1 << width`.
    Gif,
    /// TIFF 6.0 section 13: MSB-first codes, early width change at
    /// `(1 << width) - 1`.
    Tiff,
}

impl Flavor {
    const fn msb_first(self) -> bool {
        matches!(self, Self::Tiff)
    }

    const fn early_change(self) -> bool {
        matches!(self, Self::Tiff)
    }
}

/// Errors produced by encoding and decoding.
#[derive(Debug)]
pub enum Error {
    /// `min_code_size` is outside the supported `2..=8` range.
    InvalidMinCodeSize(u8),
    /// A code or symbol does not fit the dictionary state.
    InvalidCode(u16),
    /// The stream ended before its EOI code.
    Truncated,
    /// Decoding would have produced more bytes than the caller allowed.
    OutputTooLarge,
    /// The underlying reader or writer failed.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMinCodeSize(size) => {
                write!(f, "invalid LZW minimum code size {size}: expected 2..=8")
            }
            Self::InvalidCode(code) => write!(f, "invalid LZW code {code}"),
            Self::Truncated => f.write_str("truncated LZW stream"),
            Self::OutputTooLarge => f.write_str("decoded output exceeds the configured limit"),
            Self::Io(error) => write!(f, "I/O error: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// The Clear code for a minimum code size: `1 << min_code_size`.
///
/// `min_code_size` must be in `2..=8`; larger values overflow the 16-bit code
/// space and are not meaningful.
#[must_use]
pub const fn clear_code(min_code_size: u8) -> u16 {
    1u16 << min_code_size
}

/// The EOI code for a minimum code size: `(1 << min_code_size) + 1`.
///
/// `min_code_size` must be in `2..=8`, as for [`clear_code`].
#[must_use]
pub const fn eoi_code(min_code_size: u8) -> u16 {
    (1u16 << min_code_size) + 1
}

pub(crate) fn validate_min_code_size(min_code_size: u8) -> Result<(), Error> {
    // GIF writers occasionally emit 1 for two-color images; the GIF decoder
    // treats it as effectively 2, but this crate rejects it and documents that.
    if (2..=8).contains(&min_code_size) {
        Ok(())
    } else {
        Err(Error::InvalidMinCodeSize(min_code_size))
    }
}

/// Compresses `input` into a fresh byte vector.
///
/// # Errors
///
/// Returns [`Error::InvalidMinCodeSize`] when `min_code_size` is outside
/// `2..=8`, and [`Error::InvalidCode`] when an input byte is not a symbol of
/// the root alphabet (`byte >= 1 << min_code_size`).
pub fn encode(input: &[u8], min_code_size: u8, flavor: Flavor) -> Result<Vec<u8>, Error> {
    encode_with_capacity(input, min_code_size, flavor, input.len() / 2 + 64)
}

/// Like [`encode`], but reserves `capacity` bytes of output up front.
///
/// # Errors
///
/// Same as [`encode`].
pub fn encode_with_capacity(
    input: &[u8],
    min_code_size: u8,
    flavor: Flavor,
    capacity: usize,
) -> Result<Vec<u8>, Error> {
    let mut encoder = Encoder::new(Vec::with_capacity(capacity), min_code_size, flavor)?;
    encoder.write_chunk(input)?;
    encoder.finish()
}

/// Decompresses one LZW stream.
///
/// Strict: the stream must end with an EOI code, otherwise [`Error::Truncated`]
/// is returned. Bits after EOI are ignored. `max_output` caps the decoded size;
/// exceeding it yields [`Error::OutputTooLarge`].
///
/// # Errors
///
/// Returns [`Error::InvalidMinCodeSize`] for a minimum code size outside
/// `2..=8`, [`Error::InvalidCode`] for a code the dictionary cannot resolve,
/// [`Error::Truncated`] when EOI is missing and [`Error::OutputTooLarge`] when
/// the result would pass `max_output`.
pub fn decode(
    input: &[u8],
    min_code_size: u8,
    flavor: Flavor,
    max_output: usize,
) -> Result<Vec<u8>, Error> {
    validate_min_code_size(min_code_size)?;
    let mut table = CodeTable::new(min_code_size, flavor.early_change());
    let mut bits = SliceBits::new(input, flavor.msb_first());
    let initial = input.len().saturating_mul(4).max(64);
    let mut output = Vec::with_capacity(max_output.min(initial));
    let mut previous: Option<u16> = None;
    loop {
        let Some(code) = bits.read(table.width()) else {
            return Err(Error::Truncated);
        };
        if code == table.clear() {
            table.reset();
            previous = None;
            continue;
        }
        if code == table.eoi() {
            return Ok(output);
        }
        let start = output.len();
        if code < table.next_free() {
            let needed = usize::from(table.length(code));
            check_output_limit(max_output, start, needed)?;
            grow_output(&mut output, max_output, needed);
            output.resize(start + needed, 0);
            expand(&table, code, &mut output[start..])?;
            if let Some(prefix) = previous {
                table.add(prefix, output[start]);
                table.grow();
            }
            previous = Some(code);
        } else if code == table.next_free() && previous.is_some() && usize::from(code) < MAX_CODES {
            let prefix = previous.ok_or(Error::InvalidCode(code))?;
            let needed = usize::from(table.length(prefix)) + 1;
            check_output_limit(max_output, start, needed)?;
            grow_output(&mut output, max_output, needed);
            output.resize(start + needed, 0);
            expand(&table, prefix, &mut output[start..start + needed - 1])?;
            // The classic KwKwK case: the entry is the previous string plus
            // its own first byte.
            output[start + needed - 1] = output[start];
            table.add(prefix, output[start]);
            table.grow();
            previous = Some(code);
        } else {
            return Err(Error::InvalidCode(code));
        }
    }
}

fn check_output_limit(max_output: usize, produced: usize, needed: usize) -> Result<(), Error> {
    match max_output.checked_sub(produced) {
        Some(remaining) if remaining >= needed => Ok(()),
        _ => Err(Error::OutputTooLarge),
    }
}

/// Reserves room for `needed` more bytes, doubling the capacity so a highly
/// compressed stream does not allocate once per emitted phrase. The capacity is
/// capped at `max_output`, which already bounds the produced bytes.
fn grow_output(output: &mut Vec<u8>, max_output: usize, needed: usize) {
    let target = output.len().saturating_add(needed);
    if target <= output.capacity() {
        return;
    }
    let capacity = output
        .capacity()
        .saturating_mul(2)
        .max(target)
        .min(max_output);
    output.reserve_exact(capacity.saturating_sub(output.len()));
}

/// Expands dictionary entry `code` into `dst`, which must be exactly
/// `table.length(code)` bytes long.
///
/// The chain is walked backwards from the end of `dst`, so no intermediate
/// stack is needed: the length table already told us where every byte lands.
fn expand(table: &CodeTable, code: u16, dst: &mut [u8]) -> Result<(), Error> {
    let mut position = dst.len();
    let mut current = code;
    while !table.is_root(current) {
        position = position.checked_sub(1).ok_or(Error::InvalidCode(code))?;
        dst[position] = table.suffix(current);
        current = table.prefix(current);
    }
    position = position.checked_sub(1).ok_or(Error::InvalidCode(code))?;
    // A root code is below the Clear code, i.e. below 256, so it is one byte.
    dst[position] = u8::try_from(current).map_err(|_| Error::InvalidCode(current))?;
    if position == 0 {
        Ok(())
    } else {
        Err(Error::InvalidCode(code))
    }
}

/// Streaming LZW encoder.
///
/// Produces exactly the bytes [`encode`] produces for the same input, minimum
/// code size and flavor, no matter how the input is split across
/// [`Encoder::write_chunk`] calls.
#[derive(Debug)]
pub struct Encoder<W: Write> {
    writer: W,
    bits: BitWriter,
    buffer: Vec<u8>,
    // Trie over dictionary codes: children of a code are linked through
    // `first_child` / `next_sibling`, each edge labelled by its last byte.
    first_child: [u16; MAX_CODES],
    next_sibling: [u16; MAX_CODES],
    suffix: [u8; MAX_CODES],
    next_free: u16,
    width: u8,
    min: u8,
    early_change: bool,
    prefix: Option<u16>,
    started: bool,
    // A failed writer is permanent: bytes may already have been accepted, so the
    // encoder must never resend its buffer and never report success again.
    failure: Option<io::Error>,
}

impl<W: Write> Encoder<W> {
    /// Creates an encoder writing to `writer`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidMinCodeSize`] when `min_code_size` is outside
    /// `2..=8`.
    pub fn new(writer: W, min_code_size: u8, flavor: Flavor) -> Result<Self, Error> {
        validate_min_code_size(min_code_size)?;
        Ok(Self {
            writer,
            bits: BitWriter::new(flavor.msb_first()),
            buffer: Vec::new(),
            first_child: [0; MAX_CODES],
            next_sibling: [0; MAX_CODES],
            suffix: [0; MAX_CODES],
            next_free: clear_code(min_code_size) + 2,
            width: min_code_size + 1,
            min: min_code_size,
            early_change: flavor.early_change(),
            prefix: None,
            started: false,
            failure: None,
        })
    }

    /// Compresses the next run of input bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCode`] when a byte is not a symbol of the root
    /// alphabet (`byte >= 1 << min_code_size`), and [`Error::Io`] when the
    /// writer fails.
    pub fn write_chunk(&mut self, data: &[u8]) -> Result<(), Error> {
        // Reject an out-of-alphabet symbol before touching any state, so invalid
        // input consumes nothing and writes nothing.
        let alphabet = 1u16 << self.min;
        if let Some(&byte) = data.iter().find(|&&byte| u16::from(byte) >= alphabet) {
            return Err(Error::InvalidCode(u16::from(byte)));
        }
        self.write_clear_once()?;
        for &byte in data {
            let symbol = u16::from(byte);
            match self.prefix {
                None => self.prefix = Some(symbol),
                Some(prefix) => {
                    if let Some(child) = self.lookup(prefix, byte) {
                        self.prefix = Some(child);
                    } else {
                        self.write_code(prefix)?;
                        if self.next_free < 1u16 << MAX_CODE_SIZE {
                            self.insert(prefix, byte);
                            self.next_free += 1;
                            self.grow_width();
                        } else {
                            // Dictionary full: reset instead of assigning 4096.
                            self.write_code(clear_code(self.min))?;
                            self.first_child = [0; MAX_CODES];
                            self.next_free = clear_code(self.min) + 2;
                            self.width = self.min + 1;
                        }
                        self.prefix = Some(symbol);
                    }
                }
            }
        }
        self.flush_bytes()
    }

    /// Flushes the pending string, writes EOI, pads the last byte and returns
    /// the writer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] when the writer fails.
    pub fn finish(mut self) -> Result<W, Error> {
        self.write_clear_once()?;
        if let Some(prefix) = self.prefix.take() {
            self.write_code(prefix)?;
            self.grow_before_eoi();
        }
        self.write_code(eoi_code(self.min))?;
        self.bits.finish(&mut self.buffer);
        self.flush_bytes()?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    fn write_clear_once(&mut self) -> Result<(), Error> {
        if !self.started {
            self.started = true;
            self.write_code(clear_code(self.min))?;
        }
        Ok(())
    }

    fn write_code(&mut self, code: u16) -> Result<(), Error> {
        self.bits.write(code, self.width, &mut self.buffer);
        if self.buffer.len() >= 4096 {
            self.flush_bytes()?;
        }
        Ok(())
    }

    fn failure_error(&self) -> Option<io::Error> {
        self.failure
            .as_ref()
            .map(|error| io::Error::new(error.kind(), error.to_string()))
    }

    fn flush_bytes(&mut self) -> Result<(), Error> {
        if let Some(error) = self.failure_error() {
            return Err(Error::Io(error));
        }
        if !self.buffer.is_empty() {
            if let Err(error) = self.writer.write_all(&self.buffer) {
                // The writer may have accepted a prefix of the buffer, so any
                // retry could duplicate bytes: drop it and fail permanently.
                self.buffer.clear();
                self.failure = Some(io::Error::new(error.kind(), error.to_string()));
                return Err(Error::Io(error));
            }
            self.buffer.clear();
        }
        Ok(())
    }

    fn lookup(&self, prefix: u16, byte: u8) -> Option<u16> {
        let mut child = self.first_child[usize::from(prefix)];
        while child != 0 {
            if self.suffix[usize::from(child)] == byte {
                return Some(child);
            }
            child = self.next_sibling[usize::from(child)];
        }
        None
    }

    fn insert(&mut self, prefix: u16, byte: u8) {
        let entry = self.next_free;
        let index = usize::from(entry);
        self.suffix[index] = byte;
        self.next_sibling[index] = self.first_child[usize::from(prefix)];
        self.first_child[usize::from(prefix)] = entry;
    }

    fn grow_width(&mut self) {
        if self.width >= MAX_CODE_SIZE {
            return;
        }
        let base = 1u16 << self.width;
        // The encoder's table is one code ahead of the decoder's, so it grows
        // one code later: GIF at `1 << width`, TIFF early at `1 << width - 1`.
        let limit = if self.early_change { base } else { base + 1 };
        if self.next_free == limit {
            self.width += 1;
        }
    }

    /// Grows the code width for EOI when the decoder's table, which is one
    /// entry behind, reaches its own growth limit after the final data code.
    fn grow_before_eoi(&mut self) {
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

impl<W: Write> Write for Encoder<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(error) = self.failure_error() {
            return Err(error);
        }
        match self.write_chunk(buf) {
            // On a writer error the input was consumed into the codec state
            // before the failure and the encoder is permanently failed: report
            // progress so the caller never replays the buffer; the next call or
            // `finish` surfaces the stored error.
            Ok(()) | Err(Error::Io(_)) => Ok(buf.len()),
            Err(other) => Err(into_io_error(other)),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_bytes().map_err(into_io_error)?;
        self.writer.flush()
    }
}

fn into_io_error(error: Error) -> io::Error {
    match error {
        Error::Io(error) => error,
        other => io::Error::new(io::ErrorKind::InvalidInput, other),
    }
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Streaming LZW decoder.
///
/// Yields exactly the bytes [`decode`] yields for the same stream and
/// parameters, independent of the caller's buffer size. A stream that ends
/// before EOI, exceeds `max_output`, or contains an unresolvable code produces
/// an [`std::io::ErrorKind::InvalidData`] error once everything decoded before
/// the failure has been delivered.
#[derive(Debug)]
pub struct Decoder<R: Read> {
    bits: StreamBits<R>,
    table: CodeTable,
    max_output: usize,
    produced: usize,
    previous: Option<u16>,
    // Spill buffer for entries larger than the caller's read buffer.
    pending: [u8; MAX_CODES],
    pending_start: usize,
    pending_len: usize,
    done: bool,
    // Terminal codec failure: malformed codes, limit violations, invalid setup.
    failure: Option<io::Error>,
    // Reader failure kept until it is reported once; the source may recover.
    source_failure: Option<io::Error>,
}

/// A decoder step failure, classified by origin: codec failures are terminal,
/// reader failures are retryable.
enum StepError {
    Format(io::Error),
    Source(io::Error),
}

impl<R: Read> Decoder<R> {
    /// Creates a decoder reading from `reader`.
    ///
    /// `min_code_size` is validated on first use: since this constructor
    /// cannot fail, an out-of-range value surfaces as an
    /// [`std::io::ErrorKind::InvalidData`] error from the first read.
    #[must_use]
    pub fn new(reader: R, min_code_size: u8, flavor: Flavor, max_output: usize) -> Self {
        let valid = (2..=8).contains(&min_code_size);
        // The table is never consulted for an invalid size: the decoder starts
        // in the failed state below, so this fallback cannot affect output.
        let min = if valid { min_code_size } else { 8 };
        Self {
            bits: StreamBits::new(reader, flavor.msb_first()),
            table: CodeTable::new(min, flavor.early_change()),
            max_output,
            produced: 0,
            previous: None,
            pending: [0; MAX_CODES],
            pending_start: 0,
            pending_len: 0,
            done: false,
            failure: if valid {
                None
            } else {
                Some(invalid_data("invalid LZW minimum code size"))
            },
            source_failure: None,
        }
    }

    fn failure_error(&self) -> Option<io::Error> {
        self.failure
            .as_ref()
            .map(|error| io::Error::new(error.kind(), error.to_string()))
    }

    fn source_failure_error(&self) -> Option<io::Error> {
        self.source_failure
            .as_ref()
            .map(|error| io::Error::new(error.kind(), error.to_string()))
    }

    fn check_limit(&self, needed: usize) -> io::Result<()> {
        match self.max_output.checked_sub(self.produced) {
            Some(remaining) if remaining >= needed => Ok(()),
            _ => Err(invalid_data("decoded output exceeds the configured limit")),
        }
    }

    fn fill_pending(&mut self, code: u16, needed: usize) -> io::Result<()> {
        expand(&self.table, code, &mut self.pending[..needed])
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        self.pending_start = 0;
        self.pending_len = needed;
        self.produced += needed;
        Ok(())
    }

    fn step(&mut self) -> Result<(), StepError> {
        let code = match self.bits.read(self.table.width()) {
            Ok(code) => code,
            Err(error) => return Err(StepError::Source(error)),
        };
        let Some(code) = code else {
            return Err(StepError::Format(invalid_data(
                "LZW stream ended before EOI",
            )));
        };
        if code == self.table.clear() {
            self.table.reset();
            self.previous = None;
            return Ok(());
        }
        if code == self.table.eoi() {
            self.done = true;
            return Ok(());
        }
        let Some(previous) = self.previous else {
            if code >= self.table.next_free() {
                return Err(StepError::Format(invalid_data("invalid LZW code")));
            }
            let needed = usize::from(self.table.length(code));
            self.check_limit(needed).map_err(StepError::Format)?;
            self.fill_pending(code, needed).map_err(StepError::Format)?;
            self.previous = Some(code);
            return Ok(());
        };
        if code < self.table.next_free() {
            let needed = usize::from(self.table.length(code));
            self.check_limit(needed).map_err(StepError::Format)?;
            self.fill_pending(code, needed).map_err(StepError::Format)?;
            self.table.add(previous, self.pending[0]);
            self.table.grow();
            self.previous = Some(code);
            Ok(())
        } else if code == self.table.next_free() && usize::from(code) < MAX_CODES {
            let needed = usize::from(self.table.length(previous)) + 1;
            self.check_limit(needed).map_err(StepError::Format)?;
            self.fill_pending(previous, needed - 1)
                .map_err(StepError::Format)?;
            self.pending[needed - 1] = self.pending[0];
            self.pending_len = needed;
            self.produced += 1;
            self.table.add(previous, self.pending[0]);
            self.table.grow();
            self.previous = Some(code);
            Ok(())
        } else {
            Err(StepError::Format(invalid_data("invalid LZW code")))
        }
    }
}

impl<R: Read> Read for Decoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut written = 0;
        loop {
            if self.pending_start < self.pending_len {
                let take = (self.pending_len - self.pending_start).min(buf.len() - written);
                let end = self.pending_start + take;
                buf[written..written + take]
                    .copy_from_slice(&self.pending[self.pending_start..end]);
                self.pending_start = end;
                written += take;
                if written == buf.len() {
                    return Ok(written);
                }
            }
            if let Some(error) = self.failure_error() {
                if written > 0 {
                    return Ok(written);
                }
                return Err(error);
            }
            if let Some(error) = self.source_failure_error() {
                // Report a reader failure exactly once, on a read that produced
                // nothing, then let the caller retry the source.
                if written > 0 {
                    return Ok(written);
                }
                self.source_failure = None;
                return Err(error);
            }
            if self.done {
                return Ok(written);
            }
            match self.step() {
                Ok(()) => {}
                Err(StepError::Format(error)) => {
                    // Malformed codes and limit violations are terminal: the
                    // codec state after the rejected code is no longer trusted.
                    self.failure = Some(error);
                }
                Err(StepError::Source(error)) => {
                    // A reader error is retryable; keep the codec state and make
                    // sure the caller still learns about it after output.
                    self.source_failure = Some(io::Error::new(error.kind(), error.to_string()));
                    if written > 0 {
                        return Ok(written);
                    }
                    self.source_failure = None;
                    return Err(error);
                }
            }
        }
    }
}
