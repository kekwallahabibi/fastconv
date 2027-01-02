//! In-tree AVIF (ISO/IEC 23008-12 image sequences over ISO/IEC 14496-12
//! boxes) parser implementing the surface fastconv uses: still primary/alpha
//! item metadata and data, grid descriptors, and animated track sample
//! extraction.
//!
//! # Laziness (cand-b)
//!
//! Construction walks the top-level boxes, validates the `ftyp` brand,
//! recursively bounds-checks the boxes inside `meta`/`moov`, and enforces
//! the resource caps (peak bytes, megapixels, sample-table payload sizes).
//! It stores only the `meta`/`moov`/`mdat`/`idat` content ranges plus the
//! `ftyp` brands. Item, property, reference and track/sample tables are
//! resolved on demand: reference-returning accessors cache their result in
//! a [`std::cell::OnceCell`], and [`AvifParser::frames`] builds its sample
//! ranges once per call. The eager cap pass resolves just enough to check
//! megapixels and table payload lengths, then discards the tables.
//!
//! # Configuration
//!
//! [`DecodeConfig::default`] is strict: `lenient == false`, a 512 MiB peak
//! memory limit, and `total_megapixels_limit == 0`, meaning unlimited
//! megapixels. A peak limit of 0 disables the input-length cap for
//! [`AvifParser::from_bytes_with_config`]; for
//! [`AvifParser::from_reader_with_config`] a peak limit of 0 selects the
//! 512 MiB default instead, because the reader must bound its allocation.
//!
//! Lenient mode tolerates trailing zero padding shorter than one box
//! header at end of file, duplicate singleton boxes (first wins),
//! missing optional properties, property indexes outside the `ipco`
//! list, and unterminated `infe` item names (the rest of the box is taken
//! as the name). Structural box errors (short headers, sizes past the
//! parent or file, bad `ftyp`) are errors in both modes.
//!
//! One deliberate deviation from the pinned contract signatures: data
//! accessors return slices tied to the `&self` borrow
//! ([`AvifParser::primary_data`], [`AvifParser::alpha_data`] and
//! [`AvifParser::frames`]) rather than to the parser lifetime `'a`. A
//! reader-owned parser cannot hand out `'static` slices into its own
//! buffer in safe code, and leaking that buffer is worse. Call sites do
//! not name the lifetime, so they are unaffected.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Read;
use std::num::NonZeroU32;
use std::ops::Range;

/// Default peak memory cap (512 MiB) applied when a config carries 0.
const DEFAULT_PEAK_MEMORY_LIMIT: u64 = 512 * 1024 * 1024;
/// Hard cap on samples in one track sample table.
const MAX_SAMPLES: u64 = 16_777_216;
/// Hard cap on entries in a track table (`stts`, `stsc`, `stco`, ...).
const MAX_TABLE_ENTRIES: u64 = 16_777_216;
/// Hard cap on items decoded from a `meta` box.
const MAX_ITEMS: usize = 1 << 20;
/// Hard cap on extents decoded from one `iloc` box.
const MAX_EXTENTS: usize = 1 << 22;
/// Most compatible brands retained from a single `ftyp` box.
const MAX_COMPATIBLE_BRANDS: usize = 1024;
/// Hard cap on nested box depth validated under `meta`/`moov`.
const MAX_CONTAINER_DEPTH: usize = 32;
/// Alpha-signal URNs searched for inside a track's bytes (aux track cue).
const ALPHA_AUX_URNS: [&[u8]; 2] = [
    b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha",
    b"urn:mpeg:hevc:2015:auxid:1",
];

/// Parse failure. The message is human-readable diagnostics only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// A structurally invalid or truncated container.
    #[must_use]
    pub fn invalid(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// A well-formed container using a feature this parser rejects.
    #[must_use]
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// A configured or hard resource cap was exceeded.
    #[must_use]
    pub fn resource(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// An I/O failure while reading owned bytes.
    #[must_use]
    pub fn io(error: &std::io::Error) -> Self {
        Self(format!("io error: {error}"))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::io(&error)
    }
}

/// Result alias for this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Decoder limits and strictness. Builders consume and return `self`.
#[derive(Clone, Debug)]
pub struct DecodeConfig {
    lenient: bool,
    peak_memory_limit: u64,
    total_megapixels_limit: u32,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            lenient: false,
            peak_memory_limit: DEFAULT_PEAK_MEMORY_LIMIT,
            total_megapixels_limit: 0,
        }
    }
}

impl DecodeConfig {
    /// Enables or disables the lenient tolerances listed in the crate docs.
    #[must_use]
    pub fn lenient(mut self, value: bool) -> Self {
        self.lenient = value;
        self
    }

    /// Caps input bytes (and sample-table allocations). 0 disables the cap
    /// for byte-slice parsing and selects 512 MiB for reader parsing.
    #[must_use]
    pub fn with_peak_memory_limit(mut self, value: u64) -> Self {
        self.peak_memory_limit = value;
        self
    }

    /// Caps known image dimensions, in units of 10^6 pixels. 0 is unlimited.
    #[must_use]
    pub fn with_total_megapixels_limit(mut self, value: u32) -> Self {
        self.total_megapixels_limit = value;
        self
    }
}

/// Sequence-level animation facts from the `moov` track tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationInfo {
    /// Number of samples in the main track.
    pub frame_count: usize,
    /// 0 when the main track edit list repeats, otherwise 1.
    pub loop_count: u32,
    /// Whether an auxiliary alpha track was identified.
    pub has_alpha: bool,
}

/// Derived output geometry of a grid primary item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridConfig {
    /// Composed image width in pixels.
    pub output_width: u32,
    /// Composed image height in pixels.
    pub output_height: u32,
    /// Tile rows.
    pub rows: u32,
    /// Tile columns.
    pub cols: u32,
}

/// One animated sample with its alpha companion, if the aux track has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimatedFrame<'a> {
    /// Main-track sample bytes.
    pub data: &'a [u8],
    /// Aux-track sample bytes for the same index, when present.
    pub alpha_data: Option<&'a [u8]>,
    /// Sample duration in milliseconds from `stts`/`mdhd`; 0 when the
    /// table carries no duration for this sample (callers substitute).
    pub duration_ms: u32,
}

/// `av1C` codec configuration record fields this parser extracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1Config {
    /// `seq_profile` (3 bits).
    pub profile: u8,
    /// `seq_level_idx_0` (5 bits).
    pub level: u8,
    /// `seq_tier_0` (1 bit).
    pub tier: u8,
    /// Derived bit depth: 8, 10 or 12.
    pub bit_depth: u8,
    /// `monochrome` flag.
    pub monochrome: bool,
    /// Chroma subsampling in x (1 means subsampled).
    pub chroma_subsampling_x: u8,
    /// Chroma subsampling in y (1 means subsampled).
    pub chroma_subsampling_y: u8,
    /// `chroma_sample_position` (2 bits).
    pub chroma_sample_position: u8,
}

/// Colour description associated with an item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorInformation {
    /// CICP `nclx` values plus the full-range flag.
    Nclx {
        /// Colour primaries code point.
        color_primaries: u16,
        /// Transfer characteristics code point.
        transfer_characteristics: u16,
        /// Matrix coefficients code point.
        matrix_coefficients: u16,
        /// True when the `full_range_flag` bit is set.
        full_range: bool,
    },
    /// Raw ICC profile bytes from a `prof`/`rICC` `colr` box.
    IccProfile(Vec<u8>),
}

/// Counter-clockwise rotation from an `irot` property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRotation {
    /// Angle in degrees: 0, 90, 180 or 270.
    pub angle: u16,
}

/// Mirroring from an `imir` property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageMirror {
    /// Axis selector bit: 0 horizontal, 1 vertical.
    pub axis: u8,
}

/// Clean-aperture crop rationals from a `clap` property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CleanAperture {
    /// Visible width numerator.
    pub width_n: u32,
    /// Visible width denominator.
    pub width_d: u32,
    /// Visible height numerator.
    pub height_n: u32,
    /// Visible height denominator.
    pub height_d: u32,
    /// Horizontal offset numerator (signed).
    pub horiz_off_n: i32,
    /// Horizontal offset denominator.
    pub horiz_off_d: u32,
    /// Vertical offset numerator (signed).
    pub vert_off_n: i32,
    /// Vertical offset denominator.
    pub vert_off_d: u32,
}

/// Resolved still-image metadata for one item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageMetadata {
    /// Maximum frame width (`ispe`); non-zero by construction.
    pub max_frame_width: NonZeroU32,
    /// Maximum frame height (`ispe`); non-zero by construction.
    pub max_frame_height: NonZeroU32,
    /// Associated `av1C` configuration, if any.
    pub av1_config: Option<Av1Config>,
    /// Associated `colr` colour information, if any.
    pub color: Option<ColorInformation>,
    /// Associated `irot` rotation, if any.
    pub rotation: Option<ImageRotation>,
    /// Associated `imir` mirroring, if any.
    pub mirror: Option<ImageMirror>,
    /// Associated `clap` clean aperture, if any.
    pub clean_aperture: Option<CleanAperture>,
}

/// One top-level (or child) box located inside the input bytes.
#[derive(Clone, Debug)]
struct RawBox {
    kind: [u8; 4],
    /// Content range (after the 8- or 16-byte header), input-relative.
    content: Range<usize>,
}

/// Bounds-checked box iterator over one container range.
struct BoxIter<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    lenient: bool,
}

impl<'a> BoxIter<'a> {
    fn new(data: &'a [u8], start: usize, end: usize, lenient: bool) -> Self {
        Self {
            data,
            pos: start,
            end,
            lenient,
        }
    }
}

impl Iterator for BoxIter<'_> {
    type Item = Result<RawBox>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        let remaining = self.end - self.pos;
        // Tolerate trailing zero padding at end of file in lenient mode.
        if self.lenient
            && self.end == self.data.len()
            && remaining < 8
            && self
                .data
                .get(self.pos..self.end)
                .is_some_and(|pad| pad.iter().all(|byte| *byte == 0))
        {
            self.pos = self.end;
            return None;
        }
        let header = self.data.get(self.pos..self.end)?;
        if header.len() < 8 {
            self.pos = self.end;
            return Some(Err(Error::invalid("truncated box header")));
        }
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let mut kind = [0_u8; 4];
        kind.copy_from_slice(&header[4..8]);
        let (total, header_len): (u64, usize) = if size32 == 1 {
            if header.len() < 16 {
                self.pos = self.end;
                return Some(Err(Error::invalid("truncated largesize box header")));
            }
            let large = u64::from_be_bytes([
                header[8], header[9], header[10], header[11], header[12], header[13], header[14],
                header[15],
            ]);
            (large, 16)
        } else if size32 == 0 {
            (u64::try_from(remaining).unwrap_or(u64::MAX), 8)
        } else {
            (u64::from(size32), 8)
        };
        if total < u64::try_from(header_len).unwrap_or(u64::MAX) {
            self.pos = self.end;
            return Some(Err(Error::invalid("box size smaller than its header")));
        }
        let Some(box_end) = usize::try_from(total)
            .ok()
            .and_then(|total_usize| self.pos.checked_add(total_usize))
        else {
            self.pos = self.end;
            return Some(Err(Error::invalid("box size overflows the container")));
        };
        if box_end > self.end {
            self.pos = self.end;
            return Some(Err(Error::invalid("box extends past its container")));
        }
        let content_start = self.pos.checked_add(header_len).unwrap_or(self.end);
        let found = RawBox {
            kind,
            content: content_start..box_end,
        };
        self.pos = box_end;
        Some(Ok(found))
    }
}

/// Sequential checked reader over one box payload.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or_else(|| Error::invalid("box field overflows the payload"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| Error::invalid("truncated box payload"))?;
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, count: usize) -> Result<()> {
        self.take(count)?;
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    /// Reads a variable-length unsigned integer of `count` bytes (0..=8).
    fn uint_n(&mut self, count: usize) -> Result<u64> {
        if count > 8 {
            return Err(Error::unsupported("box integer wider than 64 bits"));
        }
        let bytes = self.take(count)?;
        let mut value = 0_u64;
        for byte in bytes {
            value = (value << 8) | u64::from(*byte);
        }
        Ok(value)
    }

    /// Reads a NUL-terminated string; unterminated takes the rest.
    fn cstring(&mut self) -> &'a [u8] {
        let rest = &self.data[self.pos.min(self.data.len())..];
        let end = rest
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(rest.len());
        self.pos = self.pos.saturating_add(end + 1);
        &rest[..end]
    }
}

/// Splits a `FullBox` payload into version, flags and the remaining bytes.
fn full_box(payload: &[u8]) -> Result<(u8, u32, &[u8])> {
    if payload.len() < 4 {
        return Err(Error::invalid("truncated FullBox header"));
    }
    let version = payload[0];
    let flags = u32::from_be_bytes([0, payload[1], payload[2], payload[3]]);
    Ok((version, flags, &payload[4..]))
}

/// Rejects a parsed buffer whose live bytes would exceed the configured
/// peak cap. Callers charge every simultaneously live buffer *before*
/// reserving it, so a file whose declared tables expand past the cap fails
/// instead of over-allocating.
fn charge_peak(peak: Option<u64>, bytes: u64, what: &str) -> Result<()> {
    if let Some(limit) = peak
        && bytes > limit
    {
        return Err(Error::resource(format!(
            "{what} exceeds the peak memory limit"
        )));
    }
    Ok(())
}

/// One shared live-memory budget for a single resolution pass. Every
/// allocation that stays live is charged before it is reserved; temporaries
/// are released when dropped.
struct PeakBudget {
    limit: Option<u64>,
    used: u64,
}

impl PeakBudget {
    fn new(limit: Option<u64>) -> Self {
        Self { limit, used: 0 }
    }

    fn charge(&mut self, bytes: u64, what: &str) -> Result<()> {
        self.used = self
            .used
            .checked_add(bytes)
            .ok_or_else(|| Error::resource(format!("{what} exceeds the peak memory limit")))?;
        if let Some(limit) = self.limit
            && self.used > limit
        {
            return Err(Error::resource(format!(
                "{what} exceeds the peak memory limit"
            )));
        }
        Ok(())
    }

    fn release(&mut self, bytes: u64) {
        self.used = self.used.saturating_sub(bytes);
    }
}

/// One item property from `ipco`, in stored order.
#[derive(Clone, Debug)]
enum Property {
    Ispe {
        width: u32,
        height: u32,
    },
    Av1C(Av1Config),
    Colr(Option<ColorInformation>),
    Irot(ImageRotation),
    Imir(ImageMirror),
    Clap(CleanAperture),
    /// `auxC` with its alpha classification precomputed.
    AuxC {
        alpha: bool,
    },
    /// Parsed and discarded (or unrecognised) property.
    Other,
}

/// One `iloc` extent with its base kept separate for checked anchoring.
#[derive(Clone, Copy, Debug)]
struct Extent {
    base_offset: u64,
    offset: u64,
    length: u64,
    length_to_eof: bool,
}

/// One meta item merged from `infe` and `iloc`.
#[derive(Clone, Debug)]
struct ItemInfo {
    id: u32,
    item_type: Option<[u8; 4]>,
    #[allow(
        dead_code,
        reason = "parsed for the spec record; alpha routing uses iref/auxC"
    )]
    hidden: bool,
    construction_method: u16,
    data_reference_index: u16,
    extents: Vec<Extent>,
}

/// One `iref` reference record.
#[derive(Clone, Debug)]
struct ItemRef {
    kind: [u8; 4],
    from_id: u32,
    to_ids: Vec<u32>,
}

/// Lazily resolved `meta` contents (built on demand, never stored).
#[derive(Clone, Debug, Default)]
struct MetaIndex {
    primary_id: Option<u32>,
    items: Vec<ItemInfo>,
    properties: Vec<Property>,
    /// `item_id -> 1-based property indexes` in `ipma` order.
    associations: HashMap<u32, Vec<u32>>,
    refs: Vec<ItemRef>,
    /// Bytes this index keeps live, charged against the peak cap by
    /// [`Self::alpha_item_id`].
    retained_bytes: u64,
}

impl MetaIndex {
    fn item(&self, id: u32) -> Option<&ItemInfo> {
        self.items.iter().find(|item| item.id == id)
    }

    fn associations_for(&self, id: u32) -> &[u32] {
        self.associations.get(&id).map_or(&[], Vec::as_slice)
    }

    /// Alpha still identification: an `auxl` link targeting the primary whose
    /// source item declares an alpha `auxC`, then any non-grid item with an
    /// alpha `auxC` association. The link alone (or any `auxC`) is not proof:
    /// depth and other auxiliary types also use `auxl`/`auxC`.
    fn alpha_item_id(&self, peak: Option<u64>) -> Result<Option<u32>> {
        let Some(primary) = self.primary_id else {
            return Ok(None);
        };
        // Charge the classification index on top of every allocation this
        // `MetaIndex` already keeps live (source, item tables, associations,
        // references), so the total is bounded by one cap.
        let index_bytes = u64::try_from(self.items.len())
            .unwrap_or(u64::MAX)
            .checked_mul(16)
            .ok_or_else(|| Error::resource("alpha item index size overflow"))?;
        let live_bytes = self
            .retained_bytes
            .checked_add(index_bytes)
            .ok_or_else(|| Error::resource("alpha item index size overflow"))?;
        charge_peak(peak, live_bytes, "alpha item index")?;
        let mut alpha_by_item: HashMap<u32, bool> = HashMap::new();
        alpha_by_item
            .try_reserve(self.items.len())
            .map_err(|_| Error::resource("alpha item index allocation failed"))?;
        for item in &self.items {
            if alpha_by_item.contains_key(&item.id) {
                continue;
            }
            let alpha = self.item_has_alpha_auxc(item.id);
            alpha_by_item.insert(item.id, alpha);
        }
        let is_alpha = |id: u32| alpha_by_item.get(&id).is_some_and(|alpha| *alpha);
        for reference in &self.refs {
            if reference.kind == *b"auxl"
                && reference.to_ids.contains(&primary)
                && is_alpha(reference.from_id)
            {
                return Ok(Some(reference.from_id));
            }
        }
        for item in &self.items {
            if item.id != primary && item.item_type != Some(*b"grid") && is_alpha(item.id) {
                return Ok(Some(item.id));
            }
        }
        Ok(None)
    }

    /// Whether `item_id` has an alpha `auxC` association, without
    /// materializing a temporary property vector.
    fn item_has_alpha_auxc(&self, item_id: u32) -> bool {
        self.associations_for(item_id)
            .iter()
            .any(|index1| matches!(self.property(*index1), Some(Property::AuxC { alpha: true })))
    }

    fn property(&self, index1: u32) -> Option<&Property> {
        let index0 = usize::try_from(index1.checked_sub(1)?).ok()?;
        self.properties.get(index0)
    }
}

/// One `moov/trak` track resolved on demand.
#[derive(Clone, Debug, Default)]
struct TrackInfo {
    track_id: u32,
    handler: [u8; 4],
    timescale: u32,
    first_sample_type: Option<[u8; 4]>,
    sample_sizes: Vec<u32>,
    /// Per-sample `stts` deltas, truncated/padded to the access pattern.
    durations: Vec<u32>,
    chunk_offsets: Vec<u64>,
    /// `(first_chunk, samples_per_chunk)` runs from `stsc`.
    stsc_runs: Vec<(u32, u32)>,
    /// Edit-list repeat flag: `Some(true)` repeats, `Some(false)` plays
    /// once, `None` means no edit list was present.
    elst_repeat: Option<bool>,
    /// `tref/auxl` target track ids.
    auxl_targets: Vec<u32>,
    /// `tref/auxi` declares an alpha auxiliary type.
    alpha_aux: bool,
    width: u32,
    height: u32,
}

/// Lazy AVIF parser. Construction stores only box ranges; item and track
/// tables are resolved by the accessors described in the crate docs.
#[derive(Debug)]
pub struct AvifParser<'a> {
    data: Cow<'a, [u8]>,
    config: DecodeConfig,
    peak_limit: Option<u64>,
    major_brand: [u8; 4],
    compatible_brands: Vec<[u8; 4]>,
    meta_range: Option<Range<usize>>,
    moov_range: Option<Range<usize>>,
    idat_range: Option<Range<usize>>,
    primary_meta_cache: OnceCell<Result<ImageMetadata>>,
    alpha_meta_cache: OnceCell<Result<Option<ImageMetadata>>>,
    primary_concat_cache: OnceCell<Result<Vec<u8>>>,
    alpha_concat_cache: OnceCell<Result<Option<Vec<u8>>>>,
    grid_cache: OnceCell<Option<GridConfig>>,
    animation_cache: OnceCell<Option<AnimationInfo>>,
}

impl<'a> AvifParser<'a> {
    /// Parses with the default (strict) [`DecodeConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the input exceeds the peak cap, its first
    /// box is not a well-formed `ftyp`, `ftyp` carries no `avif` or `avis`
    /// brand, a box extends past its container, known dimensions exceed
    /// the megapixel cap, or a sample table claims more entries than its
    /// box payload can hold.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        Self::from_bytes_with_config(bytes, &DecodeConfig::default())
    }

    /// Parses borrowed bytes under `config`; see [`Self::from_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] for the same structural and cap failures as
    /// [`Self::from_bytes`].
    pub fn from_bytes_with_config(bytes: &'a [u8], config: &DecodeConfig) -> Result<Self> {
        let peak_limit = (config.peak_memory_limit > 0).then_some(config.peak_memory_limit);
        Self::construct(Cow::Borrowed(bytes), config.clone(), peak_limit)
    }

    /// Reads at most the peak cap (default 512 MiB when the config carries
    /// 0) plus one sentinel byte from `reader` and parses the owned bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the reader yields more than the cap, on I/O
    /// failure, or for the same structural failures as [`Self::from_bytes`].
    pub fn from_reader_with_config<R: Read>(
        reader: &mut R,
        config: &DecodeConfig,
    ) -> Result<AvifParser<'static>> {
        let limit = if config.peak_memory_limit == 0 {
            DEFAULT_PEAK_MEMORY_LIMIT
        } else {
            config.peak_memory_limit
        };
        let mut bytes = Vec::new();
        reader
            .by_ref()
            .take(limit.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > limit {
            return Err(Error::resource("AVIF input exceeds the peak memory limit"));
        }
        Self::construct(Cow::Owned(bytes), config.clone(), Some(limit))
    }

    /// The `ftyp` major brand, preserved verbatim. Accepted inputs carry an
    /// `avif`/`avis` brand as major or compatible, so this is not necessarily
    /// `avif` (a `mif1` major with an `avif` compatible brand is accepted).
    #[must_use]
    pub fn major_brand(&self) -> [u8; 4] {
        self.major_brand
    }

    /// Compatible brands recorded from `ftyp`, in stored order.
    #[must_use]
    pub fn compatible_brands(&self) -> &[[u8; 4]] {
        &self.compatible_brands
    }

    /// Animation facts when a `moov` box with a main track is present.
    ///
    /// # Errors
    ///
    /// This accessor returns an `Option`, so a malformed track table
    /// resolves to `None` here; [`Self::frames`] surfaces the error.
    #[must_use]
    pub fn animation_info(&self) -> Option<&AnimationInfo> {
        self.animation_cache
            .get_or_init(|| self.resolve_animation_info())
            .as_ref()
    }

    /// Whether a main animation track exists or a track table fails to
    /// resolve. Callers use this to reject a malformed sequence instead of
    /// silently treating its still primary as the whole image; a still file
    /// with only non-main tracks (e.g. audio) is not affected.
    #[must_use]
    pub fn has_animation_track(&self) -> bool {
        if self.moov_range.is_none() {
            return false;
        }
        match self.resolve_tracks() {
            Ok(tracks) => select_main_track(&tracks).is_some(),
            // Surface the malformed table instead of falling back to still.
            Err(_) => true,
        }
    }

    /// Grid geometry when the primary item is a `grid` item.
    #[must_use]
    pub fn grid_config(&self) -> Option<&GridConfig> {
        self.grid_cache
            .get_or_init(|| self.resolve_grid_config().ok().flatten())
            .as_ref()
    }

    /// Metadata of the primary still item.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when there is no `meta` box, no primary item, or
    /// the primary item carries no non-zero `ispe` dimensions.
    pub fn primary_metadata(&self) -> Result<&ImageMetadata> {
        match self
            .primary_meta_cache
            .get_or_init(|| self.resolve_primary_metadata())
        {
            Ok(metadata) => Ok(metadata),
            Err(error) => Err(error.clone()),
        }
    }

    /// Metadata of the auxiliary alpha still item, if one is identified.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the alpha item exists but carries no usable
    /// `ispe` dimensions, or the `meta` box is malformed.
    pub fn alpha_metadata(&self) -> Result<Option<&ImageMetadata>> {
        match self
            .alpha_meta_cache
            .get_or_init(|| self.resolve_alpha_metadata())
        {
            Ok(metadata) => Ok(metadata.as_ref()),
            Err(error) => Err(error.clone()),
        }
    }

    /// Whether a still alpha auxiliary item is identified, independent of
    /// whether its metadata is usable. Callers that only need alpha presence
    /// (animation demux) use this instead of [`Self::alpha_metadata`], which
    /// errors when the alpha item has no `ispe`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the `meta` box is malformed or the alpha
    /// classification index cannot be allocated.
    pub fn has_alpha_item(&self) -> Result<bool> {
        let meta = self.resolve_meta()?;
        Ok(meta.alpha_item_id(self.peak_limit)?.is_some())
    }

    /// Whether a `prem` item reference links the primary item to its alpha
    /// auxiliary item (straight vs premultiplied RGB).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the `meta` box is malformed or the alpha
    /// classification index cannot be allocated.
    pub fn premultiplied_alpha(&self) -> Result<bool> {
        let meta = self.resolve_meta()?;
        let Some(primary_id) = meta.primary_id else {
            return Ok(false);
        };
        let Some(alpha_id) = meta.alpha_item_id(self.peak_limit)? else {
            return Ok(false);
        };
        Ok(meta.refs.iter().any(|reference| {
            reference.kind == *b"prem"
                && reference.from_id == primary_id
                && reference.to_ids.contains(&alpha_id)
        }))
    }

    /// Grid geometry when the auxiliary alpha item is itself a `grid` item.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the `meta` box or alpha grid descriptor is
    /// malformed.
    pub fn alpha_grid_config(&self) -> Result<Option<GridConfig>> {
        let meta = self.resolve_meta()?;
        let Some(alpha_id) = meta.alpha_item_id(self.peak_limit)? else {
            return Ok(None);
        };
        Ok(self
            .resolve_item_grid(&meta, alpha_id, false)?
            .map(|(grid, _)| grid))
    }

    /// Iterates over the primary `grid` item's `dimg` tile payloads in
    /// row-major order. Single-extent tiles borrow straight from the parser's
    /// backing buffer; multi-extent tiles are concatenated on demand and
    /// dropped after each step.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when there is no primary `grid` item, its `dimg`
    /// reference is missing or mismatched, or its lookup index exceeds the
    /// configured peak limit.
    pub fn grid_tiles(&self) -> Result<impl Iterator<Item = Result<Cow<'_, [u8]>>> + '_> {
        self.grid_tiles_with_live(0)
    }

    /// Same as [`Self::grid_tiles`], charging `extra_live` caller-owned bytes
    /// (excluding this parser's input source bytes, which are counted once
    /// internally) against the parser's peak limit when reserving the iterator
    /// and each multi-extent tile payload.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when there is no primary `grid` item, its `dimg`
    /// reference is missing or mismatched, or combined live bytes exceed the
    /// configured peak limit.
    pub fn grid_tiles_with_live(&self, extra_live: u64) -> Result<GridTiles<'_, '_>> {
        let meta = self.resolve_meta()?;
        let primary_id = meta
            .primary_id
            .ok_or_else(|| Error::invalid("no primary item in meta"))?;
        self.build_grid_tile_iter(meta, primary_id, extra_live)
    }

    /// Iterates over the auxiliary alpha `grid` item's `dimg` tile payloads in
    /// row-major order, or returns `Ok(None)` when there is no alpha item or
    /// the alpha item is not a `grid`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the `meta` box, alpha `grid` descriptor, or
    /// `dimg` references are malformed, or when the lookup index exceeds the
    /// configured peak limit.
    pub fn alpha_grid_tiles(
        &self,
    ) -> Result<Option<impl Iterator<Item = Result<Cow<'_, [u8]>>> + '_>> {
        self.alpha_grid_tiles_with_live(0)
    }

    /// Same as [`Self::alpha_grid_tiles`], charging `extra_live` caller-owned
    /// bytes (excluding this parser's input source bytes, which are counted
    /// once internally) against the parser's peak limit when reserving the
    /// iterator and each multi-extent tile payload.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the `meta` box, alpha `grid` descriptor, or
    /// `dimg` references are malformed, or when combined live bytes exceed the
    /// configured peak limit.
    pub fn alpha_grid_tiles_with_live(&self, extra_live: u64) -> Result<Option<GridTiles<'_, '_>>> {
        let meta = self.resolve_meta()?;
        let Some(alpha_id) = meta.alpha_item_id(self.peak_limit)? else {
            return Ok(None);
        };
        let Some(item) = meta.item(alpha_id) else {
            return Err(Error::invalid("alpha item has no iloc/infe record"));
        };
        if item.item_type != Some(*b"grid") {
            return Ok(None);
        }
        self.build_grid_tile_iter(meta, alpha_id, extra_live)
            .map(Some)
    }

    /// Concatenated extents of the primary still item.
    ///
    /// Grid primaries have no single coded payload here and return
    /// [`Error::unsupported`]; callers route grids through their geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] for a grid primary, missing item extents, an
    /// unsupported construction method or data reference, or extents
    /// outside the input.
    pub fn primary_data(&self) -> Result<&[u8]> {
        let meta = self.resolve_meta()?;
        let primary_id = meta
            .primary_id
            .ok_or_else(|| Error::invalid("no primary item in meta"))?;
        let item = meta
            .item(primary_id)
            .ok_or_else(|| Error::invalid("primary item has no iloc/infe record"))?
            .clone();
        if item.item_type == Some(*b"grid") {
            return Err(Error::unsupported(
                "grid primary item has no single data extent",
            ));
        }
        match item.extents.len() {
            0 => Err(Error::invalid("primary item has no extents")),
            1 => {
                let range = self.extent_range(&item, &item.extents[0])?;
                Ok(self
                    .data
                    .get(range)
                    .ok_or_else(|| Error::invalid("primary extent out of bounds"))?)
            }
            _ => {
                let alpha_live = self
                    .alpha_concat_cache
                    .get()
                    .and_then(|res| res.as_ref().ok())
                    .and_then(Option::as_ref)
                    .map_or(0, |bytes| {
                        u64::try_from(bytes.capacity()).unwrap_or(u64::MAX)
                    });
                let cached = self.primary_concat_cache.get_or_init(|| {
                    self.concat_extents_with_live(&item, alpha_live)
                        .map_err(|error| error.clone())
                });
                match cached {
                    Ok(bytes) => Ok(bytes.as_slice()),
                    Err(error) => Err(error.clone()),
                }
            }
        }
    }

    /// Returns the primary still item payload without populating the parser's
    /// internal concatenation cache, charging `extra_live` caller bytes
    /// (excluding this parser's input source bytes, which `meta.retained_bytes`
    /// already counts once) against the peak cap on multi-extent items.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] for a grid primary, missing or out-of-bounds
    /// extents, unsupported construction methods, or peak-limit violations.
    pub fn primary_data_with_live(&self, extra_live: u64) -> Result<Cow<'_, [u8]>> {
        let meta = self.resolve_meta()?;
        let primary_id = meta
            .primary_id
            .ok_or_else(|| Error::invalid("no primary item in meta"))?;
        let item = meta
            .item(primary_id)
            .ok_or_else(|| Error::invalid("primary item has no iloc/infe record"))?
            .clone();
        if item.item_type == Some(*b"grid") {
            return Err(Error::unsupported(
                "grid primary item has no single data extent",
            ));
        }
        let live = extra_live
            .checked_add(meta.retained_bytes)
            .ok_or_else(|| Error::resource("item extents overflow the peak limit"))?;
        match item.extents.len() {
            0 => Err(Error::invalid("primary item has no extents")),
            1 => {
                let range = self.extent_range(&item, &item.extents[0])?;
                self.data
                    .get(range)
                    .map(Cow::Borrowed)
                    .ok_or_else(|| Error::invalid("primary extent out of bounds"))
            }
            _ => self.concat_extents_with_live(&item, live).map(Cow::Owned),
        }
    }

    /// Concatenated extents of the alpha still item, when one exists.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] for missing extents on an identified alpha item,
    /// an unsupported construction method or data reference, or extents
    /// outside the input.
    pub fn alpha_data(&self) -> Result<Option<&[u8]>> {
        let meta = self.resolve_meta()?;
        let Some(alpha_id) = meta.alpha_item_id(self.peak_limit)? else {
            return Ok(None);
        };
        let item = meta
            .item(alpha_id)
            .ok_or_else(|| Error::invalid("alpha item has no iloc/infe record"))?
            .clone();
        if item.item_type == Some(*b"grid") {
            return Err(Error::unsupported(
                "grid alpha item has no single data extent",
            ));
        }
        if item.extents.is_empty() {
            return Err(Error::invalid("alpha item has no extents"));
        }
        if item.extents.len() == 1 {
            let range = self.extent_range(&item, &item.extents[0])?;
            let slice = self
                .data
                .get(range)
                .ok_or_else(|| Error::invalid("alpha extent out of bounds"))?;
            return Ok(Some(slice));
        }
        let primary_live = self
            .primary_concat_cache
            .get()
            .and_then(|res| res.as_ref().ok())
            .map_or(0, |bytes| {
                u64::try_from(bytes.capacity()).unwrap_or(u64::MAX)
            });
        let cached = self.alpha_concat_cache.get_or_init(|| {
            self.concat_extents_with_live(&item, primary_live)
                .map(Some)
                .map_err(|e| e.clone())
        });
        match cached {
            Ok(Some(bytes)) => Ok(Some(bytes.as_slice())),
            Ok(None) => Ok(None),
            Err(error) => Err(error.clone()),
        }
    }

    /// Returns the alpha still item payload without populating the parser's
    /// internal concatenation cache, charging `extra_live` caller bytes
    /// (excluding this parser's input source bytes, which `meta.retained_bytes`
    /// already counts once) against the peak cap on multi-extent items.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] for a grid alpha item, missing or out-of-bounds
    /// extents, unsupported construction methods, or peak-limit violations.
    pub fn alpha_data_with_live(&self, extra_live: u64) -> Result<Option<Cow<'_, [u8]>>> {
        let meta = self.resolve_meta()?;
        let Some(alpha_id) = meta.alpha_item_id(self.peak_limit)? else {
            return Ok(None);
        };
        let item = meta
            .item(alpha_id)
            .ok_or_else(|| Error::invalid("alpha item has no iloc/infe record"))?
            .clone();
        if item.item_type == Some(*b"grid") {
            return Err(Error::unsupported(
                "grid alpha item has no single data extent",
            ));
        }
        if item.extents.is_empty() {
            return Err(Error::invalid("alpha item has no extents"));
        }
        if item.extents.len() == 1 {
            let range = self.extent_range(&item, &item.extents[0])?;
            return self
                .data
                .get(range)
                .map(|slice| Some(Cow::Borrowed(slice)))
                .ok_or_else(|| Error::invalid("alpha extent out of bounds"));
        }
        let live = extra_live
            .checked_add(meta.retained_bytes)
            .ok_or_else(|| Error::resource("item extents overflow the peak limit"))?;
        self.concat_extents_with_live(&item, live)
            .map(|bytes| Some(Cow::Owned(bytes)))
    }

    /// Main-track samples in sample-table order; empty when not animated.
    /// A malformed table yields one `Err` item.
    pub fn frames(&self) -> impl Iterator<Item = Result<AnimatedFrame<'_>>> + '_ {
        self.build_frames().into_iter()
    }

    fn construct(
        data: Cow<'_, [u8]>,
        config: DecodeConfig,
        peak_limit: Option<u64>,
    ) -> Result<AvifParser<'_>> {
        if let Some(peak) = peak_limit
            && u64::try_from(data.len()).unwrap_or(u64::MAX) > peak
        {
            return Err(Error::resource("AVIF input exceeds the peak memory limit"));
        }
        let top = scan_top_level(&data, config.lenient)?;
        let parser = AvifParser {
            data,
            config,
            peak_limit,
            major_brand: top.major_brand,
            compatible_brands: top.compatible_brands,
            meta_range: top.meta_range,
            moov_range: top.moov_range,
            idat_range: top.idat_range,
            primary_meta_cache: OnceCell::new(),
            alpha_meta_cache: OnceCell::new(),
            primary_concat_cache: OnceCell::new(),
            alpha_concat_cache: OnceCell::new(),
            grid_cache: OnceCell::new(),
            animation_cache: OnceCell::new(),
        };
        // Eager structural and cap validation; results are discarded so
        // the stored state stays ranges-only (the lazy axis).
        parser.validate_structure()?;
        parser.validate_caps()?;
        Ok(parser)
    }
}

/// Lazy iterator over a `grid` item's `dimg` tiles with caller-aware peak
/// memory charging on multi-extent tile payloads.
pub struct GridTiles<'p, 'a> {
    parser: &'p AvifParser<'a>,
    meta: MetaIndex,
    item_by_id: HashMap<u32, usize>,
    grid_item_id: u32,
    tile_ids: Vec<u32>,
    retained_bytes: u64,
    next: usize,
}

impl<'p> GridTiles<'p, '_> {
    /// Non-source heap bytes retained by this iterator's metadata index,
    /// lookup map, and tile list (excludes the parser's input slice).
    #[must_use]
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    /// Reads the next tile payload while charging `extra_live` caller-owned
    /// bytes (excluding the parser's input slice and this iterator's own
    /// [`Self::retained_bytes`]) against the peak limit before concatenating
    /// multi-extent tiles.
    pub fn next_with_live(&mut self, extra_live: u64) -> Option<Result<Cow<'p, [u8]>>> {
        let tile_id = *self.tile_ids.get(self.next)?;
        self.next += 1;
        if tile_id == self.grid_item_id {
            self.next = self.tile_ids.len();
            return Some(Err(Error::invalid("grid tile references itself")));
        }
        let Some(&idx) = self.item_by_id.get(&tile_id) else {
            self.next = self.tile_ids.len();
            return Some(Err(Error::invalid("grid tile item missing from meta")));
        };
        let item = &self.meta.items[idx];
        if item.item_type == Some(*b"grid") {
            self.next = self.tile_ids.len();
            return Some(Err(Error::unsupported("nested grid tile is not supported")));
        }
        let tile = match item.extents.len() {
            0 => Err(Error::invalid("grid tile has no extents")),
            1 => self
                .parser
                .extent_range(item, &item.extents[0])
                .and_then(|range| {
                    self.parser
                        .data
                        .get(range)
                        .map(Cow::Borrowed)
                        .ok_or_else(|| Error::invalid("grid tile extent out of bounds"))
                }),
            _ => {
                let source_len = u64::try_from(self.parser.data.len()).unwrap_or(u64::MAX);
                match source_len
                    .checked_add(self.retained_bytes)
                    .and_then(|v| v.checked_add(extra_live))
                {
                    Some(live) => self
                        .parser
                        .concat_extents_with_live(item, live)
                        .map(Cow::Owned),
                    None => Err(Error::resource("grid tile memory budget overflow")),
                }
            }
        };
        if tile.is_err() {
            self.next = self.tile_ids.len();
        }
        Some(tile)
    }
}

impl<'p> Iterator for GridTiles<'p, '_> {
    type Item = Result<Cow<'p, [u8]>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_live(0)
    }
}

/// Top-level facts recorded at construction (the only stored index).
struct TopLevel {
    major_brand: [u8; 4],
    compatible_brands: Vec<[u8; 4]>,
    meta_range: Option<Range<usize>>,
    moov_range: Option<Range<usize>>,
    idat_range: Option<Range<usize>>,
}

/// Walks top-level boxes, requires `ftyp` first with an `avif`/`avis` brand
/// (major or compatible), and records the first `meta`/`moov`/`mdat`/`idat`
/// ranges. Duplicate singleton boxes are rejected in strict mode and keep the
/// first occurrence in lenient mode.
fn scan_top_level(data: &[u8], lenient: bool) -> Result<TopLevel> {
    let mut iter = BoxIter::new(data, 0, data.len(), lenient);
    let first = iter
        .next()
        .ok_or_else(|| Error::invalid("empty AVIF input"))??;
    if first.kind != *b"ftyp" {
        return Err(Error::invalid("first box is not ftyp"));
    }
    let ftyp = data
        .get(first.content.clone())
        .ok_or_else(|| Error::invalid("ftyp box out of bounds"))?;
    if ftyp.len() < 8 {
        return Err(Error::invalid("truncated ftyp box"));
    }
    let mut major_brand = [0_u8; 4];
    major_brand.copy_from_slice(&ftyp[..4]);
    let brand_count = (ftyp.len() - 8) / 4;
    if brand_count > MAX_COMPATIBLE_BRANDS && !lenient {
        return Err(Error::resource("ftyp carries too many compatible brands"));
    }
    let kept = brand_count.min(MAX_COMPATIBLE_BRANDS);
    let mut compatible_brands = Vec::new();
    compatible_brands
        .try_reserve_exact(kept)
        .map_err(|_| Error::resource("compatible brand allocation failed"))?;
    for index in 0..kept {
        let start = 8 + index * 4;
        let mut brand = [0_u8; 4];
        brand.copy_from_slice(&ftyp[start..start + 4]);
        compatible_brands.push(brand);
    }
    let is_avif = |brand: &[u8; 4]| *brand == *b"avif" || *brand == *b"avis";
    if !is_avif(&major_brand) && !compatible_brands.iter().any(is_avif) {
        return Err(Error::invalid("ftyp carries no avif or avis brand"));
    }
    let mut top = TopLevel {
        major_brand,
        compatible_brands,
        meta_range: None,
        moov_range: None,
        idat_range: None,
    };
    for raw in &mut iter {
        let raw_box = raw?;
        match &raw_box.kind {
            b"meta" => set_singleton(&mut top.meta_range, raw_box.content, lenient, "meta")?,
            b"moov" => set_singleton(&mut top.moov_range, raw_box.content, lenient, "moov")?,
            b"idat" => set_singleton(&mut top.idat_range, raw_box.content, lenient, "idat")?,
            _ => {}
        }
    }
    // HEIF files normally carry `idat` inside `meta`; scan its children
    // (after the 4-byte FullBox header) when no top-level `idat` was seen.
    if top.idat_range.is_none() {
        let meta_range = top.meta_range.clone();
        if let Some(meta) = meta_range
            && let Some(start) = meta.start.checked_add(4).filter(|start| *start <= meta.end)
        {
            let mut iter = BoxIter::new(data, start, meta.end, lenient);
            for raw in &mut iter {
                let Ok(raw_box) = raw else { break };
                if raw_box.kind == *b"idat" {
                    set_singleton(&mut top.idat_range, raw_box.content, lenient, "idat")?;
                }
            }
        }
    }
    Ok(top)
}

/// Records a singleton box range: a duplicate is an error in strict mode and
/// keeps the first occurrence in lenient mode.
fn set_singleton(
    slot: &mut Option<Range<usize>>,
    value: Range<usize>,
    lenient: bool,
    what: &str,
) -> Result<()> {
    if slot.is_some() {
        if lenient {
            return Ok(());
        }
        return Err(Error::invalid(format!("duplicate {what} box")));
    }
    *slot = Some(value);
    Ok(())
}

impl AvifParser<'_> {
    fn content_of(&self, range: &Range<usize>) -> &[u8] {
        self.data.get(range.clone()).unwrap_or(&[])
    }

    /// Iterates child boxes of `parent` (a content range), skipping `skip`
    /// leading bytes (`FullBox` headers and counted entries).
    fn children(&self, parent: &Range<usize>, skip: usize) -> Result<BoxIter<'_>> {
        let start = parent
            .start
            .checked_add(skip)
            .filter(|start| *start <= parent.end)
            .ok_or_else(|| Error::invalid("container skip exceeds the box"))?;
        Ok(BoxIter::new(
            &self.data,
            start,
            parent.end,
            self.config.lenient,
        ))
    }

    fn find_child(
        &self,
        parent: &Range<usize>,
        skip: usize,
        kind: [u8; 4],
    ) -> Result<Option<RawBox>> {
        for raw in self.children(parent, skip)? {
            let raw_box = raw?;
            if raw_box.kind == kind {
                return Ok(Some(raw_box));
            }
        }
        Ok(None)
    }

    /// Recursively bounds-checks boxes under the stored `meta`/`moov`
    /// ranges. Only known containers are descended into.
    fn validate_structure(&self) -> Result<()> {
        if let Some(meta) = &self.meta_range {
            self.validate_container(meta, 4, 0)?;
        }
        if let Some(moov) = &self.moov_range {
            self.validate_container(moov, 0, 0)?;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one match over the container vocabulary keeps the descent table in one place"
    )]
    fn validate_container(&self, parent: &Range<usize>, skip: usize, depth: usize) -> Result<()> {
        if depth > MAX_CONTAINER_DEPTH {
            return Err(Error::resource("AVIF box nesting exceeds the depth limit"));
        }
        for raw in self.children(parent, skip)? {
            let raw_box = raw?;
            let content = &raw_box.content;
            match &raw_box.kind {
                b"meta" | b"iref" => {
                    if self.content_of(content).len() < 4 {
                        return Err(Error::invalid("truncated FullBox container header"));
                    }
                    self.validate_container(content, 4, depth + 1)?;
                }
                b"iinf" => {
                    let bytes = self.content_of(content);
                    let (version, _, _) = full_box(bytes)?;
                    let count_bytes = if version == 0 { 2 } else { 4 };
                    self.validate_container(content, 4 + count_bytes, depth + 1)?;
                }
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"tref" | b"iprp"
                | b"ipco" | b"dinf" | b"mvex" | b"udta" => {
                    self.validate_container(content, 0, depth + 1)?;
                }
                b"dref" => {
                    self.validate_container(content, 8, depth + 1)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Eager cap pass: megapixel limit plus sample-table payload checks.
    /// Tables built here are discarded; accessors rebuild them lazily.
    fn validate_caps(&self) -> Result<()> {
        self.validate_megapixels()?;
        self.validate_track_tables()?;
        Ok(())
    }

    fn validate_megapixels(&self) -> Result<()> {
        let limit = self.config.total_megapixels_limit;
        if limit == 0 {
            return Ok(());
        }
        let mut dims: Option<(u32, u32)> = None;
        if self.meta_range.is_some() {
            match self.resolve_grid_config() {
                Ok(Some(grid)) => {
                    dims = Some((grid.output_width, grid.output_height));
                }
                Ok(None) => {
                    if let Ok(meta) = self.resolve_primary_metadata() {
                        dims = Some((meta.max_frame_width.get(), meta.max_frame_height.get()));
                    }
                }
                Err(error) => {
                    if !self.config.lenient {
                        return Err(error);
                    }
                }
            }
        }
        let cap = u64::from(limit) * 1_000_000;
        if let Some((width, height)) = dims
            && u64::from(width) * u64::from(height) > cap
        {
            return Err(Error::resource(
                "AVIF dimensions exceed the megapixel limit",
            ));
        }
        // A still primary does not exempt the main track: each known
        // dimension source is checked against the constructor's own cap.
        if self.moov_range.is_some()
            && let Ok(tracks) = self.resolve_tracks()
            && let Some(main) = select_main_track(&tracks)
            && let Some(track) = tracks.get(main)
            && track.width > 0
            && track.height > 0
            && u64::from(track.width) * u64::from(track.height) > cap
        {
            return Err(Error::resource(
                "AVIF track dimensions exceed the megapixel limit",
            ));
        }
        Ok(())
    }

    /// Checks every `stbl` table count against its actual box payload
    /// before any accessor may allocate from it.
    fn validate_track_tables(&self) -> Result<()> {
        let Some(moov) = &self.moov_range else {
            return Ok(());
        };
        for trak in self.children(moov, 0)? {
            let trak = trak?;
            if trak.kind != *b"trak" {
                continue;
            }
            let Some(mdia) = self.find_child(&trak.content, 0, *b"mdia")? else {
                continue;
            };
            let Some(minf) = self.find_child(&mdia.content, 0, *b"minf")? else {
                continue;
            };
            let Some(stbl) = self.find_child(&minf.content, 0, *b"stbl")? else {
                continue;
            };
            self.validate_stbl_tables(&stbl.content)?;
        }
        Ok(())
    }

    fn validate_stbl_tables(&self, stbl: &Range<usize>) -> Result<()> {
        for raw in self.children(stbl, 0)? {
            let raw_box = raw?;
            let payload = self.content_of(&raw_box.content);
            let (_, _, rest) = full_box(payload)?;
            match &raw_box.kind {
                b"stsz" => {
                    if rest.len() < 8 {
                        return Err(Error::invalid("truncated stsz box"));
                    }
                    let sample_size = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
                    let count = u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]);
                    Self::check_count(u64::from(count), MAX_SAMPLES, "stsz sample count")?;
                    if sample_size == 0 {
                        self.check_table_bytes(u64::from(count), 4, rest.len() - 8, "stsz")?;
                    }
                }
                b"stz2" => {
                    if rest.len() < 8 {
                        return Err(Error::invalid("truncated stz2 box"));
                    }
                    let field_size = u64::from(rest[3]);
                    let count = u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]);
                    Self::check_count(u64::from(count), MAX_SAMPLES, "stz2 sample count")?;
                    if ![4_u64, 8, 16].contains(&field_size) {
                        return Err(Error::unsupported("stz2 field size is not 4, 8 or 16"));
                    }
                    let bits = u64::from(count) * field_size;
                    let bytes = bits.div_ceil(8);
                    if bytes > u64::try_from(rest.len() - 8).unwrap_or(u64::MAX) {
                        return Err(Error::invalid("stz2 table exceeds its box payload"));
                    }
                }
                b"stts" | b"ctts" => {
                    if rest.len() < 4 {
                        return Err(Error::invalid("truncated sample timing box"));
                    }
                    let count = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
                    Self::check_count(u64::from(count), MAX_TABLE_ENTRIES, "timing entries")?;
                    self.check_table_bytes(u64::from(count), 8, rest.len() - 4, "stts/ctts")?;
                }
                b"stsc" => {
                    if rest.len() < 4 {
                        return Err(Error::invalid("truncated stsc box"));
                    }
                    let count = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
                    Self::check_count(u64::from(count), MAX_TABLE_ENTRIES, "stsc entries")?;
                    self.check_table_bytes(u64::from(count), 12, rest.len() - 4, "stsc")?;
                }
                b"stco" => {
                    if rest.len() < 4 {
                        return Err(Error::invalid("truncated stco box"));
                    }
                    let count = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
                    Self::check_count(u64::from(count), MAX_TABLE_ENTRIES, "stco entries")?;
                    self.check_table_bytes(u64::from(count), 4, rest.len() - 4, "stco")?;
                }
                b"co64" => {
                    if rest.len() < 4 {
                        return Err(Error::invalid("truncated co64 box"));
                    }
                    let count = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
                    Self::check_count(u64::from(count), MAX_TABLE_ENTRIES, "co64 entries")?;
                    self.check_table_bytes(u64::from(count), 8, rest.len() - 4, "co64")?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn check_count(count: u64, max: u64, what: &str) -> Result<()> {
        if count > max {
            return Err(Error::resource(format!(
                "{what} exceeds the hard sample-table cap"
            )));
        }
        Ok(())
    }

    fn check_table_bytes(
        &self,
        count: u64,
        record: u64,
        available: usize,
        what: &str,
    ) -> Result<()> {
        let needed = count
            .checked_mul(record)
            .ok_or_else(|| Error::resource(format!("{what} table size overflows")))?;
        if needed > u64::try_from(available).unwrap_or(u64::MAX) {
            return Err(Error::invalid(format!(
                "{what} table exceeds its box payload"
            )));
        }
        if let Some(peak) = self.peak_limit
            && needed > peak
        {
            return Err(Error::resource(format!(
                "{what} table exceeds the peak memory limit"
            )));
        }
        Ok(())
    }

    /// Resolves the full `meta` index on demand (uncached).
    #[allow(
        clippy::too_many_lines,
        reason = "meta resolution is one sequential pass over pitm/iinf/iprp/iref/iloc"
    )]
    fn resolve_meta(&self) -> Result<MetaIndex> {
        let mut budget = PeakBudget::new(self.peak_limit);
        // The source bytes stay live for the whole parser lifetime.
        budget.charge(
            u64::try_from(self.data.len()).unwrap_or(u64::MAX),
            "AVIF source",
        )?;
        let mut index = MetaIndex::default();
        let Some(meta) = &self.meta_range else {
            // No meta box: an empty index; primary accessors turn the
            // missing primary into their documented errors.
            return Ok(index);
        };
        let meta_content: &[u8] = self.content_of(meta);
        if meta_content.len() < 4 {
            return Err(Error::invalid("truncated meta box"));
        }
        if let Some(pitm) = self.find_child(meta, 4, *b"pitm")? {
            let (version, _, rest) = full_box(self.content_of(&pitm.content))?;
            let mut cursor = Cursor::new(rest);
            index.primary_id = Some(match version {
                0 => u32::from(cursor.u16()?),
                1 => cursor.u32()?,
                _ => {
                    return Err(Error::unsupported("pitm version is not 0 or 1"));
                }
            });
        }
        let mut infe_items: Vec<ItemInfo> = Vec::new();
        if let Some(iinf) = self.find_child(meta, 4, *b"iinf")? {
            let (version, _, rest) = full_box(self.content_of(&iinf.content))?;
            let mut head = Cursor::new(rest);
            let entry_count = if version == 0 {
                u64::from(head.u16()?)
            } else {
                u64::from(head.u32()?)
            };
            if entry_count > u64::try_from(MAX_ITEMS).unwrap_or(u64::MAX) {
                return Err(Error::resource("iinf declares too many items"));
            }
            let infe_range = iinf.content.clone();
            for raw in self.children(&infe_range, 4 + if version == 0 { 2 } else { 4 })? {
                let raw_box = raw?;
                if raw_box.kind != *b"infe" {
                    continue;
                }
                if infe_items.len() >= MAX_ITEMS {
                    return Err(Error::resource("iinf carries too many items"));
                }
                budget.charge(
                    u64::try_from(std::mem::size_of::<ItemInfo>()).unwrap_or(u64::MAX),
                    "iinf items",
                )?;
                infe_items
                    .try_reserve(1)
                    .map_err(|_| Error::resource("iinf item allocation failed"))?;
                infe_items.push(parse_infe(self.content_of(&raw_box.content))?);
            }
            if !self.config.lenient
                && u64::try_from(infe_items.len()).unwrap_or(u64::MAX) != entry_count
            {
                return Err(Error::invalid(
                    "iinf entry count does not match its declared count",
                ));
            }
        }
        if let Some(iprp) = self.find_child(meta, 4, *b"iprp")? {
            self.resolve_iprp(&iprp.content, &mut index, &mut budget)?;
        }
        if let Some(iref) = self.find_child(meta, 4, *b"iref")? {
            index.refs = self.resolve_iref(&iref.content, &mut budget)?;
        }
        let mut iloc_items = Vec::new();
        if let Some(iloc) = self.find_child(meta, 4, *b"iloc")? {
            iloc_items = parse_iloc(self.content_of(&iloc.content), &mut budget)?;
        }
        // Index the infe records once so the merge stays linear instead of
        // rescanning the list per iloc item. Charge both lookups before
        // reserving them and release them once the merge is done.
        let lookup_entries = infe_items
            .len()
            .saturating_add(iloc_items.len())
            .saturating_add(infe_items.len());
        let lookup_bytes = u64::try_from(lookup_entries)
            .unwrap_or(u64::MAX)
            .checked_mul(16)
            .ok_or_else(|| Error::resource("item lookup index size overflow"))?;
        budget.charge(lookup_bytes, "item lookup indexes")?;
        let mut infe_by_id: HashMap<u32, &ItemInfo> = HashMap::new();
        infe_by_id
            .try_reserve(infe_items.len())
            .map_err(|_| Error::resource("item index allocation failed"))?;
        for infe in &infe_items {
            infe_by_id.entry(infe.id).or_insert(infe);
        }
        let mut merged_ids: HashSet<u32> = HashSet::new();
        merged_ids
            .try_reserve(iloc_items.len().saturating_add(infe_items.len()))
            .map_err(|_| Error::resource("item index allocation failed"))?;
        for mut item in iloc_items {
            if let Some(infe) = infe_by_id.get(&item.id) {
                item.item_type = infe.item_type;
                item.hidden = infe.hidden;
            }
            merged_ids.insert(item.id);
            index.items.push(item);
        }
        drop(infe_by_id);
        for infe in infe_items {
            if merged_ids.insert(infe.id) {
                index.items.push(infe);
            }
        }
        drop(merged_ids);
        budget.release(lookup_bytes);
        index.retained_bytes = budget.used;
        Ok(index)
    }

    fn resolve_iprp(
        &self,
        iprp: &Range<usize>,
        index: &mut MetaIndex,
        budget: &mut PeakBudget,
    ) -> Result<()> {
        if let Some(ipco) = self.find_child(iprp, 0, *b"ipco")? {
            for raw in self.children(&ipco.content, 0)? {
                let raw_box = raw?;
                if index.properties.len() >= MAX_ITEMS {
                    return Err(Error::resource("ipco carries too many properties"));
                }
                budget.charge(
                    u64::try_from(std::mem::size_of::<Property>()).unwrap_or(u64::MAX),
                    "ipco properties",
                )?;
                index
                    .properties
                    .try_reserve(1)
                    .map_err(|_| Error::resource("ipco property allocation failed"))?;
                index
                    .properties
                    .push(parse_property(self, &raw_box, self.peak_limit)?);
            }
        }
        for raw in self.children(iprp, 0)? {
            let raw_box = raw?;
            if raw_box.kind != *b"ipma" {
                continue;
            }
            let entry_bytes =
                u64::try_from(std::mem::size_of::<(u32, Vec<u32>)>()).unwrap_or(u64::MAX);
            let associations = parse_ipma(self.content_of(&raw_box.content), budget)?;
            let entry_count = u64::try_from(associations.len()).unwrap_or(u64::MAX);
            for (item_id, indexes) in associations {
                let is_new_key = !index.associations.contains_key(&item_id);
                if is_new_key {
                    if index.associations.len() >= MAX_ITEMS {
                        return Err(Error::resource("ipma carries too many items"));
                    }
                    budget.charge(entry_bytes, "ipma item keys")?;
                    index
                        .associations
                        .try_reserve(1)
                        .map_err(|_| Error::resource("ipma item allocation failed"))?;
                }
                // `parse_ipma` already charged the source payload. Charge the
                // retained destination capacity (reserved exactly below) and
                // release the source charge once `extend` has consumed it.
                let destination = index.associations.entry(item_id).or_default();
                let needed = destination.len().saturating_add(indexes.len());
                let growth = needed.saturating_sub(destination.capacity());
                let growth_bytes = u64::try_from(growth).unwrap_or(u64::MAX).saturating_mul(4);
                budget.charge(growth_bytes, "ipma destinations")?;
                destination
                    .try_reserve_exact(indexes.len())
                    .map_err(|_| Error::resource("ipma association allocation failed"))?;
                let source_bytes = u64::try_from(indexes.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(4);
                destination.extend(indexes);
                budget.release(source_bytes);
            }
            // The outer entry vector is gone now; its payloads moved into
            // the association map and stay charged.
            budget.release(entry_bytes.saturating_mul(entry_count));
        }
        Ok(())
    }

    fn resolve_iref(&self, iref: &Range<usize>, budget: &mut PeakBudget) -> Result<Vec<ItemRef>> {
        let (version, _, _) = full_box(self.content_of(iref))?;
        let mut refs = Vec::new();
        for raw in self.children(iref, 4)? {
            let raw_box = raw?;
            let mut cursor = Cursor::new(self.content_of(&raw_box.content));
            let (from_id, count) = if version == 1 {
                // Version 1 widens the item ids only; the reference count
                // stays 16-bit.
                (cursor.u32()?, u64::from(cursor.u16()?))
            } else {
                (u32::from(cursor.u16()?), u64::from(cursor.u16()?))
            };
            // Targets are stored as `u32` in both versions, even when the
            // version-0 wire field is 16-bit.
            budget.charge(
                u64::try_from(std::mem::size_of::<ItemRef>()).unwrap_or(u64::MAX),
                "iref records",
            )?;
            budget.charge(
                count
                    .checked_mul(4)
                    .ok_or_else(|| Error::resource("iref target table size overflow"))?,
                "iref targets",
            )?;
            let mut to_ids = Vec::new();
            to_ids
                .try_reserve(usize::try_from(count).unwrap_or(usize::MAX))
                .map_err(|_| Error::resource("iref target allocation failed"))?;
            for _ in 0..count {
                to_ids.push(if version == 1 {
                    cursor.u32()?
                } else {
                    u32::from(cursor.u16()?)
                });
            }
            refs.try_reserve(1)
                .map_err(|_| Error::resource("iref record allocation failed"))?;
            refs.push(ItemRef {
                kind: raw_box.kind,
                from_id,
                to_ids,
            });
        }
        Ok(refs)
    }

    fn build_metadata(&self, meta: &MetaIndex, item_id: u32) -> Result<ImageMetadata> {
        let mut dims: Option<(u32, u32)> = None;
        let mut seen_ispe = false;
        let mut av1_config: Option<Av1Config> = None;
        let mut color: Option<ColorInformation> = None;
        let mut seen_color = false;
        let mut rotation: Option<ImageRotation> = None;
        let mut mirror: Option<ImageMirror> = None;
        let mut clean_aperture: Option<CleanAperture> = None;
        for index1 in meta.associations_for(item_id) {
            let Some(property) = meta.property(*index1) else {
                if self.config.lenient {
                    continue;
                }
                return Err(Error::invalid("ipma property index outside the ipco list"));
            };
            match property {
                Property::Ispe { width, height } => {
                    if !seen_ispe {
                        seen_ispe = true;
                        if *width > 0 && *height > 0 {
                            dims = Some((*width, *height));
                        }
                    }
                }
                Property::Av1C(config) => {
                    if av1_config.is_none() {
                        av1_config = Some(*config);
                    }
                }
                Property::Colr(info) => {
                    if !seen_color {
                        seen_color = true;
                        color.clone_from(info);
                    }
                }
                Property::Irot(value) => {
                    if rotation.is_none() {
                        rotation = Some(*value);
                    }
                }
                Property::Imir(value) => {
                    if mirror.is_none() {
                        mirror = Some(*value);
                    }
                }
                Property::Clap(value) => {
                    if clean_aperture.is_none() {
                        clean_aperture = Some(*value);
                    }
                }
                Property::AuxC { .. } | Property::Other => {}
            }
        }
        let (width, height) =
            dims.ok_or_else(|| Error::invalid("item carries no usable ispe dimensions"))?;
        Ok(ImageMetadata {
            max_frame_width: NonZeroU32::new(width)
                .ok_or_else(|| Error::invalid("zero ispe width"))?,
            max_frame_height: NonZeroU32::new(height)
                .ok_or_else(|| Error::invalid("zero ispe height"))?,
            av1_config,
            color,
            rotation,
            mirror,
            clean_aperture,
        })
    }

    fn resolve_primary_metadata(&self) -> Result<ImageMetadata> {
        let meta = self.resolve_meta()?;
        let primary_id = meta
            .primary_id
            .ok_or_else(|| Error::invalid("no primary item in meta"))?;
        self.build_metadata(&meta, primary_id)
    }

    fn resolve_alpha_metadata(&self) -> Result<Option<ImageMetadata>> {
        let meta = self.resolve_meta()?;
        match meta.alpha_item_id(self.peak_limit)? {
            Some(alpha_id) => Ok(Some(self.build_metadata(&meta, alpha_id)?)),
            None => Ok(None),
        }
    }

    fn resolve_grid_config(&self) -> Result<Option<GridConfig>> {
        let meta = self.resolve_meta()?;
        let Some(primary_id) = meta.primary_id else {
            return Ok(None);
        };
        Ok(self
            .resolve_item_grid(&meta, primary_id, false)?
            .map(|(grid, _)| grid))
    }

    fn resolve_item_grid(
        &self,
        meta: &MetaIndex,
        item_id: u32,
        require_dimg: bool,
    ) -> Result<Option<(GridConfig, Option<usize>)>> {
        let Some(item) = meta.item(item_id) else {
            return Ok(None);
        };
        if item.item_type != Some(*b"grid") {
            return Ok(None);
        }
        let payload = self.item_data_vec(item)?;
        let grid = parse_grid_payload(&payload)?;
        let expected = u64::from(grid.rows)
            .checked_mul(u64::from(grid.cols))
            .ok_or_else(|| Error::resource("grid tile count overflows"))?;
        let dimg_index = meta
            .refs
            .iter()
            .position(|reference| reference.kind == *b"dimg" && reference.from_id == item_id);
        if let Some(index) = dimg_index {
            let dimg = &meta.refs[index];
            if u64::try_from(dimg.to_ids.len()).unwrap_or(u64::MAX) != expected {
                return Err(Error::invalid(
                    "grid dimg tile count does not match rows*cols",
                ));
            }
        } else if require_dimg {
            return Err(Error::invalid("grid item has no dimg reference"));
        }
        Ok(Some((grid, dimg_index)))
    }

    fn build_grid_tile_iter(
        &self,
        meta: MetaIndex,
        grid_item_id: u32,
        extra_live: u64,
    ) -> Result<GridTiles<'_, '_>> {
        let Some((_grid, Some(dimg_index))) = self.resolve_item_grid(&meta, grid_item_id, true)?
        else {
            return Err(Error::invalid("item is not a valid grid"));
        };
        let tile_count = meta.refs[dimg_index].to_ids.len();
        let mut budget = PeakBudget::new(self.peak_limit);
        budget.charge(extra_live, "caller live bytes")?;
        budget.charge(meta.retained_bytes, "grid meta index")?;
        let lookup_bytes = u64::try_from(meta.items.len())
            .unwrap_or(u64::MAX)
            .checked_mul(16)
            .ok_or_else(|| Error::resource("grid item index size overflow"))?;
        budget.charge(lookup_bytes, "grid item index")?;
        let mut item_by_id: HashMap<u32, usize> = HashMap::new();
        item_by_id
            .try_reserve(meta.items.len())
            .map_err(|_| Error::resource("grid item index allocation failed"))?;
        for (idx, item) in meta.items.iter().enumerate() {
            item_by_id.entry(item.id).or_insert(idx);
        }
        let tile_id_bytes = u64::try_from(tile_count)
            .unwrap_or(u64::MAX)
            .checked_mul(4)
            .ok_or_else(|| Error::resource("grid tile id list overflow"))?;
        budget.charge(tile_id_bytes, "grid tile ids")?;
        let mut tile_ids = Vec::new();
        tile_ids
            .try_reserve_exact(tile_count)
            .map_err(|_| Error::resource("grid tile id allocation failed"))?;
        tile_ids.extend_from_slice(&meta.refs[dimg_index].to_ids);
        let source_len = u64::try_from(self.data.len()).unwrap_or(u64::MAX);
        let retained_bytes = budget
            .used
            .saturating_sub(extra_live)
            .saturating_sub(source_len);
        Ok(GridTiles {
            parser: self,
            meta,
            item_by_id,
            grid_item_id,
            tile_ids,
            retained_bytes,
            next: 0,
        })
    }

    fn extent_range(&self, item: &ItemInfo, extent: &Extent) -> Result<Range<usize>> {
        if item.data_reference_index != 0 {
            return Err(Error::unsupported(
                "iloc data_reference_index outside this file is not supported",
            ));
        }
        // Source range the extents address: the whole file for construction
        // method 0, the `meta/idat` payload for method 1. Method 2
        // (item-relative) is not implemented.
        let file_len = u64::try_from(self.data.len()).unwrap_or(u64::MAX);
        let (anchor, source_end) = match item.construction_method {
            0 => (0, file_len),
            1 => {
                let idat = self
                    .idat_range
                    .as_ref()
                    .ok_or_else(|| Error::invalid("idat-relative item in a file without idat"))?;
                (
                    u64::try_from(idat.start).unwrap_or(u64::MAX),
                    u64::try_from(idat.end).unwrap_or(u64::MAX),
                )
            }
            2 => {
                return Err(Error::unsupported(
                    "item-relative iloc construction method is not supported",
                ));
            }
            _ => {
                return Err(Error::unsupported(
                    "iloc construction method above 2 is not supported",
                ));
            }
        };
        let start = anchor
            .checked_add(extent.base_offset)
            .and_then(|value| value.checked_add(extent.offset))
            .ok_or_else(|| Error::invalid("iloc extent offset overflows"))?;
        if start > source_end {
            return Err(Error::invalid(
                "iloc extent starts past the end of its source",
            ));
        }
        let length = if extent.length_to_eof {
            source_end - start
        } else {
            extent.length
        };
        let end = start
            .checked_add(length)
            .ok_or_else(|| Error::invalid("iloc extent overflows the file"))?;
        if end > source_end {
            return Err(Error::invalid("iloc extent out of bounds"));
        }
        let start_usize = usize::try_from(start)
            .map_err(|_| Error::invalid("iloc extent offset does not fit"))?;
        let end_usize =
            usize::try_from(end).map_err(|_| Error::invalid("iloc extent end does not fit"))?;
        Ok(start_usize..end_usize)
    }

    fn concat_extents(&self, item: &ItemInfo) -> Result<Vec<u8>> {
        self.concat_extents_with_live(item, 0)
    }

    fn concat_extents_with_live(&self, item: &ItemInfo, extra_live: u64) -> Result<Vec<u8>> {
        let mut out: Vec<u8> = Vec::new();
        let mut total: u64 = 0;
        for extent in &item.extents {
            let range = self.extent_range(item, extent)?;
            total = total
                .checked_add(u64::try_from(range.end - range.start).unwrap_or(u64::MAX))
                .ok_or_else(|| Error::resource("item extents overflow the peak limit"))?;
            let live = total
                .checked_add(extra_live)
                .ok_or_else(|| Error::resource("item extents overflow the peak limit"))?;
            if let Some(peak) = self.peak_limit
                && live > peak
            {
                return Err(Error::resource("item extents exceed the peak memory limit"));
            }
        }
        out.try_reserve_exact(usize::try_from(total).unwrap_or(usize::MAX))
            .map_err(|_| Error::resource("item extent allocation failed"))?;
        for extent in &item.extents {
            let range = self.extent_range(item, extent)?;
            out.extend_from_slice(&self.data[range]);
        }
        Ok(out)
    }

    fn item_data_vec(&self, item: &ItemInfo) -> Result<Vec<u8>> {
        // `concat_extents` peak-charges the total and reserves fallibly
        // before copying, including for a single extent (R-MEM-02).
        self.concat_extents(item)
    }

    fn resolve_animation_info(&self) -> Option<AnimationInfo> {
        let tracks = self.resolve_tracks().ok()?;
        let main = select_main_track(&tracks)?;
        let track = tracks.get(main)?;
        Some(AnimationInfo {
            frame_count: track.sample_sizes.len(),
            loop_count: u32::from(track.elst_repeat != Some(true)),
            has_alpha: select_aux_track(&tracks, main).is_some(),
        })
    }

    fn resolve_tracks(&self) -> Result<Vec<TrackInfo>> {
        let Some(moov) = &self.moov_range else {
            return Ok(Vec::new());
        };
        let mut tracks = Vec::new();
        for trak in self.children(moov, 0)? {
            let trak = trak?;
            if trak.kind != *b"trak" {
                continue;
            }
            tracks.push(self.resolve_track(&trak.content)?);
        }
        Ok(tracks)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one track is one sequential descent through tkhd/edts/mdia/minf/stbl"
    )]
    fn resolve_track(&self, trak_range: &Range<usize>) -> Result<TrackInfo> {
        let mut track = TrackInfo::default();
        if let Some(tkhd) = self.find_child(trak_range, 0, *b"tkhd")? {
            let (version, _, rest) = full_box(self.content_of(&tkhd.content))?;
            let mut cursor = Cursor::new(rest);
            cursor.skip(if version == 1 { 16 } else { 8 })?;
            track.track_id = cursor.u32()?;
            if rest.len() >= 8 {
                let tail = &rest[rest.len() - 8..];
                track.width = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]) >> 16;
                track.height = u32::from_be_bytes([tail[4], tail[5], tail[6], tail[7]]) >> 16;
            }
        }
        if let Some(tref) = self.find_child(trak_range, 0, *b"tref")? {
            for raw in self.children(&tref.content, 0)? {
                let raw_box = raw?;
                match &raw_box.kind {
                    b"auxl" => {
                        let payload = self.content_of(&raw_box.content);
                        for chunk in payload.as_chunks::<4>().0 {
                            track
                                .auxl_targets
                                .push(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                        }
                    }
                    b"auxi" => {
                        // Declared auxiliary type: a FullBox carrying a
                        // NUL-terminated URN. Only an exact alpha URN counts.
                        let (_, _, rest) = full_box(self.content_of(&raw_box.content))?;
                        let mut cursor = Cursor::new(rest);
                        track.alpha_aux = ALPHA_AUX_URNS.contains(&cursor.cstring());
                    }
                    _ => {}
                }
            }
        }
        if let Some(edts) = self.find_child(trak_range, 0, *b"edts")?
            && let Some(elst) = self.find_child(&edts.content, 0, *b"elst")?
        {
            let (_, flags, _) = full_box(self.content_of(&elst.content))?;
            track.elst_repeat = Some(flags & 1 == 1);
        }
        let Some(mdia) = self.find_child(trak_range, 0, *b"mdia")? else {
            return Ok(track);
        };
        if let Some(mdhd) = self.find_child(&mdia.content, 0, *b"mdhd")? {
            let (version, _, rest) = full_box(self.content_of(&mdhd.content))?;
            let mut cursor = Cursor::new(rest);
            cursor.skip(if version == 1 { 16 } else { 8 })?;
            track.timescale = cursor.u32()?;
        }
        if let Some(hdlr) = self.find_child(&mdia.content, 0, *b"hdlr")? {
            let (_, _, rest) = full_box(self.content_of(&hdlr.content))?;
            if rest.len() >= 8 {
                track.handler.copy_from_slice(&rest[4..8]);
            }
        }
        let Some(minf) = self.find_child(&mdia.content, 0, *b"minf")? else {
            return Ok(track);
        };
        let Some(stbl) = self.find_child(&minf.content, 0, *b"stbl")? else {
            return Ok(track);
        };
        self.resolve_stbl(&stbl.content, &mut track)?;
        Ok(track)
    }

    fn resolve_stbl(&self, stbl: &Range<usize>, track: &mut TrackInfo) -> Result<()> {
        // Singleton sample-table boxes follow the crate-wide policy:
        // duplicates are rejected in strict mode and keep the first
        // occurrence in lenient mode. `stsz`/`stz2` and `stco`/`co64` are
        // alternative spellings of one table, so they share a group.
        let mut seen: Vec<[u8; 4]> = Vec::new();
        for raw in self.children(stbl, 0)? {
            let raw_box = raw?;
            let group = match &raw_box.kind {
                b"stsd" => Some(*b"stsd"),
                b"stts" => Some(*b"stts"),
                b"stsz" | b"stz2" => Some(*b"samp"),
                b"stsc" => Some(*b"stsc"),
                b"stco" | b"co64" => Some(*b"chof"),
                b"ctts" => Some(*b"ctts"),
                _ => None,
            };
            if let Some(group) = group {
                if seen.contains(&group) {
                    if self.config.lenient {
                        continue;
                    }
                    return Err(Error::invalid("duplicate sample table box"));
                }
                seen.push(group);
            }
            let payload = self.content_of(&raw_box.content);
            let (_, _, rest) = full_box(payload)?;
            match &raw_box.kind {
                b"stsd" => {
                    let (kind, alpha) = parse_stsd_first_entry(rest)?;
                    track.first_sample_type = kind;
                    track.alpha_aux |= alpha;
                }
                b"stts" => track.durations = parse_stts_durations(rest, self.peak_limit)?,
                b"stsz" => track.sample_sizes = parse_stsz(rest, self.peak_limit)?,
                b"stz2" => track.sample_sizes = parse_stz2(rest, self.peak_limit)?,
                b"stsc" => track.stsc_runs = parse_stsc(rest)?,
                b"stco" => track.chunk_offsets = parse_chunk_offsets(rest, false)?,
                b"co64" => track.chunk_offsets = parse_chunk_offsets(rest, true)?,
                b"ctts" => {
                    // Timing offsets are not exposed; only bounds-check.
                    let mut cursor = Cursor::new(rest);
                    let count = cursor.u32()?;
                    self.check_table_bytes(u64::from(count), 8, rest.len() - 4, "ctts")?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn build_frames(&self) -> Vec<Result<AnimatedFrame<'_>>> {
        match self.build_frames_inner() {
            Ok(frames) => frames.into_iter().map(Ok).collect(),
            Err(error) => vec![Err(error)],
        }
    }

    fn build_frames_inner(&self) -> Result<Vec<AnimatedFrame<'_>>> {
        let tracks = self.resolve_tracks()?;
        let Some(main_index) = select_main_track(&tracks) else {
            return Ok(Vec::new());
        };
        let aux_index = select_aux_track(&tracks, main_index);
        let main = &tracks[main_index];
        // Charge every buffer this call keeps live (both sample-range vectors
        // plus the frame vector) against the peak cap before reserving.
        let aux_samples = aux_index.map_or(0, |index| tracks[index].sample_sizes.len());
        let range_bytes = u64::try_from(main.sample_sizes.len().saturating_add(aux_samples))
            .unwrap_or(u64::MAX)
            .checked_mul(u64::try_from(std::mem::size_of::<Range<usize>>()).unwrap_or(u64::MAX))
            .ok_or_else(|| Error::resource("sample range size overflow"))?;
        let frame_bytes = u64::try_from(main.sample_sizes.len())
            .unwrap_or(u64::MAX)
            .checked_mul(
                u64::try_from(std::mem::size_of::<AnimatedFrame<'_>>()).unwrap_or(u64::MAX),
            )
            .ok_or_else(|| Error::resource("frame buffer size overflow"))?;
        let live_bytes = range_bytes
            .checked_add(frame_bytes)
            .ok_or_else(|| Error::resource("frame buffer size overflow"))?;
        charge_peak(self.peak_limit, live_bytes, "animation frame buffers")?;
        let main_ranges = track_sample_ranges(main, &self.data)?;
        let aux_ranges: Vec<Range<usize>> = match aux_index {
            Some(index) => track_sample_ranges(&tracks[index], &self.data)?,
            None => Vec::new(),
        };
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(main_ranges.len())
            .map_err(|_| Error::resource("frame vec allocation failed"))?;
        for (index, range) in main_ranges.iter().enumerate() {
            let main_track = &tracks[main_index];
            let delta = main_track.durations.get(index).copied().unwrap_or(0);
            let duration_ms = duration_ms(delta, main_track.timescale);
            frames.push(AnimatedFrame {
                data: &self.data[range.clone()],
                alpha_data: aux_ranges
                    .get(index)
                    .map(|aux_range| &self.data[aux_range.clone()]),
                duration_ms,
            });
        }
        Ok(frames)
    }
}

/// Picks the main (picture) track: `vide`, then `pict`, then the first
/// `av01` track that is not carried as auxiliary.
fn select_main_track(tracks: &[TrackInfo]) -> Option<usize> {
    if let Some(index) = tracks.iter().position(|track| track.handler == *b"vide") {
        return Some(index);
    }
    if let Some(index) = tracks.iter().position(|track| track.handler == *b"pict") {
        return Some(index);
    }
    tracks
        .iter()
        .position(|track| track.first_sample_type == Some(*b"av01") && track.handler != *b"auxv")
}

/// Picks the aux track for `main`: a `tref/auxl` reference to the main track
/// whose declared auxiliary type is alpha wins, then a non-conflicting track
/// that declares an alpha type. The type comes from the `tref/auxi` box, never
/// a raw byte scan, so a depth or other aux track cannot be paired as alpha.
fn select_aux_track(tracks: &[TrackInfo], main: usize) -> Option<usize> {
    let main_track = tracks.get(main)?;
    let linked = |track: &TrackInfo| {
        main_track.track_id != 0 && track.auxl_targets.contains(&main_track.track_id)
    };
    if let Some((index, _)) = tracks
        .iter()
        .enumerate()
        .find(|(index, track)| *index != main && linked(track) && track.alpha_aux)
    {
        return Some(index);
    }
    tracks
        .iter()
        .enumerate()
        .find(|(index, track)| {
            *index != main && (track.auxl_targets.is_empty() || linked(track)) && track.alpha_aux
        })
        .map(|(index, _)| index)
}

fn duration_ms(delta: u32, timescale: u32) -> u32 {
    if timescale == 0 || delta == 0 {
        return 0;
    }
    let scaled = (u64::from(delta) * 1000 + u64::from(timescale) / 2) / u64::from(timescale);
    u32::try_from(scaled).unwrap_or(u32::MAX)
}

/// Builds file ranges for one track: chunks in `stco`/`co64` order,
/// samples per chunk from the covering `stsc` run, sizes from the table.
fn track_sample_ranges(track: &TrackInfo, data: &[u8]) -> Result<Vec<Range<usize>>> {
    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(track.sample_sizes.len())
        .map_err(|_| Error::resource("sample range allocation failed"))?;
    if track.sample_sizes.is_empty() {
        return Ok(ranges);
    }
    if track.chunk_offsets.is_empty() {
        return Err(Error::invalid("track has samples but no chunk offsets"));
    }
    if track.stsc_runs.is_empty() {
        return Err(Error::invalid("track has samples but no stsc runs"));
    }
    let mut sample_index = 0_usize;
    let mut run_index = 0_usize;
    for (chunk_zero_based, chunk_offset) in track.chunk_offsets.iter().enumerate() {
        let chunk_number = u32::try_from(chunk_zero_based + 1)
            .map_err(|_| Error::resource("chunk index overflow"))?;
        while run_index + 1 < track.stsc_runs.len()
            && track.stsc_runs[run_index + 1].0 <= chunk_number
        {
            run_index += 1;
        }
        let run = track
            .stsc_runs
            .get(run_index)
            .ok_or_else(|| Error::invalid("stsc run missing"))?;
        if chunk_number < run.0 {
            return Err(Error::invalid("stsc runs do not cover the first chunk"));
        }
        let mut offset = *chunk_offset;
        for _ in 0..run.1 {
            let size = track
                .sample_sizes
                .get(sample_index)
                .copied()
                .ok_or_else(|| Error::invalid("chunk sample count exceeds the sample table"))?;
            let start_usize = usize::try_from(offset)
                .map_err(|_| Error::invalid("sample offset does not fit"))?;
            let size_u64 = u64::from(size);
            let end = offset
                .checked_add(size_u64)
                .ok_or_else(|| Error::invalid("sample range overflows the file"))?;
            let end_usize =
                usize::try_from(end).map_err(|_| Error::invalid("sample end does not fit"))?;
            if end_usize > data.len() {
                return Err(Error::invalid("sample range out of bounds"));
            }
            ranges.push(start_usize..end_usize);
            offset = end;
            sample_index += 1;
        }
    }
    if sample_index != track.sample_sizes.len() {
        return Err(Error::invalid("sample table extends past the chunk map"));
    }
    Ok(ranges)
}

/// Parses one `infe` entry. Version 2 writers in-tree emit 16-bit item
/// ids where the current spec text uses 32-bit ids; the printable-type
/// discriminator below accepts both layouts.
fn parse_infe(payload: &[u8]) -> Result<ItemInfo> {
    let (version, flags, rest) = full_box(payload)?;
    let hidden = version >= 1 && flags & 1 == 1;
    let mut cursor = Cursor::new(rest);
    let mut item_type: Option<[u8; 4]> = None;
    let id = match version {
        0 => {
            let id = u32::from(cursor.u16()?);
            cursor.skip(2)?; // item_protection_index
            cursor.cstring();
            id
        }
        1 => {
            let id = u32::from(cursor.u16()?);
            cursor.skip(2)?;
            item_type = Some(read_fourcc(&mut cursor)?);
            id
        }
        2 | 3 => {
            if looks_like_u16_layout(rest) {
                let id = u32::from(cursor.u16()?);
                cursor.skip(2)?;
                item_type = Some(read_fourcc(&mut cursor)?);
                id
            } else {
                let id = cursor.u32()?;
                cursor.skip(2)?;
                item_type = Some(read_fourcc(&mut cursor)?);
                id
            }
        }
        _ => {
            return Err(Error::unsupported("infe version is not 0..=3"));
        }
    };
    Ok(ItemInfo {
        id,
        item_type,
        hidden,
        construction_method: 0,
        data_reference_index: 0,
        extents: Vec::new(),
    })
}

/// True when bytes 4..8 look like a printable `FourCC` (16-bit-id layout).
fn looks_like_u16_layout(rest: &[u8]) -> bool {
    rest.get(4..8).is_some_and(|kind| {
        kind.iter()
            .all(|byte| byte.is_ascii_graphic() || *byte == b' ')
    }) && rest.get(2..4).is_some_and(|prot| prot == [0, 0])
}

fn read_fourcc(cursor: &mut Cursor<'_>) -> Result<[u8; 4]> {
    let bytes = cursor.take(4)?;
    Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Parses one `ipco` property box.
fn parse_property(
    parser: &AvifParser<'_>,
    raw_box: &RawBox,
    peak: Option<u64>,
) -> Result<Property> {
    let payload = parser.content_of(&raw_box.content);
    let property = match &raw_box.kind {
        b"ispe" => {
            let (_, _, rest) = full_box(payload)?;
            let mut cursor = Cursor::new(rest);
            let width = cursor.u32()?;
            let height = cursor.u32()?;
            Property::Ispe { width, height }
        }
        b"av1C" => parse_av1c(payload).map_or(Property::Other, Property::Av1C),
        b"colr" => Property::Colr(parse_colr(payload, peak)?),
        b"irot" => match payload.first() {
            Some(byte) => Property::Irot(ImageRotation {
                angle: u16::from(byte & 0x03) * 90,
            }),
            None => Property::Other,
        },
        b"imir" => match payload.first() {
            Some(byte) => Property::Imir(ImageMirror { axis: byte & 1 }),
            None => Property::Other,
        },
        b"clap" => {
            let mut cursor = Cursor::new(payload);
            let mut values = [0_u32; 8];
            for value in &mut values {
                *value = cursor.u32()?;
            }
            let signed = |raw: u32| i32::from_be_bytes(raw.to_be_bytes());
            Property::Clap(CleanAperture {
                width_n: values[0],
                width_d: values[1],
                height_n: values[2],
                height_d: values[3],
                horiz_off_n: signed(values[4]),
                horiz_off_d: values[5],
                vert_off_n: signed(values[6]),
                vert_off_d: values[7],
            })
        }
        b"auxC" => {
            let (_, _, rest) = full_box(payload)?;
            let mut cursor = Cursor::new(rest);
            let aux_type = cursor.cstring();
            // Exact match against the known alpha URNs: an auxC type that
            // merely contains "alpha" (or names another auxiliary kind) is
            // not proof of an alpha plane.
            let alpha = ALPHA_AUX_URNS.contains(&aux_type);
            Property::AuxC { alpha }
        }
        // `pasp` and unrecognised properties are parsed and discarded.
        _ => Property::Other,
    };
    Ok(property)
}

/// Parses `av1C` per the `AV1CodecConfigurationRecord` bit packing:
/// marker(1)=1 + version(7)=1 in byte 0, profile(3) + level(5) in byte 1,
/// tier(1), `high_bitdepth(1)`, `twelve_bit(1)`, monochrome(1),
/// `subsampling_x(1)`, `subsampling_y(1)`, `chroma_sample_position(2)` in
/// byte 2, all MSB-first.
fn parse_av1c(payload: &[u8]) -> Option<Av1Config> {
    let b0 = *payload.first()?;
    let b1 = *payload.get(1)?;
    let b2 = *payload.get(2)?;
    // Marker bit must be set and the record version must be 1.
    if b0 & 0x80 == 0 || b0 & 0x7F != 1 {
        return None;
    }
    let high_bitdepth = (b2 >> 6) & 1 == 1;
    let twelve_bit = (b2 >> 5) & 1 == 1;
    let bit_depth = if high_bitdepth {
        if twelve_bit { 12 } else { 10 }
    } else {
        8
    };
    Some(Av1Config {
        profile: b1 >> 5,
        level: b1 & 0x1F,
        tier: b2 >> 7,
        bit_depth,
        monochrome: (b2 >> 4) & 1 == 1,
        chroma_subsampling_x: (b2 >> 3) & 1,
        chroma_subsampling_y: (b2 >> 2) & 1,
        chroma_sample_position: b2 & 0x03,
    })
}

/// Parses a `colr` box: `nclx`, or ICC bytes for `rICC`/`prof`.
fn parse_colr(payload: &[u8], peak: Option<u64>) -> Result<Option<ColorInformation>> {
    if payload.len() < 4 {
        return Ok(None);
    }
    let mut kind = [0_u8; 4];
    kind.copy_from_slice(&payload[..4]);
    match &kind {
        b"nclx" => {
            let mut cursor = Cursor::new(&payload[4..]);
            let color_primaries = cursor.u16()?;
            let transfer = cursor.u16()?;
            let matrix = cursor.u16()?;
            let full_range = cursor.u8()? >= 0x80;
            Ok(Some(ColorInformation::Nclx {
                color_primaries,
                transfer_characteristics: transfer,
                matrix_coefficients: matrix,
                full_range,
            }))
        }
        b"rICC" | b"prof" => {
            let profile = &payload[4..];
            if let Some(peak_limit) = peak
                && u64::try_from(profile.len()).unwrap_or(u64::MAX) > peak_limit
            {
                return Err(Error::resource("ICC profile exceeds the peak memory limit"));
            }
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(profile.len())
                .map_err(|_| Error::resource("ICC profile allocation failed"))?;
            owned.extend_from_slice(profile);
            Ok(Some(ColorInformation::IccProfile(owned)))
        }
        _ => Ok(None),
    }
}

/// Parses `ipma` into per-item 1-based property index lists, charging each
/// entry and its association payload against the shared budget as it is read.
fn parse_ipma(payload: &[u8], budget: &mut PeakBudget) -> Result<Vec<(u32, Vec<u32>)>> {
    let (version, flags, rest) = full_box(payload)?;
    if version > 1 {
        return Err(Error::unsupported("ipma version is not 0 or 1"));
    }
    // Version selects the item-id width; flag bit 0 selects the association
    // width (and therefore the property-index mask).
    let wide_associations = flags & 1 == 1;
    let mut cursor = Cursor::new(rest);
    let entry_count = cursor.u32()?;
    if u64::from(entry_count) > u64::try_from(MAX_ITEMS).unwrap_or(u64::MAX) {
        return Err(Error::resource("ipma carries too many items"));
    }
    let entry_bytes = u64::try_from(std::mem::size_of::<(u32, Vec<u32>)>()).unwrap_or(u64::MAX);
    budget.charge(
        u64::from(entry_count)
            .checked_mul(entry_bytes)
            .ok_or_else(|| Error::resource("ipma entry table size overflow"))?,
        "ipma entries",
    )?;
    let mut associations = Vec::new();
    associations
        .try_reserve(usize::try_from(entry_count).unwrap_or(usize::MAX))
        .map_err(|_| Error::resource("ipma entry allocation failed"))?;
    for _ in 0..entry_count {
        let item_id = if version == 1 {
            cursor.u32()?
        } else {
            u32::from(cursor.u16()?)
        };
        let assoc_count = cursor.u8()?;
        let mut indexes = Vec::new();
        if assoc_count > 0 {
            budget.charge(u64::from(assoc_count) * 4, "ipma associations")?;
            indexes
                .try_reserve(usize::from(assoc_count))
                .map_err(|_| Error::resource("ipma association allocation failed"))?;
        }
        for _ in 0..assoc_count {
            let raw = if wide_associations {
                u32::from(cursor.u16()?)
            } else {
                u32::from(cursor.u8()?)
            };
            let property_index = if wide_associations {
                raw & 0x7FFF
            } else {
                raw & 0x7F
            };
            if property_index > 0 {
                indexes.push(property_index);
            }
        }
        associations.push((item_id, indexes));
    }
    Ok(associations)
}

/// Parses `iloc` versions 0, 1 and 2 into merged item records.
fn parse_iloc(payload: &[u8], budget: &mut PeakBudget) -> Result<Vec<ItemInfo>> {
    let (version, _, rest) = full_box(payload)?;
    if version > 2 {
        return Err(Error::unsupported("iloc version is not 0..=2"));
    }
    let mut cursor = Cursor::new(rest);
    let nibbles = cursor.take(2)?;
    let offset_size = usize::from(nibbles[0] >> 4);
    let length_size = usize::from(nibbles[0] & 0x0F);
    let base_offset_size = usize::from(nibbles[1] >> 4);
    let index_size = if version == 0 {
        0
    } else {
        usize::from(nibbles[1] & 0x0F)
    };
    if offset_size > 8 || length_size > 8 || base_offset_size > 8 || index_size > 8 {
        return Err(Error::unsupported("iloc field wider than 64 bits"));
    }
    let entry_count = if version == 2 {
        usize::try_from(cursor.u32()?)
            .map_err(|_| Error::resource("iloc item count does not fit"))?
    } else {
        usize::from(cursor.u16()?)
    };
    if entry_count > MAX_ITEMS {
        return Err(Error::resource("iloc declares too many items"));
    }
    let mut items = Vec::new();
    let item_bytes = u64::try_from(entry_count)
        .unwrap_or(u64::MAX)
        .checked_mul(u64::try_from(std::mem::size_of::<ItemInfo>()).unwrap_or(u64::MAX))
        .ok_or_else(|| Error::resource("iloc item table size overflow"))?;
    budget.charge(item_bytes, "iloc item table")?;
    items
        .try_reserve_exact(entry_count)
        .map_err(|_| Error::resource("iloc item allocation failed"))?;
    let mut total_extents: usize = 0;
    for _ in 0..entry_count {
        let id = if version == 2 {
            cursor.u32()?
        } else {
            u32::from(cursor.u16()?)
        };
        let construction_method = if version == 0 { 0 } else { cursor.u16()? };
        let data_reference_index = cursor.u16()?;
        let base_offset = cursor.uint_n(base_offset_size)?;
        let extent_count = usize::from(cursor.u16()?);
        total_extents = total_extents
            .checked_add(extent_count)
            .ok_or_else(|| Error::resource("iloc extent count overflows"))?;
        if total_extents > MAX_EXTENTS {
            return Err(Error::resource("iloc declares too many extents"));
        }
        let mut extents = Vec::new();
        let extent_bytes = u64::try_from(extent_count)
            .unwrap_or(u64::MAX)
            .checked_mul(u64::try_from(std::mem::size_of::<Extent>()).unwrap_or(u64::MAX))
            .ok_or_else(|| Error::resource("iloc extent table size overflow"))?;
        budget.charge(extent_bytes, "iloc extent table")?;
        extents
            .try_reserve_exact(extent_count)
            .map_err(|_| Error::resource("iloc extent allocation failed"))?;
        for _ in 0..extent_count {
            if version >= 1 && index_size > 0 {
                cursor.skip(index_size)?;
            }
            let offset = cursor.uint_n(offset_size)?;
            let (length, length_to_eof) = if length_size == 0 {
                (0, true)
            } else {
                (cursor.uint_n(length_size)?, false)
            };
            extents.push(Extent {
                base_offset,
                offset,
                length,
                length_to_eof,
            });
        }
        items.push(ItemInfo {
            id,
            item_type: None,
            hidden: false,
            construction_method,
            data_reference_index,
            extents,
        });
    }
    Ok(items)
}

/// Parses a grid item payload into its output geometry.
fn parse_grid_payload(payload: &[u8]) -> Result<GridConfig> {
    if payload.len() < 4 {
        return Err(Error::invalid("truncated grid payload"));
    }
    let flags = payload[1];
    let rows = u32::from(payload[2]) + 1;
    let cols = u32::from(payload[3]) + 1;
    let wide = flags & 1 == 1;
    let need = if wide { 12 } else { 8 };
    if payload.len() < need {
        return Err(Error::invalid("truncated grid output dimensions"));
    }
    let (output_width, output_height) = if wide {
        let w = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
        let h = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]);
        (w, h)
    } else {
        let w = u32::from(u16::from_be_bytes([payload[4], payload[5]]));
        let h = u32::from(u16::from_be_bytes([payload[6], payload[7]]));
        (w, h)
    };
    if output_width == 0 || output_height == 0 {
        return Err(Error::invalid("grid output dimensions are zero"));
    }
    Ok(GridConfig {
        output_width,
        output_height,
        rows,
        cols,
    })
}

fn parse_stsd_first_entry(rest: &[u8]) -> Result<(Option<[u8; 4]>, bool)> {
    let mut cursor = Cursor::new(rest);
    let entry_count = cursor.u32()?;
    if entry_count == 0 {
        return Ok((None, false));
    }
    let entry_start = cursor.pos;
    let size = cursor.u32()?;
    let mut kind = [0_u8; 4];
    kind.copy_from_slice(cursor.take(4)?);
    let entry_end = entry_start
        .checked_add(usize::try_from(size).unwrap_or(usize::MAX))
        .ok_or_else(|| Error::invalid("stsd entry size overflows"))?;
    if size < 8 || entry_end > rest.len() {
        return Err(Error::invalid("stsd entry extends past the box"));
    }
    // The sample entry may declare its auxiliary type with an `auxi` box
    // (fastconv's own AVIF sequence muxer does this for alpha tracks). The
    // fixed VisualSampleEntry header is 78 bytes before the child boxes.
    let mut alpha = false;
    let child_start = entry_start.saturating_add(8).saturating_add(78);
    for raw in BoxIter::new(rest, child_start, entry_end, false) {
        let raw_box = raw?;
        if raw_box.kind == *b"auxi" {
            let (_, _, aux_rest) = full_box(&rest[raw_box.content])?;
            let mut aux_cursor = Cursor::new(aux_rest);
            alpha = ALPHA_AUX_URNS.contains(&aux_cursor.cstring());
        }
    }
    Ok((Some(kind), alpha))
}

fn parse_stts_durations(rest: &[u8], peak: Option<u64>) -> Result<Vec<u32>> {
    let mut cursor = Cursor::new(rest);
    let entry_count = cursor.u32()?;
    let mut total: u64 = 0;
    let mut durations = Vec::new();
    for _ in 0..entry_count {
        let count = cursor.u32()?;
        cursor.u32()?;
        total = total
            .checked_add(u64::from(count))
            .ok_or_else(|| Error::resource("stts sample count overflows"))?;
        if total > MAX_SAMPLES {
            return Err(Error::resource("stts expands past the sample cap"));
        }
        if let Some(peak_limit) = peak
            && total * 4 > peak_limit
        {
            return Err(Error::resource(
                "stts durations exceed the peak memory limit",
            ));
        }
    }
    durations
        .try_reserve_exact(usize::try_from(total).unwrap_or(usize::MAX))
        .map_err(|_| Error::resource("stts duration allocation failed"))?;
    let mut cursor = Cursor::new(rest);
    cursor.u32()?;
    for _ in 0..entry_count {
        let count = cursor.u32()?;
        let delta = cursor.u32()?;
        for _ in 0..count {
            durations.push(delta);
        }
    }
    Ok(durations)
}

fn parse_stsz(rest: &[u8], peak: Option<u64>) -> Result<Vec<u32>> {
    let mut cursor = Cursor::new(rest);
    let sample_size = cursor.u32()?;
    let count = cursor.u32()?;
    if u64::from(count) > MAX_SAMPLES {
        return Err(Error::resource("stsz sample count exceeds the hard cap"));
    }
    // A constant-size table carries no per-entry payload to bound the
    // allocation, so charge the expanded table against the peak instead.
    if sample_size != 0
        && let Some(peak_limit) = peak
    {
        let table_bytes = u64::from(count)
            .checked_mul(4)
            .ok_or_else(|| Error::resource("stsz sample table size overflow"))?;
        if table_bytes > peak_limit {
            return Err(Error::resource(
                "stsz sample table exceeds the peak memory limit",
            ));
        }
    }
    let count_usize =
        usize::try_from(count).map_err(|_| Error::resource("stsz sample count does not fit"))?;
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(count_usize)
        .map_err(|_| Error::resource("stsz allocation failed"))?;
    if sample_size != 0 {
        // Capacity was reserved exactly above, so this fill cannot grow
        // the allocation (R-MEM-02: no infallible `resize` on media paths).
        sizes.extend(std::iter::repeat_n(sample_size, count_usize));
        return Ok(sizes);
    }
    for _ in 0..count {
        sizes.push(cursor.u32()?);
    }
    Ok(sizes)
}

fn parse_stz2(rest: &[u8], peak: Option<u64>) -> Result<Vec<u32>> {
    let mut cursor = Cursor::new(rest);
    cursor.skip(3)?;
    let field_size = cursor.u8()?;
    let count = cursor.u32()?;
    if u64::from(count) > MAX_SAMPLES {
        return Err(Error::resource("stz2 sample count exceeds the hard cap"));
    }
    if ![4_u8, 8, 16].contains(&field_size) {
        return Err(Error::unsupported("stz2 field size is not 4, 8 or 16"));
    }
    let packed = cursor.take(cursor.remaining())?;
    let needed_bits = u64::from(count) * u64::from(field_size);
    let needed_bytes = needed_bits.div_ceil(8);
    if needed_bytes > u64::try_from(packed.len()).unwrap_or(u64::MAX) {
        return Err(Error::invalid("stz2 table exceeds its box payload"));
    }
    let count_usize =
        usize::try_from(count).map_err(|_| Error::resource("stz2 sample count does not fit"))?;
    // The packed payload is bounded above, but the expanded table is four
    // bytes per sample: charge that expansion against the peak cap.
    let table_bytes = u64::from(count)
        .checked_mul(4)
        .ok_or_else(|| Error::resource("stz2 expansion size overflow"))?;
    charge_peak(peak, table_bytes, "stz2 sample table")?;
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(count_usize)
        .map_err(|_| Error::resource("stz2 allocation failed"))?;
    for index in 0..count_usize {
        let bit_pos = index * usize::from(field_size);
        let byte_pos = bit_pos / 8;
        let value = match field_size {
            4 => {
                let shift = 8 - (4 + (bit_pos % 8));
                u32::from((packed[byte_pos] >> shift) & 0x0F)
            }
            8 => u32::from(packed[byte_pos]),
            _ => {
                let high = packed.get(byte_pos).copied().unwrap_or(0);
                let low = packed.get(byte_pos + 1).copied().unwrap_or(0);
                (u32::from(high) << 8) | u32::from(low)
            }
        };
        sizes.push(value);
    }
    Ok(sizes)
}

fn parse_stsc(rest: &[u8]) -> Result<Vec<(u32, u32)>> {
    let mut cursor = Cursor::new(rest);
    let entry_count = cursor.u32()?;
    let mut runs = Vec::new();
    for _ in 0..entry_count {
        let first_chunk = cursor.u32()?;
        let samples_per_chunk = cursor.u32()?;
        cursor.skip(4)?;
        runs.push((first_chunk, samples_per_chunk));
    }
    Ok(runs)
}

fn parse_chunk_offsets(rest: &[u8], wide: bool) -> Result<Vec<u64>> {
    let mut cursor = Cursor::new(rest);
    let entry_count = cursor.u32()?;
    let record = if wide { 8 } else { 4 };
    let needed = u64::from(entry_count) * record;
    let available = u64::try_from(rest.len() - 4).unwrap_or(u64::MAX);
    if needed > available {
        return Err(Error::invalid("chunk offset table exceeds its box payload"));
    }
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(
            usize::try_from(entry_count)
                .map_err(|_| Error::resource("chunk offset count does not fit"))?,
        )
        .map_err(|_| Error::resource("chunk offset allocation failed"))?;
    for _ in 0..entry_count {
        offsets.push(if wide {
            cursor.u64()?
        } else {
            u64::from(cursor.u32()?)
        });
    }
    Ok(offsets)
}
