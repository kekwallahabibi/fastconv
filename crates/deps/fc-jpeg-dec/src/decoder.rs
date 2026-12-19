//! T.81 marker parsing, entropy decoding (baseline and progressive), and
//! colour conversion. Written from the specification; see the crate-level
//! documentation for the supported subset and the resource caps.

use crate::{ColorSpace, DecoderOptions, Error, JpegInfo};

/// Hard pixel cap for one frame (matches fastconv's still-image cap).
pub(crate) const MAX_PIXELS: usize = 128 * 1024 * 1024;
/// Cap on buffered input bytes read from the source stream.
pub(crate) const MAX_INPUT_BYTES: usize = 512 * 1024 * 1024;
/// Cap on the summed progressive coefficient buffer (i16 elements).
pub(crate) const MAX_COEFF_ELEMENTS: usize = 1 << 28;

/// Zigzag scan order: `ZIGZAG[k]` is the raster index of the k-th
/// coefficient in zigzag order (ITU-T T.81 Annex A).
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Inverse of [`ZIGZAG`]: `INV_ZIGZAG[raster]` is the zigzag position.
/// Derived at compile time so the two tables can never drift apart.
const INV_ZIGZAG: [usize; 64] = {
    let mut inverse = [0_usize; 64];
    let mut k = 0;
    while k < ZIGZAG.len() {
        inverse[ZIGZAG[k]] = k;
        k += 1;
    }
    inverse
};

fn format_err(reason: &'static str) -> Error {
    Error::Format(reason)
}
fn limit_err(reason: &'static str) -> Error {
    Error::Limit(reason)
}
fn unsupported_err(reason: &'static str) -> Error {
    Error::Unsupported(reason)
}

// ---------------------------------------------------------------------------
// Header snapshot shared with the public decoder type.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(crate) struct HeaderSnapshot {
    pub(crate) info: JpegInfo,
    pub(crate) input_colorspace: ColorSpace,
}

// ---------------------------------------------------------------------------
// Frame / component model.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct ComponentDef {
    id: u8,
    h_factor: usize,
    v_factor: usize,
    quant_table: usize,
}

#[derive(Debug)]
struct Component {
    def: ComponentDef,
    width_samples: usize,
    height_samples: usize,
    /// Block-grid dimensions used for the coefficient buffer (MCU-padded).
    blocks_x: usize,
    blocks_y: usize,
    /// Block-grid dimensions of the actual image samples.
    image_blocks_x: usize,
    image_blocks_y: usize,
    coeffs: Vec<i16>,
    plane: Vec<u8>,
}

#[derive(Debug)]
struct Frame {
    width: usize,
    height: usize,
    components: Vec<Component>,
    h_max: usize,
    v_max: usize,
    progressive: bool,
}

#[derive(Debug, Default)]
struct Tables {
    quant: [Option<QuantTable>; 4],
    dc: [Option<HuffmanTable>; 4],
    ac: [Option<HuffmanTable>; 4],
}

#[derive(Debug, Clone, Copy)]
struct QuantTable {
    /// Values in zigzag order.
    values: [u16; 64],
    /// True when the table used 16-bit entries (unsupported when referenced).
    bits16: bool,
}

// ---------------------------------------------------------------------------
// Huffman decoding (canonical codes from DHT, T.81 Annex C).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HuffmanTable {
    mincode: [i32; 17],
    maxcode: [i32; 17],
    valptr: [i32; 17],
    symbols: Vec<u8>,
}

impl HuffmanTable {
    fn build(counts: &[u8; 16], symbols: Vec<u8>) -> Result<Self, Error> {
        let mut table = Self {
            mincode: [0; 17],
            maxcode: [-1; 17],
            valptr: [0; 17],
            symbols,
        };
        let mut code: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=16_usize {
            let count = i32::from(counts[len - 1]);
            if count > 0
                && code
                    .checked_add(count)
                    .is_none_or(|end| end > (1_i32 << len))
            {
                return Err(format_err("oversubscribed Huffman table"));
            }
            table.valptr[len] = index;
            table.mincode[len] = code;
            code += count;
            table.maxcode[len] = if count > 0 { code - 1 } else { -1 };
            index += count;
            code <<= 1;
        }
        Ok(table)
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u8, Error> {
        let mut code: i32 = i32::from(reader.get_bit()?);
        let mut len = 1_usize;
        while len <= 16 && (self.maxcode[len] < 0 || code > self.maxcode[len]) {
            code = (code << 1) | i32::from(reader.get_bit()?);
            len += 1;
        }
        if len > 16 {
            // Lenient mode pads truncated scans with one-bits; the all-ones
            // path may not be a valid code. Recover with a zero symbol
            // (DC size 0 / AC end-of-block) instead of failing.
            if reader.strict {
                return Err(format_err("invalid Huffman code"));
            }
            return Ok(0);
        }
        let offset = code - self.mincode[len] + self.valptr[len];
        let idx = usize::try_from(offset).unwrap_or(usize::MAX);
        match self.symbols.get(idx).copied() {
            Some(symbol) => Ok(symbol),
            None if !reader.strict => Ok(0),
            None => Err(format_err("invalid Huffman code")),
        }
    }
}

// ---------------------------------------------------------------------------
// Entropy bit reader over one scan's data (T.81 Annex B byte stuffing,
// restart markers, fill bits).
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_acc: u32,
    bits_left: u32,
    strict: bool,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize, strict: bool) -> Self {
        Self {
            data,
            pos,
            bit_acc: 0,
            bits_left: 0,
            strict,
        }
    }

    fn load_byte(&mut self) -> Result<(), Error> {
        loop {
            let Some(&byte) = self.data.get(self.pos) else {
                if self.strict {
                    return Err(format_err("truncated entropy data"));
                }
                self.bit_acc = 0xFF;
                self.bits_left = 8;
                return Ok(());
            };
            if byte != 0xFF {
                self.pos += 1;
                self.bit_acc = u32::from(byte);
                self.bits_left = 8;
                return Ok(());
            }
            let Some(&next) = self.data.get(self.pos + 1) else {
                if self.strict {
                    return Err(format_err("truncated entropy data"));
                }
                self.bit_acc = 0xFF;
                self.bits_left = 8;
                return Ok(());
            };
            if next == 0x00 {
                // Byte-stuffed 0xFF data byte.
                self.pos += 2;
                self.bit_acc = 0xFF;
                self.bits_left = 8;
                return Ok(());
            }
            if next == 0xFF {
                // Fill byte: skip one 0xFF and re-examine.
                self.pos += 1;
                continue;
            }
            // A real marker: the scan ended early.
            if self.strict {
                return Err(format_err("truncated entropy data"));
            }
            self.bit_acc = 0xFF;
            self.bits_left = 8;
            return Ok(());
        }
    }

    #[inline]
    fn get_bit(&mut self) -> Result<bool, Error> {
        if self.bits_left == 0 {
            self.load_byte()?;
        }
        self.bits_left -= 1;
        Ok((self.bit_acc >> self.bits_left) & 1 == 1)
    }

    fn get_bits(&mut self, count: u32) -> Result<u32, Error> {
        let mut value: u32 = 0;
        for _ in 0..count {
            value = (value << 1) | u32::from(self.get_bit()?);
        }
        Ok(value)
    }

    /// Discard bits up to the next byte boundary (restart alignment).
    fn align(&mut self) {
        self.bits_left = 0;
        self.bit_acc = 0;
    }

    /// Consume the expected restart marker after aligning.
    fn restart(&mut self, expected: u8) -> Result<(), Error> {
        self.align();
        let mut idx = self.pos;
        while self.data.get(idx).copied() == Some(0xFF) {
            idx += 1;
        }
        let Some(&marker) = self.data.get(idx) else {
            if self.strict {
                return Err(format_err("missing restart marker"));
            }
            return Ok(());
        };
        if self.pos == idx || !(0xD0..=0xD7).contains(&marker) {
            // Not at a marker (or no marker): strict rejects, lenient continues.
            if self.strict {
                return Err(format_err("missing restart marker"));
            }
            return Ok(());
        }
        if marker != 0xD0 + expected {
            return Err(format_err("restart marker out of sequence"));
        }
        self.pos = idx + 1;
        Ok(())
    }

    /// Byte position for the outer marker parser after this scan.
    fn finish_pos(&mut self) -> usize {
        self.align();
        self.pos
    }
}

/// Sign-extension of a received magnitude (T.81 `EXTEND`).
fn extend(value: u32, bits: u32) -> i32 {
    if bits == 0 {
        return 0;
    }
    let threshold = 1_i32 << (bits - 1);
    let raw = i32::try_from(value).unwrap_or(i32::MAX);
    if raw < threshold {
        raw - ((1_i32 << bits) - 1)
    } else {
        raw
    }
}

// ---------------------------------------------------------------------------
// Marker-level parsing.
// ---------------------------------------------------------------------------

struct MarkerReader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SOFKind {
    Baseline,
    ExtendedSequential,
    Progressive,
}

impl MarkerReader<'_> {
    fn next_marker(&mut self) -> Result<u8, Error> {
        let first = self
            .data
            .get(self.pos)
            .copied()
            .ok_or_else(|| format_err("unexpected end of JPEG stream"))?;
        if first != 0xFF {
            return Err(format_err("expected JPEG marker"));
        }
        let mut idx = self.pos + 1;
        loop {
            let marker = self
                .data
                .get(idx)
                .copied()
                .ok_or_else(|| format_err("truncated JPEG marker"))?;
            if marker != 0xFF {
                self.pos = idx + 1;
                return Ok(marker);
            }
            idx += 1;
        }
    }

    /// Read a length-prefixed segment body starting after the marker.
    /// Returns `(payload_start, payload_len)` and advances past the segment.
    fn segment(&mut self) -> Result<(usize, usize), Error> {
        let hi = self
            .data
            .get(self.pos)
            .copied()
            .ok_or_else(|| format_err("truncated segment header"))?;
        let lo = self
            .data
            .get(self.pos + 1)
            .copied()
            .ok_or_else(|| format_err("truncated segment header"))?;
        let total = usize::from(u16::from_be_bytes([hi, lo]));
        if total < 2 {
            return Err(format_err("invalid segment length"));
        }
        let payload_start = self.pos + 2;
        let payload_len = total - 2;
        let end = payload_start
            .checked_add(payload_len)
            .ok_or_else(|| format_err("invalid segment length"))?;
        if end > self.data.len() {
            return Err(format_err("segment extends past end of stream"));
        }
        self.pos = end;
        Ok((payload_start, payload_len))
    }

    fn byte_at(&self, index: usize) -> Result<u8, Error> {
        self.data
            .get(index)
            .copied()
            .ok_or_else(|| format_err("segment payload truncated"))
    }

    fn u16_at(&self, index: usize) -> Result<u16, Error> {
        let hi = self.byte_at(index)?;
        let lo = self.byte_at(index + 1)?;
        Ok(u16::from_be_bytes([hi, lo]))
    }
}

fn sof_kind(marker: u8) -> Option<SOFKind> {
    match marker {
        0xC0 => Some(SOFKind::Baseline),
        0xC1 => Some(SOFKind::ExtendedSequential),
        0xC2 => Some(SOFKind::Progressive),
        _ => None,
    }
}

fn is_unsupported_frame_marker(marker: u8) -> bool {
    // SOF3, SOF5-7, SOF9-11, SOF13-15 (lossless / differential / arithmetic),
    // DAC (0xCC), DHP (0xDE), EXP (0xDF).
    matches!(
        marker,
        0xC3 | 0xC5..=0xC7 | 0xC9..=0xCF | 0xDE | 0xDF
    )
}

fn parse_quant_segment(
    reader: &MarkerReader<'_>,
    start: usize,
    len: usize,
    tables: &mut Tables,
) -> Result<(), Error> {
    let mut offset = start;
    let end = start + len;
    while offset < end {
        let info = reader.byte_at(offset)?;
        offset += 1;
        let precision16 = info >> 4 != 0;
        let table_id = usize::from(info & 0x0F);
        if table_id > 3 {
            return Err(format_err("quantization table id out of range"));
        }
        let mut values = [0_u16; 64];
        if precision16 {
            for slot in &mut values {
                *slot = reader.u16_at(offset)?;
                offset += 2;
            }
        } else {
            for slot in &mut values {
                *slot = u16::from(reader.byte_at(offset)?);
                offset += 1;
            }
        }
        if offset > end {
            return Err(format_err("quantization segment truncated"));
        }
        tables.quant[table_id] = Some(QuantTable {
            values,
            bits16: precision16,
        });
    }
    Ok(())
}

fn parse_huffman_segment(
    reader: &MarkerReader<'_>,
    start: usize,
    len: usize,
    tables: &mut Tables,
) -> Result<(), Error> {
    let mut offset = start;
    let end = start + len;
    while offset < end {
        let info = reader.byte_at(offset)?;
        offset += 1;
        let class_ac = info >> 4 != 0;
        let table_id = usize::from(info & 0x0F);
        if table_id > 3 {
            return Err(format_err("Huffman table id out of range"));
        }
        let mut counts = [0_u8; 16];
        let mut total = 0_usize;
        for slot in &mut counts {
            let count = reader.byte_at(offset)?;
            offset += 1;
            *slot = count;
            total += usize::from(count);
        }
        if total > 256 {
            return Err(format_err("Huffman table has too many symbols"));
        }
        let mut symbols = Vec::with_capacity(total);
        for _ in 0..total {
            symbols.push(reader.byte_at(offset)?);
            offset += 1;
        }
        if offset > end {
            return Err(format_err("Huffman segment truncated"));
        }
        let table = HuffmanTable::build(&counts, symbols)?;
        if class_ac {
            tables.ac[table_id] = Some(table);
        } else {
            tables.dc[table_id] = Some(table);
        }
    }
    Ok(())
}

fn parse_adobe(
    data: &[u8],
    start: usize,
    len: usize,
    adobe_transform: &mut Option<u8>,
) -> Result<(), Error> {
    if len >= 12 && data.get(start..start + 5) == Some(b"Adobe") {
        let transform = data
            .get(start + 11)
            .copied()
            .ok_or_else(|| format_err("Adobe segment truncated"))?;
        *adobe_transform = Some(transform);
    }
    Ok(())
}

fn parse_component_defs(
    reader: &MarkerReader<'_>,
    start: usize,
    count: usize,
) -> Result<(Vec<ComponentDef>, usize, usize), Error> {
    let mut defs: Vec<ComponentDef> = Vec::with_capacity(count);
    let mut h_max = 1_usize;
    let mut v_max = 1_usize;
    for i in 0..count {
        let base = start + 6 + i * 3;
        let id = reader.byte_at(base)?;
        let sampling = reader.byte_at(base + 1)?;
        let quant_table = usize::from(reader.byte_at(base + 2)?);
        let h_factor = usize::from(sampling >> 4);
        let v_factor = usize::from(sampling & 0x0F);
        if !(1..=4).contains(&h_factor) || !(1..=4).contains(&v_factor) {
            return Err(format_err("invalid sampling factor in SOF"));
        }
        if quant_table > 3 {
            return Err(format_err("quantization table id out of range"));
        }
        if defs.iter().any(|def: &ComponentDef| def.id == id) {
            return Err(format_err("duplicate component id in SOF"));
        }
        h_max = h_max.max(h_factor);
        v_max = v_max.max(v_factor);
        defs.push(ComponentDef {
            id,
            h_factor,
            v_factor,
            quant_table,
        });
    }
    Ok((defs, h_max, v_max))
}

fn parse_frame(
    reader: &MarkerReader<'_>,
    start: usize,
    len: usize,
    kind: SOFKind,
    options: &DecoderOptions,
) -> Result<Frame, Error> {
    let precision = reader.byte_at(start)?;
    if precision != 8 {
        return Err(unsupported_err("only 8-bit sample precision is supported"));
    }
    let height = usize::from(reader.u16_at(start + 1)?);
    let width = usize::from(reader.u16_at(start + 3)?);
    let count = usize::from(reader.byte_at(start + 5)?);
    if width == 0 || height == 0 {
        return Err(format_err("JPEG frame has a zero dimension"));
    }
    if len != 6usize.checked_add(count.saturating_mul(3)).unwrap_or(0) {
        return Err(format_err("bad SOF segment length"));
    }
    match count {
        1 | 3 | 4 => {}
        2 => return Err(unsupported_err("two-component JPEG is not supported")),
        _ => return Err(format_err("invalid component count in SOF")),
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| limit_err("JPEG pixel count overflows"))?;
    if pixels > MAX_PIXELS {
        return Err(limit_err("JPEG pixel count exceeds the decoder limit"));
    }
    if options.max_width.is_some_and(|max| width > max)
        || options.max_height.is_some_and(|max| height > max)
    {
        return Err(limit_err("JPEG dimensions exceed the configured maximum"));
    }

    let (defs, h_max, v_max) = parse_component_defs(reader, start, count)?;

    let mcus_x = ceil_div(width, 8 * h_max);
    let mcus_y = ceil_div(height, 8 * v_max);
    let mut components = Vec::with_capacity(count);
    let mut total_coeffs: usize = 0;
    for def in defs {
        let width_samples = ceil_div(width * def.h_factor, h_max);
        let height_samples = ceil_div(height * def.v_factor, v_max);
        let image_blocks_x = ceil_div(width_samples, 8);
        let image_blocks_y = ceil_div(height_samples, 8);
        // Interleaved scans pad to whole MCUs; size the buffer for the max.
        let blocks_x = image_blocks_x.max(mcus_x * def.h_factor);
        let blocks_y = image_blocks_y.max(mcus_y * def.v_factor);
        let elems = blocks_x
            .checked_mul(blocks_y)
            .and_then(|blocks| blocks.checked_mul(64))
            .ok_or_else(|| limit_err("JPEG coefficient buffer overflows"))?;
        total_coeffs = total_coeffs
            .checked_add(elems)
            .ok_or_else(|| limit_err("JPEG coefficient buffer overflows"))?;
        if total_coeffs > MAX_COEFF_ELEMENTS {
            return Err(limit_err(
                "JPEG coefficient buffer exceeds the decoder limit",
            ));
        }
        components.push(Component {
            def,
            width_samples,
            height_samples,
            blocks_x,
            blocks_y,
            image_blocks_x,
            image_blocks_y,
            // Coefficient storage is allocated lazily by the full decoder;
            // header-only probing must not allocate it.
            coeffs: Vec::new(),
            plane: Vec::new(),
        });
    }

    Ok(Frame {
        width,
        height,
        components,
        h_max,
        v_max,
        progressive: matches!(kind, SOFKind::Progressive),
    })
}

const fn ceil_div(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor)
}

/// Input colour space from component ids and the Adobe transform byte.
/// Explicit component-id sets win over APP14; APP14 wins over the defaults
/// (3-component: YCbCr, 4-component: YCCK, the libjpeg convention).
fn input_colorspace(frame: &Frame, adobe_transform: Option<u8>) -> ColorSpace {
    let ids: Vec<u8> = frame.components.iter().map(|c| c.def.id).collect();
    match ids.len() {
        1 => ColorSpace::Luma,
        3 => {
            if ids == *b"RGB" || adobe_transform == Some(0) {
                ColorSpace::RGB
            } else {
                ColorSpace::YCbCr
            }
        }
        4 => {
            if ids == *b"YCCK" || adobe_transform == Some(2) {
                ColorSpace::YCCK
            } else {
                // Explicit CMYK ids, an Adobe transform of 0, or no APP14 at
                // all: libjpeg assumes plain CMYK here.
                ColorSpace::CMYK
            }
        }
        _ => ColorSpace::YCbCr,
    }
}

/// Parse markers up to (and including) the first SOS header.
pub(crate) fn parse_headers(
    data: &[u8],
    options: &DecoderOptions,
) -> Result<HeaderSnapshot, Error> {
    let mut reader = MarkerReader { data, pos: 0 };
    let soi = reader.next_marker()?;
    if soi != 0xD8 {
        return Err(format_err("JPEG stream does not start with SOI"));
    }
    let mut tables = Tables::default();
    let mut frame: Option<Frame> = None;
    let mut adobe_transform: Option<u8> = None;
    loop {
        let marker = reader.next_marker()?;
        match marker {
            0xDA => {
                let frame_ref = frame.as_ref().ok_or_else(|| format_err("SOS before SOF"))?;
                let (start, len) = reader.segment()?;
                parse_sos_header(data, start, len, frame_ref)?;
                let cs = input_colorspace(frame_ref, adobe_transform);
                return Ok(HeaderSnapshot {
                    info: JpegInfo {
                        width: u16::try_from(frame_ref.width).unwrap_or(u16::MAX),
                        height: u16::try_from(frame_ref.height).unwrap_or(u16::MAX),
                    },
                    input_colorspace: cs,
                });
            }
            0xD9 => return Err(format_err("JPEG ended before any scan")),
            0x01 | 0xD0..=0xD7 => {}
            0xD8 => return Err(format_err("duplicate SOI marker")),
            0xDB => {
                let (start, len) = reader.segment()?;
                parse_quant_segment(&reader, start, len, &mut tables)?;
            }
            0xC4 => {
                let (start, len) = reader.segment()?;
                parse_huffman_segment(&reader, start, len, &mut tables)?;
            }
            0xDC => {
                reader.segment()?;
            }
            0xC0..=0xC2 => {
                if frame.is_some() {
                    // A second SOF in one stream: hierarchical JPEG support
                    // is out of scope.
                    return Err(unsupported_err("multiple frames in one JPEG stream"));
                }
                let (start, len) = reader.segment()?;
                let kind = sof_kind(marker).ok_or_else(|| format_err("unknown SOF marker"))?;
                frame = Some(parse_frame(&reader, start, len, kind, options)?);
            }
            0xEE => {
                let (start, len) = reader.segment()?;
                parse_adobe(data, start, len, &mut adobe_transform)?;
            }
            marker if is_unsupported_frame_marker(marker) => {
                return Err(unsupported_err("unsupported JPEG frame type"));
            }
            _ => {
                reader.segment()?;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scan (SOS) decoding.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct ScanComponent {
    component_index: usize,
    dc_table: usize,
    ac_table: usize,
}

#[derive(Debug, Clone, Copy)]
enum ScanKind {
    Baseline,
    DcFirst { point: u32 },
    DcRefine { point: u32 },
    AcFirst { ss: usize, se: usize, point: u32 },
    AcRefine { ss: usize, se: usize, point: u32 },
}

#[derive(Debug)]
struct Scan {
    components: Vec<ScanComponent>,
    kind: ScanKind,
}

fn parse_sos_header(
    data: &[u8],
    start: usize,
    len: usize,
    frame: &Frame,
) -> Result<(Vec<ScanComponent>, usize, usize, u32, u32), Error> {
    let get = |index: usize| -> Result<u8, Error> {
        data.get(index)
            .copied()
            .ok_or_else(|| format_err("SOS segment truncated"))
    };
    let count = usize::from(get(start)?);
    if count == 0 || count > 4 || count > frame.components.len() {
        return Err(format_err("invalid component count in SOS"));
    }
    // Payload: Ns(1) + 2*Ns component bytes + Ss,Se,Ah/Al(3).
    if len != 1 + count * 2 + 3 {
        return Err(format_err("bad SOS segment length"));
    }
    let mut components = Vec::with_capacity(count);
    for i in 0..count {
        let base = start + 1 + i * 2;
        let id = get(base)?;
        let tables_byte = get(base + 1)?;
        let component_index = frame
            .components
            .iter()
            .position(|c| c.def.id == id)
            .ok_or_else(|| format_err("SOS references unknown component"))?;
        if components
            .iter()
            .any(|c: &ScanComponent| c.component_index == component_index)
        {
            return Err(format_err("duplicate component in SOS"));
        }
        let dc_table = usize::from(tables_byte >> 4);
        let ac_table = usize::from(tables_byte & 0x0F);
        if dc_table > 3 || ac_table > 3 {
            return Err(format_err("Huffman table id out of range"));
        }
        components.push(ScanComponent {
            component_index,
            dc_table,
            ac_table,
        });
    }
    let tail = start + 1 + count * 2;
    let ss = usize::from(get(tail)?);
    let se = usize::from(get(tail + 1)?);
    let ah_al = get(tail + 2)?;
    let ah = u32::from(ah_al >> 4);
    let al = u32::from(ah_al & 0x0F);
    Ok((components, ss, se, ah, al))
}

fn store_coeff(component: &mut Component, index: usize, value: i32) -> Result<(), Error> {
    let stored = i16::try_from(value).map_err(|_| format_err("coefficient out of range"))?;
    let slot = component
        .coeffs
        .get_mut(index)
        .ok_or_else(|| format_err("coefficient index out of range"))?;
    *slot = stored;
    Ok(())
}

fn coeff_at(component: &Component, index: usize) -> i32 {
    i32::from(component.coeffs.get(index).copied().unwrap_or(0))
}

fn block_offset(component: &Component, bx: usize, by: usize) -> usize {
    (by * component.blocks_x + bx) * 64
}

fn check_dc_value(value: i32) -> Result<(), Error> {
    if !(-8192..=8191).contains(&value) {
        return Err(format_err("DC coefficient out of range"));
    }
    Ok(())
}

/// Decode the DC term of one baseline/first block.
fn decode_dc_term(
    reader: &mut BitReader<'_>,
    table: &HuffmanTable,
    pred: &mut i32,
) -> Result<i32, Error> {
    let size = u32::from(table.decode(reader)?);
    if size > 11 {
        return Err(format_err("DC size category out of range"));
    }
    let diff = if size == 0 {
        0
    } else {
        extend(reader.get_bits(size)?, size)
    };
    *pred = pred
        .checked_add(diff)
        .ok_or_else(|| format_err("DC predictor overflow"))?;
    check_dc_value(*pred)?;
    Ok(*pred)
}

fn decode_baseline_block(
    component: &mut Component,
    bx: usize,
    by: usize,
    dc_table: &HuffmanTable,
    ac_table: &HuffmanTable,
    pred: &mut i32,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let dc = decode_dc_term(reader, dc_table, pred)?;
    let base = block_offset(component, bx, by);
    store_coeff(component, base, dc)?;
    let mut k = 1_usize;
    while k < 64 {
        let rs = ac_table.decode(reader)?;
        let run = usize::from(rs >> 4);
        let size = u32::from(rs & 0x0F);
        if size == 0 {
            if run == 15 {
                k += 16;
                if k > 64 {
                    return Err(format_err("AC run past end of block"));
                }
                continue;
            }
            break; // EOB
        }
        if size > 11 {
            return Err(format_err("AC size category out of range"));
        }
        k += run;
        if k >= 64 {
            return Err(format_err("AC run past end of block"));
        }
        let value = extend(reader.get_bits(size)?, size);
        check_dc_value(value)?;
        store_coeff(component, base + ZIGZAG[k], value)?;
        k += 1;
    }
    Ok(())
}

fn decode_dc_first_block(
    component: &mut Component,
    bx: usize,
    by: usize,
    dc_table: &HuffmanTable,
    pred: &mut i32,
    point: u32,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let dc = decode_dc_term(reader, dc_table, pred)?;
    let shifted = i64::from(dc) << point;
    let shifted = i32::try_from(shifted).map_err(|_| format_err("DC coefficient overflow"))?;
    store_coeff(component, block_offset(component, bx, by), shifted)
}

fn refine_existing(
    component: &mut Component,
    index: usize,
    point: u32,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    if !reader.get_bit()? {
        return Ok(());
    }
    let p1 = 1_i32 << point;
    let current = coeff_at(component, index);
    if current & p1 == 0 {
        let refined = if current >= 0 {
            current + p1
        } else {
            current - p1
        };
        store_coeff(component, index, refined)?;
    }
    Ok(())
}

/// Spectral band and successive-approximation point of an AC scan.
#[derive(Debug, Clone, Copy)]
struct AcBand {
    ss: usize,
    se: usize,
    point: u32,
}

fn decode_ac_first_block(
    component: &mut Component,
    bx: usize,
    by: usize,
    ac_table: &HuffmanTable,
    band: AcBand,
    eobrun: &mut usize,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let (ss, se, point) = (band.ss, band.se, band.point);
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let base = block_offset(component, bx, by);
    let mut k = ss;
    while k <= se {
        let rs = ac_table.decode(reader)?;
        let run = usize::from(rs >> 4);
        let size = u32::from(rs & 0x0F);
        if size == 0 {
            if run == 15 {
                k += 16;
                if k > se + 1 {
                    return Err(format_err("AC run past end of spectral band"));
                }
                continue;
            }
            let mut total = 1_usize << run;
            if run > 0 {
                total += reader.get_bits(u32::try_from(run).unwrap_or(0))? as usize;
            }
            *eobrun = total - 1;
            break;
        }
        if size > 11 {
            return Err(format_err("AC size category out of range"));
        }
        let target = k + run;
        if target > se {
            return Err(format_err("AC run past end of spectral band"));
        }
        let value = extend(reader.get_bits(size)?, size);
        check_dc_value(value)?;
        let shifted = i64::from(value) << point;
        let shifted = i32::try_from(shifted).map_err(|_| format_err("AC coefficient overflow"))?;
        store_coeff(component, base + ZIGZAG[target], shifted)?;
        k = target + 1;
    }
    Ok(())
}

fn decode_ac_refine_block(
    component: &mut Component,
    bx: usize,
    by: usize,
    ac_table: &HuffmanTable,
    band: AcBand,
    eobrun: &mut usize,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let (ss, se, point) = (band.ss, band.se, band.point);
    let p1 = 1_i32 << point;
    let base = block_offset(component, bx, by);
    if *eobrun > 0 {
        for &raster in &ZIGZAG[ss..=se] {
            let index = base + raster;
            if coeff_at(component, index) != 0 {
                refine_existing(component, index, point, reader)?;
            }
        }
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        let rs = ac_table.decode(reader)?;
        let run = usize::from(rs >> 4);
        let size = u32::from(rs & 0x0F);
        if size == 0 {
            if run == 15 {
                // ZRL: skip 16 zero coefficients, refining nonzeros met.
                let mut remaining = 16_usize;
                while remaining > 0 {
                    if k > se {
                        return Err(format_err("AC refinement run past band end"));
                    }
                    let index = base + ZIGZAG[k];
                    if coeff_at(component, index) != 0 {
                        refine_existing(component, index, point, reader)?;
                    } else {
                        remaining -= 1;
                    }
                    k += 1;
                }
                continue;
            }
            let mut total = 1_usize << run;
            if run > 0 {
                total += reader.get_bits(u32::try_from(run).unwrap_or(0))? as usize;
            }
            *eobrun = total - 1;
            while k <= se {
                let index = base + ZIGZAG[k];
                if coeff_at(component, index) != 0 {
                    refine_existing(component, index, point, reader)?;
                }
                k += 1;
            }
            break;
        }
        if size != 1 {
            return Err(format_err("AC refinement symbol must have size 1"));
        }
        let positive = reader.get_bit()?;
        let mut remaining = run;
        loop {
            if k > se {
                return Err(format_err("AC refinement run past band end"));
            }
            let index = base + ZIGZAG[k];
            if coeff_at(component, index) != 0 {
                refine_existing(component, index, point, reader)?;
                k += 1;
                continue;
            }
            if remaining > 0 {
                remaining -= 1;
                k += 1;
                continue;
            }
            let value = if positive { p1 } else { -p1 };
            store_coeff(component, index, value)?;
            k += 1;
            break;
        }
    }
    Ok(())
}

fn decode_dc_refine_block(
    component: &mut Component,
    bx: usize,
    by: usize,
    point: u32,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let index = block_offset(component, bx, by);
    if !reader.get_bit()? {
        return Ok(());
    }
    let p1 = 1_i32 << point;
    let current = coeff_at(component, index);
    // DC successive approximation works on the arithmetically shifted
    // value, so a set refinement bit increments it by 2^point.
    if current & p1 == 0 {
        store_coeff(component, index, current + p1)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_block(
    frame: &mut Frame,
    scan: &Scan,
    scan_pos: usize,
    bx: usize,
    by: usize,
    dc_preds: &mut [i32; 4],
    eobrun: &mut usize,
    tables: &Tables,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let scan_comp = scan
        .components
        .get(scan_pos)
        .ok_or_else(|| format_err("scan component missing"))?;
    // Tables are fetched lazily per scan kind: DC-only scans may name an
    // AC table that was never defined, and vice versa.
    let dc_table = || {
        tables.dc[scan_comp.dc_table]
            .as_ref()
            .ok_or_else(|| format_err("missing DC Huffman table"))
    };
    let ac_table = || {
        tables.ac[scan_comp.ac_table]
            .as_ref()
            .ok_or_else(|| format_err("missing AC Huffman table"))
    };
    let component = frame
        .components
        .get_mut(scan_comp.component_index)
        .ok_or_else(|| format_err("scan component missing"))?;
    let pred = dc_preds
        .get_mut(scan_pos)
        .ok_or_else(|| format_err("DC predictor missing"))?;
    match scan.kind {
        ScanKind::Baseline => {
            decode_baseline_block(component, bx, by, dc_table()?, ac_table()?, pred, reader)
        }
        ScanKind::DcFirst { point } => {
            decode_dc_first_block(component, bx, by, dc_table()?, pred, point, reader)
        }
        ScanKind::DcRefine { point } => decode_dc_refine_block(component, bx, by, point, reader),
        ScanKind::AcFirst { ss, se, point } => decode_ac_first_block(
            component,
            bx,
            by,
            ac_table()?,
            AcBand { ss, se, point },
            eobrun,
            reader,
        ),
        ScanKind::AcRefine { ss, se, point } => decode_ac_refine_block(
            component,
            bx,
            by,
            ac_table()?,
            AcBand { ss, se, point },
            eobrun,
            reader,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_scan(
    frame: &mut Frame,
    scan: &Scan,
    tables: &Tables,
    restart_interval: usize,
    reader: &mut BitReader<'_>,
) -> Result<(), Error> {
    let mut dc_preds = [0_i32; 4];
    let mut eobrun = 0_usize;
    let mut since_restart = 0_usize;
    let mut expected_rst = 0_u8;

    let restart_due = |reader: &mut BitReader<'_>,
                       dc_preds: &mut [i32; 4],
                       eobrun: &mut usize,
                       since_restart: &mut usize,
                       expected_rst: &mut u8|
     -> Result<(), Error> {
        if restart_interval > 0 && *since_restart == restart_interval {
            reader.restart(*expected_rst)?;
            dc_preds.fill(0);
            *eobrun = 0;
            *since_restart = 0;
            *expected_rst = (*expected_rst + 1) & 7;
        }
        Ok(())
    };

    if scan.components.len() == 1 {
        let scan_comp = scan.components[0];
        let (blocks_x, blocks_y) = {
            let component = &frame.components[scan_comp.component_index];
            (component.image_blocks_x, component.image_blocks_y)
        };
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                restart_due(
                    reader,
                    &mut dc_preds,
                    &mut eobrun,
                    &mut since_restart,
                    &mut expected_rst,
                )?;
                decode_block(
                    frame,
                    scan,
                    0,
                    bx,
                    by,
                    &mut dc_preds,
                    &mut eobrun,
                    tables,
                    reader,
                )?;
                since_restart += 1;
            }
        }
    } else {
        let mcus_x = ceil_div(frame.width, 8 * frame.h_max);
        let mcus_y = ceil_div(frame.height, 8 * frame.v_max);
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                restart_due(
                    reader,
                    &mut dc_preds,
                    &mut eobrun,
                    &mut since_restart,
                    &mut expected_rst,
                )?;
                for (scan_pos, scan_comp) in scan.components.iter().enumerate() {
                    let (h_factor, v_factor) = {
                        let component = &frame.components[scan_comp.component_index];
                        (component.def.h_factor, component.def.v_factor)
                    };
                    for vy in 0..v_factor {
                        for hx in 0..h_factor {
                            decode_block(
                                frame,
                                scan,
                                scan_pos,
                                mx * h_factor + hx,
                                my * v_factor + vy,
                                &mut dc_preds,
                                &mut eobrun,
                                tables,
                                reader,
                            )?;
                        }
                    }
                }
                since_restart += 1;
            }
        }
    }
    Ok(())
}

fn validate_scan(
    frame: &Frame,
    scan: &Scan,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
) -> Result<(), Error> {
    if frame.progressive {
        if scan.components.is_empty() || scan.components.len() > 4 {
            return Err(format_err("invalid progressive scan"));
        }
        if ss == 0 {
            if se != 0 {
                return Err(format_err("progressive DC scan band must be 0..=0"));
            }
            if ah > 0 && al >= ah {
                return Err(format_err("successive approximation points out of order"));
            }
        } else {
            if scan.components.len() != 1 {
                return Err(format_err("progressive AC scans carry one component"));
            }
            if se < ss || se > 63 {
                return Err(format_err("invalid spectral selection in AC scan"));
            }
            if ah > 0 && al >= ah {
                return Err(format_err("successive approximation points out of order"));
            }
        }
    } else if ss != 0 || se != 63 || ah != 0 || al != 0 {
        return Err(format_err(
            "sequential scan header must be Ss=0 Se=63 Ah=Al=0",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// IDCT + colour conversion.
// ---------------------------------------------------------------------------

fn idct_components(frame: &mut Frame, tables: &Tables) -> Result<(), Error> {
    for component in &mut frame.components {
        let quant = tables.quant[component.def.quant_table]
            .as_ref()
            .ok_or_else(|| format_err("missing quantization table"))?;
        if quant.bits16 {
            return Err(unsupported_err(
                "16-bit quantization tables are not supported",
            ));
        }
        let plane_len = component
            .width_samples
            .checked_mul(component.height_samples)
            .ok_or_else(|| limit_err("component plane size overflows"))?;
        let mut plane = vec![0_u8; plane_len];
        let mut block = [0_i32; 64];
        let mut out_block = [0_u8; 64];
        for by in 0..component.image_blocks_y {
            for bx in 0..component.image_blocks_x {
                let base = block_offset(component, bx, by);
                for (raster, slot) in block.iter_mut().enumerate() {
                    let coeff =
                        i32::from(component.coeffs.get(base + raster).copied().unwrap_or(0));
                    let step = i32::from(quant.values[INV_ZIGZAG[raster]]);
                    *slot = coeff
                        .checked_mul(step)
                        .ok_or_else(|| format_err("dequantized coefficient overflow"))?;
                }
                crate::idct::idct_block(&block, &mut out_block);
                for row in 0..8 {
                    let y = by * 8 + row;
                    if y >= component.height_samples {
                        break;
                    }
                    for col in 0..8 {
                        let x = bx * 8 + col;
                        if x >= component.width_samples {
                            break;
                        }
                        plane[y * component.width_samples + x] = out_block[row * 8 + col];
                    }
                }
            }
        }
        component.plane = plane;
        component.coeffs = Vec::new();
    }
    Ok(())
}

fn clamp_i32(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

/// JFIF (BT.601, full range) YCbCr -> RGB with fixed-point coefficients.
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let y = i32::from(y);
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    // 1.402, -0.344136/-0.714136, 1.772 in Q16.
    let r = y + ((91_881 * cr + 32_768) >> 16);
    let g = y - ((22_554 * cb + 46_802 * cr + 32_768) >> 16);
    let b = y + ((116_130 * cb + 32_768) >> 16);
    (clamp_i32(r), clamp_i32(g), clamp_i32(b))
}

fn luma_from_rgb(r: u8, g: u8, b: u8) -> u8 {
    let value = (77 * i32::from(r) + 150 * i32::from(g) + 29 * i32::from(b) + 128) >> 8;
    clamp_i32(value)
}

fn mul255(a: u8, b: u8) -> u8 {
    let value = (i32::from(a) * i32::from(b) + 127) / 255;
    clamp_i32(value)
}

#[allow(clippy::too_many_arguments)]
fn pixel_rgb(samples: &[u8], input: ColorSpace, adobe_inverted: bool) -> ((u8, u8, u8), u8) {
    match input {
        ColorSpace::Luma => {
            let y = samples.first().copied().unwrap_or(0);
            ((y, y, y), y)
        }
        ColorSpace::YCbCr => {
            let y = samples.first().copied().unwrap_or(0);
            let cb = samples.get(1).copied().unwrap_or(128);
            let cr = samples.get(2).copied().unwrap_or(128);
            (ycbcr_to_rgb(y, cb, cr), y)
        }
        ColorSpace::RGB | ColorSpace::RGBA => {
            let r = samples.first().copied().unwrap_or(0);
            let g = samples.get(1).copied().unwrap_or(0);
            let b = samples.get(2).copied().unwrap_or(0);
            ((r, g, b), luma_from_rgb(r, g, b))
        }
        ColorSpace::CMYK => {
            let invert = |v: u8| if adobe_inverted { 255 - v } else { v };
            let c = invert(samples.first().copied().unwrap_or(0));
            let m = invert(samples.get(1).copied().unwrap_or(0));
            let yy = invert(samples.get(2).copied().unwrap_or(0));
            let kk = invert(samples.get(3).copied().unwrap_or(0));
            let rgb = (
                mul255(255 - c, 255 - kk),
                mul255(255 - m, 255 - kk),
                mul255(255 - yy, 255 - kk),
            );
            (rgb, luma_from_rgb(rgb.0, rgb.1, rgb.2))
        }
        ColorSpace::YCCK => {
            let invert = |v: u8| if adobe_inverted { 255 - v } else { v };
            let y = invert(samples.first().copied().unwrap_or(0));
            let cb = invert(samples.get(1).copied().unwrap_or(128));
            let cr = invert(samples.get(2).copied().unwrap_or(128));
            let kk = invert(samples.get(3).copied().unwrap_or(0));
            let (r, g, b) = ycbcr_to_rgb(y, cb, cr);
            let rgb = (
                mul255(r, 255 - kk),
                mul255(g, 255 - kk),
                mul255(b, 255 - kk),
            );
            (rgb, y)
        }
    }
}

fn convert_pixels(
    frame: &Frame,
    input: ColorSpace,
    output: ColorSpace,
    adobe_transform: Option<u8>,
    dst: &mut [u8],
) -> Result<(), Error> {
    let adobe_inverted = matches!(input, ColorSpace::CMYK | ColorSpace::YCCK)
        && matches!(adobe_transform, Some(0 | 2));
    let channels = match output {
        ColorSpace::Luma => 1_usize,
        ColorSpace::RGB => 3,
        ColorSpace::RGBA => 4,
        ColorSpace::YCbCr | ColorSpace::CMYK | ColorSpace::YCCK => {
            return Err(unsupported_err("unsupported JPEG output colour space"));
        }
    };
    let mut samples = [0_u8; 4];
    for y in 0..frame.height {
        for x in 0..frame.width {
            for (index, component) in frame.components.iter().enumerate() {
                let sx = ((x * component.def.h_factor) / frame.h_max)
                    .min(component.width_samples.saturating_sub(1));
                let sy = ((y * component.def.v_factor) / frame.v_max)
                    .min(component.height_samples.saturating_sub(1));
                let sample = component
                    .plane
                    .get(sy * component.width_samples + sx)
                    .copied()
                    .unwrap_or(0);
                if index < samples.len() {
                    samples[index] = sample;
                }
            }
            let ((r, g, b), luma) =
                pixel_rgb(&samples[..frame.components.len()], input, adobe_inverted);
            let base = (y * frame.width + x) * channels;
            match output {
                ColorSpace::Luma => {
                    if let Some(slot) = dst.get_mut(base) {
                        *slot = luma;
                    }
                }
                ColorSpace::RGB => {
                    for (offset, value) in [r, g, b].iter().enumerate() {
                        if let Some(slot) = dst.get_mut(base + offset) {
                            *slot = *value;
                        }
                    }
                }
                ColorSpace::RGBA => {
                    for (offset, value) in [r, g, b, 255].iter().enumerate() {
                        if let Some(slot) = dst.get_mut(base + offset) {
                            *slot = *value;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Full decode driver.
// ---------------------------------------------------------------------------

pub(crate) fn effective_output(options: &DecoderOptions, _input: ColorSpace) -> ColorSpace {
    // Unset output defaults to RGB for every input (luma replicated),
    // matching the `zune-jpeg` default fastconv callers were written
    // against; `decode()` on a greyscale JPEG therefore returns 3 bytes
    // per pixel unless `Luma` output is requested explicitly.
    options.out_colorspace.unwrap_or(ColorSpace::RGB)
}

/// Decode the whole stream. When `dst` is `Some` the pixels are written
/// there (erroring if it is too small) and an empty vec is returned;
/// otherwise a freshly allocated buffer is returned.
pub(crate) fn decode_all(
    data: &[u8],
    options: &DecoderOptions,
    dst: Option<&mut [u8]>,
) -> Result<(Vec<u8>, JpegInfo, ColorSpace), Error> {
    let mut reader = MarkerReader { data, pos: 0 };
    if reader.next_marker()? != 0xD8 {
        return Err(format_err("JPEG stream does not start with SOI"));
    }
    let mut tables = Tables::default();
    let mut frame: Option<Frame> = None;
    let mut adobe_transform: Option<u8> = None;
    let mut restart_interval = 0_usize;
    let mut scan_state = ScanState::default();
    let mut saw_eoi = false;

    loop {
        let marker = match reader.next_marker() {
            Ok(marker) => marker,
            Err(err) => {
                if options.strict || frame.is_none() || scan_state.scan_count == 0 {
                    return Err(err);
                }
                break;
            }
        };
        match marker {
            0xD9 => {
                saw_eoi = true;
                break;
            }
            0x01 | 0xD0..=0xD7 => {}
            0xD8 => return Err(format_err("duplicate SOI marker")),
            0xDB => {
                let (start, len) = reader.segment()?;
                parse_quant_segment(&reader, start, len, &mut tables)?;
            }
            0xC4 => {
                let (start, len) = reader.segment()?;
                parse_huffman_segment(&reader, start, len, &mut tables)?;
            }
            0xDC => {
                reader.segment()?;
            }
            0xDD => {
                let (start, len) = reader.segment()?;
                if len != 2 {
                    return Err(format_err("bad DRI segment length"));
                }
                restart_interval = usize::from(reader.u16_at(start)?);
            }
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err(unsupported_err("multiple frames in one JPEG stream"));
                }
                let (start, len) = reader.segment()?;
                let kind = sof_kind(marker).ok_or_else(|| format_err("unknown SOF marker"))?;
                let mut parsed = parse_frame(&reader, start, len, kind, options)?;
                if matches!(
                    options.out_colorspace,
                    Some(ColorSpace::CMYK | ColorSpace::YCCK)
                ) {
                    return Err(unsupported_err(
                        "CMYK/YCCK output colour space is not supported",
                    ));
                }
                allocate_coefficients(&mut parsed)?;
                scan_state.component_seen = vec![false; parsed.components.len()];
                frame = Some(parsed);
            }
            0xEE => {
                let (start, len) = reader.segment()?;
                parse_adobe(data, start, len, &mut adobe_transform)?;
            }
            0xDA => {
                let frame_mut = frame.as_mut().ok_or_else(|| format_err("SOS before SOF"))?;
                decode_one_scan(
                    &mut reader,
                    frame_mut,
                    &tables,
                    data,
                    options,
                    restart_interval,
                    &mut scan_state,
                )?;
            }
            marker if is_unsupported_frame_marker(marker) => {
                return Err(unsupported_err("unsupported JPEG frame type"));
            }
            _ => {
                reader.segment()?;
            }
        }
    }

    if options.strict && !scan_state.component_seen.iter().all(|&seen| seen) {
        return Err(format_err("JPEG is missing scan data for a component"));
    }
    finish_decode(
        frame,
        &tables,
        scan_state.scan_count,
        saw_eoi,
        adobe_transform,
        options,
        dst,
    )
}

fn allocate_coefficients(frame: &mut Frame) -> Result<(), Error> {
    for component in &mut frame.components {
        let elems = component
            .blocks_x
            .checked_mul(component.blocks_y)
            .and_then(|blocks| blocks.checked_mul(64))
            .ok_or_else(|| limit_err("JPEG coefficient buffer overflows"))?;
        component.coeffs = vec![0; elems];
    }
    Ok(())
}

/// Decode one SOS scan: parse its header, classify the scan kind, and run
/// the entropy decoder over the scan data.
/// Per-stream scan bookkeeping: how many scans were decoded and which
/// frame components were covered by an initial scan.
#[derive(Debug, Default)]
struct ScanState {
    scan_count: usize,
    component_seen: Vec<bool>,
}

fn decode_one_scan(
    reader: &mut MarkerReader<'_>,
    frame: &mut Frame,
    tables: &Tables,
    data: &[u8],
    options: &DecoderOptions,
    restart_interval: usize,
    state: &mut ScanState,
) -> Result<(), Error> {
    let (start, len) = reader.segment()?;
    let (components, ss, se, ah, al) = parse_sos_header(data, start, len, frame)?;
    let max_scans = 64 * frame.components.len();
    state.scan_count += 1;
    if state.scan_count > max_scans {
        return Err(limit_err("too many JPEG scans"));
    }
    // A sequential scan codes every coefficient of its components; a
    // progressive component is complete once its DC first scan ran (later
    // AC bands and refinement scans may legitimately be absent or empty).
    if !frame.progressive || (ss == 0 && ah == 0) {
        for scan_comp in &components {
            if let Some(slot) = state.component_seen.get_mut(scan_comp.component_index) {
                *slot = true;
            }
        }
    }
    let kind = if frame.progressive {
        if ss == 0 {
            if ah == 0 {
                ScanKind::DcFirst { point: al }
            } else {
                ScanKind::DcRefine { point: al }
            }
        } else if ah == 0 {
            ScanKind::AcFirst { ss, se, point: al }
        } else {
            ScanKind::AcRefine { ss, se, point: al }
        }
    } else {
        ScanKind::Baseline
    };
    let scan = Scan { components, kind };
    validate_scan(frame, &scan, ss, se, ah, al)?;
    let mut bit_reader = BitReader::new(data, reader.pos, options.strict);
    decode_scan(frame, &scan, tables, restart_interval, &mut bit_reader)?;
    reader.pos = bit_reader.finish_pos();
    Ok(())
}

fn finish_decode(
    frame: Option<Frame>,
    tables: &Tables,
    scan_count: usize,
    saw_eoi: bool,
    adobe_transform: Option<u8>,
    options: &DecoderOptions,
    dst: Option<&mut [u8]>,
) -> Result<(Vec<u8>, JpegInfo, ColorSpace), Error> {
    if options.strict && !saw_eoi {
        return Err(format_err("JPEG stream is missing its EOI marker"));
    }
    let mut frame = frame.ok_or_else(|| format_err("JPEG stream has no frame"))?;
    if scan_count == 0 {
        return Err(format_err("JPEG stream has no scan data"));
    }
    let input = input_colorspace(&frame, adobe_transform);
    let output = effective_output(options, input);
    if matches!(
        output,
        ColorSpace::CMYK | ColorSpace::YCCK | ColorSpace::YCbCr
    ) {
        return Err(unsupported_err("unsupported JPEG output colour space"));
    }
    let info = JpegInfo {
        width: u16::try_from(frame.width).unwrap_or(u16::MAX),
        height: u16::try_from(frame.height).unwrap_or(u16::MAX),
    };
    let channels = if output == ColorSpace::Luma {
        1_usize
    } else if output == ColorSpace::RGBA {
        4
    } else {
        3
    };
    let required = frame
        .width
        .checked_mul(frame.height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| limit_err("decoded JPEG buffer size overflows"))?;

    let mut allocated: Vec<u8> = Vec::new();
    let out_slice: &mut [u8] = if let Some(existing) = dst {
        if existing.len() < required {
            return Err(limit_err("output buffer too small for decoded JPEG"));
        }
        existing
    } else {
        allocated = vec![0; required];
        &mut allocated
    };

    idct_components(&mut frame, tables)?;
    convert_pixels(&frame, input, output, adobe_transform, out_slice)?;
    Ok((allocated, info, input))
}

#[cfg(test)]
mod tests {
    use super::{INV_ZIGZAG, ZIGZAG};

    #[test]
    fn zigzag_tables_are_exact_inverses() {
        let mut seen = [false; 64];
        for (position, &raster) in ZIGZAG.iter().enumerate() {
            assert!(!seen[raster], "ZIGZAG is not a permutation at {raster}");
            seen[raster] = true;
            assert_eq!(INV_ZIGZAG[raster], position);
        }
        assert!(seen.iter().all(|&hit| hit));
    }
}
