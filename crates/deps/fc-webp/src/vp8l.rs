//! VP8L lossless bitstream: decoding and encoding per RFC 9649 section 3.
//!
//! The decoder supports the full entropy layer (meta prefix groups,
//! color cache, LZ77 backward references) and all four transforms.
//! The encoder emits subtract-green plus a block predictor transform
//! with a single prefix-code group and canonical Huffman codes built
//! from measured symbol frequencies (length-limited via package-merge).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "dimensions are bounded by the format (14-bit VP8 frames, 8-bit channels, masked shifts); each cast site operates on a validated range"
)]
use crate::{DecodeError, EncodeError, tables::DISTANCE_MAP};

type Result<T> = std::result::Result<T, DecodeError>;

fn invalid(msg: &'static str) -> DecodeError {
    DecodeError::Invalid(msg.to_owned())
}

fn encode_invalid(msg: &str) -> EncodeError {
    EncodeError::InvalidInput(msg.to_owned())
}

fn charge(bytes: usize, limit: usize) -> Result<()> {
    if bytes > limit {
        return Err(DecodeError::LimitExceeded(
            "vp8l: decoded image exceeds memory limit".to_owned(),
        ));
    }
    Ok(())
}

const fn low_byte(v: u32) -> u8 {
    (v & 0xff) as u8
}

#[inline]
fn shift_channel(px: u32, shift: u32) -> u32 {
    (px >> shift) & 0xff
}

// ---------------------------------------------------------------------------
// Bit reader / writer (least-significant-bit first within each byte).
// ---------------------------------------------------------------------------

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u32,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    pub(crate) fn read_bit(&mut self) -> Result<u32> {
        let byte = *self
            .data
            .get(self.byte_pos)
            .ok_or_else(|| invalid("vp8l: unexpected end of stream"))?;
        let bit = (u32::from(byte) >> self.bit_pos) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    pub(crate) fn read_bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0_u32;
        for i in 0..n {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }
}

pub(crate) struct BitWriter {
    data: Vec<u8>,
    cur: u32,
    nbits: u32,
    failed: bool,
}

impl BitWriter {
    pub(crate) fn new(capacity: usize) -> std::result::Result<Self, EncodeError> {
        let mut data = Vec::new();
        data.try_reserve_exact(capacity)
            .map_err(|_| encode_invalid("vp8l: bitstream allocation failed"))?;
        Ok(Self {
            data,
            cur: 0,
            nbits: 0,
            failed: false,
        })
    }

    fn push_byte(&mut self, byte: u8) {
        if self.failed {
            return;
        }
        if self.data.len() == self.data.capacity() {
            self.failed = true;
            return;
        }
        self.data.push(byte);
    }

    pub(crate) fn write_bit(&mut self, bit: u32) {
        if bit != 0 {
            self.cur |= 1 << self.nbits;
        }
        self.nbits += 1;
        if self.nbits == 8 {
            self.push_byte(low_byte(self.cur));
            self.cur = 0;
            self.nbits = 0;
        }
    }

    pub(crate) fn write_bits(&mut self, value: u32, n: u32) {
        for i in 0..n {
            self.write_bit((value >> i) & 1);
        }
    }

    /// Write a canonical Huffman code, most-significant bit first.
    pub(crate) fn write_code(&mut self, code: u32, len: u8) {
        if len == 0 {
            return;
        }
        for i in (0..u32::from(len)).rev() {
            self.write_bit((code >> i) & 1);
        }
    }

    pub(crate) fn finish(mut self) -> std::result::Result<Vec<u8>, EncodeError> {
        if self.nbits > 0 {
            self.push_byte(low_byte(self.cur));
        }
        if self.failed {
            return Err(encode_invalid("vp8l: bitstream allocation failed"));
        }
        Ok(self.data)
    }
}

// ---------------------------------------------------------------------------
// Canonical Huffman codes.
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u32>,
    single: Option<u32>,
    empty: bool,
}

impl Huffman {
    pub(crate) fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0_u16; 16];
        let mut kraft: u32 = 0;
        let mut used: Vec<(u8, u32)> = Vec::new();
        used.try_reserve_exact(lengths.len()).map_err(|_| {
            DecodeError::LimitExceeded("vp8l: huffman table exceeds memory".to_owned())
        })?;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 15 {
                return Err(invalid("vp8l: huffman code length exceeds 15"));
            }
            if len > 0 {
                counts[len as usize] = counts[len as usize].saturating_add(1);
                kraft += 1_u32 << (15 - len);
                used.push((len, u32::try_from(sym).unwrap_or(u32::MAX)));
            }
        }
        if kraft > (1 << 15) {
            return Err(invalid("vp8l: overfull huffman code"));
        }
        if used.len() == 1 && used[0].0 != 1 {
            return Err(invalid(
                "vp8l: single-symbol huffman code must have length 1",
            ));
        }
        if used.len() > 1 && kraft != (1 << 15) {
            return Err(invalid("vp8l: incomplete huffman code"));
        }
        used.sort_unstable();
        let mut symbols: Vec<u32> = Vec::new();
        symbols.try_reserve_exact(used.len()).map_err(|_| {
            DecodeError::LimitExceeded("vp8l: huffman table exceeds memory".to_owned())
        })?;
        for &(_, sym) in &used {
            symbols.push(sym);
        }
        let single = if symbols.len() == 1 {
            symbols.first().copied()
        } else {
            None
        };
        let empty = symbols.is_empty();
        Ok(Self {
            counts,
            symbols,
            single,
            empty,
        })
    }

    pub(crate) fn decode(&self, reader: &mut BitReader<'_>) -> Result<u32> {
        if self.empty {
            return Err(invalid("vp8l: empty huffman code used"));
        }
        if let Some(sym) = self.single {
            return Ok(sym);
        }
        let mut code = 0_u32;
        let mut first = 0_u32;
        let mut index = 0_u16;
        for len in 1..16_usize {
            code = (code << 1) | reader.read_bit()?;
            let cnt = u32::from(self.counts[len]);
            if cnt > 0 && code >= first && code < first.saturating_add(cnt) {
                let pos = usize::from(
                    index.saturating_add(u16::try_from(code - first).unwrap_or(u16::MAX)),
                );
                return self
                    .symbols
                    .get(pos)
                    .copied()
                    .ok_or_else(|| invalid("vp8l: huffman index out of range"));
            }
            index = index.saturating_add(self.counts[len]);
            first = (first + cnt) << 1;
        }
        Err(invalid("vp8l: invalid huffman codeword"))
    }
}

fn canonical_codes(lengths: &[u8]) -> Vec<(u32, u8)> {
    let mut order: Vec<(u8, u32)> = lengths
        .iter()
        .enumerate()
        .filter_map(|(sym, &len)| {
            if len > 0 {
                Some((len, u32::try_from(sym).unwrap_or(0)))
            } else {
                None
            }
        })
        .collect();
    order.sort_unstable();
    let mut codes = vec![(0_u32, 0_u8); lengths.len()];
    let mut code = 0_u32;
    let mut prev_len = 0_u8;
    for (len, sym) in order {
        code <<= len - prev_len;
        if let Some(slot) = codes.get_mut(sym as usize) {
            *slot = (code, len);
        }
        code += 1;
        prev_len = len;
    }
    codes
}

/// Length-limited code lengths from symbol frequencies via package-merge.
pub(crate) fn code_lengths_from_freqs(freqs: &[u64], max_len: u8) -> Vec<u8> {
    #[derive(Clone)]
    struct Item {
        weight: u64,
        counts: Vec<u16>,
    }

    let mut lengths = vec![0_u8; freqs.len()];
    let mut present: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| if f > 0 { Some(i) } else { None })
        .collect();
    if present.is_empty() {
        return lengths;
    }
    if present.len() == 1 {
        if let Some(&sym) = present.first() {
            lengths[sym] = 1;
        }
        return lengths;
    }
    present.sort_unstable_by(|&a, &b| freqs[a].cmp(&freqs[b]).then_with(|| a.cmp(&b)));
    let n = present.len();
    let leaves: Vec<Item> = present
        .iter()
        .enumerate()
        .map(|(pos, &sym)| {
            let mut counts = vec![0_u16; n];
            counts[pos] = 1;
            Item {
                weight: freqs[sym],
                counts,
            }
        })
        .collect();
    let mut cur: Vec<Item> = leaves.clone();
    for _ in 1..max_len {
        let mut packages: Vec<Item> = Vec::with_capacity(cur.len() / 2);
        let mut i = 0_usize;
        while i + 1 < cur.len() {
            let a = &cur[i];
            let b = &cur[i + 1];
            let mut counts = vec![0_u16; n];
            for (c, (&x, &y)) in counts.iter_mut().zip(a.counts.iter().zip(b.counts.iter())) {
                *c = x.saturating_add(y);
            }
            packages.push(Item {
                weight: a.weight.saturating_add(b.weight),
                counts,
            });
            i += 2;
        }
        let mut merged: Vec<Item> = Vec::with_capacity(leaves.len() + packages.len());
        let (mut li, mut pi) = (0_usize, 0_usize);
        while li < leaves.len() || pi < packages.len() {
            let take_leaf = match (leaves.get(li), packages.get(pi)) {
                (Some(l), Some(p)) => l.weight <= p.weight,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_leaf {
                if let Some(item) = leaves.get(li) {
                    merged.push(item.clone());
                }
                li += 1;
            } else {
                if let Some(item) = packages.get(pi) {
                    merged.push(item.clone());
                }
                pi += 1;
            }
        }
        cur = merged;
    }
    let take = (2 * n - 2).min(cur.len());
    let mut totals = vec![0_u16; n];
    for item in cur.iter().take(take) {
        for (t, &c) in totals.iter_mut().zip(item.counts.iter()) {
            *t = t.saturating_add(c);
        }
    }
    for (pos, &sym) in present.iter().enumerate() {
        let len = totals.get(pos).copied().unwrap_or(0);
        lengths[sym] = u8::try_from(len.min(u16::from(max_len))).unwrap_or(max_len);
    }
    lengths
}

// ---------------------------------------------------------------------------
// Prefix-code length stream (simple / normal forms).
// ---------------------------------------------------------------------------

const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

fn read_prefix_code(reader: &mut BitReader<'_>, alphabet: usize) -> Result<Huffman> {
    let mut lengths = vec![0_u8; alphabet];
    if reader.read_bit()? == 1 {
        // Simple code.
        let num_symbols = reader.read_bit()? + 1;
        let is_first_8bits = reader.read_bit()?;
        let sym0 = reader.read_bits(1 + 7 * is_first_8bits)? as usize;
        if sym0 >= alphabet {
            return Err(invalid("vp8l: simple prefix symbol out of range"));
        }
        if let Some(slot) = lengths.get_mut(sym0) {
            *slot = 1;
        }
        if num_symbols == 2 {
            let sym1 = reader.read_bits(8)? as usize;
            if sym1 >= alphabet {
                return Err(invalid("vp8l: simple prefix symbol out of range"));
            }
            if let Some(slot) = lengths.get_mut(sym1) {
                *slot = 1;
            }
        }
        return Huffman::from_lengths(&lengths);
    }
    // Normal code.
    let num_code_lengths = 4 + reader.read_bits(4)? as usize;
    let mut cl_lengths = [0_u8; 19];
    for &idx in CODE_LENGTH_ORDER.iter().take(num_code_lengths.min(19)) {
        let v = reader.read_bits(3)?;
        cl_lengths[idx] = low_byte(v);
    }
    let cl_huffman = Huffman::from_lengths(&cl_lengths)?;
    let max_symbol = if reader.read_bit()? == 0 {
        alphabet
    } else {
        let length_nbits = 2 + 2 * reader.read_bits(3)?;
        let v = 2 + reader.read_bits(length_nbits)?;
        let v = usize::try_from(v).unwrap_or(usize::MAX);
        if v > alphabet {
            return Err(invalid("vp8l: max_symbol exceeds alphabet"));
        }
        v
    };
    let mut prev_nonzero: u8 = 8;
    let mut i = 0_usize;
    // `max_symbol` bounds the number of code-length symbols read
    // (repeat symbols count once), while expansion is bounded by
    // the alphabet size.
    let mut remaining = max_symbol;
    while i < alphabet {
        if remaining == 0 {
            break;
        }
        remaining -= 1;
        let sym = cl_huffman.decode(reader)?;
        match sym {
            0 => {
                i += 1;
            }
            1..=15 => {
                let v = low_byte(sym);
                if let Some(slot) = lengths.get_mut(i) {
                    *slot = v;
                }
                prev_nonzero = v;
                i += 1;
            }
            16 => {
                let repeat = 3 + reader.read_bits(2)? as usize;
                if i + repeat > alphabet {
                    return Err(invalid("vp8l: code-length repeat overruns alphabet"));
                }
                for slot in lengths.iter_mut().skip(i).take(repeat) {
                    *slot = prev_nonzero;
                }
                i += repeat;
            }
            17 => {
                let repeat = 3 + reader.read_bits(3)? as usize;
                if i + repeat > alphabet {
                    return Err(invalid("vp8l: zero streak overruns alphabet"));
                }
                i += repeat;
            }
            18 => {
                let repeat = 11 + reader.read_bits(7)? as usize;
                if i + repeat > alphabet {
                    return Err(invalid("vp8l: zero streak overruns alphabet"));
                }
                i += repeat;
            }
            _ => return Err(invalid("vp8l: bad code-length symbol")),
        }
    }
    Huffman::from_lengths(&lengths)
}

fn write_code_lengths(writer: &mut BitWriter, lengths: &[u8]) {
    let used: Vec<usize> = lengths
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| if l > 0 { Some(i) } else { None })
        .collect();
    let simple_ok = used.len() <= 2 && used.iter().all(|&s| s <= 255);
    if used.is_empty() {
        // Empty code: emit the single-symbol code for symbol 0.
        writer.write_bit(1);
        writer.write_bit(0);
        writer.write_bit(0);
        writer.write_bit(0);
        return;
    }
    if simple_ok {
        writer.write_bit(1);
        writer.write_bit(u32::try_from(used.len() - 1).unwrap_or(0));
        let sym0 = used[0];
        if sym0 <= 1 {
            writer.write_bit(0);
            writer.write_bits(u32::try_from(sym0).unwrap_or(0), 1);
        } else {
            writer.write_bit(1);
            writer.write_bits(u32::try_from(sym0).unwrap_or(0), 8);
        }
        if used.len() == 2 {
            writer.write_bits(u32::try_from(used[1]).unwrap_or(0), 8);
        }
        return;
    }
    // Normal code.
    writer.write_bit(0);
    writer.write_bits(15, 4); // 19 code-length entries follow
    let mut cl_freqs = [0_u64; 19];
    for &l in lengths {
        if (l as usize) < 19 {
            cl_freqs[l as usize] += 1;
        }
    }
    let cl_lengths = code_lengths_from_freqs(&cl_freqs, 7);
    for &idx in &CODE_LENGTH_ORDER {
        writer.write_bits(u32::from(cl_lengths[idx]), 3);
    }
    let cl_codes = canonical_codes(&cl_lengths);
    writer.write_bit(0); // full alphabet follows
    let single = cl_freqs.iter().filter(|&&f| f > 0).count() == 1;
    for &l in lengths {
        if single {
            break;
        }
        let (code, len) = cl_codes[l as usize];
        writer.write_code(code, len);
    }
}

// ---------------------------------------------------------------------------
// Predictor arithmetic (per channel).
// ---------------------------------------------------------------------------

fn avg2_ch(a: u32, b: u32) -> u32 {
    let mut out = 0_u32;
    for shift in [24_u32, 16, 8, 0] {
        let v = u32::midpoint(shift_channel(a, shift), shift_channel(b, shift));
        out |= v << shift;
    }
    out
}

fn clamp_ch(v: i32) -> u32 {
    u32::try_from(v.clamp(0, 255)).unwrap_or(0)
}

fn predict_pixel(mode: u32, l: u32, t: u32, tl: u32, tr: u32) -> u32 {
    match mode {
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2_ch(avg2_ch(l, tr), t),
        6 => avg2_ch(l, tl),
        7 => avg2_ch(l, t),
        8 => avg2_ch(tl, t),
        9 => avg2_ch(t, tr),
        10 => avg2_ch(avg2_ch(l, tl), avg2_ch(t, tr)),
        11 => {
            let mut p = [0_i32; 4];
            let mut pl = 0_i32;
            let mut pt = 0_i32;
            for (k, shift) in [24_u32, 16, 8, 0].into_iter().enumerate() {
                let est = shift_channel(l, shift) as i32 + shift_channel(t, shift) as i32
                    - shift_channel(tl, shift) as i32;
                p[k] = est;
                pl += (est - shift_channel(l, shift) as i32).abs();
                pt += (est - shift_channel(t, shift) as i32).abs();
            }
            let _ = p;
            if pl < pt { l } else { t }
        }
        12 | 13 => {
            let mut out = 0_u32;
            for shift in [24_u32, 16, 8, 0] {
                let lc = shift_channel(l, shift) as i32;
                let tc = shift_channel(t, shift) as i32;
                let tlc = shift_channel(tl, shift) as i32;
                let v = if mode == 12 {
                    (lc + tc - tlc).clamp(0, 255)
                } else {
                    let a = i32::midpoint(lc, tc);
                    (a + (a - tlc) / 2).clamp(0, 255)
                };
                out |= clamp_ch(v) << shift;
            }
            out
        }
        _ => 0xff00_0000,
    }
}

fn add_pixel(a: u32, b: u32) -> u32 {
    let mut out = 0_u32;
    for shift in [24_u32, 16, 8, 0] {
        let v = (shift_channel(a, shift) + shift_channel(b, shift)) & 0xff;
        out |= v << shift;
    }
    out
}

fn sub_pixel(a: u32, b: u32) -> u32 {
    let mut out = 0_u32;
    for shift in [24_u32, 16, 8, 0] {
        let v = (shift_channel(a, shift) as i32 - shift_channel(b, shift) as i32) & 0xff;
        out |= (v as u32) << shift;
    }
    out
}

/// Neighbour-aware prediction for pixel (x, y); `get` yields ARGB at
/// scan-line coordinates. Border rules follow RFC 9649 section 3.5.1.
#[allow(
    clippy::many_single_char_names,
    reason = "pixel coordinates follow the RFC 9649 predictor notation"
)]
fn pixel_prediction<F: Fn(usize, usize) -> u32>(
    mode: u32,
    x: usize,
    y: usize,
    w: usize,
    get: &F,
) -> u32 {
    if x == 0 && y == 0 {
        return 0xff00_0000;
    }
    if y == 0 {
        return get(x - 1, y);
    }
    if x == 0 {
        return get(x, y - 1);
    }
    let l = get(x - 1, y);
    let t = get(x, y - 1);
    let tl = get(x - 1, y - 1);
    let tr = if x + 1 >= w {
        get(0, y)
    } else {
        get(x + 1, y - 1)
    };
    predict_pixel(mode, l, t, tl, tr)
}

// ---------------------------------------------------------------------------
// Entropy-coded image data.
// ---------------------------------------------------------------------------

struct PrefixGroup {
    green: Huffman,
    red: Huffman,
    blue: Huffman,
    alpha: Huffman,
    dist: Huffman,
}

fn prefix_value(prefix_code: u32, reader: &mut BitReader<'_>) -> Result<u32> {
    if prefix_code < 4 {
        return Ok(prefix_code + 1);
    }
    let extra_bits = (prefix_code - 2) >> 1;
    let offset = (2 + (prefix_code & 1)) << extra_bits;
    Ok(offset + reader.read_bits(extra_bits)? + 1)
}

fn distance_for_code(code: u32, width: usize) -> Result<usize> {
    if code <= 120 {
        let idx = (code.wrapping_sub(1)) as usize;
        let (dx, dy) = *DISTANCE_MAP
            .get(idx)
            .ok_or_else(|| invalid("vp8l: distance code out of range"))?;
        let dist = dx as isize + dy as isize * width as isize;
        Ok(if dist < 1 { 1 } else { dist as usize })
    } else {
        Ok((code - 120) as usize)
    }
}

fn check_budget(npixels: usize, limit: usize) -> Result<()> {
    let bytes = npixels
        .checked_mul(4)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: pixel count overflow".to_owned()))?;
    if bytes > limit {
        return Err(DecodeError::LimitExceeded(
            "vp8l: decoded image exceeds memory limit".to_owned(),
        ));
    }
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "prefix-group, cache and LZ77 decode follow RFC 9649 section 3.7.2.3 in one pass"
)]
fn decode_image_data(
    reader: &mut BitReader<'_>,
    width: usize,
    height: usize,
    allow_meta: bool,
    limit: usize,
    base_bytes: usize,
) -> Result<Vec<u32>> {
    let npixels = width
        .checked_mul(height)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: pixel count overflow".to_owned()))?;
    let pixel_bytes = npixels
        .checked_mul(4)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: pixel count overflow".to_owned()))?;
    charge(
        base_bytes
            .checked_add(pixel_bytes)
            .ok_or_else(|| DecodeError::LimitExceeded("vp8l: pixel count overflow".to_owned()))?,
        limit,
    )?;
    // Color cache.
    let (cache_bits, cache_size) = if reader.read_bit()? == 1 {
        let bits = reader.read_bits(4)?;
        if !(1..=11).contains(&bits) {
            return Err(invalid("vp8l: invalid color cache size bits"));
        }
        (bits, 1_usize << bits)
    } else {
        (0, 0_usize)
    };
    let cache_bytes = cache_size
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: cache size overflow".to_owned()))?;
    let pixel_cache_bytes = base_bytes
        .checked_add(pixel_bytes)
        .and_then(|n| n.checked_add(cache_bytes))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: cache size overflow".to_owned()))?;
    charge(pixel_cache_bytes, limit)?;
    let mut cache: Vec<u32> = Vec::new();
    cache
        .try_reserve_exact(cache_size)
        .map_err(|_| DecodeError::LimitExceeded("vp8l: cache exceeds memory".to_owned()))?;
    cache.resize(cache_size, 0);
    // Meta prefix groups.
    let mut entropy_image: Vec<u32> = Vec::new();
    let mut entropy_w = 0_usize;
    let mut prefix_bits = 0_u32;
    let num_groups = if allow_meta && reader.read_bit()? == 1 {
        prefix_bits = reader.read_bits(3)? + 2;
        let pw = width.div_ceil(1_usize << prefix_bits);
        let ph = height.div_ceil(1_usize << prefix_bits);
        let entropy_base = base_bytes
            .checked_add(cache_bytes)
            .ok_or_else(|| DecodeError::LimitExceeded("vp8l: entropy image overflow".to_owned()))?;
        entropy_image = decode_image_data(reader, pw, ph, false, limit, entropy_base)?;
        entropy_w = pw;
        let max_meta = entropy_image
            .iter()
            .map(|&px| (px >> 8) & 0xffff)
            .max()
            .unwrap_or(0);
        (max_meta as usize).saturating_add(1)
    } else {
        1
    };
    if num_groups > 65_536 {
        return Err(invalid("vp8l: too many meta prefix groups"));
    }
    let entropy_bytes = entropy_image
        .len()
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: entropy image overflow".to_owned()))?;
    // Charge the expanded prefix-code tables plus every retained buffer
    // against the decode limit before allocating: a tiny entropy image can
    // request 65536 groups.
    let group_symbols = (256 + 24 + cache_size)
        .checked_add(256 * 3)
        .and_then(|n| n.checked_add(40))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: prefix code size overflow".to_owned()))?;
    let group_bytes = group_symbols
        .checked_mul(std::mem::size_of::<u32>() * 2)
        .and_then(|n| n.checked_add(512))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: prefix code size overflow".to_owned()))?;
    let table_bytes = num_groups
        .checked_mul(group_bytes)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: prefix code size overflow".to_owned()))?;
    let total_live = pixel_cache_bytes
        .checked_add(entropy_bytes)
        .and_then(|n| n.checked_add(table_bytes))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: prefix code size overflow".to_owned()))?;
    // Charge one peak transient while a prefix code is constructed: lengths
    // (1 B), `used` (8 B) and `symbols` (4 B) per green-alphabet symbol.
    // Do not multiply this by num_groups: the transient is sequential.
    let green_alphabet = 256 + 24 + cache_size;
    let construction_scratch = green_alphabet
        .checked_mul(1 + std::mem::size_of::<(u8, u32)>() + std::mem::size_of::<u32>())
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: prefix code size overflow".to_owned()))?;
    let total_peak = total_live
        .checked_add(construction_scratch)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: prefix code size overflow".to_owned()))?;
    charge(total_peak, limit)?;
    let mut groups: Vec<PrefixGroup> = Vec::new();
    groups
        .try_reserve_exact(num_groups)
        .map_err(|_| DecodeError::LimitExceeded("vp8l: prefix groups exceed memory".to_owned()))?;
    for _ in 0..num_groups {
        groups.push(PrefixGroup {
            green: read_prefix_code(reader, 256 + 24 + cache_size)?,
            red: read_prefix_code(reader, 256)?,
            blue: read_prefix_code(reader, 256)?,
            alpha: read_prefix_code(reader, 256)?,
            dist: read_prefix_code(reader, 40)?,
        });
    }
    let mut pixels: Vec<u32> = Vec::new();
    pixels
        .try_reserve_exact(npixels)
        .map_err(|_| DecodeError::LimitExceeded("vp8l: pixel buffer exceeds memory".to_owned()))?;
    let mut idx = 0_usize;
    while idx < npixels {
        let group_idx = if entropy_image.is_empty() {
            0
        } else {
            let x = idx % width.max(1);
            let y = idx / width.max(1);
            let pos = (y >> prefix_bits) * entropy_w + (x >> prefix_bits);
            let px = entropy_image.get(pos).copied().unwrap_or(0);
            ((px >> 8) & 0xffff) as usize
        };
        let group = groups
            .get(group_idx)
            .ok_or_else(|| invalid("vp8l: meta prefix group out of range"))?;
        let sym = group.green.decode(reader)?;
        if sym < 256 {
            let r = group.red.decode(reader)?;
            let b = group.blue.decode(reader)?;
            let a = group.alpha.decode(reader)?;
            let px = (a << 24) | (r << 16) | (sym << 8) | b;
            pixels.push(px);
            insert_cache(&mut cache, cache_bits, px);
            idx += 1;
        } else if sym < 280 {
            let len_prefix = sym - 256;
            let copy_len = prefix_value(len_prefix, reader)? as usize;
            let dist_sym = group.dist.decode(reader)?;
            let dist_code = prefix_value(dist_sym, reader)?;
            let dist = distance_for_code(dist_code, width)?;
            if dist == 0 || dist > idx {
                return Err(invalid("vp8l: backward reference distance out of range"));
            }
            if copy_len == 0
                || idx
                    .checked_add(copy_len)
                    .ok_or_else(|| invalid("vp8l: copy length overflow"))?
                    > npixels
            {
                return Err(invalid("vp8l: backward reference overruns image"));
            }
            for _ in 0..copy_len {
                let src_px = pixels[idx - dist];
                pixels.push(src_px);
                insert_cache(&mut cache, cache_bits, src_px);
                idx += 1;
            }
        } else {
            let cache_idx = (sym - 280) as usize;
            let px = *cache
                .get(cache_idx)
                .ok_or_else(|| invalid("vp8l: color cache index out of range"))?;
            pixels.push(px);
            insert_cache(&mut cache, cache_bits, px);
            idx += 1;
        }
    }
    Ok(pixels)
}

fn insert_cache(cache: &mut [u32], cache_bits: u32, px: u32) {
    if cache.is_empty() || cache_bits == 0 {
        return;
    }
    let h = (px.wrapping_mul(0x1e35_a7bd) >> (32 - cache_bits)) as usize;
    if let Some(slot) = cache.get_mut(h) {
        *slot = px;
    }
}

// ---------------------------------------------------------------------------
// Transforms.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ColorElem {
    green_to_red: i32,
    green_to_blue: i32,
    red_to_blue: i32,
}

enum Transform {
    Predictor {
        size_bits: u32,
        modes: Vec<u8>,
        tw: usize,
        w: usize,
        h: usize,
    },
    Color {
        size_bits: u32,
        elems: Vec<ColorElem>,
        tw: usize,
        w: usize,
        h: usize,
    },
    SubtractGreen,
    Indexing {
        palette: Vec<u32>,
        width_bits: u32,
        w: usize,
        h: usize,
        orig_w: usize,
    },
}

fn color_delta(t: i32, c: i32) -> i32 {
    (t * c) >> 5
}

#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "transform loops use the RFC 9649 scan-line x/y notation and cover all four transforms in one pass"
)]
fn apply_inverse_transforms(
    mut pixels: Vec<u32>,
    transforms: &[Transform],
    orig_h: usize,
    limit: usize,
    retained: usize,
) -> Result<Vec<u32>> {
    for tr in transforms.iter().rev() {
        match tr {
            Transform::Predictor {
                size_bits,
                modes,
                tw,
                w,
                h,
            } => {
                let (iw, ih) = (*w, *h);
                // The inverse predictor only reads already-reconstructed
                // neighbours (left/top/top-left/top-right), so it can
                // reconstruct in place in scan-line order without a
                // second full-frame buffer.
                for y in 0..ih {
                    for x in 0..iw {
                        let i = y * iw + x;
                        let block = (y >> size_bits) * tw + (x >> size_bits);
                        let mode = u32::from(modes.get(block).copied().unwrap_or(0));
                        let pred = {
                            let get = |gx: usize, gy: usize| pixels[gy * iw + gx];
                            pixel_prediction(mode, x, y, iw, &get)
                        };
                        pixels[i] = add_pixel(pixels[i], pred);
                    }
                }
            }
            Transform::Color {
                size_bits,
                elems,
                tw,
                w,
                h,
            } => {
                let (iw, ih) = (*w, *h);
                for y in 0..ih {
                    for x in 0..iw {
                        let i = y * iw + x;
                        let block = (y >> size_bits) * tw + (x >> size_bits);
                        let Some(el) = elems.get(block).copied() else {
                            continue;
                        };
                        let px = pixels[i];
                        let g = shift_channel(px, 8) as i32;
                        let gc = if g >= 128 { g - 256 } else { g };
                        let r = shift_channel(px, 16) as i32;
                        let b = shift_channel(px, 0) as i32;
                        let nr = r + color_delta(el.green_to_red, gc);
                        let nb = b + color_delta(el.green_to_blue, gc);
                        let nrc = nr & 0xff;
                        let nrc_signed = if nrc >= 128 { nrc - 256 } else { nrc };
                        let nb2 = nb + color_delta(el.red_to_blue, nrc_signed);
                        let a = shift_channel(px, 24);
                        pixels[i] = (a << 24)
                            | u32::from(low_byte(nr as u32)) << 16
                            | (px & 0xff00)
                            | u32::from(low_byte(nb2 as u32));
                    }
                }
            }
            Transform::SubtractGreen => {
                for px in &mut pixels {
                    let g = shift_channel(*px, 8);
                    let r = (shift_channel(*px, 16) + g) & 0xff;
                    let b = (shift_channel(*px, 0) + g) & 0xff;
                    *px = (*px & 0xff00_ff00) | (r << 16) | (g << 8) | b;
                }
            }
            Transform::Indexing {
                palette,
                width_bits,
                w,
                h,
                orig_w: stage_w,
            } => {
                let per = 1_usize << width_bits;
                // RFC 9649 section 3.5.4: `width_bits` is the number of
                // bundled indices per green byte's bit width (log2), while
                // each packed index itself takes 8 >> width_bits bits.
                let index_bits = 8_u32 >> *width_bits;
                let index_mask = (1_u32 << index_bits) - 1;
                let target_len = stage_w * orig_h;
                let target_bytes = target_len
                    .checked_mul(std::mem::size_of::<u32>())
                    .ok_or_else(|| {
                        DecodeError::LimitExceeded("vp8l: palette size overflow".to_owned())
                    })?;
                let combined = target_bytes.checked_add(retained).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: palette size overflow".to_owned())
                })?;
                if combined > limit {
                    return Err(DecodeError::LimitExceeded(
                        "vp8l: palette expansion exceeds memory limit".to_owned(),
                    ));
                }
                // Expand in place: every output position of bundled pixel
                // (y, bx) is >= its input index, so walking bundled pixels
                // in reverse order never overwrites unread input.
                if target_len > pixels.len() {
                    pixels
                        .try_reserve_exact(target_len - pixels.len())
                        .map_err(|_| {
                            DecodeError::LimitExceeded(
                                "vp8l: palette output exceeds memory".to_owned(),
                            )
                        })?;
                }
                pixels.resize(target_len, 0);
                for y in (0..*h).rev() {
                    for bx in (0..*w).rev() {
                        let bundled = pixels[y * *w + bx];
                        let g = shift_channel(bundled, 8);
                        for k in 0..per {
                            if bx * per + k >= *stage_w {
                                continue;
                            }
                            let sub_idx = ((g >> (k as u32 * index_bits)) & index_mask) as usize;
                            pixels[y * *stage_w + bx * per + k] =
                                palette.get(sub_idx).copied().unwrap_or(0);
                        }
                    }
                }
            }
        }
    }
    Ok(pixels)
}

#[allow(
    clippy::too_many_lines,
    reason = "one pass parses all four transforms and charges each retained table against the decode budget"
)]
fn read_transforms(
    reader: &mut BitReader<'_>,
    width: usize,
    height: usize,
    limit: usize,
) -> Result<(Vec<Transform>, usize, usize, usize)> {
    let mut transforms: Vec<Transform> = Vec::new();
    transforms.try_reserve_exact(4).map_err(|_| {
        DecodeError::LimitExceeded("vp8l: transform list exceeds memory".to_owned())
    })?;
    let mut cur_w = width;
    let cur_h = height;
    let mut seen = [false; 4];
    let mut retained = 0_usize;
    while reader.read_bit()? == 1 {
        let tt = reader.read_bits(2)? as usize;
        if tt > 3 || seen[tt] {
            return Err(invalid("vp8l: duplicate or unknown transform"));
        }
        seen[tt] = true;
        match tt {
            0 => {
                let size_bits = reader.read_bits(3)? + 2;
                let tw = cur_w.div_ceil(1_usize << size_bits);
                let th = cur_h.div_ceil(1_usize << size_bits);
                let img = decode_image_data(reader, tw, th, false, limit, retained)?;
                let extra = tw.checked_mul(th).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                })?;
                let img_bytes = img.len().checked_mul(4).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                })?;
                let peak = retained
                    .checked_add(img_bytes)
                    .and_then(|n| n.checked_add(extra))
                    .ok_or_else(|| {
                        DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                    })?;
                charge(peak, limit)?;
                let mut modes = Vec::new();
                modes.try_reserve_exact(img.len()).map_err(|_| {
                    DecodeError::LimitExceeded("vp8l: predictor modes exceed memory".to_owned())
                })?;
                for &px in &img {
                    modes.push(low_byte(px >> 8));
                }
                if modes.iter().any(|&m| m > 13) {
                    return Err(invalid("vp8l: predictor mode out of range"));
                }
                retained = retained.checked_add(extra).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                })?;
                transforms.push(Transform::Predictor {
                    size_bits,
                    modes,
                    tw,
                    w: cur_w,
                    h: cur_h,
                });
            }
            1 => {
                let size_bits = reader.read_bits(3)? + 2;
                let tw = cur_w.div_ceil(1_usize << size_bits);
                let th = cur_h.div_ceil(1_usize << size_bits);
                let img = decode_image_data(reader, tw, th, false, limit, retained)?;
                let extra = tw
                    .checked_mul(th)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<ColorElem>()))
                    .ok_or_else(|| {
                        DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                    })?;
                let img_bytes = img.len().checked_mul(4).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                })?;
                let peak = retained
                    .checked_add(img_bytes)
                    .and_then(|n| n.checked_add(extra))
                    .ok_or_else(|| {
                        DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                    })?;
                charge(peak, limit)?;
                let mut elems = Vec::new();
                elems.try_reserve_exact(img.len()).map_err(|_| {
                    DecodeError::LimitExceeded("vp8l: color transform exceeds memory".to_owned())
                })?;
                let as_i8 = |v: u32| -> i32 {
                    let b = v as i32 & 0xff;
                    if b >= 128 { b - 256 } else { b }
                };
                for &px in &img {
                    elems.push(ColorElem {
                        green_to_red: as_i8(px & 0xff),
                        green_to_blue: as_i8((px >> 8) & 0xff),
                        red_to_blue: as_i8((px >> 16) & 0xff),
                    });
                }
                retained = retained.checked_add(extra).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: transform size overflow".to_owned())
                })?;
                transforms.push(Transform::Color {
                    size_bits,
                    elems,
                    tw,
                    w: cur_w,
                    h: cur_h,
                });
            }
            2 => transforms.push(Transform::SubtractGreen),
            _ => {
                let table_size = reader.read_bits(8)? as usize + 1;
                let img = decode_image_data(reader, table_size, 1, false, limit, retained)?;
                let extra = table_size
                    .checked_mul(std::mem::size_of::<u32>())
                    .ok_or_else(|| {
                        DecodeError::LimitExceeded("vp8l: palette size overflow".to_owned())
                    })?;
                let img_bytes = img.len().checked_mul(4).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: palette size overflow".to_owned())
                })?;
                let peak = retained
                    .checked_add(img_bytes)
                    .and_then(|n| n.checked_add(extra))
                    .ok_or_else(|| {
                        DecodeError::LimitExceeded("vp8l: palette size overflow".to_owned())
                    })?;
                charge(peak, limit)?;
                let mut palette = Vec::new();
                palette.try_reserve_exact(table_size).map_err(|_| {
                    DecodeError::LimitExceeded("vp8l: palette exceeds memory".to_owned())
                })?;
                let mut prev = [0_u32; 4];
                for &px in &img {
                    let mut acc = 0_u32;
                    for (k, shift) in [24_u32, 16, 8, 0].into_iter().enumerate() {
                        prev[k] = (prev[k] + shift_channel(px, shift)) & 0xff;
                        acc |= prev[k] << shift;
                    }
                    palette.push(acc);
                }
                retained = retained.checked_add(extra).ok_or_else(|| {
                    DecodeError::LimitExceeded("vp8l: palette size overflow".to_owned())
                })?;
                let width_bits = match table_size {
                    1..=2 => 3,
                    3..=4 => 2,
                    5..=16 => 1,
                    _ => 0,
                };
                transforms.push(Transform::Indexing {
                    palette,
                    width_bits,
                    w: cur_w.div_ceil(1_usize << width_bits),
                    h: cur_h,
                    orig_w: cur_w,
                });
                cur_w = cur_w.div_ceil(1_usize << width_bits);
            }
        }
    }
    Ok((transforms, cur_w, cur_h, retained))
}

/// Parse the VP8L header (signature, size, alpha flag, version).
pub(crate) fn parse_header(data: &[u8]) -> Result<(u32, u32, bool)> {
    if data.len() < 5 || data[0] != 0x2f {
        return Err(invalid("vp8l: bad signature"));
    }
    let mut reader = BitReader::new(&data[1..]);
    let width = reader.read_bits(14)? + 1;
    let height = reader.read_bits(14)? + 1;
    let alpha_used = reader.read_bit()? == 1;
    let version = reader.read_bits(3)?;
    if version != 0 {
        return Err(invalid("vp8l: unsupported version"));
    }
    Ok((width, height, alpha_used))
}

/// Decode a VP8L chunk payload (starting with the 0x2f signature byte).
pub(crate) fn decode(data: &[u8], limit: usize) -> Result<(Vec<u32>, u32, u32, bool)> {
    let (width, height, alpha_used) = parse_header(data)?;
    let (w, h) = (width as usize, height as usize);
    check_budget(
        w.checked_mul(h)
            .ok_or_else(|| DecodeError::LimitExceeded("vp8l: pixel count overflow".to_owned()))?,
        limit,
    )?;
    let mut reader = BitReader::new(&data[1..]);
    let _ = reader.read_bits(14)?;
    let _ = reader.read_bits(14)?;
    let _ = reader.read_bits(1)?;
    let _ = reader.read_bits(3)?;
    let (transforms, cur_w, cur_h, retained) = read_transforms(&mut reader, w, h, limit)?;
    let pixels = decode_image_data(&mut reader, cur_w, cur_h, true, limit, retained)?;
    let out = apply_inverse_transforms(pixels, &transforms, h, limit, retained)?;
    Ok((out, width, height, alpha_used))
}

/// Decode a headerless VP8L stream (the ALPH-chunk alpha payload) at
/// implicit dimensions. Returns the green channel per pixel, which the
/// format defines as the alpha carrier.
pub(crate) fn decode_alpha_stream(
    data: &[u8],
    width: usize,
    height: usize,
    limit: usize,
) -> Result<Vec<u8>> {
    let npixels = width
        .checked_mul(height)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: pixel count overflow".to_owned()))?;
    check_budget(npixels, limit)?;
    let mut reader = BitReader::new(data);
    // The stream carries the transform section (here always empty for
    // conforming encoders) followed by entropy-coded image data.
    let (transforms, cur_w, cur_h, retained) = read_transforms(&mut reader, width, height, limit)?;
    let pixels = decode_image_data(&mut reader, cur_w, cur_h, true, limit, retained)?;
    let out = apply_inverse_transforms(pixels, &transforms, height, limit, retained)?;
    drop(transforms);
    let alpha_live = out
        .len()
        .checked_mul(1 + std::mem::size_of::<u32>())
        .ok_or_else(|| DecodeError::LimitExceeded("vp8l: alpha output overflow".to_owned()))?;
    if alpha_live > limit {
        return Err(DecodeError::LimitExceeded(
            "vp8l: alpha output exceeds memory limit".to_owned(),
        ));
    }
    let mut alpha = Vec::new();
    alpha
        .try_reserve_exact(out.len())
        .map_err(|_| DecodeError::LimitExceeded("vp8l: alpha output exceeds memory".to_owned()))?;
    for &px in &out {
        alpha.push(low_byte(px >> 8));
    }
    Ok(alpha)
}

// ---------------------------------------------------------------------------
// Encoder.
// ---------------------------------------------------------------------------

struct PreparedCode {
    codes: Vec<(u32, u8)>,
    single: bool,
}

fn prepare(freqs: &[u64]) -> PreparedCode {
    let lengths = code_lengths_from_freqs(freqs, 15);
    let single = freqs.iter().filter(|&&f| f > 0).count() <= 1;
    PreparedCode {
        codes: canonical_codes(&lengths),
        single,
    }
}

fn channel_freqs(
    pixels: &[u32],
    alphabet_g: usize,
) -> ([u64; 256], [u64; 256], [u64; 256], [u64; 256]) {
    let mut fr = [0_u64; 256];
    let mut fg = [0_u64; 256];
    let mut fb = [0_u64; 256];
    let mut fa = [0_u64; 256];
    let _ = alphabet_g;
    for &px in pixels {
        fg[low_byte(px >> 8) as usize] += 1;
        fr[low_byte(px >> 16) as usize] += 1;
        fb[low_byte(px) as usize] += 1;
        fa[low_byte(px >> 24) as usize] += 1;
    }
    (fr, fg, fb, fa)
}

fn write_prepared(writer: &mut BitWriter, prepared: &PreparedCode, sym: u8) {
    if prepared.single {
        return;
    }
    let (code, len) = prepared.codes[sym as usize];
    writer.write_code(code, len);
}

fn write_entropy_group(writer: &mut BitWriter, pixels: &[u32], alphabet_g: usize) {
    let (fr, fg, fb, fa) = channel_freqs(pixels, alphabet_g);
    let mut fg_full = vec![0_u64; alphabet_g];
    fg_full[..256].copy_from_slice(&fg);
    let pg = prepare(&fg_full);
    let pr = prepare(&fr);
    let pb = prepare(&fb);
    let pa = prepare(&fa);
    // Write code lengths: G, R, B, A, dist(empty).
    let lengths_of = |freqs: &[u64]| {
        if freqs.iter().filter(|&&f| f > 0).count() <= 1 {
            let mut l = vec![0_u8; freqs.len()];
            if let Some(pos) = freqs.iter().position(|&f| f > 0) {
                l[pos] = 1;
            }
            l
        } else {
            code_lengths_from_freqs(freqs, 15)
        }
    };
    write_code_lengths(writer, &lengths_of(&fg_full));
    write_code_lengths(writer, &lengths_of(&fr));
    write_code_lengths(writer, &lengths_of(&fb));
    write_code_lengths(writer, &lengths_of(&fa));
    let mut dist_lengths = vec![0_u8; 40];
    dist_lengths[0] = 1;
    write_code_lengths(writer, &dist_lengths);
    for &px in pixels {
        write_prepared(writer, &pg, low_byte(px >> 8));
        write_prepared(writer, &pr, low_byte(px >> 16));
        write_prepared(writer, &pb, low_byte(px));
        write_prepared(writer, &pa, low_byte(px >> 24));
    }
}

fn signed_residual_cost(residual: u32) -> u64 {
    let mut cost = 0_u64;
    for shift in [24_u32, 16, 8, 0] {
        let b = shift_channel(residual, shift) as i32;
        let s = if b >= 128 { b - 256 } else { b };
        cost += u64::from(s.unsigned_abs());
    }
    cost
}

/// Encode ARGB pixels as a VP8L stream (with signature and header).
pub(crate) fn encode(
    argb: &[u32],
    width: usize,
    height: usize,
    alpha_used: bool,
    exhaustive_predictors: bool,
) -> std::result::Result<Vec<u8>, EncodeError> {
    let capacity = argb.len().saturating_mul(5).saturating_add(4096);
    let mut writer = BitWriter::new(capacity)?;
    writer.push_byte(0x2f);
    writer.write_bits(u32::try_from(width.saturating_sub(1)).unwrap_or(0), 14);
    writer.write_bits(u32::try_from(height.saturating_sub(1)).unwrap_or(0), 14);
    writer.write_bit(u32::from(alpha_used));
    writer.write_bits(0, 3);
    encode_body(&mut writer, argb, width, height, exhaustive_predictors)?;
    writer.finish()
}

/// Encode the headerless alpha stream carried by an ALPH chunk. Alpha
/// values travel in the green channel of synthetic ARGB pixels.
pub(crate) fn encode_alpha(
    alpha: &[u8],
    width: usize,
    height: usize,
) -> std::result::Result<Vec<u8>, EncodeError> {
    let mut argb = Vec::new();
    argb.try_reserve_exact(alpha.len())
        .map_err(|_| encode_invalid("vp8l: alpha buffer allocation failed"))?;
    for &a in alpha {
        argb.push(0xff00_0000 | (u32::from(a) << 8));
    }
    let capacity = alpha.len().saturating_mul(5).saturating_add(4096);
    let mut writer = BitWriter::new(capacity)?;
    // Transform section: no transforms. The entropy-coded image then
    // follows the spatially-coded form (cache bit, meta-prefix bit,
    // one prefix-code group), matching `decode_alpha_stream`.
    writer.write_bit(0);
    writer.write_bit(0);
    writer.write_bit(0);
    write_entropy_group(&mut writer, &argb, 280);
    let _ = (width, height);
    writer.finish()
}

fn write_entropy_group_no_meta(writer: &mut BitWriter, pixels: &[u32]) {
    writer.write_bit(0); // no color cache
    write_entropy_group(writer, pixels, 280);
}

fn encode_body(
    writer: &mut BitWriter,
    argb: &[u32],
    width: usize,
    height: usize,
    exhaustive: bool,
) -> std::result::Result<(), EncodeError> {
    // Forward subtract-green.
    let mut stage: Vec<u32> = Vec::new();
    stage
        .try_reserve_exact(argb.len())
        .map_err(|_| encode_invalid("vp8l: pixel buffer allocation failed"))?;
    for &px in argb {
        let g = shift_channel(px, 8);
        let r = (shift_channel(px, 16) + 256 - g) & 0xff;
        let b = (shift_channel(px, 0) + 256 - g) & 0xff;
        stage.push((px & 0xff00_ff00) | (r << 16) | (g << 8) | b);
    }
    // Forward predictor transform, 16x16 blocks.
    let size_bits: u32 = 4;
    let block = 1_usize << size_bits;
    let tw = width.div_ceil(block);
    let th = height.div_ceil(block);
    let mut modes = Vec::new();
    modes
        .try_reserve_exact(tw * th)
        .map_err(|_| encode_invalid("vp8l: predictor modes allocation failed"))?;
    modes.resize(tw * th, 0_u8);
    let candidate_modes: &[u8] = if exhaustive {
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    } else {
        &[0, 1, 2, 7, 12, 13]
    };
    let mut source = Vec::new();
    source
        .try_reserve_exact(stage.len())
        .map_err(|_| encode_invalid("vp8l: source buffer allocation failed"))?;
    source.extend_from_slice(&stage);
    for by in 0..th {
        for bx in 0..tw {
            let mut best_mode = 0_u8;
            let mut best_cost = u64::MAX;
            for &mode in candidate_modes {
                let mut cost = 0_u64;
                for y in (by * block)..((by + 1) * block).min(height) {
                    for x in (bx * block)..((bx + 1) * block).min(width) {
                        let pred = pixel_prediction(u32::from(mode), x, y, width, &|gx, gy| {
                            source[gy * width + gx]
                        });
                        cost = cost.saturating_add(signed_residual_cost(sub_pixel(
                            source[y * width + x],
                            pred,
                        )));
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = mode;
                }
            }
            modes[by * tw + bx] = best_mode;
        }
    }
    // Residuals.
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let block_idx = (y >> size_bits) * tw + (x >> size_bits);
            let mode = u32::from(modes[block_idx]);
            let pred = pixel_prediction(mode, x, y, width, &|gx, gy| source[gy * width + gx]);
            stage[i] = sub_pixel(source[i], pred);
        }
    }
    // Stream: subtract-green transform, predictor transform, end.
    writer.write_bit(1);
    writer.write_bits(2, 2);
    writer.write_bit(1);
    writer.write_bits(0, 2);
    writer.write_bits(size_bits - 2, 3);
    let mut pred_pixels = Vec::new();
    pred_pixels
        .try_reserve_exact(modes.len())
        .map_err(|_| encode_invalid("vp8l: predictor modes allocation failed"))?;
    for &m in &modes {
        pred_pixels.push(0xff00_0000 | (u32::from(m) << 8));
    }
    write_entropy_group_no_meta(writer, &pred_pixels);
    writer.write_bit(0);
    // Main image data: no cache, one prefix group.
    writer.write_bit(0);
    writer.write_bit(0);
    write_entropy_group(writer, &stage, 280);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huffman_rejects_incomplete_and_overfull_tables() {
        assert!(matches!(
            Huffman::from_lengths(&[2, 0]),
            Err(DecodeError::Invalid(_))
        ));
        assert!(matches!(
            Huffman::from_lengths(&[1, 1, 1]),
            Err(DecodeError::Invalid(_))
        ));
        assert!(matches!(
            Huffman::from_lengths(&[2, 2, 0]),
            Err(DecodeError::Invalid(_))
        ));
        assert!(Huffman::from_lengths(&[1, 0]).is_ok());
        assert!(Huffman::from_lengths(&[1, 1]).is_ok());
    }

    #[test]
    fn meta_prefix_group_tables_are_charged_against_the_limit()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut w = BitWriter::new(16_384)?;
        w.push_byte(0x2f); // VP8L signature
        w.write_bits(3, 14); // width - 1
        w.write_bits(3, 14); // height - 1
        w.write_bit(0); // alpha not used
        w.write_bits(0, 3); // version
        w.write_bit(0); // no transforms
        w.write_bit(0); // no color cache
        w.write_bit(1); // meta prefix codes present
        w.write_bits(0, 3); // prefix_bits = 2 -> 1x1 entropy image
        w.write_bit(0); // entropy image: no color cache
        // 1x1 entropy image with pixel 0x00ffff00 -> max meta code 0xffff,
        // i.e. 65536 prefix groups requested from a tiny input.
        write_entropy_group(&mut w, &[0x00ff_ff00], 280);
        let bytes = w.finish()?;
        let err = decode(&bytes, 1_000_000);
        assert!(
            matches!(err, Err(DecodeError::LimitExceeded(_))),
            "expected LimitExceeded, got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn palette_expansion_is_charged_with_retained_transforms()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut w = BitWriter::new(65_536)?;
        // Color transform on 64x64 with 16x16 blocks (size_bits 2): retains
        // 256 ColorElem entries (3072 bytes).
        w.write_bit(1);
        w.write_bits(1, 2);
        w.write_bits(0, 3);
        w.write_bit(0);
        write_entropy_group(&mut w, &[0xff00_0000_u32; 256], 280);
        // Two-color indexing transform: retained palette 8 bytes; bundled
        // image is 8x64, expanding back to 64x64 (16384 bytes).
        w.write_bit(1);
        w.write_bits(3, 2);
        w.write_bits(1, 8);
        w.write_bit(0);
        // Palette is delta-coded: black, then red delta.
        write_entropy_group(&mut w, &[0xff00_0000_u32, 0x00ff_0000_u32], 280);
        w.write_bit(0); // end transforms
        let mut main = Vec::new();
        main.try_reserve_exact(8 * 64)
            .map_err(|_| encode_invalid("test buffer allocation failed"))?;
        // One-bit indices alternate 0,1,0,1,... across each bundle.
        main.extend(std::iter::repeat_n(0x0000_aa00_u32, 8 * 64));
        w.write_bit(0); // no color cache
        w.write_bit(0); // no meta prefix
        write_entropy_group(&mut w, &main, 280);
        let stream = w.finish()?;
        // 18_400 lets the initial pixel check (16384), every transform image
        // and the main image decode (14344 + 3640 construction scratch =
        // 17984) pass, then the combined palette expansion (16384) + retained
        // transforms (3080) = 19464 fails.
        assert!(matches!(
            decode_alpha_stream(&stream, 64, 64, 18_400),
            Err(DecodeError::LimitExceeded(ref msg)) if msg.contains("palette expansion")
        ));
        let mut full = vec![0x2f_u8];
        let header = 63_u32 | (63_u32 << 14);
        full.extend_from_slice(&header.to_le_bytes());
        full.extend_from_slice(&stream);
        assert!(matches!(
            decode(&full, 18_400),
            Err(DecodeError::LimitExceeded(ref msg)) if msg.contains("palette expansion")
        ));
        let (pixels, width, height, _) = decode(&full, 100_000)?;
        assert_eq!((width, height), (64, 64));
        assert_eq!(pixels.first().copied(), Some(0xff00_0000));
        assert_eq!(pixels.get(1).copied(), Some(0xffff_0000));
        let alpha = decode_alpha_stream(&stream, 64, 64, 100_000)?;
        assert_eq!(alpha.len(), 64 * 64);
        Ok(())
    }
}
