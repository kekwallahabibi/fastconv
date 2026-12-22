//! Streaming MPEG Layer III decoder.

use crate::tables;
use crate::{BitReader, ChannelMode, Error, GLOBAL_GAIN, Version};
use std::sync::OnceLock;

/// Maximum bytes buffered while searching for a frame. A valid frame
/// plus the 511-byte reservoir is far below this; the cap keeps garbage
/// input from growing memory without bound.
const MAX_BUFFERED: usize = 1 << 20;
/// Bytes of reservoir retained between frames.
const RESERVOIR_KEEP: usize = 4096;
/// Synthesis output gain, calibrated so decoded full-scale signals
/// match the specification PCM level.
const SYNTH_GAIN: f32 = 0.8795;

/// Parsed MP3 frame-header facts, exposed for demuxers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Header {
    version: Version,
    protected: bool,
    bitrate_kbps: u32,
    sample_rate: u32,
    padding: bool,
    channel_mode: ChannelMode,
    frame_length: usize,
    band_row: usize,
}

impl Header {
    /// MPEG-1 (1152 samples/frame) rather than MPEG-2/2.5 (576).
    #[must_use]
    pub const fn is_mpeg1(&self) -> bool {
        matches!(self.version, Version::V1)
    }

    /// Whether a CRC16 follows the header (carries over side info).
    #[must_use]
    pub const fn protected(&self) -> bool {
        self.protected
    }

    /// Compressed bitrate in kbps.
    #[must_use]
    pub const fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }

    /// Sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Samples per channel carried by one frame (1152 or 576).
    #[must_use]
    pub const fn samples_per_frame(&self) -> usize {
        self.version.samples_per_frame()
    }

    /// Total frame length in bytes including header and padding slot.
    #[must_use]
    pub const fn frame_length(&self) -> usize {
        self.frame_length
    }

    /// Number of audio channels (1 or 2).
    #[must_use]
    pub const fn channels(&self) -> u16 {
        match self.channel_mode {
            ChannelMode::SingleChannel => 1,
            _ => 2,
        }
    }
}

/// Try to parse a 4-byte frame header at the start of `bytes`.
/// Returns `None` when the bytes are not a valid Layer III header.
#[must_use]
pub fn parse_header(bytes: &[u8]) -> Option<Header> {
    if bytes.len() < 4 {
        return None;
    }
    if bytes[0] != 0xFF || (bytes[1] & 0xE0) != 0xE0 {
        return None;
    }
    let version = match (bytes[1] >> 3) & 0x3 {
        0b00 => Version::V25,
        0b10 => Version::V2,
        0b11 => Version::V1,
        _ => return None,
    };
    if ((bytes[1] >> 1) & 0x3) != 0b01 {
        return None;
    }
    let protected = (bytes[1] & 0x1) == 0;
    let bitrate_index = (bytes[2] >> 4) & 0x0F;
    if bitrate_index == 0 || bitrate_index == 0x0F {
        return None;
    }
    let bitrate_kbps = match version {
        Version::V1 => crate::BITRATES_MPEG1[usize::from(bitrate_index - 1)],
        Version::V2 | Version::V25 => crate::BITRATES_MPEG2[usize::from(bitrate_index - 1)],
    };
    if bitrate_kbps == 0 {
        return None;
    }
    let sample_rate_index_bits = u32::from((bytes[2] >> 2) & 0x3);
    let sample_rate = crate::sample_rate(version, sample_rate_index_bits)?;
    let padding = ((bytes[2] >> 1) & 0x1) != 0;
    let mode_ext = (bytes[3] >> 4) & 0x3;
    let channel_mode = match bytes[3] >> 6 {
        0b00 => ChannelMode::Stereo,
        0b01 => ChannelMode::JointStereo {
            ms: (mode_ext & 0x2) != 0,
            intensity: (mode_ext & 0x1) != 0,
        },
        0b10 => ChannelMode::DualChannel,
        _ => ChannelMode::SingleChannel,
    };
    Some(Header {
        version,
        protected,
        bitrate_kbps,
        sample_rate,
        padding,
        channel_mode,
        frame_length: crate::frame_length(version, bitrate_kbps, sample_rate, padding),
        band_row: crate::band_row(version, sample_rate_index_bits),
    })
}

/// One decoded frame: interleaved `f32` samples plus stream facts.
pub struct DecodedFrame {
    /// Interleaved samples, `samples_per_channel * channels` long.
    pub samples: Vec<f32>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count (1 or 2).
    pub channels: u16,
    /// Header this frame was decoded from.
    pub header: Header,
}

/// Streaming Layer III decoder with bit-reservoir handling.
pub struct Mp3Decoder {
    buffer: Vec<u8>,
    buffer_start: usize,
    reservoir: Vec<u8>,
    /// Per-channel IMDCT overlap tails: `[channel][subband][18]`.
    imdct_tail: [[[f32; 18]; 32]; 2],
    /// Per-channel synthesis history: last 16 subband blocks.
    synth_hist: [[[f32; 32]; 16]; 2],
    synth_head: [usize; 2],
    header: Option<Header>,
    /// Bytes of a leading `ID3v2` payload still to discard.
    id3_remaining: usize,
}

impl Default for Mp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp3Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            buffer_start: 0,
            reservoir: Vec::new(),
            imdct_tail: [[[0.0; 18]; 32]; 2],
            synth_hist: [[[0.0; 32]; 16]; 2],
            synth_head: [0, 0],
            header: None,
            id3_remaining: 0,
        }
    }

    /// Facts from the most recent valid frame header, if any.
    #[must_use]
    pub const fn header(&self) -> Option<Header> {
        self.header
    }

    /// Append compressed bytes to the input buffer.
    ///
    /// # Errors
    /// [`Error::BufferOverflow`] when more than 1 MiB is buffered without
    /// a complete frame being consumed (garbage-stream protection).
    pub fn feed(&mut self, data: &[u8]) -> Result<(), Error> {
        if data.is_empty() {
            return Ok(());
        }
        let buffered = self.buffer.len().saturating_sub(self.buffer_start);
        if data.len() > MAX_BUFFERED.saturating_sub(buffered) {
            return Err(Error::BufferOverflow);
        }
        self.buffer
            .try_reserve(data.len())
            .map_err(|_| Error::BufferOverflow)?;
        self.buffer.extend_from_slice(data);
        Ok(())
    }

    /// Decode the next complete frame.
    ///
    /// Returns `Ok(None)` when more input is needed (or only a partial
    /// frame is buffered).
    ///
    /// # Errors
    /// [`Error::InvalidFrame`] on corrupt granule data.
    pub fn next_frame(&mut self) -> Result<Option<DecodedFrame>, Error> {
        loop {
            let available = &self.buffer[self.buffer_start..];
            if available.len() < 4 {
                return Ok(None);
            }
            // Discard the rest of a leading ID3v2 payload as it arrives, so a
            // tag larger than the audio buffer cap can still be skipped.
            if self.id3_remaining > 0 {
                let drop = self.id3_remaining.min(available.len());
                self.buffer_start += drop;
                self.id3_remaining -= drop;
                self.compact();
                if self.id3_remaining > 0 {
                    return Ok(None);
                }
                continue;
            }
            // Skip a leading ID3v2 tag (header + syncsafe payload size)
            // without buffering its payload as audio. An incomplete header is
            // retained until the remaining bytes arrive.
            if available.len() >= 3 && &available[..3] == b"ID3" {
                if available.len() < 10 {
                    return Ok(None);
                }
                let size = (usize::from(available[6] & 0x7F) << 21)
                    | (usize::from(available[7] & 0x7F) << 14)
                    | (usize::from(available[8] & 0x7F) << 7)
                    | usize::from(available[9] & 0x7F);
                let footer = if available[5] & 0x10 != 0 { 10 } else { 0 };
                self.id3_remaining = size + footer;
                self.buffer_start += 10;
                self.compact();
                continue;
            }
            let Some(header) = parse_header(available) else {
                self.buffer_start += 1;
                self.compact();
                continue;
            };
            if available.len() < header.frame_length {
                return Ok(None);
            }
            let frame: Vec<u8> = available[..header.frame_length].to_vec();
            self.buffer_start += header.frame_length;
            self.compact();
            self.header = Some(header);
            let samples = self.decode_frame(&frame, header)?;
            if samples.is_empty() {
                // Metadata frame (Xing/Info): not audio, keep scanning.
                continue;
            }
            return Ok(Some(DecodedFrame {
                samples,
                sample_rate: header.sample_rate,
                channels: header.channels(),
                header,
            }));
        }
    }

    fn compact(&mut self) {
        if self.buffer_start == 0 {
            return;
        }
        if self.buffer_start == self.buffer.len() {
            self.buffer.clear();
            self.buffer_start = 0;
        } else if self.buffer_start >= 65_536 {
            self.buffer.drain(..self.buffer_start);
            self.buffer_start = 0;
        }
    }
}

/// One granule's parsed side information plus decoded spectral lines.
#[derive(Clone)]
struct Granule {
    part2_3_length: usize,
    big_values: usize,
    global_gain: i32,
    scalefac_compress: u32,
    block_type: u8,
    switch_point: bool,
    table_select: [u32; 3],
    subblock_gain: [i32; 3],
    region_size: [usize; 3],
    preflag: bool,
    scalefac_scale: bool,
    count1table_select: u32,
    long_end: usize,
    short_start: usize,
    /// Long subbands at the start of a mixed block (0 otherwise).
    long_subbands: usize,
    scale_factors: [i32; 40],
    is_illegal: u64,
    /// 576 requantized spectral lines in Huffman order (window-major
    /// within short scalefactor bands).
    hybrid: [f32; 576],
}

impl Default for Granule {
    fn default() -> Self {
        Self {
            part2_3_length: 0,
            big_values: 0,
            global_gain: 0,
            scalefac_compress: 0,
            block_type: 0,
            switch_point: false,
            table_select: [0; 3],
            subblock_gain: [0; 3],
            region_size: [0; 3],
            preflag: false,
            scalefac_scale: false,
            count1table_select: 0,
            long_end: 22,
            short_start: 13,
            long_subbands: 0,
            scale_factors: [0; 40],
            is_illegal: 0,
            hybrid: [0.0; 576],
        }
    }
}

/// Cumulative long-band boundaries in units of spectral-line pairs.
const BAND_INDEX_LONG: [[usize; 23]; 9] = {
    let mut table = [[0_usize; 23]; 9];
    let mut row = 0;
    while row < 9 {
        let mut acc = 0_usize;
        let mut col = 0;
        while col < 22 {
            table[row][col] = acc;
            acc += (tables::BAND_SIZE_LONG[row][col] as usize) >> 1;
            col += 1;
        }
        table[row][22] = acc;
        row += 1;
    }
    table
};

fn region_offset2size(g: &mut Granule) {
    g.region_size[2] = 288;
    let mut prev = 0_usize;
    for slot in &mut g.region_size {
        let clamped = (*slot).min(g.big_values);
        *slot = clamped.saturating_sub(prev);
        prev = clamped;
    }
}

fn init_long_region(g: &mut Granule, header: &Header, ra1: usize, ra2: usize) {
    g.region_size[0] = BAND_INDEX_LONG[header.band_row][ra1 + 1];
    let end = (ra1 + ra2 + 2).min(22);
    g.region_size[1] = BAND_INDEX_LONG[header.band_row][end];
}

fn init_short_region(g: &mut Granule, header: &Header) {
    g.region_size[0] = if g.block_type == 2 {
        if header.band_row == 8 { 36 } else { 18 }
    } else if header.band_row <= 2 {
        18
    } else if header.band_row != 8 {
        27
    } else {
        54
    };
    g.region_size[1] = 288;
}

fn compute_band_indexes(g: &mut Granule, header: &Header) {
    if g.block_type == 2 {
        if g.switch_point {
            g.long_end = if header.band_row <= 2 { 8 } else { 6 };
            g.short_start = 3;
            // Lines before the switch point are long: the band-table sum
            // (BAND_INDEX_LONG halves each width) decides how many subbands
            // that is (2 at 32/44.1/48 kHz, 4 at 8 kHz).
            g.long_subbands = 2 * BAND_INDEX_LONG[header.band_row][g.long_end] / 18;
        } else {
            g.long_end = 0;
            g.short_start = 0;
            g.long_subbands = 0;
        }
    } else {
        g.short_start = 13;
        g.long_end = 22;
        g.long_subbands = 0;
    }
}

/// Split an LSF `scalefac_compress` value into per-region bit widths.
fn lsf_sf_expand(sf_in: u32, n1: u32, n2: u32, n3: u32) -> [u32; 4] {
    fn split(sf: &mut u32, n: u32) -> u32 {
        if n == 3 {
            let m = (*sf * 171) >> 9;
            let dst = *sf - 3 * m;
            *sf = m;
            dst
        } else if n == 4 {
            let dst = *sf & 3;
            *sf >>= 2;
            dst
        } else if n == 5 {
            let m = (*sf * 205) >> 10;
            let dst = *sf - 5 * m;
            *sf = m;
            dst
        } else if n == 6 {
            let m = (*sf * 171) >> 10;
            let dst = *sf - 6 * m;
            *sf = m;
            dst
        } else {
            0
        }
    }
    let mut sf = sf_in;
    let s3 = split(&mut sf, n3);
    let s2 = split(&mut sf, n2);
    let s1 = split(&mut sf, n1);
    [sf, s1, s2, s3]
}

struct PairTable {
    /// (codeword length, codeword) -> packed symbol.
    by_code: std::collections::HashMap<(u32, u32), u16>,
    max_len: u32,
}

fn build_pair_tables() -> Vec<PairTable> {
    // Codewords are assigned sequentially in specification table order:
    // each entry takes the next available code at its length. This is
    // the assignment the format mandates (the tables are listed in
    // codeword order), not a length-sorted canonical assignment.
    let mut tables = Vec::with_capacity(16);
    tables.push(PairTable {
        by_code: std::collections::HashMap::new(),
        max_len: 0,
    });
    let mut offset = 0_usize;
    for &size_minus_one in tables::HUFF_TABLE_SIZES_MINUS_ONE {
        let count = size_minus_one + 1;
        let slice = &tables::HUFF_LENS[offset..offset + count];
        let syms = &tables::HUFF_SYMBOLS[offset..offset + count];
        let mut by_code = std::collections::HashMap::new();
        let mut code: u32 = 0;
        let mut max_len = 0_u32;
        for (i, &len_byte) in slice.iter().enumerate() {
            let len = u32::from(len_byte);
            if len == 0 || len > 32 {
                continue;
            }
            let raw = u16::from(syms[i]);
            let x = raw >> 4;
            let y = raw & 0x0F;
            let packed = (x << 5) | (if x != 0 && y != 0 { 16 } else { 0 }) | y;
            by_code.insert((len, code >> (32 - len)), packed);
            code = code.wrapping_add(1_u32 << (32 - len));
            max_len = max_len.max(len);
        }
        tables.push(PairTable { by_code, max_len });
        offset += count;
    }
    tables
}

fn pair_tables() -> &'static Vec<PairTable> {
    static TABLES: OnceLock<Vec<PairTable>> = OnceLock::new();
    TABLES.get_or_init(build_pair_tables)
}

fn decode_pair_symbol(reader: &mut BitReader<'_>, table_index: usize) -> Option<u16> {
    let table = pair_tables().get(table_index)?;
    if table.max_len == 0 {
        return None;
    }
    let mut code: u32 = 0;
    for len in 1..=table.max_len {
        code = (code << 1) | reader.read(1);
        if let Some(&symbol) = table.by_code.get(&(len, code)) {
            return Some(symbol);
        }
    }
    None
}

fn quad_lookup(which: usize, code: u32, len: u32) -> Option<u16> {
    for symbol in 0..16_usize {
        if u32::from(tables::QUAD_BITS[which][symbol]) == len
            && u32::from(tables::QUAD_CODES[which][symbol]) == code
        {
            return u16::try_from(symbol).ok();
        }
    }
    None
}

fn requantize(value: i32, exponent: i32) -> f32 {
    if value <= 0 {
        return 0.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "quantized magnitudes are small integers"
    )]
    let v = value as f32;
    #[allow(clippy::cast_precision_loss, reason = "exponents are small integers")]
    let e = exponent as f32;
    v.powf(4.0 / 3.0) * (e * 0.25).exp2() * GLOBAL_GAIN
}

fn exponents_from_scale_factors(g: &Granule, header: &Header) -> [i32; 576] {
    let mut exponents = [0_i32; 576];
    let mut pos = 0_usize;
    let gain = g.global_gain - 210;
    let shift = u32::from(g.scalefac_scale) + 1;
    let row = header.band_row;
    for i in 0..g.long_end {
        let pre = i32::from(tables::PRETAB[usize::from(g.preflag)][i.min(21)]);
        let sf = g.scale_factors.get(i).copied().unwrap_or(0);
        let value = gain - ((sf + pre) << shift);
        let len = usize::from(tables::BAND_SIZE_LONG[row][i]);
        for _ in 0..len {
            if pos < 576 {
                exponents[pos] = value;
                pos += 1;
            }
        }
    }
    if g.short_start < 13 {
        let mut k = g.long_end;
        for i in g.short_start..13 {
            let len = usize::from(tables::BAND_SIZE_SHORT[row][i]);
            for window in 0..3_usize {
                let sub_gain = g.subblock_gain[window];
                let sf = g.scale_factors.get(k).copied().unwrap_or(0);
                let value = gain - (sub_gain << 3) - (sf << shift);
                k += 1;
                for _ in 0..len {
                    if pos < 576 {
                        exponents[pos] = value;
                        pos += 1;
                    }
                }
            }
        }
    }
    exponents
}

impl Mp3Decoder {
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        reason = "granule-major indexing over [channel][granule] slots is the wire order; splitting further would obscure the reservoir flow"
    )]
    fn decode_frame(&mut self, frame: &[u8], header: Header) -> Result<Vec<f32>, Error> {
        let channels = usize::from(header.channels());
        let version = header.version;
        // The optional CRC16 after the header is skipped without
        // verification, matching common decoder practice: several
        // encoders in the wild emit incorrect CRCs, and the granule
        // syntax itself is fully validated below.
        let header_bytes = if header.protected { 6 } else { 4 };
        if frame.len() < header_bytes {
            return Err(Error::InvalidFrame);
        }
        let mut side = BitReader::new(&frame[header_bytes..]);
        let main_data_begin;
        let mut scfsi = [[0_u32; 2]; 2];
        let mut granules: [[Granule; 2]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| Granule::default()));
        let nb_granules = version.granules();
        if version.is_lsf() {
            main_data_begin = usize::try_from(side.read(8)).unwrap_or(0);
            let _ = side.read(u32::try_from(channels).unwrap_or(0));
        } else {
            main_data_begin = usize::try_from(side.read(9)).unwrap_or(0);
            if channels == 2 {
                let _ = side.read(3);
            } else {
                let _ = side.read(5);
            }
            for slot in &mut scfsi[..channels] {
                slot[1] = side.read(4);
            }
        }
        for gr in 0..nb_granules {
            for ch in 0..channels {
                read_granule_side_info(&mut side, &mut granules[ch][gr], &header)?;
            }
        }
        let side_bytes = side.bits_read().div_ceil(8);
        let frame_main = frame
            .get(header_bytes + side_bytes..)
            .ok_or(Error::InvalidFrame)?;
        // Assemble reservoir + this frame's main data.
        let mut segment: Vec<u8> = Vec::with_capacity(frame_main.len() + main_data_begin);
        let reservoir_take = main_data_begin.min(self.reservoir.len());
        let skipped = self.reservoir.len() - reservoir_take;
        // Missing reservoir bytes (stream start, cut or loss) are zeros that
        // precede the retained bytes: the retained tail must sit immediately
        // before this frame's main data.
        if reservoir_take < main_data_begin {
            segment.resize(main_data_begin - reservoir_take, 0);
        }
        segment.extend_from_slice(&self.reservoir[skipped..]);
        segment.extend_from_slice(frame_main);
        // The segment begins exactly `main_data_begin` bytes before this
        // frame's main data; granule bits start at its first byte.
        let mut reader = BitReader::new(&segment);
        let tag_at = header_bytes + side_bytes;
        let is_xing = frame
            .get(tag_at..tag_at + 4)
            .is_some_and(|tag| tag == b"Xing" || tag == b"Info");
        if is_xing {
            // Xing/Info is a metadata frame, not audio: skip it instead of
            // synthesizing a silent frame, and drop its bytes from the
            // reservoir (they are a tag, not main data).
            self.reservoir.clear();
            return Ok(Vec::new());
        }
        let mut out = vec![0.0_f32; version.samples_per_frame() * channels];
        for gr in 0..nb_granules {
            for ch in 0..channels {
                let previous_sf = granules[ch][0].scale_factors;
                let granule_start = reader.bits_read();
                let granule_end = granule_start + granules[ch][gr].part2_3_length;
                if granule_end > segment.len() * 8 {
                    return Err(Error::InvalidFrame);
                }
                read_scalefactors(
                    &mut reader,
                    &mut granules[ch][gr],
                    &header,
                    previous_sf,
                    ch,
                    gr,
                    scfsi[ch][gr],
                );
                if reader.bits_read() > granule_end {
                    return Err(Error::InvalidFrame);
                }
                let exponents = exponents_from_scale_factors(&granules[ch][gr], &header);
                huffman_decode(&mut reader, &mut granules[ch][gr], &exponents, granule_end)?;
                if reader.bits_read() > granule_end {
                    return Err(Error::InvalidFrame);
                }
                if reader.bits_read() < granule_end {
                    reader.skip_bits(granule_end - reader.bits_read());
                }
            }
            if channels == 2 {
                compute_stereo(&mut granules, gr, &header);
            }
            for ch in 0..channels {
                let g = granules[ch][gr].clone();
                let coeffs = reorder_coeffs(&g, &header);
                let coeffs = antialias(coeffs, &g);
                let subband = self.compute_imdct(&coeffs, &g, ch);
                let matrix = crate::modulation_matrix();
                for block in 0..18 {
                    let pcm = self.synth_block(matrix, ch, &subband[block]);
                    for (i, sample) in pcm.iter().enumerate() {
                        out[(gr * 576 + block * 32 + i) * channels + ch] = *sample;
                    }
                }
            }
        }
        let consumed = reader.bits_read() / 8;
        let remaining: &[u8] = if consumed < segment.len() {
            &segment[consumed..]
        } else {
            &[]
        };
        let keep_from = remaining.len().saturating_sub(RESERVOIR_KEEP);
        self.reservoir = remaining[keep_from..].to_vec();
        Ok(out)
    }

    fn compute_imdct(
        &mut self,
        coeffs: &[[f32; 18]; 32],
        g: &Granule,
        channel: usize,
    ) -> [[f32; 32]; 18] {
        let mut out = [[0.0_f32; 32]; 18];
        let is_short = g.block_type == 2;
        for subband in 0..32 {
            let tail = &mut self.imdct_tail[channel][subband];
            let odd = subband % 2 == 1;
            let long_type = !is_short || (g.switch_point && subband < g.long_subbands);
            if long_type {
                let window_kind = if is_short { 0 } else { g.block_type };
                let mut y = crate::imdct36(&coeffs[subband]);
                if odd {
                    for (n, slot) in y.iter_mut().enumerate() {
                        if n % 2 == 1 {
                            *slot = -*slot;
                        }
                    }
                }
                let window_fn: fn(usize) -> f32 = match window_kind {
                    1 => crate::start_window,
                    3 => crate::stop_window,
                    _ => crate::long_window,
                };
                for (n, slot) in y.iter_mut().enumerate() {
                    *slot *= window_fn(n);
                }
                for i in 0..18 {
                    out[i][subband] = tail[i] + y[i];
                    tail[i] = y[i + 18];
                }
            } else {
                let mut ys = [[0.0_f32; 12]; 3];
                for w in 0..3 {
                    let mut c = [0.0_f32; 6];
                    c.copy_from_slice(&coeffs[subband][w * 6..w * 6 + 6]);
                    ys[w] = crate::imdct12(&c);
                    if odd {
                        for (n, slot) in ys[w].iter_mut().enumerate() {
                            if n % 2 == 1 {
                                *slot = -*slot;
                            }
                        }
                    }
                    for (n, slot) in ys[w].iter_mut().enumerate() {
                        *slot *= crate::short_window(n);
                    }
                }
                let mut next = [0.0_f32; 18];
                for i in 0..6 {
                    out[i][subband] = tail[i];
                    out[6 + i][subband] = tail[6 + i] + ys[0][i];
                    out[12 + i][subband] = tail[12 + i] + ys[0][6 + i] + ys[1][i];
                    next[i] = ys[1][6 + i] + ys[2][i];
                    next[6 + i] = ys[2][6 + i];
                }
                *tail = next;
            }
        }
        out
    }

    fn synth_block(
        &mut self,
        matrix: &[[f32; 32]],
        channel: usize,
        sb_samples: &[f32; 32],
    ) -> [f32; 32] {
        let head = self.synth_head[channel];
        self.synth_hist[channel][head] = *sb_samples;
        self.synth_head[channel] = (head + 1) % 16;
        let mut out = [0.0_f32; 32];
        for lag in 0..16 {
            let slot = (head + 16 - lag) % 16;
            let block = &self.synth_hist[channel][slot];
            for j in 0..32 {
                let mut acc = 0.0_f32;
                for k in 0..32 {
                    acc += matrix[lag * 32 + j][k] * block[k];
                }
                out[j] += acc;
            }
        }
        for slot in &mut out {
            *slot *= SYNTH_GAIN;
        }
        out
    }
}

fn read_granule_side_info(
    reader: &mut BitReader<'_>,
    g: &mut Granule,
    header: &Header,
) -> Result<(), Error> {
    g.part2_3_length = usize::try_from(reader.read(12)).unwrap_or(0);
    g.big_values = usize::try_from(reader.read(9)).unwrap_or(0);
    // 288 pairs cover the full 576-line granule; larger counts are corrupt.
    if g.big_values > 288 {
        return Err(Error::InvalidFrame);
    }
    let mut global_gain = i32::try_from(reader.read(8)).unwrap_or(0);
    let (ms, intensity) = match header.channel_mode {
        ChannelMode::JointStereo { ms, intensity } => (ms, intensity),
        _ => (false, false),
    };
    if ms && !intensity {
        global_gain -= 2;
    }
    g.global_gain = global_gain;
    if header.version.is_lsf() {
        g.scalefac_compress = reader.read(9);
    } else {
        g.scalefac_compress = reader.read(4);
    }
    if reader.read_bool() {
        g.block_type = u8::try_from(reader.read(2)).unwrap_or(0);
        // Block type 00 is reserved when window switching is on.
        if g.block_type == 0 {
            return Err(Error::InvalidFrame);
        }
        g.switch_point = reader.read_bool();
        for slot in g.table_select.iter_mut().take(2) {
            *slot = reader.read(5);
        }
        for slot in &mut g.subblock_gain {
            *slot = i32::try_from(reader.read(3)).unwrap_or(0);
        }
        init_short_region(g, header);
    } else {
        g.block_type = 0;
        g.switch_point = false;
        for slot in &mut g.table_select {
            *slot = reader.read(5);
        }
        let ra1 = usize::try_from(reader.read(4)).unwrap_or(0);
        let ra2 = usize::try_from(reader.read(3)).unwrap_or(0);
        init_long_region(g, header, ra1, ra2);
    }
    region_offset2size(g);
    compute_band_indexes(g, header);
    g.preflag = if header.version.is_lsf() {
        false
    } else {
        reader.read_bool()
    };
    g.scalefac_scale = reader.read_bool();
    g.count1table_select = reader.read(1);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "scalefactor read needs granule slot, header and previous granule for scfsi reuse; MPEG-1 and LSF layouts share one sequential reader"
)]
fn read_scalefactors(
    reader: &mut BitReader<'_>,
    g: &mut Granule,
    header: &Header,
    previous_sf: [i32; 40],
    channel: usize,
    granule_index: usize,
    scfsi: u32,
) {
    if !header.version.is_lsf() {
        let idx = usize::try_from(g.scalefac_compress).unwrap_or(0) % 16;
        let slen1 = u32::from(tables::SLEN1[idx]);
        let slen2 = u32::from(tables::SLEN2[idx]);
        if g.block_type == 2 {
            let n1 = if g.switch_point { 17 } else { 18 };
            let mut j = 0_usize;
            for _ in 0..n1 {
                g.scale_factors[j] = i32::try_from(reader.read(slen1)).unwrap_or(0);
                j += 1;
            }
            if slen2 > 0 {
                for _ in 0..18 {
                    g.scale_factors[j] = i32::try_from(reader.read(slen2)).unwrap_or(0);
                    j += 1;
                }
                for _ in 0..3 {
                    g.scale_factors[j] = 0;
                    j += 1;
                }
            } else {
                for _ in 0..21 {
                    g.scale_factors[j] = 0;
                    j += 1;
                }
            }
        } else {
            let previous = previous_sf;
            let mut j = 0_usize;
            for group in 0..4_usize {
                let n = if group == 0 { 6 } else { 5 };
                let reuse = granule_index == 1 && (scfsi & (0x8_u32 >> group)) != 0;
                if reuse {
                    for _ in 0..n {
                        g.scale_factors[j] = previous[j];
                        j += 1;
                    }
                } else {
                    let slen = if group < 2 { slen1 } else { slen2 };
                    for _ in 0..n {
                        g.scale_factors[j] = i32::try_from(reader.read(slen)).unwrap_or(0);
                        j += 1;
                    }
                }
            }
            g.scale_factors[j] = 0;
        }
        return;
    }
    let tindex = if g.block_type == 2 {
        if g.switch_point { 2 } else { 1 }
    } else {
        0
    };
    let intensity_ch = matches!(
        header.channel_mode,
        ChannelMode::JointStereo {
            intensity: true,
            ..
        }
    ) && channel == 1;
    let (slen, tindex2) = if intensity_ch {
        let sf = g.scalefac_compress >> 1;
        if sf < 180 {
            (lsf_sf_expand(sf, 6, 6, 0), 3_usize)
        } else if sf < 244 {
            (lsf_sf_expand(sf - 180, 4, 4, 0), 4)
        } else {
            (lsf_sf_expand(sf - 244, 3, 0, 0), 5)
        }
    } else {
        let sf = g.scalefac_compress;
        if sf < 400 {
            (lsf_sf_expand(sf, 5, 4, 4), 0_usize)
        } else if sf < 500 {
            (lsf_sf_expand(sf - 400, 5, 4, 0), 1)
        } else {
            (lsf_sf_expand(sf - 500, 3, 0, 0), 2)
        }
    };
    if !intensity_ch && g.scalefac_compress >= 500 {
        g.preflag = true;
    }
    let mut is_illegal = 0_u64;
    let mut j = 0_usize;
    for (region, &sl) in slen.iter().enumerate() {
        let n = usize::from(tables::LSF_NSF[tindex2][tindex][region]);
        if sl > 0 {
            let illegal_value = (1_u32 << sl) - 1;
            for _ in 0..n {
                let value = reader.read(sl);
                if value == illegal_value && j < 64 {
                    is_illegal |= 1_u64 << j;
                }
                g.scale_factors[j] = i32::try_from(value).unwrap_or(0);
                j += 1;
            }
        } else {
            for _ in 0..n {
                g.scale_factors[j] = 0;
                j += 1;
            }
        }
    }
    for slot in g.scale_factors.iter_mut().skip(j) {
        *slot = 0;
    }
    g.is_illegal = is_illegal;
}

#[allow(
    clippy::too_many_lines,
    reason = "pair regions, escape handling and count1 region form one sequential bitstream read"
)]
fn huffman_decode(
    reader: &mut BitReader<'_>,
    g: &mut Granule,
    exponents: &[i32; 576],
    granule_end_bit: usize,
) -> Result<(), Error> {
    let mut hybrid = [0.0_f32; 576];
    let mut pos = 0_usize;
    for region in 0..3_usize {
        let pairs = g.region_size[region];
        let select = usize::try_from(g.table_select[region]).unwrap_or(0);
        let (table_index, linbits) = tables::HUFF_DATA[select.min(31)];
        if table_index == 0 {
            pos += pairs * 2;
            continue;
        }
        for _ in 0..pairs {
            if pos + 1 >= 576 {
                break;
            }
            if reader.bits_read() >= granule_end_bit {
                // The pairs below `big_values` are mandatory: running out of
                // granule payload here is corruption, not a clean end.
                return Err(Error::InvalidFrame);
            }
            if reader.bits_left() == 0 {
                return Err(Error::InvalidFrame);
            }
            let Some(symbol) = decode_pair_symbol(reader, usize::from(table_index)) else {
                return Err(Error::InvalidFrame);
            };
            let x_part = i32::from(symbol >> 5);
            let y_part = i32::from(symbol & 0x0F);
            let exponent = exponents[pos];
            if symbol & 16 != 0 {
                let mut xv = x_part;
                if xv == 15 {
                    xv += i32::try_from(reader.read(u32::from(linbits))).unwrap_or(0);
                }
                let v = requantize(xv, exponent);
                hybrid[pos] = if xv != 0 && reader.read_bool() { -v } else { v };
                let exponent_y = exponents[pos + 1];
                let mut yv = y_part;
                if yv == 15 {
                    yv += i32::try_from(reader.read(u32::from(linbits))).unwrap_or(0);
                }
                let v = requantize(yv, exponent_y);
                hybrid[pos + 1] = if yv != 0 && reader.read_bool() { -v } else { v };
            } else {
                let total = x_part + y_part;
                let at = if y_part != 0 { pos + 1 } else { pos };
                let at_exponent = exponents[at];
                let mut v = total;
                if v == 0 {
                    // No sign bit follows a zero pair.
                } else if v == 15 {
                    v += i32::try_from(reader.read(u32::from(linbits))).unwrap_or(0);
                    let value = requantize(v, at_exponent);
                    hybrid[at] = if reader.read_bool() { -value } else { value };
                } else {
                    let value = requantize(v, at_exponent);
                    hybrid[at] = if reader.read_bool() { -value } else { value };
                }
            }
            pos += 2;
        }
    }
    let which = usize::try_from(g.count1table_select).unwrap_or(0);
    while pos <= 572 {
        // A full granule can end exactly at the segment end: stop there
        // instead of treating the clean end as corruption.
        if reader.bits_read() >= granule_end_bit {
            break;
        }
        if reader.bits_left() == 0 {
            return Err(Error::InvalidFrame);
        }
        // count1 is speculative padding: decode one quad on a temporary
        // cursor and commit it only if the code and all its sign bits fit
        // inside the granule endpoint.
        let start = reader.bits_read();
        let mut code = 0_u32;
        let mut len = 0_u32;
        let mut found = None;
        while len < 6 {
            if reader.bits_read() >= granule_end_bit {
                break;
            }
            code = (code << 1) | reader.read(1);
            len += 1;
            if let Some(symbol) = quad_lookup(which, code, len) {
                found = Some(symbol);
                break;
            }
        }
        let Some(mask) = found else {
            reader.set_position(start);
            if len == 6 {
                eprintln!(
                    "DBG count1 no-match read={} end={granule_end_bit}",
                    reader.bits_read()
                );
                return Err(Error::InvalidFrame);
            }
            break;
        };
        let sign_bits = usize::try_from(mask.count_ones()).unwrap_or(0);
        if reader.bits_read() + sign_bits > granule_end_bit {
            reader.set_position(start);
            break;
        }
        let quad_exponents = [
            exponents[pos],
            exponents[pos + 1],
            exponents[pos + 2],
            exponents[pos + 3],
        ];
        let mut remaining = mask;
        while remaining != 0 {
            let bit_pos = match remaining {
                8..=15 => 0_usize,
                4..=7 => 1,
                2 | 3 => 2,
                _ => 3,
            };
            remaining ^= 8_u16 >> bit_pos;
            let value = requantize(1, quad_exponents[bit_pos]);
            hybrid[pos + bit_pos] = if reader.read_bool() { -value } else { value };
        }
        pos += 4;
    }
    g.hybrid = hybrid;
    Ok(())
}

fn lsf_intensity_factors(select: u32, sf: i32) -> (f32, f32) {
    // ISO/IEC 13818-3: for an intensity position is_pos, the attenuated
    // channel is the left one for odd is_pos and the right one for even
    // is_pos, scaled by i0^((is_pos + 1) / 2) with i0 = 2^-1/4 when
    // `scalefac_compress` is even and 2^-1/2 when it is odd.
    let is_pos = u32::try_from(sf).unwrap_or(0);
    #[allow(
        clippy::cast_precision_loss,
        reason = "intensity positions are small integers"
    )]
    let steps = (((is_pos + 1) >> 1).saturating_mul(select + 1)) as f32 / 4.0;
    let factor = (-steps).exp2();
    if is_pos & 1 == 1 {
        (factor, 1.0)
    } else {
        (1.0, factor)
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "intensity-stereo band scan mirrors the specification order (short bands, then long bands)"
)]
fn compute_stereo(granules: &mut [[Granule; 2]; 2], gr: usize, header: &Header) {
    let (ms, intensity) = match header.channel_mode {
        ChannelMode::JointStereo { ms, intensity } => (ms, intensity),
        _ => (false, false),
    };
    if !ms && !intensity {
        return;
    }
    let mut h0 = granules[0][gr].hybrid;
    let mut h1 = granules[1][gr].hybrid;
    if intensity {
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let apply_ms = |h0: &mut [f32; 576], h1: &mut [f32; 576], start: usize, len: usize| {
            for j in 0..len {
                let a = h0[start + j];
                let b = h1[start + j];
                h0[start + j] = (a + b) * inv_sqrt2;
                h1[start + j] = (a - b) * inv_sqrt2;
            }
        };
        let g1_snapshot = granules[1][gr].clone();
        let lsf = header.version.is_lsf();
        let sf_max: i32 = if lsf { 32 } else { 7 };
        let select = g1_snapshot.scalefac_compress & 1;
        let mut pos: i32 = 576;
        let mut non_zero_short = [false; 3];
        if g1_snapshot.block_type == 2 {
            let mut k: i32 =
                i32::try_from((13 - g1_snapshot.short_start) * 3 + g1_snapshot.long_end)
                    .unwrap_or(0)
                    - 3;
            for band in (g1_snapshot.short_start..=12_usize).rev() {
                if band != 11 {
                    k -= 3;
                }
                let len = usize::from(tables::BAND_SIZE_SHORT[header.band_row][band]);
                for window in (0..3_usize).rev() {
                    pos -= i32::try_from(len).unwrap_or(0);
                    let start = usize::try_from(pos).unwrap_or(0);
                    if non_zero_short[window] {
                        if ms {
                            apply_ms(&mut h0, &mut h1, start, len);
                        }
                        continue;
                    }
                    let found = h1[start..start + len].iter().any(|&v| v != 0.0);
                    let sf_index = k + i32::try_from(window).unwrap_or(0);
                    let sf = if (0..40).contains(&sf_index) {
                        g1_snapshot.scale_factors[usize::try_from(sf_index).unwrap_or(0)]
                    } else {
                        0
                    };
                    let illegal = (0..64).contains(&sf_index)
                        && (g1_snapshot.is_illegal >> usize::try_from(sf_index).unwrap_or(0)) & 1
                            == 1;
                    if found || sf >= sf_max || illegal {
                        non_zero_short[window] = true;
                        if ms {
                            apply_ms(&mut h0, &mut h1, start, len);
                        }
                    } else {
                        let (f0, f1) = if lsf {
                            lsf_intensity_factors(select, sf)
                        } else {
                            tables::IS_TABLE
                                .get(usize::try_from(sf).unwrap_or(0))
                                .copied()
                                .unwrap_or((0.0, 1.0))
                        };
                        for j in 0..len {
                            let a = h0[start + j];
                            h0[start + j] = a * f0;
                            h1[start + j] = a * f1;
                        }
                    }
                }
            }
        }
        let mut non_zero = non_zero_short.iter().any(|&v| v);
        for band in (0..g1_snapshot.long_end).rev() {
            let len = usize::from(tables::BAND_SIZE_LONG[header.band_row][band.min(21)]);
            pos -= i32::try_from(len).unwrap_or(0);
            let start = usize::try_from(pos).unwrap_or(0);
            if non_zero {
                if ms {
                    apply_ms(&mut h0, &mut h1, start, len);
                }
                continue;
            }
            let found = h1[start..start + len].iter().any(|&v| v != 0.0);
            let sf_index = if band == 21 { 20 } else { band };
            let sf = g1_snapshot
                .scale_factors
                .get(sf_index)
                .copied()
                .unwrap_or(0);
            let illegal = sf_index < 64 && (g1_snapshot.is_illegal >> sf_index) & 1 == 1;
            if found || sf >= sf_max || illegal {
                non_zero = true;
                if ms {
                    apply_ms(&mut h0, &mut h1, start, len);
                }
            } else {
                let (f0, f1) = if lsf {
                    lsf_intensity_factors(select, sf)
                } else {
                    tables::IS_TABLE
                        .get(usize::try_from(sf).unwrap_or(0))
                        .copied()
                        .unwrap_or((0.0, 1.0))
                };
                for j in 0..len {
                    let a = h0[start + j];
                    h0[start + j] = a * f0;
                    h1[start + j] = a * f1;
                }
            }
        }
    } else {
        for i in 0..576 {
            let a = h0[i];
            let b = h1[i];
            h0[i] = a + b;
            h1[i] = a - b;
        }
    }
    granules[0][gr].hybrid = h0;
    granules[1][gr].hybrid = h1;
}

/// Convert Huffman-order spectral lines to `[subband][coeff]` form:
/// long blocks are direct; short blocks map (band, window, position) to
/// per-subband window coefficient groups.
fn reorder_coeffs(g: &Granule, header: &Header) -> [[f32; 18]; 32] {
    let mut out = [[0.0_f32; 18]; 32];
    if g.block_type != 2 {
        for subband in 0..32 {
            out[subband].copy_from_slice(&g.hybrid[subband * 18..subband * 18 + 18]);
        }
        return out;
    }
    // Mixed blocks: the leading long lines are set by the band geometry and
    // shared with the IMDCT and antialias stages.
    let long_lines = g.long_subbands * 18;
    let long_subbands = g.long_subbands;
    for subband in 0..long_subbands {
        out[subband].copy_from_slice(&g.hybrid[subband * 18..subband * 18 + 18]);
    }
    let mut src = long_lines;
    let mut position = 0_usize;
    let row = header.band_row;
    for band in g.short_start..13 {
        let len = usize::from(tables::BAND_SIZE_SHORT[row][band]);
        for j in 0..len {
            let subband = long_subbands + position / 6;
            let coeff = position % 6;
            if subband < 32 {
                for w in 0..3 {
                    out[subband][w * 6 + coeff] = g.hybrid[src + w * len + j];
                }
            }
            position += 1;
        }
        src += 3 * len;
    }
    out
}

fn antialias(mut coeffs: [[f32; 18]; 32], g: &Granule) -> [[f32; 18]; 32] {
    let boundaries = if g.block_type == 2 {
        g.long_subbands.saturating_sub(1)
    } else {
        31
    };
    for boundary in 1..=boundaries {
        for j in 0..8 {
            let (cs, sn) = tables::CSA[j];
            let a = coeffs[boundary - 1][17 - j];
            let b = coeffs[boundary][j];
            coeffs[boundary - 1][17 - j] = a * cs - b * sn;
            coeffs[boundary][j] = a * sn + b * cs;
        }
    }
    coeffs
}

#[cfg(test)]
mod unit_tests {
    use super::{
        ChannelMode, Granule, Header, Version, compute_band_indexes, huffman_decode,
        lsf_intensity_factors, reorder_coeffs,
    };
    use crate::{BitReader, Error};

    fn header(band_row: usize) -> Header {
        Header {
            version: Version::V1,
            protected: false,
            bitrate_kbps: 128,
            sample_rate: 44_100,
            padding: false,
            channel_mode: ChannelMode::Stereo,
            frame_length: 0,
            band_row,
        }
    }

    // A mixed block keeps its first 36 lines (2 subbands) long; the short
    // bands start at line 36. Using the pre-drain long length (72 at MPEG-1
    // rates) read past the 576-line hybrid buffer.
    #[test]
    fn mixed_block_reorders_without_reading_past_the_hybrid_buffer() {
        let mut g = Granule {
            block_type: 2,
            switch_point: true,
            ..Granule::default()
        };
        compute_band_indexes(&mut g, &header(0));
        assert_eq!(g.long_subbands, 2);
        for (i, value) in g.hybrid.iter_mut().enumerate() {
            *value = f32::from(u16::try_from(i).unwrap_or(0));
        }
        let out = reorder_coeffs(&g, &header(0));
        assert_eq!(out[0], g.hybrid[0..18]);
        assert_eq!(out[1], g.hybrid[18..36]);
        // The first short line follows the two long subbands.
        assert_eq!(out[2][0], g.hybrid[36]);
        // At 8 kHz the band table makes four subbands long.
        let mut g8 = Granule {
            block_type: 2,
            switch_point: true,
            ..Granule::default()
        };
        compute_band_indexes(&mut g8, &header(8));
        assert_eq!(g8.long_subbands, 4);
        for (i, value) in g8.hybrid.iter_mut().enumerate() {
            *value = f32::from(u16::try_from(i).unwrap_or(0));
        }
        let out8 = reorder_coeffs(&g8, &header(8));
        assert_eq!(out8[3], g8.hybrid[54..72]);
        assert_eq!(out8[4][0], g8.hybrid[72]);
    }

    #[test]
    fn huffman_requires_mandatory_pairs_within_the_granule() {
        let data = [0xFF_u8; 16];
        let mut reader = BitReader::new(&data);
        let mut g = Granule {
            big_values: 1,
            region_size: [1, 0, 0],
            table_select: [1, 0, 0],
            ..Granule::default()
        };
        let exponents = [0_i32; 576];
        assert_eq!(
            huffman_decode(&mut reader, &mut g, &exponents, 0),
            Err(Error::InvalidFrame)
        );
    }

    #[test]
    fn huffman_count1_stops_before_crossing_the_granule_end() {
        let data = [0x00_u8; 8];
        let mut reader = BitReader::new(&data);
        let mut g = Granule {
            count1table_select: 0,
            ..Granule::default()
        };
        let exponents = [0_i32; 576];
        assert_eq!(huffman_decode(&mut reader, &mut g, &exponents, 1), Ok(()));
        assert!(reader.bits_read() <= 1);
    }

    /// First quad symbol of `which` whose code length and sign-bit count
    /// match the requested pair.
    fn quad_with(which: usize, want_len: u32, want_signs: u32) -> Option<(u32, u32, u16)> {
        for symbol in 0..16_u16 {
            let index = usize::from(symbol);
            let len = u32::from(crate::tables::QUAD_BITS[which][index]);
            if len == want_len && symbol.count_ones() == want_signs {
                return Some((
                    u32::from(crate::tables::QUAD_CODES[which][index]),
                    len,
                    symbol,
                ));
            }
        }
        None
    }

    fn count1_reader(code: u32, len: u32, trailing: usize) -> BitReader<'static> {
        let mut writer = crate::BitWriter::new();
        writer.write(code, len);
        writer.write(0, u32::try_from(trailing).unwrap_or(0));
        BitReader::new(writer.finish().leak())
    }

    #[test]
    fn huffman_count1_keeps_a_short_quad_that_fits_the_endpoint() {
        // A quad whose code plus sign bits is shorter than six bits must not
        // be skipped just because six bits do not remain.
        let (code, len, _) = quad_with(1, 4, 1).unwrap_or((0, 0, 0));
        assert_eq!(len, 4);
        let endpoint = 5_usize;
        let mut reader = count1_reader(code, len, 1);
        let mut g = Granule {
            count1table_select: 1,
            ..Granule::default()
        };
        let exponents = [0_i32; 576];
        assert_eq!(
            huffman_decode(&mut reader, &mut g, &exponents, endpoint),
            Ok(())
        );
        assert_eq!(reader.bits_read(), endpoint);
    }

    #[test]
    fn huffman_count1_does_not_consume_sign_bits_past_the_endpoint() {
        let (code, len, symbol) = quad_with(0, 6, 3).unwrap_or((0, 0, 0));
        let signs = usize::try_from(symbol.count_ones()).unwrap_or(0);
        assert_eq!((len, signs), (6, 3));
        // One bit less than the code plus all sign bits.
        let endpoint = usize::try_from(len).unwrap_or(0) + signs - 1;
        let mut reader = count1_reader(code, len, signs);
        let mut g = Granule::default();
        let exponents = [0_i32; 576];
        assert_eq!(
            huffman_decode(&mut reader, &mut g, &exponents, endpoint),
            Ok(())
        );
        assert_eq!(reader.bits_read(), 0);
    }

    #[test]
    fn lsf_intensity_factors_follow_the_iso_attenuation() {
        // i0 = 2^-1/4 for even scalefac_compress, 2^-1/2 for odd.
        for (select, step) in [(0_u32, 0.25_f32), (1, 0.5)] {
            for is_pos in 0..8_i32 {
                let (left, right) = lsf_intensity_factors(select, is_pos);
                let k = f32::from(u8::try_from((is_pos + 1) >> 1).unwrap_or(0));
                let attenuated = (-k * step).exp2();
                let expected = if is_pos & 1 == 1 {
                    (attenuated, 1.0)
                } else {
                    (1.0, attenuated)
                };
                assert!(
                    (left - expected.0).abs() < 1e-6 && (right - expected.1).abs() < 1e-6,
                    "select {select} is_pos {is_pos}: got ({left}, {right}), expected {expected:?}"
                );
            }
        }
    }
}
