//! Frame-level decoding: TOC parsing, section slicing, modular frame
//! assembly and (in `vardct.rs`) `VarDCT` reconstruction.

use crate::bit_reader::BitReader;
use crate::bit_reader::U2s;
use crate::entropy::{Histograms, SymbolReader};
use crate::error::{Error, Result};
use crate::frame_header::{Encoding, FrameHeader, FrameType, flags};
use crate::headers::{FileHeader, ImageMetadata, Size, bool_, u2s};
use crate::modular::{
    Channel, ChannelInfo, GroupHeader, TransformStep, Tree, decode_substream, meta_apply,
    run_inverse_steps,
};

/// Maximum number of TOC entries we will materialise (bounded by the
/// sample limit in practice; this guards the allocation itself).
const MAX_TOC_ENTRIES: usize = 1 << 20;

#[derive(Clone, Debug)]
pub(crate) struct Toc {
    pub permuted: bool,
    pub permutation: Vec<u32>,
    pub entries: Vec<u32>,
}

impl Toc {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(
        br: &mut BitReader<'_>,
        num_entries: usize,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        if num_entries > MAX_TOC_ENTRIES {
            return Err(Error::LimitExceeded("TOC entries"));
        }
        let permuted = bool_(br)?;
        let permutation = if permuted {
            read_permutation(num_entries as u32, br, lz77_window)?
        } else {
            (0..num_entries as u32).collect()
        };
        br.jump_to_byte_boundary();
        let mut entries: Vec<u32> = Vec::new();
        entries
            .try_reserve_exact(num_entries)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..num_entries {
            entries.push(u2s(
                br,
                &[
                    U2s::Bits(10),
                    U2s::BitsOffset { n: 14, off: 1024 },
                    U2s::BitsOffset { n: 22, off: 17_408 },
                    U2s::BitsOffset {
                        n: 30,
                        off: 4_211_712,
                    },
                ],
            )?);
        }
        Ok(Self {
            permuted,
            permutation,
            entries,
        })
    }

    /// Total bytes covered by all sections.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.entries.iter().map(|&e| u64::from(e)).sum()
    }
}

fn perm_context(x: u32) -> usize {
    let v = x + 1;
    let bits = if v <= 1 {
        0
    } else {
        (v - 1).ilog2() as usize + 1
    };
    bits.min(7)
}

/// Decodes one permutation (Lehmer code) of `size` elements, keeping the
/// first `skip` positions fixed. Contexts follow the spec formula
/// `ceil_log2(value + 1)` clamped to 7.
pub(crate) fn decode_permutation(
    size: u32,
    skip: u32,
    br: &mut BitReader<'_>,
    histograms: &Histograms,
    reader: &mut SymbolReader,
) -> Result<Vec<u32>> {
    let end = reader.read_unsigned(br, histograms, perm_context(size))?;
    if end > size.saturating_sub(skip) {
        return Err(Error::InvalidValue("permutation length"));
    }
    let mut lehmer: Vec<u32> = Vec::new();
    lehmer
        .try_reserve_exact(end as usize)
        .map_err(|_| Error::SizeOverflow)?;
    let mut prev_val = 0u32;
    for idx in skip..(skip + end) {
        let val = reader.read_unsigned(br, histograms, perm_context(prev_val))?;
        if val >= size - idx {
            return Err(Error::InvalidValue("permutation Lehmer code"));
        }
        lehmer.push(val);
        prev_val = val;
    }
    // Lehmer-code expansion with a Fenwick tree over the not-yet-taken
    // suffix: O(n log n) instead of O(n^2) Vec::remove shifts, which a
    // crafted permuted TOC with ~1M entries could otherwise turn into a
    // CPU hang during header scans.
    let n = (size - skip) as usize;
    // BIT over positions 0..n, initially all-present (ones).
    let mut bit: Vec<u32> = vec![0; n + 1];
    for (i, slot) in bit.iter_mut().enumerate().skip(1) {
        *slot = u32::try_from(i.isolate_lowest_one()).unwrap_or(u32::MAX);
    }
    // Decrement position `idx` (only removals are needed).
    let fenwick_remove = |bit: &mut [u32], mut idx: usize| {
        idx += 1;
        while idx <= n {
            bit[idx] -= 1;
            idx += idx.isolate_lowest_one();
        }
    };
    // 0-based position of the k-th still-present element (k < remaining).
    let fenwick_kth = |bit: &[u32], mut k: u32| -> usize {
        let mut idx = 0usize;
        let mut step = 1usize << n.bit_width();
        while step > 0 {
            let next = idx + step;
            if next <= n && bit[next] <= k {
                idx = next;
                k -= bit[next];
            }
            step >>= 1;
        }
        idx
    };
    let mut slice: Vec<u32> = Vec::with_capacity(n);
    let mut taken = vec![false; n];
    for &code in &lehmer {
        let pos = fenwick_kth(&bit, code);
        let pos_u32 = u32::try_from(pos).map_err(|_| Error::SizeOverflow)?;
        slice.push(skip + pos_u32);
        taken[pos] = true;
        fenwick_remove(&mut bit, pos);
    }
    for (off, &was_taken) in taken.iter().enumerate() {
        if !was_taken {
            let off_u32 = u32::try_from(off).map_err(|_| Error::SizeOverflow)?;
            slice.push(skip + off_u32);
        }
    }
    let mut permutation: Vec<u32> = (0..size).collect();
    permutation[skip as usize..].copy_from_slice(&slice);
    Ok(permutation)
}

fn read_permutation(
    size: u32,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<Vec<u32>> {
    let histograms = Histograms::decode(8, br, true, lz77_window)?;
    let mut reader = SymbolReader::new(&histograms, br, None, lz77_window)?;
    let permutation = decode_permutation(size, 0, br, &histograms, &mut reader)?;
    reader.reclaim_window(lz77_window);
    reader.check_final_state(&histograms)?;
    Ok(permutation)
}

/// Logical sections of a frame, in spec decode order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogicalSection {
    LfGlobal,
    Lf(usize),
    HfGlobal,
    Hf { pass: usize, group: usize },
}

/// Slice of codestream bytes for one section, plus its logical identity.
pub(crate) struct SectionData<'a> {
    pub logical: LogicalSection,
    pub bytes: &'a [u8],
}

/// Splits the section payload following a TOC into logical sections.
pub(crate) fn section_slices<'a>(
    toc: &Toc,
    header: &FrameHeader,
    payload: &'a [u8],
) -> Result<Vec<SectionData<'a>>> {
    let total: usize = toc.entries.iter().map(|&e| e as usize).sum::<usize>();
    if payload.len() < total {
        return Err(Error::OutOfBounds(total - payload.len()));
    }
    let mut offsets: Vec<usize> = Vec::with_capacity(toc.entries.len() + 1);
    let mut acc = 0usize;
    for &e in &toc.entries {
        offsets.push(acc);
        acc += e as usize;
    }
    let physical = |logical_idx: usize| -> usize {
        if toc.permuted {
            toc.permutation[logical_idx] as usize
        } else {
            logical_idx
        }
    };
    let mut logicals: Vec<LogicalSection> = vec![LogicalSection::LfGlobal];
    if header.num_toc_entries() > 1 {
        logicals = Vec::new();
        logicals.push(LogicalSection::LfGlobal);
        for g in 0..header.num_lf_groups() {
            logicals.push(LogicalSection::Lf(g));
        }
        logicals.push(LogicalSection::HfGlobal);
        for pass in 0..header.passes.num_passes as usize {
            for group in 0..header.num_groups() {
                logicals.push(LogicalSection::Hf { pass, group });
            }
        }
    }
    let mut out = Vec::with_capacity(logicals.len());
    for (logical_idx, logical) in logicals.iter().enumerate() {
        let phys = physical(logical_idx);
        if phys >= toc.entries.len() {
            return Err(Error::InvalidValue("TOC section mapping"));
        }
        let start = offsets[phys];
        let len = toc.entries[phys] as usize;
        out.push(SectionData {
            logical: *logical,
            bytes: &payload[start..start + len],
        });
    }
    Ok(out)
}

/// Returns the bit reader for the next logical section, threading a
/// single reader through single-section frames.
pub(crate) fn next_section_reader<'a>(
    single_reader: &mut Option<BitReader<'a>>,
    sections: &[SectionData<'a>],
    want: LogicalSection,
    single: bool,
) -> BitReader<'a> {
    if single && let Some(r) = single_reader.take() {
        return r;
    }
    for sec in sections {
        if sec.logical == want {
            return BitReader::new(sec.bytes);
        }
    }
    BitReader::new(&[])
}

fn initial_modular_channels(header: &FrameHeader, metadata: &ImageMetadata) -> Vec<ChannelInfo> {
    let mut infos: Vec<ChannelInfo> = Vec::new();
    let num_color = if header.encoding == Encoding::VarDct {
        0
    } else if metadata.color_encoding.channels() == 1 {
        1
    } else {
        3
    };
    let coded_size = header.size();
    for c in 0..num_color {
        let (hs, vs) = (header.hshift(c), header.vshift(c));
        infos.push(ChannelInfo {
            size: (
                coded_size.0.div_ceil(1 << hs),
                coded_size.1.div_ceil(1 << vs),
            ),
            shift: Some((hs, vs)),
            bit_depth: metadata.bit_depth,
            output_idx: Some(c),
            followed_by_palette: false,
        });
    }
    let upsampled = header.size_upsampled();
    for (idx, ec) in metadata.extra_channels.iter().enumerate() {
        let ec_up = header.ec_upsampling.get(idx).copied().unwrap_or(1);
        let shift_ec = ec_up.ilog2() as usize;
        let shift_color = header.upsampling.ilog2() as usize;
        let shift = shift_ec.saturating_sub(shift_color);
        infos.push(ChannelInfo {
            size: (
                upsampled.0.div_ceil(ec_up as usize),
                upsampled.1.div_ceil(ec_up as usize),
            ),
            shift: Some((shift, shift)),
            bit_depth: ec.bit_depth,
            output_idx: Some(num_color + idx),
            followed_by_palette: false,
        });
    }
    infos
}

pub(crate) struct ModularFrameState {
    pub buffers: Vec<Channel>,
    pub coded_order: Vec<usize>,
    pub steps: Vec<TransformStep>,
    pub global_header: GroupHeader,
}

/// Reads the LF-global prefix shared by modular and `VarDCT` frames:
/// optional patches/splines/noise (rejected when present), LF quant
/// factors, and (for `VarDCT`) quantizer params, block context map and
/// colour correlation parameters. Returns the vardct-only parameters.
pub(crate) struct LfGlobalPrefix {
    pub quant_factors: [f32; 3],
    pub vardct: Option<crate::vardct::LfGlobalParams>,
    pub global_tree: Option<Tree>,
}

pub(crate) fn read_lf_global_prefix(
    br: &mut BitReader<'_>,
    header: &FrameHeader,
    metadata: &ImageMetadata,
    file_header: &FileHeader,
    lz77_window: &mut Vec<u32>,
) -> Result<LfGlobalPrefix> {
    let _ = file_header;
    if header.has_patches() {
        return Err(Error::Unsupported("patch dictionary"));
    }
    if header.has_splines() {
        return Err(Error::Unsupported("splines"));
    }
    if header.has_noise() {
        return Err(Error::Unsupported("noise synthesis"));
    }
    let quant_factors = read_lf_quant_factors(br)?;
    let vardct_params = if header.encoding == Encoding::VarDct {
        Some(crate::vardct::LfGlobalParams::read(br, lz77_window)?)
    } else {
        None
    };
    let _ = metadata;
    let global_tree = if bool_(br)? {
        let gd = header.group_dim();
        let color_channels = if header.encoding == Encoding::VarDct {
            0
        } else if metadata.color_encoding.channels() == 1 {
            1
        } else {
            3
        };
        let samples = (header.width as usize)
            .saturating_mul(header.height as usize)
            .saturating_mul(color_channels + metadata.extra_channels.len());
        let size_limit = 1024usize.saturating_add(samples / 16).min(1 << 22);
        let _ = gd;
        Some(Tree::read(br, size_limit, lz77_window)?)
    } else {
        None
    };
    Ok(LfGlobalPrefix {
        quant_factors,
        vardct: vardct_params,
        global_tree,
    })
}

pub(crate) fn read_lf_quant_factors(br: &mut BitReader<'_>) -> Result<[f32; 3]> {
    const LF_QUANT: [f32; 3] = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0];
    if bool_(br)? {
        return Ok(LF_QUANT);
    }
    let mut factors = [0.0f32; 3];
    for slot in &mut factors {
        *slot = br.read_f32()? / 128.0;
        if *slot < 1e-8 {
            return Err(Error::InvalidValue("LF quant factor"));
        }
    }
    Ok(factors)
}

/// Builds the modular image state from the global group header at a
/// section-0 stream position.
pub(crate) fn init_modular_image(
    header: &FrameHeader,
    metadata: &ImageMetadata,
    br: &mut BitReader<'_>,
    sample_limit: usize,
) -> Result<ModularFrameState> {
    let initial_infos = initial_modular_channels(header, metadata);
    if initial_infos.is_empty() {
        // VarDCT without extra channels: no global modular header exists.
        return Ok(ModularFrameState {
            buffers: Vec::new(),
            coded_order: Vec::new(),
            steps: Vec::new(),
            global_header: GroupHeader {
                use_global_tree: false,
                wp_header: crate::modular::WeightedHeader::default(),
                transforms: Vec::new(),
            },
        });
    }
    let global_header = GroupHeader::read(br)?;
    let mut pool_infos: Vec<ChannelInfo> = initial_infos.clone();
    let mut infos: Vec<(usize, ChannelInfo)> = initial_infos.iter().copied().enumerate().collect();
    let mut steps = meta_apply(
        &mut infos,
        &mut pool_infos,
        &global_header.transforms,
        sample_limit,
    )?;
    for step in &mut steps {
        if let TransformStep::Palette { wp_header, .. } = step {
            *wp_header = global_header.wp_header;
        }
    }
    let mut buffers: Vec<Channel> = Vec::with_capacity(pool_infos.len());
    for info in &pool_infos {
        buffers.push(Channel::new(*info)?);
    }
    let coded_order: Vec<usize> = infos.iter().map(|&(idx, _)| idx).collect();
    Ok(ModularFrameState {
        buffers,
        coded_order,
        steps,
        global_header,
    })
}

pub(crate) fn stream_id_for(section: LogicalSection, header: &FrameHeader) -> usize {
    match section {
        LogicalSection::LfGlobal | LogicalSection::HfGlobal => 0,
        // Modular streams also carry VarDCT extra-channel LF/HF data; the IDs
        // follow upstream's ModularStreamId::get_id regardless of frame encoding.
        LogicalSection::Lf(g) => 1 + header.num_lf_groups() + g,
        LogicalSection::Hf { pass, group } => {
            1 + header.num_lf_groups() * 3 + 17 + header.num_groups() * pass + group
        }
    }
}

/// Group rects (in channel coordinates) for a channel of the given shift
/// assigned to LF or HF streams.
pub(crate) fn channel_group_rect(
    header: &FrameHeader,
    channel_size: (usize, usize),
    shift: (usize, usize),
    group: usize,
    is_lf: bool,
) -> (usize, usize, usize, usize) {
    if is_lf {
        // LF tiles cover lf_group_dim full-res pixels.
        let lfgd = header.lf_group_dim();
        let (gx, gy) = lf_group_xy(header, group);
        tile_rect(channel_size, shift, (gx, gy), lfgd)
    } else {
        let gd = header.group_dim();
        let (gx, gy) = group_xy(header, group);
        tile_rect(channel_size, shift, (gx, gy), gd)
    }
}

pub(crate) fn tile_rect(
    channel_size: (usize, usize),
    shift: (usize, usize),
    group_xy: (usize, usize),
    tile_full: usize,
) -> (usize, usize, usize, usize) {
    let tile_w = (tile_full >> shift.0).max(1);
    let tile_h = (tile_full >> shift.1).max(1);
    let x0 = group_xy.0 * tile_w;
    let y0 = group_xy.1 * tile_h;
    let w = tile_w.min(channel_size.0.saturating_sub(x0));
    let h = tile_h.min(channel_size.1.saturating_sub(y0));
    (x0, y0, w, h)
}

pub(crate) fn group_xy(header: &FrameHeader, group: usize) -> (usize, usize) {
    let (gx_count, _) = header.size_groups();
    if gx_count == 0 {
        return (0, 0);
    }
    (group % gx_count, group / gx_count)
}

pub(crate) fn lf_group_xy(header: &FrameHeader, group: usize) -> (usize, usize) {
    let (gx_count, _) = header.size_lf_groups();
    if gx_count == 0 {
        return (0, 0);
    }
    (group % gx_count, group / gx_count)
}

/// Decodes the section-0 stream of a modular image.
pub(crate) fn decode_section0(
    state: &mut ModularFrameState,
    header: &FrameHeader,
    global_tree: Option<&Tree>,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<()> {
    let gd = header.group_dim();
    let targets: Vec<(usize, (usize, usize, usize, usize))> = state
        .coded_order
        .iter()
        .copied()
        .filter(|&idx| state.buffers[idx].info.is_meta_or_small(gd))
        .map(|idx| {
            let size = state.buffers[idx].info.size;
            (idx, (0, 0, size.0, size.1))
        })
        .collect();
    decode_substream(
        &mut state.buffers,
        &targets,
        Some(state.global_header.clone()),
        global_tree,
        br,
        0,
        lz77_window,
    )
}

/// Decodes one LF/HF modular group stream for the main modular image.
pub(crate) fn decode_modular_group_stream(
    state: &mut ModularFrameState,
    header: &FrameHeader,
    section: LogicalSection,
    global_tree: Option<&Tree>,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<()> {
    let (is_lf, min_shift, max_shift, group) = match section {
        LogicalSection::Lf(g) => (true, 3, usize::MAX, g),
        LogicalSection::Hf { pass, group } => {
            let (lo, hi) = header.passes.downsampling_bracket(pass);
            (false, lo, hi, group)
        }
        _ => return Ok(()),
    };
    let targets: Vec<(usize, (usize, usize, usize, usize))> = state
        .coded_order
        .iter()
        .copied()
        .filter(|&idx| {
            let info = &state.buffers[idx].info;
            let gd = header.group_dim();
            !info.is_meta_or_small(gd)
                && info
                    .shift_min()
                    .is_some_and(|s| min_shift <= s && s <= max_shift)
        })
        .map(|idx| {
            let info = state.buffers[idx].info;
            let rect = channel_group_rect(
                header,
                info.size,
                info.shift.unwrap_or((0, 0)),
                group,
                is_lf,
            );
            (idx, rect)
        })
        .collect();
    let stream_id = stream_id_for(section, header);
    decode_substream(
        &mut state.buffers,
        &targets,
        None,
        global_tree,
        br,
        stream_id,
        lz77_window,
    )
}

/// Finishes a modular frame: runs inverse transforms and returns output
/// channels in initial-channel order.
pub(crate) fn finish_modular_frame(state: &mut ModularFrameState) -> Result<Vec<Channel>> {
    run_inverse_steps(&mut state.buffers, &state.steps)?;
    let mut initial: Vec<usize> = Vec::new();
    for (idx, chan) in state.buffers.iter().enumerate() {
        if chan.info.output_idx.is_some() {
            initial.push(idx);
        }
    }
    initial.sort_by_key(|&idx| state.buffers[idx].info.output_idx.unwrap_or(usize::MAX));
    let out: Vec<Channel> = initial
        .iter()
        .map(|&idx| state.buffers[idx].clone())
        .collect();
    Ok(out)
}

/// Decodes a complete modular-encoded frame from its sections.
/// `sections` are logical sections in decode order (single-section frames
/// share one byte slice in order).
pub(crate) fn decode_modular_frame(
    header: &FrameHeader,
    file_header: &FileHeader,
    sections: &[SectionData<'_>],
    sample_limit: usize,
    lz77_window: &mut Vec<u32>,
) -> Result<CodedFrame> {
    let metadata = &file_header.metadata;
    if header.has_lf_frame() {
        return Err(Error::Unsupported("LF frame reconstruction"));
    }
    let single = header.num_toc_entries() == 1;
    let mut single_reader: Option<BitReader<'_>> = None;
    // LF global: prefix + global header/init + section0.
    let mut br = next_section_reader(
        &mut single_reader,
        sections,
        LogicalSection::LfGlobal,
        single,
    );
    let prefix = read_lf_global_prefix(&mut br, header, metadata, file_header, lz77_window)?;
    let mut state = init_modular_image(header, metadata, &mut br, sample_limit)?;
    decode_section0(
        &mut state,
        header,
        prefix.global_tree.as_ref(),
        &mut br,
        lz77_window,
    )?;
    if single {
        single_reader = Some(br);
    }
    // LF groups.
    for g in 0..header.num_lf_groups() {
        let mut br =
            next_section_reader(&mut single_reader, sections, LogicalSection::Lf(g), single);
        decode_modular_group_stream(
            &mut state,
            header,
            LogicalSection::Lf(g),
            prefix.global_tree.as_ref(),
            &mut br,
            lz77_window,
        )?;
        if single {
            single_reader = Some(br);
        }
    }
    // HF groups (modular only; VarDCT handled by vardct.rs).
    for pass in 0..header.passes.num_passes as usize {
        for group in 0..header.num_groups() {
            let mut br = next_section_reader(
                &mut single_reader,
                sections,
                LogicalSection::Hf { pass, group },
                single,
            );
            decode_modular_group_stream(
                &mut state,
                header,
                LogicalSection::Hf { pass, group },
                prefix.global_tree.as_ref(),
                &mut br,
                lz77_window,
            )?;
            if single {
                single_reader = Some(br);
            }
        }
    }
    let _ = flags::ENABLE_NOISE;
    let _ = FrameType::Regular;
    let finished = finish_modular_frame(&mut state)?;
    coded_from_modular_channels(header, metadata, &finished, prefix.quant_factors)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
pub(crate) fn coded_from_modular_channels(
    header: &FrameHeader,
    metadata: &ImageMetadata,
    finished: &[Channel],
    quant_factors: [f32; 3],
) -> Result<CodedFrame> {
    let _ = header;
    let gray = metadata.color_encoding.channels() == 1;
    let num_color = if gray { 1 } else { 3 };
    let mut color: Vec<Vec<f32>> = Vec::new();
    let mut color_dims: Vec<(usize, usize)> = Vec::new();
    let normalize = |chan: &Channel| -> Result<Vec<f32>> {
        let bd = chan.info.bit_depth;
        if bd.floating_point {
            return Err(Error::Unsupported("floating-point modular samples"));
        }
        let max = ((1u32 << bd.bits_per_sample) - 1) as f32;
        Ok(chan.data.iter().map(|&v| v as f32 / max).collect())
    };
    if metadata.xyb_encoded {
        if gray {
            let y = &finished[0];
            color.push(
                y.data
                    .iter()
                    .map(|&v| v as f32 * quant_factors[1])
                    .collect(),
            );
            color_dims.push(y.info.size);
        } else {
            // Modular XYB order is [Y, X, B]; convert to [X, Y, B] floats.
            let (cy, cx, cb) = (&finished[0].data, &finished[1].data, &finished[2].data);
            let x: Vec<f32> = cx.iter().map(|&v| v as f32 * quant_factors[0]).collect();
            let yv: Vec<f32> = cy.iter().map(|&v| v as f32 * quant_factors[1]).collect();
            let b: Vec<f32> = cb
                .iter()
                .zip(cy.iter())
                .map(|(&bv, &yv)| (i64::from(bv) + i64::from(yv)) as f32 * quant_factors[2])
                .collect();
            color = vec![x, yv, b];
            color_dims = vec![
                finished[1].info.size,
                finished[0].info.size,
                finished[2].info.size,
            ];
        }
    } else {
        for chan in finished.iter().take(num_color) {
            color.push(normalize(chan)?);
            color_dims.push(chan.info.size);
        }
    }
    let mut extra = Vec::new();
    let mut extra_dims = Vec::new();
    for chan in finished.iter().skip(num_color) {
        extra.push(normalize(chan)?);
        extra_dims.push(chan.info.size);
    }
    Ok(CodedFrame {
        color,
        color_dims,
        extra,
        extra_dims,
        gray,
        epf_sigma: None,
    })
}

/// Image size used for sample-limit accounting.
pub(crate) fn check_sample_limit(
    sample_limit: Option<usize>,
    size: Size,
    num_extra_channels: usize,
) -> Result<()> {
    if let Some(limit) = sample_limit {
        let pixels = (size.width as usize)
            .checked_mul(size.height as usize)
            .ok_or(Error::SizeOverflow)?;
        let samples = pixels
            .checked_mul(3 + num_extra_channels)
            .ok_or(Error::SizeOverflow)?;
        if samples > limit {
            return Err(Error::LimitExceeded("samples"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// VarDCT frame assembly
// ---------------------------------------------------------------------------

/// Decoded frame channels before restoration/colour stages: colour
/// channels are XYB floats when `xyb_encoded`, otherwise normalized
/// encoded samples; extra channels are normalized samples.
pub(crate) struct CodedFrame {
    pub color: Vec<Vec<f32>>,
    pub color_dims: Vec<(usize, usize)>,
    pub extra: Vec<Vec<f32>>,
    pub extra_dims: Vec<(usize, usize)>,
    pub gray: bool,
    pub epf_sigma: Option<crate::color::EpfSigma>,
}

/// Decodes a complete `VarDCT` frame from its sections.
#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
pub(crate) fn decode_vardct_frame(
    header: &FrameHeader,
    file_header: &FileHeader,
    sections: &[SectionData<'_>],
    sample_limit: usize,
    lz77_window: &mut Vec<u32>,
) -> Result<CodedFrame> {
    let metadata = &file_header.metadata;
    if header.has_lf_frame() {
        return Err(Error::Unsupported("LF frame reconstruction"));
    }
    let single = header.num_toc_entries() == 1;
    let mut single_reader: Option<BitReader<'_>> = None;
    // LF global.
    let mut br = next_section_reader(
        &mut single_reader,
        sections,
        LogicalSection::LfGlobal,
        single,
    );
    let prefix = read_lf_global_prefix(&mut br, header, metadata, file_header, lz77_window)?;
    let lf_params = prefix
        .vardct
        .clone()
        .ok_or(Error::InvalidValue("missing VarDCT LF parameters"))?;
    let mut modular_state = init_modular_image(header, metadata, &mut br, sample_limit)?;
    decode_section0(
        &mut modular_state,
        header,
        prefix.global_tree.as_ref(),
        &mut br,
        lz77_window,
    )?;
    if single {
        single_reader = Some(br);
    }

    // Reject padded-geometry overflow before allocating LF/metadata
    // planes: a 1px-high frame padded to a full block row would otherwise
    // allocate hundreds of MiB of LF state before the pixel check fires.
    {
        let padded = header.size_padded();
        let mut total_padded: usize = 0;
        for c in 0..3 {
            let samples = (padded.0 >> header.hshift(c))
                .checked_mul(padded.1 >> header.vshift(c))
                .ok_or(Error::SizeOverflow)?;
            total_padded = total_padded
                .checked_add(samples)
                .ok_or(Error::SizeOverflow)?;
            if total_padded > sample_limit {
                return Err(Error::LimitExceeded("padded VarDCT pixels"));
            }
        }
    }
    let blocks = header.size_blocks();
    let mut lf_image = crate::vardct::LfImage::new(header);
    let mut hf_meta = crate::vardct::HfMetadata::new(blocks.0, blocks.1);
    let mut quant_lf_map = vec![0u8; blocks.0 * blocks.1];

    // LF groups: DC + EC-LF streams + HF metadata.
    for g in 0..header.num_lf_groups() {
        let mut br =
            next_section_reader(&mut single_reader, sections, LogicalSection::Lf(g), single);
        crate::vardct::decode_vardct_lf_group(
            g,
            header,
            &lf_params,
            prefix.quant_factors,
            prefix.global_tree.as_ref(),
            &mut lf_image,
            &mut quant_lf_map,
            blocks.0,
            &mut br,
            lz77_window,
        )?;
        decode_modular_group_stream(
            &mut modular_state,
            header,
            LogicalSection::Lf(g),
            prefix.global_tree.as_ref(),
            &mut br,
            lz77_window,
        )?;
        crate::vardct::decode_hf_metadata(
            g,
            header,
            &mut hf_meta,
            blocks.0,
            prefix.global_tree.as_ref(),
            &mut br,
            lz77_window,
        )?;
        if single {
            single_reader = Some(br);
        }
    }
    hf_meta.quant_lf = quant_lf_map;

    if header.should_do_adaptive_lf_smoothing() {
        let inv_quant_lf = lf_params.quant_params.inv_quant_lf();
        let lf_factors = [
            prefix.quant_factors[0] * inv_quant_lf,
            prefix.quant_factors[1] * inv_quant_lf,
            prefix.quant_factors[2] * inv_quant_lf,
        ];
        crate::color::adaptive_lf_smoothing(
            lf_factors,
            &mut lf_image.channels,
            &lf_image.dims,
            crate::vardct::header_is444(header),
        );
    }

    // HF global.
    let mut br = next_section_reader(
        &mut single_reader,
        sections,
        LogicalSection::HfGlobal,
        single,
    );
    let hf_global = crate::vardct::HfGlobalState::read(
        &mut br,
        header,
        &lf_params,
        prefix.global_tree.as_ref(),
        lz77_window,
    )?;
    if single {
        single_reader = Some(br);
    }

    // XYB pixels at coded (padded, subsampled) resolution.
    let padded = header.size_padded();
    let mut pixel_dims = [(0usize, 0usize); 3];
    let mut pixels: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    // Charge padded geometry against the sample limit with checked
    // arithmetic before allocating: padding a 1px-high frame to a full
    // block row must not multiply the working set past the caller's cap.
    let mut total_padded_samples: usize = 0;
    for c in 0..3 {
        pixel_dims[c] = (
            (padded.0 >> header.hshift(c)),
            (padded.1 >> header.vshift(c)),
        );
        let samples = pixel_dims[c]
            .0
            .checked_mul(pixel_dims[c].1)
            .ok_or(Error::SizeOverflow)?;
        total_padded_samples = total_padded_samples
            .checked_add(samples)
            .ok_or(Error::SizeOverflow)?;
        if total_padded_samples > sample_limit {
            return Err(Error::LimitExceeded("padded VarDCT pixels"));
        }
        pixels[c]
            .try_reserve_exact(samples)
            .map_err(|_| Error::SizeOverflow)?;
        pixels[c].resize(samples, 0.0);
    }
    let num_passes = header.passes.num_passes as usize;
    for pass in 0..num_passes {
        for group in 0..header.num_groups() {
            let br = next_section_reader(
                &mut single_reader,
                sections,
                LogicalSection::Hf { pass, group },
                single,
            );
            // VarDCT HF data for this pass is interleaved per group: the
            // group's passes are separate sections when multi-section, but
            // decode_vardct_group consumes one reader per pass. In
            // multi-section mode each (pass, group) section holds only
            // that pass; in single-section mode passes are sequential
            // within the shared stream, which take_reader preserves.
            let mut pass_readers: Vec<BitReader<'_>> = Vec::new();
            pass_readers.push(br);
            // When multi-pass and multi-section, upstream decodes all
            // passes of a group together (sections arrive per pass).
            // Our per-section loop decodes pass by pass across groups:
            // coefficients accumulate in `pixels` via repeated
            // dequant+transform only valid for single-pass; for
            // multi-pass we instead decode all passes of this group
            // here by borrowing the other pass sections.
            if num_passes == 1 {
                crate::vardct::decode_hf_group(
                    group,
                    header,
                    &lf_params,
                    &hf_global,
                    &hf_meta,
                    &lf_image,
                    file_header.transform_data.opsin.quant_biases,
                    &mut pixels,
                    pixel_dims,
                    blocks.0,
                    &mut pass_readers,
                    lz77_window,
                )?;
                // EC HF stream for this pass follows in the same section.
                let mut br = pass_readers
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| BitReader::new(&[]));
                decode_modular_group_stream(
                    &mut modular_state,
                    header,
                    LogicalSection::Hf { pass, group },
                    prefix.global_tree.as_ref(),
                    &mut br,
                    lz77_window,
                )?;
                if single {
                    single_reader = Some(br);
                }
            } else {
                // Multi-pass: collect this group's pass readers. Sections
                // for other passes are consumed now (and must not be
                // revisited); track via a consumed set encoded in the
                // loop: only process when pass == 0.
                if pass != 0 {
                    continue;
                }
                let mut readers: Vec<BitReader<'_>> = Vec::new();
                readers.push(
                    pass_readers
                        .into_iter()
                        .next()
                        .ok_or(Error::InvalidValue("missing pass reader"))?,
                );
                for p in 1..num_passes {
                    let b = next_section_reader(
                        &mut single_reader,
                        sections,
                        LogicalSection::Hf { pass: p, group },
                        single,
                    );
                    readers.push(b);
                }
                crate::vardct::decode_hf_group(
                    group,
                    header,
                    &lf_params,
                    &hf_global,
                    &hf_meta,
                    &lf_image,
                    file_header.transform_data.opsin.quant_biases,
                    &mut pixels,
                    pixel_dims,
                    blocks.0,
                    &mut readers,
                    lz77_window,
                )?;
                let n_readers = readers.len();
                for (i, mut br) in readers.into_iter().enumerate() {
                    decode_modular_group_stream(
                        &mut modular_state,
                        header,
                        LogicalSection::Hf { pass: i, group },
                        prefix.global_tree.as_ref(),
                        &mut br,
                        lz77_window,
                    )?;
                    if single && i + 1 == n_readers {
                        single_reader = Some(br);
                    }
                }
            }
        }
    }

    // Extra channels from the modular image.
    let finished = finish_modular_frame(&mut modular_state)?;
    let mut extra = Vec::new();
    let mut extra_dims = Vec::new();
    for chan in &finished {
        if chan.info.output_idx.is_some_and(|i| i >= 3)
            || header.encoding == Encoding::VarDct && chan.info.output_idx.is_some()
        {
            let bd = chan.info.bit_depth;
            if bd.floating_point {
                return Err(Error::Unsupported("floating-point modular extra channels"));
            }
            let max = ((1u32 << bd.bits_per_sample) - 1) as f32;
            extra.push(chan.data.iter().map(|&v| v as f32 / max).collect());
            extra_dims.push(chan.info.size);
        }
    }
    let epf_sigma = if header.restoration.epf_iters > 0 {
        Some(crate::color::EpfSigma::for_vardct(
            header, &lf_params, &hf_meta, blocks.0, blocks.1,
        ))
    } else {
        None
    };
    Ok(CodedFrame {
        color: pixels.to_vec(),
        color_dims: pixel_dims.to_vec(),
        extra,
        extra_dims,
        gray: metadata.color_encoding.channels() == 1,
        epf_sigma,
    })
}
