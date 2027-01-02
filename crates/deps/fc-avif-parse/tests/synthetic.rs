//! Synthetic ISOBMFF/AVIF fixtures built byte by byte as the test oracle.
//! No fixture files and no upstream test data are used.

use fc_avif_parse::{AvifParser, DecodeConfig, Error, Result};

const COLOR_DATA: &[u8] = b"COLOR-FRAME-DATA-0123";
const ALPHA_DATA: &[u8] = b"ALPHA-DATA-4567";
const TILE_A: &[u8] = b"TILE-A-PAYLOAD";
const TILE_B: &[u8] = b"TILE-B-PAYLOAD";
const ALPHA_URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
const FRAME0: &[u8] = b"frame-zero-bytes";
const FRAME1: &[u8] = b"frame-one-bytes!!";
const FRAME2: &[u8] = b"frame-two";

fn bx(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(
        &u32::try_from(payload.len() + 8)
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    out.extend_from_slice(&kind);
    out.extend_from_slice(payload);
    out
}

fn full(kind: [u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(version);
    body.extend_from_slice(&flags.to_be_bytes()[1..]);
    body.extend_from_slice(payload);
    bx(kind, &body)
}

fn ftyp(major: [u8; 4]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&major);
    body.extend_from_slice(&0_u32.to_be_bytes());
    body.extend_from_slice(b"avif");
    body.extend_from_slice(b"mif1");
    bx(*b"ftyp", &body)
}

/// Packs an `av1C` record per `AV1CodecConfigurationRecord`:
/// marker(1)+version(7) = `0x81`, profile(3)+level(5),
/// tier(1)+high(1)+twelve(1)+mono(1)+ssx(1)+ssy(1)+csp(2), reserved byte.
fn av1c(profile: u8, level: u8, tier: u8, high: bool, twelve: bool, mono: bool) -> Vec<u8> {
    let b0 = 0x81;
    let b1 = ((profile & 0x07) << 5) | (level & 0x1F);
    let b2 = ((tier & 1) << 7)
        | (u8::from(high) << 6)
        | (u8::from(twelve) << 5)
        | (u8::from(mono) << 4)
        | (1 << 3); // ssx
    vec![b0, b1, b2, 0x00]
}

fn colr_nclx() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&1_u16.to_be_bytes());
    body.extend_from_slice(&13_u16.to_be_bytes());
    body.extend_from_slice(&6_u16.to_be_bytes());
    body.push(0x80);
    bx(*b"colr", &body)
}

#[allow(clippy::too_many_arguments)]
fn iloc_v0(items: &[(u16, u64, u64)]) -> Vec<u8> {
    // offset_size=4, length_size=4, base=0, index=0 (version 0).
    let mut body = Vec::new();
    body.push(0x44);
    body.push(0x00);
    body.extend_from_slice(&u16::try_from(items.len()).unwrap_or(u16::MAX).to_be_bytes());
    for (id, offset, len) in items {
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&0_u16.to_be_bytes());
        body.extend_from_slice(&1_u16.to_be_bytes());
        body.extend_from_slice(&u32::try_from(*offset).unwrap_or(u32::MAX).to_be_bytes());
        body.extend_from_slice(&u32::try_from(*len).unwrap_or(u32::MAX).to_be_bytes());
    }
    full(*b"iloc", 0, 0, &body)
}

/// `iloc` version 1 with an explicit construction method; extents are
/// stored relative to the anchor the method names.
#[allow(clippy::too_many_arguments)]
fn iloc_v1(method: u16, items: &[(u16, u64, u64)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(0x44);
    body.push(0x00);
    body.extend_from_slice(&u16::try_from(items.len()).unwrap_or(u16::MAX).to_be_bytes());
    for (id, offset, len) in items {
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&method.to_be_bytes());
        body.extend_from_slice(&0_u16.to_be_bytes());
        body.extend_from_slice(&1_u16.to_be_bytes());
        body.extend_from_slice(&u32::try_from(*offset).unwrap_or(u32::MAX).to_be_bytes());
        body.extend_from_slice(&u32::try_from(*len).unwrap_or(u32::MAX).to_be_bytes());
    }
    full(*b"iloc", 1, 0, &body)
}

fn infe_u16(id: u16, item_type: [u8; 4], hidden: bool) -> Vec<u8> {
    let mut entry = Vec::new();
    entry.extend_from_slice(&id.to_be_bytes());
    entry.extend_from_slice(&0_u16.to_be_bytes());
    entry.extend_from_slice(&item_type);
    entry.push(0);
    full(*b"infe", 2, u32::from(hidden), &entry)
}

fn meta_still(
    iloc: &[u8],
    with_alpha: bool,
    primary_type: [u8; 4],
    extra_props: &[u8],
    primary_assocs: &[u8],
) -> Vec<u8> {
    let mut body = Vec::new();
    // pitm v0 -> item 1.
    let mut pitm = Vec::new();
    pitm.extend_from_slice(&1_u16.to_be_bytes());
    body.extend_from_slice(&full(*b"pitm", 0, 0, &pitm));
    // iinf.
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(
        &u16::try_from(if with_alpha { 2 } else { 1 })
            .unwrap_or(u16::MAX)
            .to_be_bytes(),
    );
    iinf_body.extend_from_slice(&infe_u16(1, primary_type, false));
    if with_alpha {
        iinf_body.extend_from_slice(&infe_u16(2, *b"av01", true));
    }
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    // iprp: ipco properties in order:
    // 1 ispe 16x12, 2 av1C, 3 colr, 4 irot(90), 5 imir(1), 6 clap,
    // 7 auxC alpha (alpha only), 8 ispe (alpha only).
    let mut ipco = Vec::new();
    let mut ispe_body = Vec::new();
    ispe_body.extend_from_slice(&16_u32.to_be_bytes());
    ispe_body.extend_from_slice(&12_u32.to_be_bytes());
    ipco.extend_from_slice(&full(*b"ispe", 0, 0, &ispe_body));
    // Independent wire record (not produced by the `av1c` helper):
    // marker+version 0x81, profile 0 level 7, tier 0 high-bitdepth 4:2:0
    // with chroma sample position 2.
    ipco.extend_from_slice(&bx(*b"av1C", &[0x81, 0x07, 0x4E, 0x00]));
    ipco.extend_from_slice(&colr_nclx());
    ipco.extend_from_slice(&bx(*b"irot", &[1]));
    ipco.extend_from_slice(&bx(*b"imir", &[1]));
    let mut clap_body = Vec::new();
    for value in [16_u32, 1, 12, 1] {
        clap_body.extend_from_slice(&value.to_be_bytes());
    }
    clap_body.extend_from_slice(&0_i32.to_be_bytes());
    clap_body.extend_from_slice(&2_u32.to_be_bytes());
    clap_body.extend_from_slice(&0_i32.to_be_bytes());
    clap_body.extend_from_slice(&2_u32.to_be_bytes());
    ipco.extend_from_slice(&bx(*b"clap", &clap_body));
    if with_alpha {
        ipco.extend_from_slice(&full(*b"auxC", 0, 0, ALPHA_URN));
        ipco.extend_from_slice(&full(*b"ispe", 0, 0, &ispe_body));
    }
    ipco.extend_from_slice(extra_props);
    let mut ipma_body = Vec::new();
    let entry_count: u32 = if with_alpha { 2 } else { 1 };
    ipma_body.extend_from_slice(&entry_count.to_be_bytes());
    ipma_body.extend_from_slice(&1_u16.to_be_bytes());
    ipma_body.push(u8::try_from(primary_assocs.len()).unwrap_or(u8::MAX));
    ipma_body.extend_from_slice(primary_assocs);
    if with_alpha {
        ipma_body.extend_from_slice(&2_u16.to_be_bytes());
        ipma_body.push(3);
        ipma_body.extend_from_slice(&[0x87, 0x88, 0x82]);
    }
    let mut iprp = Vec::new();
    iprp.extend_from_slice(&bx(*b"ipco", &ipco));
    iprp.extend_from_slice(&full(*b"ipma", 0, 0, &ipma_body));
    body.extend_from_slice(&bx(*b"iprp", &iprp));
    if with_alpha {
        let mut auxl = Vec::new();
        auxl.extend_from_slice(&2_u16.to_be_bytes());
        auxl.extend_from_slice(&1_u16.to_be_bytes());
        auxl.extend_from_slice(&1_u16.to_be_bytes());
        body.extend_from_slice(&full(*b"iref", 0, 0, &bx(*b"auxl", &auxl)));
    }
    body.extend_from_slice(iloc);
    full(*b"meta", 0, 0, &body)
}

/// ftyp + meta + mdat still; `method` selects iloc version/anchoring.
fn still_file(method: u16, with_alpha: bool) -> Vec<u8> {
    let header = ftyp(*b"avif");
    // Two-pass: build meta once with zero offsets to learn its length
    // (iloc field widths are fixed, so lengths do not change).
    let probe_iloc = if method == 0 {
        if with_alpha {
            iloc_v0(&[
                (1, 0, COLOR_DATA.len() as u64),
                (2, 0, ALPHA_DATA.len() as u64),
            ])
        } else {
            iloc_v0(&[(1, 0, COLOR_DATA.len() as u64)])
        }
    } else if with_alpha {
        iloc_v1(
            method,
            &[
                (1, 0, COLOR_DATA.len() as u64),
                (2, 0, ALPHA_DATA.len() as u64),
            ],
        )
    } else {
        iloc_v1(method, &[(1, 0, COLOR_DATA.len() as u64)])
    };
    let probe_meta = meta_still(&probe_iloc, with_alpha, *b"av01", &[], &[1, 2, 3, 4, 5, 6]);
    let mdat_start = header.len() + probe_meta.len() + 8;
    let color_abs = mdat_start as u64;
    let alpha_abs = color_abs + COLOR_DATA.len() as u64;
    let iloc = if method == 0 {
        if with_alpha {
            iloc_v0(&[
                (1, color_abs, COLOR_DATA.len() as u64),
                (2, alpha_abs, ALPHA_DATA.len() as u64),
            ])
        } else {
            iloc_v0(&[(1, color_abs, COLOR_DATA.len() as u64)])
        }
    } else if with_alpha {
        iloc_v1(
            method,
            &[
                (1, 0, COLOR_DATA.len() as u64),
                (2, COLOR_DATA.len() as u64, ALPHA_DATA.len() as u64),
            ],
        )
    } else {
        iloc_v1(method, &[(1, 0, COLOR_DATA.len() as u64)])
    };
    let meta = meta_still(&iloc, with_alpha, *b"av01", &[], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(meta.len(), probe_meta.len());
    let mut mdat_payload = Vec::new();
    mdat_payload.extend_from_slice(COLOR_DATA);
    if with_alpha {
        mdat_payload.extend_from_slice(ALPHA_DATA);
    }
    let mut out = header;
    out.extend_from_slice(&meta);
    out.extend_from_slice(&bx(*b"mdat", &mdat_payload));
    out
}

fn grid_meta(iloc: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    let mut pitm = Vec::new();
    pitm.extend_from_slice(&1_u16.to_be_bytes());
    body.extend_from_slice(&full(*b"pitm", 0, 0, &pitm));
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&3_u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe_u16(1, *b"grid", false));
    iinf_body.extend_from_slice(&infe_u16(2, *b"av01", false));
    iinf_body.extend_from_slice(&infe_u16(3, *b"av01", false));
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    let mut ipco = Vec::new();
    let mut ispe_body = Vec::new();
    ispe_body.extend_from_slice(&32_u32.to_be_bytes());
    ispe_body.extend_from_slice(&16_u32.to_be_bytes());
    ipco.extend_from_slice(&full(*b"ispe", 0, 0, &ispe_body));
    let mut ipma_body = Vec::new();
    ipma_body.extend_from_slice(&1_u32.to_be_bytes());
    ipma_body.extend_from_slice(&1_u16.to_be_bytes());
    ipma_body.push(1);
    ipma_body.push(1);
    let mut iprp = Vec::new();
    iprp.extend_from_slice(&bx(*b"ipco", &ipco));
    iprp.extend_from_slice(&full(*b"ipma", 0, 0, &ipma_body));
    body.extend_from_slice(&bx(*b"iprp", &iprp));
    let mut dimg = Vec::new();
    dimg.extend_from_slice(&1_u16.to_be_bytes());
    dimg.extend_from_slice(&2_u16.to_be_bytes());
    dimg.extend_from_slice(&2_u16.to_be_bytes());
    dimg.extend_from_slice(&3_u16.to_be_bytes());
    body.extend_from_slice(&full(*b"iref", 0, 0, &bx(*b"dimg", &dimg)));
    body.extend_from_slice(iloc);
    full(*b"meta", 0, 0, &body)
}

fn grid_file() -> Vec<u8> {
    let header = ftyp(*b"avif");
    // Grid payload: version 0, flags 0 (u16 output), rows-1=0, cols-1=1,
    // output 32x16.
    let mut grid_payload = vec![0_u8, 0, 0, 1];
    grid_payload.extend_from_slice(&32_u16.to_be_bytes());
    grid_payload.extend_from_slice(&16_u16.to_be_bytes());
    let probe_iloc = iloc_v0(&[
        (1, 0, grid_payload.len() as u64),
        (2, 0, TILE_A.len() as u64),
        (3, 0, TILE_B.len() as u64),
    ]);
    let probe_meta = grid_meta(&probe_iloc);
    let mdat_start = (header.len() + probe_meta.len() + 8) as u64;
    let iloc = iloc_v0(&[
        (1, mdat_start, grid_payload.len() as u64),
        (
            2,
            mdat_start + grid_payload.len() as u64,
            TILE_A.len() as u64,
        ),
        (
            3,
            mdat_start + grid_payload.len() as u64 + TILE_A.len() as u64,
            TILE_B.len() as u64,
        ),
    ]);
    let meta = grid_meta(&iloc);
    assert_eq!(meta.len(), probe_meta.len());
    let mut payload = grid_payload;
    payload.extend_from_slice(TILE_A);
    payload.extend_from_slice(TILE_B);
    let mut out = header;
    out.extend_from_slice(&meta);
    out.extend_from_slice(&bx(*b"mdat", &payload));
    out
}

fn tables(stts: &[(u32, u32)], sizes: &[u32], chunk_offset: u64) -> Vec<u8> {
    let mut stbl = Vec::new();
    // stsd with one av01 entry (parser reads only the entry header).
    let mut entry = Vec::new();
    entry.extend_from_slice(&[0_u8; 78]);
    entry.extend_from_slice(&bx(*b"av1C", &av1c(0, 7, 0, false, false, false)));
    let mut entry_body = Vec::new();
    entry_body.extend_from_slice(&1_u32.to_be_bytes());
    entry_body.extend_from_slice(&bx(*b"av01", &entry));
    stbl.extend_from_slice(&full(*b"stsd", 0, 0, &entry_body));
    let mut timing_body = Vec::new();
    timing_body.extend_from_slice(&u32::try_from(stts.len()).unwrap_or(u32::MAX).to_be_bytes());
    for (count, delta) in stts {
        timing_body.extend_from_slice(&count.to_be_bytes());
        timing_body.extend_from_slice(&delta.to_be_bytes());
    }
    stbl.extend_from_slice(&full(*b"stts", 0, 0, &timing_body));
    let mut sizes_body = Vec::new();
    sizes_body.extend_from_slice(&0_u32.to_be_bytes());
    sizes_body.extend_from_slice(&u32::try_from(sizes.len()).unwrap_or(u32::MAX).to_be_bytes());
    for size in sizes {
        sizes_body.extend_from_slice(&size.to_be_bytes());
    }
    stbl.extend_from_slice(&full(*b"stsz", 0, 0, &sizes_body));
    let mut runs_body = Vec::new();
    runs_body.extend_from_slice(&1_u32.to_be_bytes());
    runs_body.extend_from_slice(&1_u32.to_be_bytes());
    runs_body.extend_from_slice(&u32::try_from(sizes.len()).unwrap_or(u32::MAX).to_be_bytes());
    runs_body.extend_from_slice(&1_u32.to_be_bytes());
    stbl.extend_from_slice(&full(*b"stsc", 0, 0, &runs_body));
    let mut offsets_body = Vec::new();
    offsets_body.extend_from_slice(&1_u32.to_be_bytes());
    offsets_body.extend_from_slice(
        &u32::try_from(chunk_offset)
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    stbl.extend_from_slice(&full(*b"stco", 0, 0, &offsets_body));
    bx(*b"stbl", &stbl)
}

fn trak(
    track_id: u32,
    handler: [u8; 4],
    flags: u32,
    elst_flags: Option<u32>,
    stbl: &[u8],
    wide_tkhd: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    let mut tkhd_body = Vec::new();
    if wide_tkhd {
        tkhd_body.extend_from_slice(&[0_u8; 16]);
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&[0_u8; 4]);
        tkhd_body.extend_from_slice(&300_u64.to_be_bytes());
    } else {
        tkhd_body.extend_from_slice(&[0_u8; 8]);
        tkhd_body.extend_from_slice(&track_id.to_be_bytes());
        tkhd_body.extend_from_slice(&[0_u8; 4]);
        tkhd_body.extend_from_slice(&300_u32.to_be_bytes());
    }
    tkhd_body.extend_from_slice(&[0_u8; 8]);
    tkhd_body.extend_from_slice(&[0_u8; 16]);
    tkhd_body.extend_from_slice(&fixed_matrix());
    tkhd_body.extend_from_slice(&(16_u32 << 16).to_be_bytes());
    tkhd_body.extend_from_slice(&(12_u32 << 16).to_be_bytes());
    body.extend_from_slice(&full(*b"tkhd", u8::from(wide_tkhd), flags, &tkhd_body));
    if handler == *b"auxv" {
        let mut tref_body = Vec::new();
        tref_body.extend_from_slice(&bx(*b"auxl", &1_u32.to_be_bytes()));
        // Declared auxiliary type: alpha.
        tref_body.extend_from_slice(&full(*b"auxi", 0, 0, ALPHA_URN));
        body.extend_from_slice(&bx(*b"tref", &tref_body));
    }
    if let Some(elst_flags_value) = elst_flags {
        let mut elst_body = Vec::new();
        elst_body.extend_from_slice(&1_u32.to_be_bytes());
        elst_body.extend_from_slice(&300_u32.to_be_bytes());
        elst_body.extend_from_slice(&0_i32.to_be_bytes());
        elst_body.extend_from_slice(&1_i16.to_be_bytes());
        elst_body.extend_from_slice(&0_i16.to_be_bytes());
        let elst = full(*b"elst", 0, elst_flags_value, &elst_body);
        body.extend_from_slice(&bx(*b"edts", &elst));
    }
    let mut mdhd_body = Vec::new();
    mdhd_body.extend_from_slice(&[0_u8; 8]);
    mdhd_body.extend_from_slice(&1000_u32.to_be_bytes());
    mdhd_body.extend_from_slice(&300_u32.to_be_bytes());
    mdhd_body.extend_from_slice(&[0_u8; 4]);
    let mut hdlr_body = Vec::new();
    hdlr_body.extend_from_slice(&0_u32.to_be_bytes());
    hdlr_body.extend_from_slice(&handler);
    hdlr_body.extend_from_slice(&[0_u8; 13]);
    let mut mdia = Vec::new();
    mdia.extend_from_slice(&full(*b"mdhd", 0, 0, &mdhd_body));
    mdia.extend_from_slice(&full(*b"hdlr", 0, 0, &hdlr_body));
    let mut minf = Vec::new();
    minf.extend_from_slice(stbl);
    mdia.extend_from_slice(&bx(*b"minf", &minf));
    body.extend_from_slice(&bx(*b"mdia", &mdia));
    bx(*b"trak", &body)
}

fn fixed_matrix() -> [u8; 36] {
    let mut matrix = [0_u8; 36];
    matrix[0..4].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
    matrix[16..20].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
    matrix[32..36].copy_from_slice(&0x4000_0000_u32.to_be_bytes());
    matrix
}

/// Animated file: avis ftyp, moov (pict main + auxv alpha), mdat samples.
/// `repeat` sets the main edit-list repeat flag.
fn animated_file(repeat: bool) -> Vec<u8> {
    let header = ftyp(*b"avis");
    let color_sizes: Vec<u32> = [FRAME0, FRAME1, FRAME2]
        .iter()
        .map(|frame| u32::try_from(frame.len()).unwrap_or(u32::MAX))
        .collect();
    let alpha_sizes: Vec<u32> = vec![4_u32, 5, 3];
    let build = |chunk_offset: u64, alpha_offset: u64| {
        let main_stbl = tables(&[(1, 50), (1, 200), (1, 100)], &color_sizes, chunk_offset);
        let aux_stbl = tables(&[(3, 100)], &alpha_sizes, alpha_offset);
        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&trak(
            1,
            *b"pict",
            7,
            Some(u32::from(repeat)),
            &main_stbl,
            false,
        ));
        moov_body.extend_from_slice(&trak(2, *b"auxv", 0, None, &aux_stbl, true));
        bx(*b"moov", &moov_body)
    };
    let probe = build(0, 0);
    let mdat_start = (header.len() + probe.len() + 8) as u64;
    let total_color: u64 = color_sizes.iter().map(|size| u64::from(*size)).sum();
    let moov = build(mdat_start, mdat_start + total_color);
    assert_eq!(moov.len(), probe.len());
    let mut payload = Vec::new();
    payload.extend_from_slice(FRAME0);
    payload.extend_from_slice(FRAME1);
    payload.extend_from_slice(FRAME2);
    payload.extend_from_slice(&[0xA0_u8; 4]);
    payload.extend_from_slice(&[0xA1_u8; 5]);
    payload.extend_from_slice(&[0xA2_u8; 3]);
    let mut out = header;
    out.extend_from_slice(&moov);
    out.extend_from_slice(&bx(*b"mdat", &payload));
    out
}

fn no_grid(parser: &AvifParser<'_>) {
    assert!(parser.grid_config().is_none());
}

#[test]
fn still_primary_dims_data_method0() -> Result<()> {
    let bytes = still_file(0, false);
    let parser = AvifParser::from_bytes(&bytes)?;
    assert_eq!(parser.major_brand(), *b"avif");
    let meta = parser.primary_metadata()?;
    assert_eq!(meta.max_frame_width.get(), 16);
    assert_eq!(meta.max_frame_height.get(), 12);
    let config = meta
        .av1_config
        .ok_or_else(|| Error::invalid("missing av1C"))?;
    assert_eq!(config.profile, 0);
    assert_eq!(config.level, 7);
    assert_eq!(config.tier, 0);
    assert_eq!(config.bit_depth, 10);
    assert!(!config.monochrome);
    assert_eq!(config.chroma_subsampling_x, 1);
    assert_eq!(config.chroma_subsampling_y, 1);
    assert_eq!(config.chroma_sample_position, 2);
    let color = meta
        .color
        .clone()
        .ok_or_else(|| Error::invalid("missing colr"))?;
    assert_eq!(
        color,
        fc_avif_parse::ColorInformation::Nclx {
            color_primaries: 1,
            transfer_characteristics: 13,
            matrix_coefficients: 6,
            full_range: true,
        }
    );
    assert_eq!(meta.rotation.map(|rotation| rotation.angle), Some(90));
    assert_eq!(meta.mirror.map(|mirror| mirror.axis), Some(1));
    let clap = meta
        .clean_aperture
        .ok_or_else(|| Error::invalid("missing clap"))?;
    assert_eq!((clap.width_n, clap.width_d, clap.height_n), (16, 1, 12));
    assert_eq!(parser.primary_data()?, COLOR_DATA);
    assert!(parser.alpha_data()?.is_none());
    no_grid(&parser);
    Ok(())
}

#[test]
fn still_primary_data_method1_idat_relative() -> Result<()> {
    // Construction method 1 addresses the `meta/idat` payload (here a
    // top-level idat, which the top-level scan records).
    let header = ftyp(*b"avif");
    let iloc = iloc_v1(1, &[(1, 0, COLOR_DATA.len() as u64)]);
    let meta = meta_still(&iloc, false, *b"av01", &[], &[1, 2, 3, 4, 5, 6]);
    let mut bytes = header;
    bytes.extend_from_slice(&meta);
    bytes.extend_from_slice(&bx(*b"idat", COLOR_DATA));
    let parser = AvifParser::from_bytes(&bytes)?;
    assert_eq!(parser.primary_data()?, COLOR_DATA);
    Ok(())
}

#[test]
fn still_primary_data_method1_extent_past_idat_is_err() -> Result<()> {
    let header = ftyp(*b"avif");
    let iloc = iloc_v1(1, &[(1, 0, COLOR_DATA.len() as u64 + 4)]);
    let meta = meta_still(&iloc, false, *b"av01", &[], &[1, 2, 3, 4, 5, 6]);
    let mut bytes = header;
    bytes.extend_from_slice(&meta);
    bytes.extend_from_slice(&bx(*b"idat", COLOR_DATA));
    let parser = AvifParser::from_bytes(&bytes)?;
    assert!(parser.primary_data().is_err());
    Ok(())
}

#[test]
fn still_primary_data_method2_item_relative_is_unsupported() -> Result<()> {
    let bytes = still_file(2, false);
    let parser = AvifParser::from_bytes(&bytes)?;
    let first = parser.primary_data();
    assert!(matches!(&first, Err(error) if error.to_string().contains("item-relative")));
    Ok(())
}

#[test]
fn compatible_avif_brand_is_accepted() -> Result<()> {
    // Major brand mif1 with an avif compatible brand: the probe routes this
    // to the AVIF parser, so construction must accept it and keep the major
    // brand verbatim.
    let mut bytes = still_file(0, false);
    let mut body = Vec::new();
    body.extend_from_slice(b"mif1");
    body.extend_from_slice(&0_u32.to_be_bytes());
    body.extend_from_slice(b"avif");
    body.extend_from_slice(b"mif1");
    let replacement = bx(*b"ftyp", &body);
    assert_eq!(replacement.len(), 24);
    bytes.splice(..24, replacement);
    let parser = AvifParser::from_bytes(&bytes)?;
    assert_eq!(parser.major_brand(), *b"mif1");
    assert_eq!(parser.primary_data()?, COLOR_DATA);
    Ok(())
}

#[test]
fn ftyp_without_avif_brand_is_rejected() {
    let mut bytes = still_file(0, false);
    let mut body = Vec::new();
    body.extend_from_slice(b"mif1");
    body.extend_from_slice(&0_u32.to_be_bytes());
    body.extend_from_slice(b"mif1");
    body.extend_from_slice(b"miaf");
    let replacement = bx(*b"ftyp", &body);
    assert_eq!(replacement.len(), 24);
    bytes.splice(..24, replacement);
    assert!(AvifParser::from_bytes(&bytes).is_err());
}

#[test]
fn duplicate_top_level_meta_strict_rejects_lenient_first_wins() -> Result<()> {
    let header = ftyp(*b"avif");
    let meta = meta_still(
        &iloc_v0(&[(1, 0, COLOR_DATA.len() as u64)]),
        false,
        *b"av01",
        &[],
        &[1, 2, 3, 4, 5, 6],
    );
    let mut bytes = header;
    bytes.extend_from_slice(&meta);
    bytes.extend_from_slice(&meta);
    assert!(AvifParser::from_bytes(&bytes).is_err());
    let config = DecodeConfig::default().lenient(true);
    let parser = AvifParser::from_bytes_with_config(&bytes, &config)?;
    assert_eq!(parser.primary_metadata()?.max_frame_width.get(), 16);
    Ok(())
}

#[test]
fn alpha_via_auxl_and_auxc() -> Result<()> {
    let bytes = still_file(0, true);
    let parser = AvifParser::from_bytes(&bytes)?;
    let alpha = parser
        .alpha_metadata()?
        .ok_or_else(|| Error::invalid("missing alpha metadata"))?;
    assert_eq!(alpha.max_frame_width.get(), 16);
    assert_eq!(alpha.max_frame_height.get(), 12);
    assert_eq!(parser.alpha_data()?, Some(ALPHA_DATA));
    assert_eq!(parser.primary_data()?, COLOR_DATA);
    Ok(())
}

#[test]
fn grid_dimg_dims() -> Result<()> {
    let bytes = grid_file();
    let parser = AvifParser::from_bytes(&bytes)?;
    let grid = parser
        .grid_config()
        .ok_or_else(|| Error::invalid("missing grid config"))?;
    assert_eq!((grid.output_width, grid.output_height), (32, 16));
    assert_eq!((grid.rows, grid.cols), (1, 2));
    assert!(parser.primary_data().is_err());
    let tiles: Vec<_> = parser.grid_tiles()?.collect::<Result<Vec<_>>>()?;
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0].as_ref(), TILE_A);
    assert_eq!(tiles[1].as_ref(), TILE_B);
    assert!(!parser.premultiplied_alpha()?);
    assert!(parser.alpha_grid_config()?.is_none());
    assert!(parser.alpha_grid_tiles()?.is_none());
    Ok(())
}

#[test]
fn premultiplied_alpha_via_iref_prem() -> Result<()> {
    let header = ftyp(*b"avif");
    let mut body = Vec::new();
    body.extend_from_slice(&full(*b"pitm", 0, 0, &1_u16.to_be_bytes()));
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&2_u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe_u16(1, *b"av01", false));
    iinf_body.extend_from_slice(&infe_u16(2, *b"av01", true));
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    let mut ipco = Vec::new();
    let mut ispe_body = Vec::new();
    ispe_body.extend_from_slice(&16_u32.to_be_bytes());
    ispe_body.extend_from_slice(&12_u32.to_be_bytes());
    ipco.extend_from_slice(&full(*b"ispe", 0, 0, &ispe_body));
    let auxc_body = Vec::from(&b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0"[..]);
    ipco.extend_from_slice(&full(*b"auxC", 0, 0, &auxc_body));
    let mut ipma_body = Vec::new();
    ipma_body.extend_from_slice(&2_u32.to_be_bytes());
    ipma_body.extend_from_slice(&1_u16.to_be_bytes());
    ipma_body.push(1);
    ipma_body.push(1);
    ipma_body.extend_from_slice(&2_u16.to_be_bytes());
    ipma_body.push(2);
    ipma_body.push(1);
    ipma_body.push(2);
    let mut iprp = bx(*b"ipco", &ipco);
    iprp.extend_from_slice(&full(*b"ipma", 0, 0, &ipma_body));
    body.extend_from_slice(&bx(*b"iprp", &iprp));
    let mut auxl = Vec::new();
    auxl.extend_from_slice(&2_u16.to_be_bytes());
    auxl.extend_from_slice(&1_u16.to_be_bytes());
    auxl.extend_from_slice(&1_u16.to_be_bytes());
    let mut prem = Vec::new();
    prem.extend_from_slice(&1_u16.to_be_bytes());
    prem.extend_from_slice(&1_u16.to_be_bytes());
    prem.extend_from_slice(&2_u16.to_be_bytes());
    let mut iref_body = bx(*b"auxl", &auxl);
    iref_body.extend_from_slice(&bx(*b"prem", &prem));
    body.extend_from_slice(&full(*b"iref", 0, 0, &iref_body));
    let probe_iloc = iloc_v0(&[
        (1, 0, COLOR_DATA.len() as u64),
        (2, 0, ALPHA_DATA.len() as u64),
    ]);
    let mut probe_body = body.clone();
    probe_body.extend_from_slice(&probe_iloc);
    let mdat_start = (header.len() + full(*b"meta", 0, 0, &probe_body).len() + 8) as u64;
    let iloc = iloc_v0(&[
        (1, mdat_start, COLOR_DATA.len() as u64),
        (
            2,
            mdat_start + COLOR_DATA.len() as u64,
            ALPHA_DATA.len() as u64,
        ),
    ]);
    body.extend_from_slice(&iloc);
    let mut payload = COLOR_DATA.to_vec();
    payload.extend_from_slice(ALPHA_DATA);
    let mut out = header;
    out.extend_from_slice(&full(*b"meta", 0, 0, &body));
    out.extend_from_slice(&bx(*b"mdat", &payload));
    let parser = AvifParser::from_bytes(&out)?;
    assert!(parser.premultiplied_alpha()?);
    assert_eq!(parser.alpha_data()?, Some(ALPHA_DATA));
    Ok(())
}

#[test]
fn grid_rejects_nested_grid_tile() -> Result<()> {
    let header = ftyp(*b"avif");
    let mut grid_payload = vec![0_u8, 0, 0, 0];
    grid_payload.extend_from_slice(&16_u16.to_be_bytes());
    grid_payload.extend_from_slice(&16_u16.to_be_bytes());
    let mut body = Vec::new();
    body.extend_from_slice(&full(*b"pitm", 0, 0, &1_u16.to_be_bytes()));
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&2_u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe_u16(1, *b"grid", false));
    iinf_body.extend_from_slice(&infe_u16(2, *b"grid", false));
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    let mut dimg = Vec::new();
    dimg.extend_from_slice(&1_u16.to_be_bytes());
    dimg.extend_from_slice(&1_u16.to_be_bytes());
    dimg.extend_from_slice(&2_u16.to_be_bytes());
    body.extend_from_slice(&full(*b"iref", 0, 0, &bx(*b"dimg", &dimg)));
    let probe_iloc = iloc_v0(&[
        (1, 0, grid_payload.len() as u64),
        (2, 0, grid_payload.len() as u64),
    ]);
    let mut probe_body = body.clone();
    probe_body.extend_from_slice(&probe_iloc);
    let mdat_start = (header.len() + full(*b"meta", 0, 0, &probe_body).len() + 8) as u64;
    let iloc = iloc_v0(&[
        (1, mdat_start, grid_payload.len() as u64),
        (2, mdat_start, grid_payload.len() as u64),
    ]);
    body.extend_from_slice(&iloc);
    let mut out = header;
    out.extend_from_slice(&full(*b"meta", 0, 0, &body));
    out.extend_from_slice(&bx(*b"mdat", &grid_payload));
    let parser = AvifParser::from_bytes(&out)?;
    let Some(Err(err)) = parser.grid_tiles()?.next() else {
        return Err(Error::invalid("nested grid tile must be rejected"));
    };
    assert!(
        err.to_string()
            .contains("nested grid tile is not supported"),
        "unexpected nested grid error: {err}"
    );
    Ok(())
}

#[test]
fn grid_tiles_rejects_missing_dimg() -> Result<()> {
    let header = ftyp(*b"avif");
    let mut grid_payload = vec![0_u8, 0, 0, 0];
    grid_payload.extend_from_slice(&16_u16.to_be_bytes());
    grid_payload.extend_from_slice(&16_u16.to_be_bytes());
    let mut body = Vec::new();
    body.extend_from_slice(&full(*b"pitm", 0, 0, &1_u16.to_be_bytes()));
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&1_u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe_u16(1, *b"grid", false));
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    let probe_iloc = iloc_v0(&[(1, 0, grid_payload.len() as u64)]);
    let mut probe_body = body.clone();
    probe_body.extend_from_slice(&probe_iloc);
    let mdat_start = (header.len() + full(*b"meta", 0, 0, &probe_body).len() + 8) as u64;
    let iloc = iloc_v0(&[(1, mdat_start, grid_payload.len() as u64)]);
    body.extend_from_slice(&iloc);
    let mut out = header;
    out.extend_from_slice(&full(*b"meta", 0, 0, &body));
    out.extend_from_slice(&bx(*b"mdat", &grid_payload));
    let parser = AvifParser::from_bytes(&out)?;
    let Err(err) = parser.grid_tiles() else {
        return Err(Error::invalid("missing dimg must fail"));
    };
    assert!(
        err.to_string().contains("grid item has no dimg reference"),
        "unexpected missing dimg error: {err}"
    );
    Ok(())
}

#[test]
fn multi_extent_accessors_charge_caller_live_bytes() -> Result<()> {
    let header = ftyp(*b"avif");
    let chunk = vec![0xab_u8; 64];
    let mut body = Vec::new();
    body.extend_from_slice(&full(*b"pitm", 0, 0, &1_u16.to_be_bytes()));
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&1_u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe_u16(1, *b"av01", false));
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    let mut iloc_body = vec![0x44, 0x00];
    iloc_body.extend_from_slice(&1_u16.to_be_bytes());
    iloc_body.extend_from_slice(&1_u16.to_be_bytes());
    iloc_body.extend_from_slice(&0_u16.to_be_bytes());
    iloc_body.extend_from_slice(&3_u16.to_be_bytes());
    let chunk_len_u32 =
        u32::try_from(chunk.len()).map_err(|_| Error::invalid("chunk length overflow"))?;
    for _ in 0..3 {
        iloc_body.extend_from_slice(&0_u32.to_be_bytes());
        iloc_body.extend_from_slice(&chunk_len_u32.to_be_bytes());
    }
    let probe_iloc = full(*b"iloc", 0, 0, &iloc_body);
    let mut probe_body = body.clone();
    probe_body.extend_from_slice(&probe_iloc);
    let mdat_start = (header.len() + full(*b"meta", 0, 0, &probe_body).len() + 8) as u64;
    let mdat_start_u32 =
        u32::try_from(mdat_start).map_err(|_| Error::invalid("mdat offset overflow"))?;
    let mut final_iloc = vec![0x44, 0x00];
    final_iloc.extend_from_slice(&1_u16.to_be_bytes());
    final_iloc.extend_from_slice(&1_u16.to_be_bytes());
    final_iloc.extend_from_slice(&0_u16.to_be_bytes());
    final_iloc.extend_from_slice(&3_u16.to_be_bytes());
    for _ in 0..3 {
        final_iloc.extend_from_slice(&mdat_start_u32.to_be_bytes());
        final_iloc.extend_from_slice(&chunk_len_u32.to_be_bytes());
    }
    body.extend_from_slice(&full(*b"iloc", 0, 0, &final_iloc));
    let mut out = header;
    out.extend_from_slice(&full(*b"meta", 0, 0, &body));
    out.extend_from_slice(&bx(*b"mdat", &chunk));
    let cap = (out.len() as u64) + 1024;
    let cfg = DecodeConfig::default().with_peak_memory_limit(cap);
    let parser = AvifParser::from_bytes_with_config(&out, &cfg)?;
    let baseline = parser.primary_data_with_live(0)?;
    assert_eq!(baseline.len(), chunk.len() * 3);
    assert!(baseline.chunks_exact(chunk.len()).all(|part| part == chunk));
    let Err(err) = parser.primary_data_with_live(cap - (out.len() as u64) - 64) else {
        return Err(Error::invalid(
            "multi-extent primary payload must respect caller live bytes",
        ));
    };
    assert!(
        err.to_string().contains("peak memory limit"),
        "unexpected live-budget error: {err}"
    );
    Ok(())
}

#[test]
fn animated_frames_durations_alpha_and_repeat_loop() -> Result<()> {
    let bytes = animated_file(true);
    let parser = AvifParser::from_bytes(&bytes)?;
    let info = parser
        .animation_info()
        .ok_or_else(|| Error::invalid("missing animation info"))?;
    assert_eq!(info.frame_count, 3);
    assert_eq!(info.loop_count, 0);
    assert!(info.has_alpha);
    let frames: Vec<_> = parser.frames().collect::<Result<Vec<_>>>()?;
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].data, FRAME0);
    assert_eq!(frames[1].data, FRAME1);
    assert_eq!(frames[2].data, FRAME2);
    assert_eq!(frames[0].duration_ms, 50);
    assert_eq!(frames[1].duration_ms, 200);
    assert_eq!(frames[2].duration_ms, 100);
    assert_eq!(frames[0].alpha_data, Some(&[0xA0_u8; 4][..]));
    assert_eq!(frames[2].alpha_data, Some(&[0xA2_u8; 3][..]));
    Ok(())
}

#[test]
fn animated_loop_without_repeat_flag_is_one() -> Result<()> {
    let bytes = animated_file(false);
    let parser = AvifParser::from_bytes(&bytes)?;
    let info = parser
        .animation_info()
        .ok_or_else(|| Error::invalid("missing animation info"))?;
    assert_eq!(info.loop_count, 1);
    Ok(())
}

#[test]
fn truncated_box_is_construction_error() {
    let mut bytes = still_file(0, false);
    bytes.truncate(bytes.len() - 10);
    assert!(AvifParser::from_bytes(&bytes).is_err());
    // Header claiming a size past the container.
    let mut bogus = ftyp(*b"avif");
    bogus.extend_from_slice(&u32::MAX.to_be_bytes());
    bogus.extend_from_slice(b"mdat");
    assert!(AvifParser::from_bytes(&bogus).is_err());
}

#[test]
fn bad_major_brand_is_construction_error() {
    let bytes = still_file(0, false);
    let mut heic = bytes.clone();
    heic[8..12].copy_from_slice(b"heic");
    // Remove the avif compatible brand too: only a major brand swap is now
    // accepted when an AVIF compatible brand remains.
    heic[16..20].copy_from_slice(b"heic");
    assert!(AvifParser::from_bytes(&heic).is_err());
}

#[test]
fn oversized_megapixels_is_construction_error() -> Result<()> {
    let bytes = still_file(0, false);
    let mut big = bytes.clone();
    // ispe width 16 -> 2000 (0x000007D0) at its first occurrence in ipco.
    let needle = [0_u8, 0, 0, 16, 0, 0, 0, 12];
    let at = big
        .windows(needle.len())
        .position(|window| window == needle)
        .ok_or_else(|| Error::invalid("ispe needle not found"))?;
    big[at..at + 4].copy_from_slice(&2000_u32.to_be_bytes());
    big[at + 4..at + 8].copy_from_slice(&2000_u32.to_be_bytes());
    let strict = DecodeConfig::default().with_total_megapixels_limit(1);
    assert!(AvifParser::from_bytes_with_config(&big, &strict).is_err());
    Ok(())
}

#[test]
fn huge_stsz_count_fails_without_allocating() -> Result<()> {
    let mut bytes = animated_file(true);
    // Patch the first stsz sample_count (variable table) to u32::MAX:
    // size(4) "stsz"(4) version/flags(4) sample_size(4) count(4).
    let at = bytes
        .windows(4)
        .position(|window| window == b"stsz")
        .ok_or_else(|| Error::invalid("stsz header not found"))?;
    bytes[at + 12..at + 16].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(AvifParser::from_bytes(&bytes).is_err());
    Ok(())
}

#[test]
fn extent_out_of_bounds_fails_on_data_access() -> Result<()> {
    let bytes = still_file(0, false);
    let mut broken = bytes.clone();
    // COLOR_DATA absolute offset field in iloc v0: search its value.
    let header = ftyp(*b"avif");
    let meta_probe_len = still_file(0, false).len() - header.len() - (COLOR_DATA.len() + 8);
    let mdat_start = u32::try_from(header.len() + meta_probe_len + 8).unwrap_or(0);
    let needle = mdat_start.to_be_bytes();
    let at = broken
        .windows(4)
        .position(|window| window == needle.as_slice())
        .ok_or_else(|| Error::invalid("iloc offset not found"))?;
    broken[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    let parser = AvifParser::from_bytes(&broken)?;
    assert!(parser.primary_data().is_err());
    Ok(())
}

#[test]
fn reader_roundtrip_still_dims() -> Result<()> {
    let bytes = still_file(0, false);
    let mut cursor = std::io::Cursor::new(bytes.clone());
    let parser = AvifParser::from_reader_with_config(&mut cursor, &DecodeConfig::default())?;
    let meta = parser.primary_metadata()?;
    assert_eq!(meta.max_frame_width.get(), 16);
    Ok(())
}

/// `iloc` version 2: item count and item ids are 32-bit per spec.
fn iloc_v2(method: u16, items: &[(u32, u64, u64)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(0x44);
    body.push(0x00);
    body.extend_from_slice(&u32::try_from(items.len()).unwrap_or(u32::MAX).to_be_bytes());
    for (id, offset, len) in items {
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&method.to_be_bytes());
        body.extend_from_slice(&0_u16.to_be_bytes());
        body.extend_from_slice(&1_u16.to_be_bytes());
        body.extend_from_slice(&u32::try_from(*offset).unwrap_or(u32::MAX).to_be_bytes());
        body.extend_from_slice(&u32::try_from(*len).unwrap_or(u32::MAX).to_be_bytes());
    }
    full(*b"iloc", 2, 0, &body)
}

fn iloc_v2_still_file() -> Vec<u8> {
    let header = ftyp(*b"avif");
    let probe_iloc = iloc_v2(
        0,
        &[(1, 0, u64::try_from(COLOR_DATA.len()).unwrap_or(u64::MAX))],
    );
    let probe_meta = meta_still(&probe_iloc, false, *b"av01", &[], &[1, 2, 3, 4, 5, 6]);
    let mdat_start = u64::try_from(header.len() + probe_meta.len() + 8).unwrap_or(u64::MAX);
    let iloc = iloc_v2(
        0,
        &[(
            1,
            mdat_start,
            u64::try_from(COLOR_DATA.len()).unwrap_or(u64::MAX),
        )],
    );
    let meta = meta_still(&iloc, false, *b"av01", &[], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(meta.len(), probe_meta.len());
    let mut out = header;
    out.extend_from_slice(&meta);
    out.extend_from_slice(&bx(*b"mdat", COLOR_DATA));
    out
}

#[test]
fn iloc_v2_primary_data_resolves() -> Result<()> {
    let bytes = iloc_v2_still_file();
    let parser = AvifParser::from_bytes(&bytes)?;
    assert_eq!(parser.primary_data()?, COLOR_DATA);
    Ok(())
}

/// Minimal meta (pitm/iinf/iprp) plus caller-supplied extra children.
fn meta_minimal(iloc: &[u8], extra: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    let mut pitm = Vec::new();
    pitm.extend_from_slice(&1_u16.to_be_bytes());
    body.extend_from_slice(&full(*b"pitm", 0, 0, &pitm));
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&1_u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe_u16(1, *b"av01", false));
    body.extend_from_slice(&full(*b"iinf", 0, 0, &iinf_body));
    let mut ipco = Vec::new();
    let mut ispe_body = Vec::new();
    ispe_body.extend_from_slice(&16_u32.to_be_bytes());
    ispe_body.extend_from_slice(&12_u32.to_be_bytes());
    ipco.extend_from_slice(&full(*b"ispe", 0, 0, &ispe_body));
    let mut ipma_body = Vec::new();
    ipma_body.extend_from_slice(&1_u32.to_be_bytes());
    ipma_body.extend_from_slice(&1_u16.to_be_bytes());
    ipma_body.push(1);
    ipma_body.push(1);
    let mut iprp = Vec::new();
    iprp.extend_from_slice(&bx(*b"ipco", &ipco));
    iprp.extend_from_slice(&full(*b"ipma", 0, 0, &ipma_body));
    body.extend_from_slice(&bx(*b"iprp", &iprp));
    body.extend_from_slice(extra);
    body.extend_from_slice(iloc);
    full(*b"meta", 0, 0, &body)
}

#[test]
fn construction_method1_idat_inside_meta_resolves() -> Result<()> {
    // HEIF-standard placement: the idat payload lives INSIDE meta and the
    // primary extent is idat-relative (construction method 1, offset 0).
    let iloc = iloc_v1(
        1,
        &[(1, 0, u64::try_from(COLOR_DATA.len()).unwrap_or(u64::MAX))],
    );
    let meta = meta_minimal(&iloc, &bx(*b"idat", COLOR_DATA));
    let mut bytes = ftyp(*b"avif");
    bytes.extend_from_slice(&meta);
    let parser = AvifParser::from_bytes(&bytes)?;
    assert_eq!(parser.primary_data()?, COLOR_DATA);
    Ok(())
}

fn stsz_variable(sizes: &[u32]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0_u32.to_be_bytes());
    body.extend_from_slice(&u32::try_from(sizes.len()).unwrap_or(u32::MAX).to_be_bytes());
    for size in sizes {
        body.extend_from_slice(&size.to_be_bytes());
    }
    full(*b"stsz", 0, 0, &body)
}

fn stsz_constant(sample_size: u32, count: u32) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&sample_size.to_be_bytes());
    body.extend_from_slice(&count.to_be_bytes());
    full(*b"stsz", 0, 0, &body)
}

fn stz2_box(field_size: u8, sizes: &[u32]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&[0_u8, 0, 0, field_size]);
    body.extend_from_slice(&u32::try_from(sizes.len()).unwrap_or(u32::MAX).to_be_bytes());
    match field_size {
        4 => {
            for pair in sizes.chunks(2) {
                let hi = u8::try_from(pair[0] & 0x0F).unwrap_or(u8::MAX);
                let lo = if pair.len() > 1 {
                    u8::try_from(pair[1] & 0x0F).unwrap_or(u8::MAX)
                } else {
                    0
                };
                body.push((hi << 4) | lo);
            }
        }
        8 => {
            for size in sizes {
                body.push(u8::try_from(*size).unwrap_or(u8::MAX));
            }
        }
        _ => {
            for size in sizes {
                body.extend_from_slice(&u16::try_from(*size).unwrap_or(u16::MAX).to_be_bytes());
            }
        }
    }
    full(*b"stz2", 0, 0, &body)
}

fn stbl_custom(sizes_box: &[u8], samples_per_chunk: u32, chunk_offset: u64) -> Vec<u8> {
    let mut stbl = Vec::new();
    let mut entry = Vec::new();
    entry.extend_from_slice(&[0_u8; 78]);
    entry.extend_from_slice(&bx(*b"av1C", &av1c(0, 7, 0, false, false, false)));
    let mut entry_body = Vec::new();
    entry_body.extend_from_slice(&1_u32.to_be_bytes());
    entry_body.extend_from_slice(&bx(*b"av01", &entry));
    stbl.extend_from_slice(&full(*b"stsd", 0, 0, &entry_body));
    let mut timing_body = Vec::new();
    timing_body.extend_from_slice(&3_u32.to_be_bytes());
    for _ in 0..3 {
        timing_body.extend_from_slice(&1_u32.to_be_bytes());
        timing_body.extend_from_slice(&100_u32.to_be_bytes());
    }
    stbl.extend_from_slice(&full(*b"stts", 0, 0, &timing_body));
    stbl.extend_from_slice(sizes_box);
    let mut runs_body = Vec::new();
    runs_body.extend_from_slice(&1_u32.to_be_bytes());
    runs_body.extend_from_slice(&1_u32.to_be_bytes());
    runs_body.extend_from_slice(&samples_per_chunk.to_be_bytes());
    runs_body.extend_from_slice(&1_u32.to_be_bytes());
    stbl.extend_from_slice(&full(*b"stsc", 0, 0, &runs_body));
    let mut offsets_body = Vec::new();
    offsets_body.extend_from_slice(&1_u32.to_be_bytes());
    offsets_body.extend_from_slice(
        &u32::try_from(chunk_offset)
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    stbl.extend_from_slice(&full(*b"stco", 0, 0, &offsets_body));
    bx(*b"stbl", &stbl)
}

/// Single-track avis whose one chunk starts at the mdat payload.
fn single_track_avis(sizes_box: &[u8], samples_per_chunk: u32, payload: &[u8]) -> Vec<u8> {
    let header = ftyp(*b"avis");
    let build = |chunk_offset: u64| {
        let stbl = stbl_custom(sizes_box, samples_per_chunk, chunk_offset);
        bx(*b"moov", &trak(1, *b"pict", 7, None, &stbl, false))
    };
    let probe = build(0);
    let mdat_start = u64::try_from(header.len() + probe.len() + 8).unwrap_or(u64::MAX);
    let moov = build(mdat_start);
    assert_eq!(moov.len(), probe.len());
    let mut out = header;
    out.extend_from_slice(&moov);
    out.extend_from_slice(&bx(*b"mdat", payload));
    out
}

fn frame_payload() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(FRAME0);
    payload.extend_from_slice(FRAME1);
    payload.extend_from_slice(FRAME2);
    payload
}

fn frame_sizes() -> Vec<u32> {
    [FRAME0, FRAME1, FRAME2]
        .iter()
        .map(|frame| u32::try_from(frame.len()).unwrap_or(u32::MAX))
        .collect()
}

#[test]
fn stz2_field_size_16_frames() -> Result<()> {
    let bytes = single_track_avis(&stz2_box(16, &frame_sizes()), 3, &frame_payload());
    let parser = AvifParser::from_bytes(&bytes)?;
    let frames: Vec<_> = parser.frames().collect::<Result<Vec<_>>>()?;
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].data, FRAME0);
    assert_eq!(frames[1].data, FRAME1);
    assert_eq!(frames[2].data, FRAME2);
    Ok(())
}

#[test]
fn constant_stsz_huge_count_small_peak_is_err() -> Result<()> {
    // 16,777,216 constant-size samples expand to a 64 MiB table; a 1 MiB
    // peak must reject it instead of allocating (and lying about frames).
    let bytes = single_track_avis(&stsz_constant(4, 16_777_216), 3, &frame_payload());
    let config = DecodeConfig::default().with_peak_memory_limit(1 << 20);
    let parser = AvifParser::from_bytes_with_config(&bytes, &config)?;
    assert!(matches!(parser.frames().next(), Some(Err(_))));
    assert!(parser.animation_info().is_none());
    Ok(())
}

#[test]
fn stz2_expansion_is_charged_against_peak() -> Result<()> {
    // 1024 16-bit samples expand to a 4 KiB table; a 2 KiB peak must reject
    // the expansion even though the packed payload itself is small.
    let bytes = single_track_avis(&stz2_box(16, &[0_u32; 1024]), 1024, &frame_payload());
    let config = DecodeConfig::default().with_peak_memory_limit(3000);
    let parser = AvifParser::from_bytes_with_config(&bytes, &config)?;
    let first = parser.frames().next();
    assert!(matches!(&first, Some(Err(error)) if error.to_string().contains("peak")));
    Ok(())
}

#[test]
fn combined_live_allocations_are_charged_cumulatively() -> Result<()> {
    // Twenty iloc entries: each table fits a 1000-byte peak on its own, but
    // the source bytes + item vector + lookup indexes do not.
    let items: Vec<(u16, u64, u64)> = (1..=20).map(|id| (id, 0, 0)).collect();
    let meta = meta_minimal(&iloc_v0(&items), &[]);
    let mut bytes = ftyp(*b"avif");
    bytes.extend_from_slice(&meta);
    let tight = DecodeConfig::default().with_peak_memory_limit(1000);
    let parser = AvifParser::from_bytes_with_config(&bytes, &tight)?;
    let error = parser
        .has_alpha_item()
        .err()
        .ok_or_else(|| Error::invalid("expected a peak-memory error"))?;
    assert!(error.to_string().contains("peak memory limit"));
    let roomy = DecodeConfig::default().with_peak_memory_limit(64 * 1024);
    let parser = AvifParser::from_bytes_with_config(&bytes, &roomy)?;
    assert!(!parser.has_alpha_item()?);
    Ok(())
}

#[test]
fn frame_buffers_are_charged_against_peak() -> Result<()> {
    // The sample-size and duration tables fit a 20 KiB peak, but the range
    // and frame vectors for 1000 samples (16 + 40 bytes each) do not.
    let sizes = vec![0_u32; 1000];
    let bytes = single_track_avis(&stsz_variable(&sizes), 1000, &frame_payload());
    let config = DecodeConfig::default().with_peak_memory_limit(20_000);
    let parser = AvifParser::from_bytes_with_config(&bytes, &config)?;
    let first = parser.frames().next();
    assert!(matches!(&first, Some(Err(error)) if error.to_string().contains("peak")));
    Ok(())
}

#[test]
fn chunk_map_not_covering_sample_count_is_err() -> Result<()> {
    // One chunk carrying a single sample cannot cover a 3-entry size
    // table: frames() must Err rather than report a short frame list.
    let bytes = single_track_avis(&stsz_variable(&frame_sizes()), 1, &frame_payload());
    let parser = AvifParser::from_bytes(&bytes)?;
    assert!(matches!(parser.frames().next(), Some(Err(_))));
    Ok(())
}
