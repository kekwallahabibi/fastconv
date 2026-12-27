use std::fmt;

/// Color metadata written to the HEIF `colr` (`nclx`) box to match the HEVC VUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeicColorInfo {
    pub colour_primaries: u16,
    pub transfer_characteristics: u16,
    pub matrix_coefficients: u16,
    pub full_range: bool,
}

impl HeicColorInfo {
    /// BT.709 primaries (1), sRGB transfer (13), SMPTE 170M / BT.601 matrix (6), limited range.
    ///
    /// Matches NVENC's internal ABGR-to-YUV BT.601 limited-range color conversion.
    pub const BT601_LIMITED: Self = Self {
        colour_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 6,
        full_range: false,
    };
}

/// Errors returned while parsing an HEVC Annex-B bitstream or assembling a HEIC container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeicMuxError {
    InvalidNal(&'static str),
    MissingNal(&'static str),
    InvalidSps(&'static str),
    SizeOverflow(&'static str),
}

impl fmt::Display for HeicMuxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidNal(reason) => write!(f, "invalid HEVC NAL unit: {reason}"),
            Self::MissingNal(kind) => write!(f, "HEVC bitstream is missing required {kind} NAL"),
            Self::InvalidSps(reason) => write!(f, "invalid HEVC SPS header: {reason}"),
            Self::SizeOverflow(field) => write!(f, "HEIC container size overflow in {field}"),
        }
    }
}

impl std::error::Error for HeicMuxError {}

const NAL_VPS: u8 = 32;
const NAL_SPS: u8 = 33;
const NAL_PPS: u8 = 34;
const NAL_AUD: u8 = 35;

/// Wraps a single HEVC intra frame (Annex-B bitstream containing VPS, SPS, PPS, and IDR NALs)
/// into an ISO/IEC 23008-12 HEIC (`heic`/`mif1`/`miaf`) still-image container.
///
/// # Errors
///
/// Returns [`HeicMuxError`] if any NAL header is truncated, required HEVC parameter sets or VCL
/// slice NALs are missing, the SPS header cannot be parsed for `hvcC`, or payload sizes exceed
/// ISO BMFF limits.
pub fn mux_annex_b_hevc_to_heic(
    annex_b: &[u8],
    width: u32,
    height: u32,
    color: HeicColorInfo,
) -> Result<Vec<u8>, HeicMuxError> {
    let mut vps_nals: Vec<&[u8]> = Vec::new();
    let mut sps_nals: Vec<&[u8]> = Vec::new();
    let mut pps_nals: Vec<&[u8]> = Vec::new();
    let mut picture_nals: Vec<&[u8]> = Vec::new();
    let mut has_vcl = false;

    for nal in fc_h265::nal::annex_b_nalus(annex_b) {
        let (Some(&hdr0), true) = (nal.first(), nal.len() >= 2) else {
            return Err(HeicMuxError::InvalidNal(
                "HEVC NAL shorter than 2-byte header",
            ));
        };
        let nal_type = (hdr0 >> 1) & 0x3F;
        match nal_type {
            NAL_VPS => vps_nals.push(nal),
            NAL_SPS => sps_nals.push(nal),
            NAL_PPS => pps_nals.push(nal),
            NAL_AUD => {}
            other => {
                if other <= 31 {
                    has_vcl = true;
                }
                picture_nals.push(nal);
            }
        }
    }

    if vps_nals.is_empty() {
        return Err(HeicMuxError::MissingNal("VPS"));
    }
    let Some(first_sps) = sps_nals.first().copied() else {
        return Err(HeicMuxError::MissingNal("SPS"));
    };
    if pps_nals.is_empty() {
        return Err(HeicMuxError::MissingNal("PPS"));
    }
    if !has_vcl {
        return Err(HeicMuxError::MissingNal("VCL/IDR"));
    }

    let sps_header = parse_heic_sps_header(first_sps)?;
    let hvcc_payload =
        fc_h265::hvcc::build_hvcc_config(&sps_header, &vps_nals, &sps_nals, &pps_nals)
            .map_err(heic_hvcc_error)?;

    // Each picture NAL is prefixed by its 4-byte length inside `mdat`. Computing
    // the length first lets us size the final container once and stream NALs
    // straight into it instead of assembling (and copying) an intermediate mdat.
    let mdat_len = heic_mdat_len(&picture_nals)?;
    let mdat_len_u32 =
        u32::try_from(mdat_len).map_err(|_| HeicMuxError::SizeOverflow("mdat payload"))?;

    let ftyp = build_ftyp_box()?;
    let hdlr = build_hdlr_box()?;
    let pitm = build_pitm_box()?;
    let iinf = build_iinf_box()?;
    let iprp = build_iprp_box(&hvcc_payload, width, height, color)?;
    let placeholder_iloc = build_iloc_box(0, mdat_len_u32)?;

    // `iloc` uses a fixed 4-byte `base_offset`, so `meta` size is invariant to the offset value.
    let meta_children_len = hdlr
        .len()
        .checked_add(pitm.len())
        .and_then(|n| n.checked_add(placeholder_iloc.len()))
        .and_then(|n| n.checked_add(iinf.len()))
        .and_then(|n| n.checked_add(iprp.len()))
        .ok_or(HeicMuxError::SizeOverflow("meta box"))?;
    // FullBox header (size + fourcc + version/flags) adds 12 bytes.
    let meta_size = meta_children_len
        .checked_add(12)
        .ok_or(HeicMuxError::SizeOverflow("meta box"))?;

    let mdat_payload_offset = ftyp
        .len()
        .checked_add(meta_size)
        .and_then(|n| n.checked_add(8))
        .ok_or(HeicMuxError::SizeOverflow("mdat offset"))?;
    let mdat_offset_u32 = u32::try_from(mdat_payload_offset)
        .map_err(|_| HeicMuxError::SizeOverflow("iloc offset"))?;
    let iloc = build_iloc_box(mdat_offset_u32, mdat_len_u32)?;

    let total_len = ftyp
        .len()
        .checked_add(meta_size)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(mdat_len))
        .ok_or(HeicMuxError::SizeOverflow("HEIC container"))?;
    let meta_size_u32 =
        u32::try_from(meta_size).map_err(|_| HeicMuxError::SizeOverflow("box size"))?;
    let mdat_size_u32 = mdat_len_u32
        .checked_add(8)
        .ok_or(HeicMuxError::SizeOverflow("box size"))?;

    let mut output = Vec::with_capacity(total_len);
    output.extend_from_slice(&ftyp);
    // FullBox `meta` header: size, fourcc, version 0, flags 0.
    output.extend_from_slice(&meta_size_u32.to_be_bytes());
    output.extend_from_slice(b"meta");
    output.extend_from_slice(&0_u32.to_be_bytes());
    output.extend_from_slice(&hdlr);
    output.extend_from_slice(&pitm);
    output.extend_from_slice(&iloc);
    output.extend_from_slice(&iinf);
    output.extend_from_slice(&iprp);
    output.extend_from_slice(&mdat_size_u32.to_be_bytes());
    output.extend_from_slice(b"mdat");
    for nal in &picture_nals {
        let len_u32 =
            u32::try_from(nal.len()).map_err(|_| HeicMuxError::SizeOverflow("mdat NAL length"))?;
        output.extend_from_slice(&len_u32.to_be_bytes());
        output.extend_from_slice(nal);
    }
    debug_assert_eq!(output.len(), total_len);
    Ok(output)
}

/// Parses the SPS header `fc-h265` must supply for `hvcC` generation and
/// applies the HEIF-side range checks (chroma <= 3, 8..=15-bit depths).
fn parse_heic_sps_header(sps_nal: &[u8]) -> Result<fc_h265::ps::SpsHeader, HeicMuxError> {
    let rbsp = fc_h265::nal::rbsp_from_nal(sps_nal)
        .map_err(|err| HeicMuxError::InvalidSps(err.reason()))?;
    let header = fc_h265::ps::parse_sps_header(&rbsp)
        .map_err(|err| HeicMuxError::InvalidSps(err.reason()))?;
    if header.chroma_format_idc > 3 {
        return Err(HeicMuxError::InvalidSps("chroma_format_idc out of 0..=3"));
    }
    if header.bit_depth_luma_minus8 > 7 || header.bit_depth_chroma_minus8 > 7 {
        return Err(HeicMuxError::InvalidSps("bit depth out of 8..=15 range"));
    }
    Ok(header)
}

/// Payload size of the `mdat` box for length-prefixed picture NALs
/// (box header excluded — callers add it where the box size is needed).
fn heic_mdat_len(picture_nals: &[&[u8]]) -> Result<usize, HeicMuxError> {
    picture_nals
        .iter()
        .try_fold(0_usize, |acc, nal| {
            acc.checked_add(4)
                .and_then(|total| total.checked_add(nal.len()))
        })
        .ok_or(HeicMuxError::SizeOverflow("mdat payload"))
}

/// Maps `fc-h265` `hvcC` generation failures onto the mux error enum:
/// size overflows stay size errors, everything else is an invalid SPS.
fn heic_hvcc_error(err: fc_h265::Error) -> HeicMuxError {
    match err {
        fc_h265::Error::Overflow(reason) => HeicMuxError::SizeOverflow(reason),
        other => HeicMuxError::InvalidSps(other.reason()),
    }
}

fn build_ftyp_box() -> Result<Vec<u8>, HeicMuxError> {
    let mut payload = Vec::with_capacity(20);
    payload.extend_from_slice(b"heic");
    payload.extend_from_slice(&0_u32.to_be_bytes());
    payload.extend_from_slice(b"mif1");
    payload.extend_from_slice(b"heic");
    payload.extend_from_slice(b"miaf");
    wrap_box(*b"ftyp", &payload)
}

fn build_hdlr_box() -> Result<Vec<u8>, HeicMuxError> {
    let mut payload = Vec::with_capacity(21);
    payload.extend_from_slice(&0_u32.to_be_bytes());
    payload.extend_from_slice(b"pict");
    payload.extend_from_slice(&[0_u8; 12]);
    payload.push(0);
    wrap_full_box(*b"hdlr", 0, 0, &payload)
}

fn build_pitm_box() -> Result<Vec<u8>, HeicMuxError> {
    wrap_full_box(*b"pitm", 0, 0, &1_u16.to_be_bytes())
}

fn build_iloc_box(base_offset: u32, extent_length: u32) -> Result<Vec<u8>, HeicMuxError> {
    let mut payload = Vec::with_capacity(22);
    // offset_size=4, length_size=4
    payload.push(0x44);
    // base_offset_size=4, reserved=0
    payload.push(0x40);
    // item_count = 1
    payload.extend_from_slice(&1_u16.to_be_bytes());
    // item_ID = 1, data_reference_index = 0
    payload.extend_from_slice(&1_u16.to_be_bytes());
    payload.extend_from_slice(&0_u16.to_be_bytes());
    // base_offset = offset of mdat payload
    payload.extend_from_slice(&base_offset.to_be_bytes());
    // extent_count = 1, extent_offset = 0, extent_length
    payload.extend_from_slice(&1_u16.to_be_bytes());
    payload.extend_from_slice(&0_u32.to_be_bytes());
    payload.extend_from_slice(&extent_length.to_be_bytes());
    wrap_full_box(*b"iloc", 0, 0, &payload)
}

fn build_iinf_box() -> Result<Vec<u8>, HeicMuxError> {
    let mut infe_payload = Vec::with_capacity(9);
    infe_payload.extend_from_slice(&1_u16.to_be_bytes());
    infe_payload.extend_from_slice(&0_u16.to_be_bytes());
    infe_payload.extend_from_slice(b"hvc1");
    infe_payload.push(0);
    let infe = wrap_full_box(*b"infe", 2, 0, &infe_payload)?;

    let mut iinf_payload = Vec::with_capacity(2 + infe.len());
    iinf_payload.extend_from_slice(&1_u16.to_be_bytes());
    iinf_payload.extend_from_slice(&infe);
    wrap_full_box(*b"iinf", 0, 0, &iinf_payload)
}

fn build_iprp_box(
    hvcc_payload: &[u8],
    width: u32,
    height: u32,
    color: HeicColorInfo,
) -> Result<Vec<u8>, HeicMuxError> {
    let hvcc = wrap_box(*b"hvcC", hvcc_payload)?;

    let mut ispe_payload = Vec::with_capacity(8);
    ispe_payload.extend_from_slice(&width.to_be_bytes());
    ispe_payload.extend_from_slice(&height.to_be_bytes());
    let ispe = wrap_full_box(*b"ispe", 0, 0, &ispe_payload)?;

    let pixi = wrap_full_box(*b"pixi", 0, 0, &[3, 8, 8, 8])?;

    let mut colr_payload = Vec::with_capacity(11);
    colr_payload.extend_from_slice(b"nclx");
    colr_payload.extend_from_slice(&color.colour_primaries.to_be_bytes());
    colr_payload.extend_from_slice(&color.transfer_characteristics.to_be_bytes());
    colr_payload.extend_from_slice(&color.matrix_coefficients.to_be_bytes());
    colr_payload.push(if color.full_range { 0x80 } else { 0x00 });
    let color_box = wrap_box(*b"colr", &colr_payload)?;

    let mut ipco_payload =
        Vec::with_capacity(hvcc.len() + ispe.len() + pixi.len() + color_box.len());
    ipco_payload.extend_from_slice(&hvcc);
    ipco_payload.extend_from_slice(&ispe);
    ipco_payload.extend_from_slice(&pixi);
    ipco_payload.extend_from_slice(&color_box);
    let ipco = wrap_box(*b"ipco", &ipco_payload)?;

    // Property indices are 1-based in ipco order: 1=hvcC (essential), 2=ispe, 3=pixi, 4=colr.
    let mut ipma_payload = Vec::with_capacity(11);
    ipma_payload.extend_from_slice(&1_u32.to_be_bytes());
    ipma_payload.extend_from_slice(&1_u16.to_be_bytes());
    ipma_payload.push(4);
    ipma_payload.extend_from_slice(&[0x81, 0x02, 0x03, 0x04]);
    let ipma = wrap_full_box(*b"ipma", 0, 0, &ipma_payload)?;

    let mut iprp_payload = Vec::with_capacity(ipco.len() + ipma.len());
    iprp_payload.extend_from_slice(&ipco);
    iprp_payload.extend_from_slice(&ipma);
    wrap_box(*b"iprp", &iprp_payload)
}

fn wrap_box(fourcc: [u8; 4], payload: &[u8]) -> Result<Vec<u8>, HeicMuxError> {
    let total_len = payload
        .len()
        .checked_add(8)
        .ok_or(HeicMuxError::SizeOverflow("ISO BMFF box"))?;
    let size_u32 = u32::try_from(total_len).map_err(|_| HeicMuxError::SizeOverflow("box size"))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&size_u32.to_be_bytes());
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(payload);
    Ok(out)
}

fn wrap_full_box(
    fourcc: [u8; 4],
    version: u8,
    flags: u32,
    payload: &[u8],
) -> Result<Vec<u8>, HeicMuxError> {
    let total_len = payload
        .len()
        .checked_add(12)
        .ok_or(HeicMuxError::SizeOverflow("ISO BMFF FullBox"))?;
    let size_u32 =
        u32::try_from(total_len).map_err(|_| HeicMuxError::SizeOverflow("FullBox size"))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&size_u32.to_be_bytes());
    out.extend_from_slice(&fourcc);
    let version_flags = (u32::from(version) << 24) | (flags & 0x00FF_FFFF);
    out.extend_from_slice(&version_flags.to_be_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::{HeicColorInfo, HeicMuxError, mux_annex_b_hevc_to_heic};

    // Minimal valid HEVC Main Profile 8-bit 4:2:0 Annex-B stream (VPS + SPS + PPS + IDR stub).
    fn sample_hevc_annex_b() -> Vec<u8> {
        let mut bs = Vec::new();
        // VPS (type 32 -> 0x40 0x01)
        bs.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x3c, 0x97, 0x02, 0x40,
        ]);
        // SPS (type 33 -> 0x42 0x01): Main profile (1), level 60, chroma=1 (4:2:0), 8-bit, 256x256
        // RBSP bits after profile_tier_level (12 bytes):
        // sps_id=0 (1), chroma_format_idc=1 (010), pic_w=256 (00000000100000001),
        // pic_h=256 (00000000100000001), conf_win=0 (0), bit_depth_luma=0 (1), bit_depth_chroma=0 (1)
        bs.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90,
            0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x3c, 0xa0, 0x08, 0x08, 0x04, 0x05, 0x80,
        ]);
        // PPS (type 34 -> 0x44 0x01)
        bs.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xc0, 0xf7, 0xc0, 0xcc, 0x90,
        ]);
        // IDR_W_RADL (type 19 -> 0x26 0x01)
        bs.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xaf, 0x04, 0xf2, 0x0d]);
        bs
    }

    #[test]
    fn muxes_valid_hevc_annex_b_into_well_formed_heic_boxes() -> Result<(), HeicMuxError> {
        let annex_b = sample_hevc_annex_b();
        assert_eq!(fc_h265::nal::annex_b_nalus(&annex_b).len(), 4);

        let heic = mux_annex_b_hevc_to_heic(&annex_b, 256, 256, HeicColorInfo::BT601_LIMITED)?;
        assert_eq!(heic.get(4..8), Some(b"ftyp".as_slice()));
        assert_eq!(heic.get(8..12), Some(b"heic".as_slice()));

        // Walk top-level ISO BMFF boxes: ftyp, meta, mdat.
        let mut pos = 0_usize;
        let mut top_boxes = Vec::new();
        while pos + 8 <= heic.len() {
            let sz = u32::from_be_bytes([heic[pos], heic[pos + 1], heic[pos + 2], heic[pos + 3]])
                as usize;
            let fourcc = &heic[pos + 4..pos + 8];
            top_boxes.push((fourcc, pos, sz));
            pos += sz;
        }
        assert_eq!(pos, heic.len());
        assert_eq!(top_boxes.len(), 3);
        assert_eq!(top_boxes[0].0, b"ftyp");
        assert_eq!(top_boxes[1].0, b"meta");
        assert_eq!(top_boxes[2].0, b"mdat");

        // Verify mdat contains the 4-byte length-prefixed IDR NAL (6 bytes + 4-byte prefix = 10 bytes).
        let mdat_payload = &heic[top_boxes[2].1 + 8..];
        assert_eq!(mdat_payload.len(), 10);
        assert_eq!(&mdat_payload[..4], &6_u32.to_be_bytes());
        assert_eq!(&mdat_payload[4..6], &[0x26, 0x01]);
        Ok(())
    }

    #[test]
    fn rejects_incomplete_annex_b_bitstreams() {
        let empty = mux_annex_b_hevc_to_heic(&[], 64, 64, HeicColorInfo::BT601_LIMITED);
        assert_eq!(empty, Err(HeicMuxError::MissingNal("VPS")));

        let only_vps = [0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c];
        assert_eq!(
            mux_annex_b_hevc_to_heic(&only_vps, 64, 64, HeicColorInfo::BT601_LIMITED),
            Err(HeicMuxError::MissingNal("SPS"))
        );

        let truncated_nal = [0x00, 0x00, 0x00, 0x01, 0x40];
        assert!(matches!(
            mux_annex_b_hevc_to_heic(&truncated_nal, 64, 64, HeicColorInfo::BT601_LIMITED),
            Err(HeicMuxError::InvalidNal(_))
        ));
    }
}
