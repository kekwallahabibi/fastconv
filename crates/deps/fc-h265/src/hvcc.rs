//! `hvcC` configuration-record parsing and generation plus Annex-B sample
//! conversion (ISO/IEC 14496-15 §8.3.3).
//!
//! Two generation flavours exist on purpose, matching the two producers the
//! pipeline has always had:
//!
//! * [`extract_hvcc_from_annex_b`] copies the first SPS's raw
//!   `profile_tier_level` bytes and writes the fixed header fields
//!   (chroma/bit-depth/temporal-layers zeroed, arrays without the
//!   completeness bit). It never requires a fully valid SPS.
//! * [`build_hvcc_config`] writes the real header fields taken from a parsed
//!   [`crate::ps::SpsHeader`] and sets the array-completeness bit — the
//!   flavour HEIF muxing needs.

use crate::nal::{annex_b_nalus, copy_nal, hevc_nalu_type, length_prefixed_nalus, push_annex_b};
use crate::ps::SpsHeader;
use crate::{Error, Result};

fn be_u16(bytes: &[u8]) -> Option<u16> {
    Some(u16::from_be_bytes(bytes.get(..2)?.try_into().ok()?))
}

/// Parses an `hvcC` record: returns the sample length-field size and the
/// VPS/SPS/PPS parameter-set NAL units (types 32..=34) it carries.
///
/// # Errors
///
/// Returns [`Error::Truncated`] on a short record, [`Error::Overflow`] on
/// checked-offset overflow, and [`Error::Allocation`] when a copied
/// parameter set cannot be reserved.
pub fn hvcc_param_sets(hvcc: &[u8]) -> Result<(usize, Vec<Vec<u8>>)> {
    // configurationVersion shall be 1 (ISO/IEC 14496-15 §8.3.3.1.2).
    if hvcc.first() != Some(&1) {
        return Err(Error::Invalid("hvcC configurationVersion"));
    }
    let length_size = usize::from(
        *hvcc
            .get(21)
            .ok_or(Error::Truncated("truncated hvcC header"))?
            & 3,
    )
    .checked_add(1)
    .ok_or(Error::Overflow("hvcC length size overflow"))?;
    let arrays = usize::from(
        *hvcc
            .get(22)
            .ok_or(Error::Truncated("truncated hvcC array count"))?,
    );
    let mut idx = 23_usize;
    let mut sets: Vec<Vec<u8>> = Vec::new();
    for _ in 0..arrays {
        let kind = *hvcc
            .get(idx)
            .ok_or(Error::Truncated("truncated hvcC array header"))?
            & 0x3F;
        let count = usize::from(
            be_u16(
                hvcc.get(idx + 1..)
                    .ok_or(Error::Truncated("truncated hvcC array count"))?,
            )
            .ok_or(Error::Truncated("truncated hvcC array count"))?,
        );
        idx = idx
            .checked_add(3)
            .ok_or(Error::Overflow("hvcC offset overflow"))?;
        for _ in 0..count {
            let len = usize::from(
                be_u16(
                    hvcc.get(idx..)
                        .ok_or(Error::Truncated("truncated hvcC NALU length"))?,
                )
                .ok_or(Error::Truncated("truncated hvcC NALU length"))?,
            );
            idx = idx
                .checked_add(2)
                .ok_or(Error::Overflow("hvcC offset overflow"))?;
            let end = idx
                .checked_add(len)
                .ok_or(Error::Overflow("hvcC NALU overflow"))?;
            let nal = hvcc
                .get(idx..end)
                .ok_or(Error::Truncated("truncated hvcC NALU"))?;
            if matches!(kind, 32..=34) && nal.len() >= 2 {
                // Fallible reserve per real entry. Shorter legacy entries
                // are skipped, not pushed: they cannot amplify memory, and
                // usable parameter sets in the same record stay available
                // (the writers reject short NALs, so new records never
                // contain them).
                sets.try_reserve(1)
                    .map_err(|_| Error::Allocation("hvcC parameter sets"))?;
                sets.push(copy_nal(nal)?);
            }
            idx = end;
        }
    }
    Ok((length_size, sets))
}

/// Converts an `hvcC` sample to Annex-B. With `prepend_param_sets`, missing
/// VPS/SPS/PPS units from the configuration record are emitted first.
///
/// # Errors
///
/// Propagates the [`hvcc_param_sets`] and sample-splitting errors.
pub fn hvcc_to_annex_b(
    hvcc_config: &[u8],
    hvcc_sample: &[u8],
    prepend_param_sets: bool,
) -> Result<Vec<u8>> {
    let (length_size, params) = hvcc_param_sets(hvcc_config)?;
    let sample_nalus = length_prefixed_nalus(hvcc_sample, length_size)?;
    // Present parameter-set types as a bitmask: O(1) lookup, no allocation,
    // no O(params x sample) scan on crafted records.
    let mut present_mask: u64 = 0;
    if prepend_param_sets {
        for nalu in &sample_nalus {
            if let Some(kind) = hevc_nalu_type(nalu) {
                present_mask |= 1_u64 << kind;
            }
        }
    }
    // Exact checked output size: emitted params plus every sample NAL,
    // each prefixed by a 4-byte start code.
    let mut total = 0_usize;
    if prepend_param_sets {
        for nalu in &params {
            let kind = hevc_nalu_type(nalu);
            if matches!(kind, Some(32..=34)) && present_mask & (1_u64 << kind.unwrap_or(0)) == 0 {
                total = total
                    .checked_add(4)
                    .and_then(|t| t.checked_add(nalu.len()))
                    .ok_or(Error::Overflow("Annex-B output size"))?;
            }
        }
    }
    for nalu in &sample_nalus {
        total = total
            .checked_add(4)
            .and_then(|t| t.checked_add(nalu.len()))
            .ok_or(Error::Overflow("Annex-B output size"))?;
    }
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::Allocation("Annex-B output buffer"))?;
    if prepend_param_sets {
        for nalu in &params {
            let kind = hevc_nalu_type(nalu);
            if matches!(kind, Some(32..=34)) && present_mask & (1_u64 << kind.unwrap_or(0)) == 0 {
                push_annex_b(&mut out, nalu);
            }
        }
    }
    for nalu in sample_nalus {
        push_annex_b(&mut out, nalu);
    }
    Ok(out)
}

/// Converts an Annex-B HEVC access unit to a length-prefixed `hvcC` sample
/// (AUD units dropped), reporting whether it contains an IRAP slice
/// (NAL types 16..=21) in a single pass.
///
/// # Errors
///
/// Returns [`Error::Overflow`] when the output size overflows and
/// [`Error::Allocation`] when the output buffer cannot be reserved — an
/// allocation failure is distinct from a genuinely empty or AUD-only input,
/// so callers fail the encode instead of silently dropping the frame.
pub fn annex_b_to_hvcc_with_keyframe(annex_b: &[u8]) -> Result<(Vec<u8>, bool)> {
    let nalus = annex_b_nalus(annex_b);
    // Exact checked size (3-byte start codes grow by 1 byte under a 4-byte
    // length prefix per NAL): reserve once instead of infallible growth.
    let mut total = 0_usize;
    for nalu in &nalus {
        if hevc_nalu_type(nalu) == Some(35) {
            continue;
        }
        // A NAL that does not fit the 4-byte length prefix is an error,
        // never a silently dropped slice.
        u32::try_from(nalu.len()).map_err(|_| Error::Overflow("hvcC NALU length"))?;
        total = total
            .checked_add(4)
            .and_then(|t| t.checked_add(nalu.len()))
            .ok_or(Error::Overflow("hvcC sample size"))?;
    }
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::Allocation("hvcC sample buffer"))?;
    let mut keyframe = false;
    for nalu in nalus {
        let kind = hevc_nalu_type(nalu);
        if matches!(kind, Some(16..=21)) {
            keyframe = true;
        }
        if kind == Some(35) {
            continue;
        }
        let len = u32::try_from(nalu.len()).map_err(|_| Error::Overflow("hvcC NALU length"))?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nalu);
    }
    Ok((out, keyframe))
}

/// Converts an Annex-B HEVC access unit to a length-prefixed `hvcC` sample.
///
/// # Errors
///
/// Same allocation/overflow contract as [`annex_b_to_hvcc_with_keyframe`].
pub fn annex_b_to_hvcc(annex_b: &[u8]) -> Result<Vec<u8>> {
    Ok(annex_b_to_hvcc_with_keyframe(annex_b)?.0)
}

/// Builds an `hvcC` configuration record from the parameter sets found in an
/// Annex-B stream, copying the first SPS's raw `profile_tier_level` bytes
/// and writing fixed header fields. Returns `None` without both SPS and PPS
/// units, or when the first SPS is too short to carry a full PTL.
#[must_use]
pub fn extract_hvcc_from_annex_b(annex_b: &[u8]) -> Option<Vec<u8>> {
    let mut vps: Vec<Vec<u8>> = Vec::new();
    let mut sps: Vec<Vec<u8>> = Vec::new();
    let mut pps: Vec<Vec<u8>> = Vec::new();
    for nalu in annex_b_nalus(annex_b) {
        // Reject short parameter NALs in every arm: a record carrying one
        // is rejected by hvcc_param_sets' consumers downstream, so it must
        // not be installed as track configuration here.
        if matches!(hevc_nalu_type(nalu), Some(32..=34)) && nalu.len() < 2 {
            return None;
        }
        match hevc_nalu_type(nalu) {
            Some(32) => vps.push(copy_nal(nalu).ok()?),
            Some(33) => sps.push(copy_nal(nalu).ok()?),
            Some(34) => pps.push(copy_nal(nalu).ok()?),
            _ => {}
        }
    }
    if sps.is_empty() || pps.is_empty() {
        return None;
    }
    let first_sps = sps.first()?;
    // The two-byte NAL header is not part of the RBSP. The first RBSP byte
    // holds sps_video_parameter_set_id / max_sub_layers / nesting flag;
    // profile_tier_level follows it and ends with general_level_idc.
    let rbsp = crate::nal::strip_emulation_prevention(first_sps.get(2..).unwrap_or(&[])).ok()?;
    // 1 prefix byte + 12 profile_tier_level bytes are mandatory; a shorter
    // SPS must not fabricate a record with zero-filled PTL fields.
    let ptl_bytes = rbsp.get(1..13)?;
    let mut profile_tier_level = [0_u8; 12];
    profile_tier_level.copy_from_slice(ptl_bytes);
    // Exact checked size: 23-byte record header, then per array a 3-byte
    // header plus per NAL a 2-byte length and the payload.
    let mut total = 23_usize;
    for sets in [&vps, &sps, &pps] {
        total = total.checked_add(3)?;
        for nalu in sets {
            total = total.checked_add(2)?.checked_add(nalu.len())?;
        }
    }
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total).ok()?;
    out.push(1);
    out.extend_from_slice(&profile_tier_level);
    out.extend_from_slice(&[0xF0, 0x00, 0xFC, 0xFC, 0xF8, 0xF8, 0x00, 0x00, 0x03, 3]);
    for (kind, sets) in [(32_u8, &vps), (33, &sps), (34, &pps)] {
        let count = u16::try_from(sets.len()).ok()?;
        out.push(kind);
        out.extend_from_slice(&count.to_be_bytes());
        for nalu in sets {
            let len = u16::try_from(nalu.len()).ok()?;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(nalu);
        }
    }
    Some(out)
}

/// Builds an `hvcC` configuration record with real header fields from a
/// parsed SPS header (array-completeness bit set, `lengthSizeMinusOne = 3`).
///
/// # Errors
///
/// Returns [`Error::Overflow`] when a NAL count or length exceeds the
/// 16-bit `hvcC` fields and [`Error::Allocation`] when the record buffer
/// cannot be reserved.
pub fn build_hvcc_config(
    header: &SpsHeader,
    vps_nals: &[&[u8]],
    sps_nals: &[&[u8]],
    pps_nals: &[&[u8]],
) -> Result<Vec<u8>> {
    // Reject out-of-range header fields instead of masking them into
    // different values (e.g. max_sub_layers_minus1=7 would wrap
    // numTemporalLayers to 0, chroma 4 to monochrome).
    if header.max_sub_layers_minus1 > 6
        || header.chroma_format_idc > 3
        || header.bit_depth_luma_minus8 > 7
        || header.bit_depth_chroma_minus8 > 7
    {
        return Err(Error::Invalid("hvcC SPS header field out of range"));
    }
    // Exact checked size: 23-byte header, per array 3 bytes plus per NAL a
    // 2-byte length and the payload.
    let mut total = 23_usize;
    for nals in [vps_nals, sps_nals, pps_nals] {
        total = total
            .checked_add(3)
            .ok_or(Error::Overflow("hvcC record size"))?;
        for nal in nals {
            // The reader rejects parameter NALs shorter than the 2-byte
            // header; the writer must not report success for a record the
            // reader necessarily rejects.
            if nal.len() < 2 {
                return Err(Error::Invalid("hvcC parameter NAL too short"));
            }
            total = total
                .checked_add(2)
                .and_then(|t| t.checked_add(nal.len()))
                .ok_or(Error::Overflow("hvcC record size"))?;
        }
    }
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::Allocation("hvcC record buffer"))?;
    // configurationVersion = 1 (ISO/IEC 14496-15 §8.3.3.1.2)
    out.push(1);
    out.push(header.ptl.profile_space_tier_idc);
    out.extend_from_slice(&header.ptl.profile_compatibility_flags);
    out.extend_from_slice(&header.ptl.constraint_indicator_flags);
    out.push(header.ptl.level_idc);
    // reserved(4)=1111 | min_spatial_segmentation_idc(12)=0
    out.extend_from_slice(&0xF000_u16.to_be_bytes());
    // reserved(6)=111111 | parallelismType(2)=0
    out.push(0xFC);
    // reserved(6)=111111 | chromaFormat(2) (range-checked above)
    out.push(
        0xFC | u8::try_from(header.chroma_format_idc)
            .map_err(|_| Error::Invalid("chroma_format_idc"))?,
    );
    // reserved(5)=11111 | bitDepthLumaMinus8(3)
    out.push(
        0xF8 | u8::try_from(header.bit_depth_luma_minus8)
            .map_err(|_| Error::Invalid("bit_depth_luma_minus8"))?,
    );
    // reserved(5)=11111 | bitDepthChromaMinus8(3)
    out.push(
        0xF8 | u8::try_from(header.bit_depth_chroma_minus8)
            .map_err(|_| Error::Invalid("bit_depth_chroma_minus8"))?,
    );
    // avgFrameRate(16)=0
    out.extend_from_slice(&0_u16.to_be_bytes());
    // constantFrameRate(2)=0 | numTemporalLayers(3) | temporalIdNested(1) | lengthSizeMinusOne(2)=3
    let num_temporal_layers = u32::from(header.max_sub_layers_minus1) + 1;
    let packed_flags = u8::try_from(
        (num_temporal_layers << 3)
            | (u32::from(u8::from(header.temporal_id_nesting_flag)) << 2)
            | 3,
    )
    .map_err(|_| Error::Invalid("numTemporalLayers"))?;
    out.push(packed_flags);
    // numOfArrays = 3 (VPS, SPS, PPS)
    out.push(3);

    for (nal_type, nals) in [(32_u8, vps_nals), (33, sps_nals), (34, pps_nals)] {
        // array_completeness(1)=1 | reserved(1)=0 | NAL_unit_type(6)
        out.push(0x80 | (nal_type & 0x3F));
        let count_u16 = u16::try_from(nals.len()).map_err(|_| Error::Overflow("hvcC NAL count"))?;
        out.extend_from_slice(&count_u16.to_be_bytes());
        for nal in nals {
            let nal_len_u16 = u16::try_from(nal.len())
                .map_err(|_| Error::Overflow("hvcC parameter NAL length"))?;
            out.extend_from_slice(&nal_len_u16.to_be_bytes());
            out.extend_from_slice(nal);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{
        annex_b_to_hvcc, annex_b_to_hvcc_with_keyframe, build_hvcc_config,
        extract_hvcc_from_annex_b, hvcc_param_sets, hvcc_to_annex_b,
    };
    use crate::Error;
    use crate::ps::{ProfileTierLevel, SpsHeader, parse_sps_header};

    fn sample_annex_b() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0, 0, 1, 0x40, 0x01, 0x0C, 0x01]);
        // SPS: 2-byte header + 1 prefix byte + full 12-byte profile_tier_level.
        out.extend_from_slice(&[0, 0, 1, 0x42, 0x01, 0x01, 0x60, 0x00, 0x00, 0x00, 0x00]);
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x78]);
        out.extend_from_slice(&[0, 0, 1, 0x44, 0x01, 0xC0]);
        out.extend_from_slice(&[0, 0, 1, 0x26, 0x01, 0x02]);
        out
    }

    #[test]
    fn annex_b_hvcc_round_trip() -> Result<(), Error> {
        let annex_b = sample_annex_b();
        let config = extract_hvcc_from_annex_b(&annex_b).ok_or(Error::Invalid("hvcC expected"))?;
        assert_eq!(config.len(), 60);
        assert_eq!(config[21] & 3, 3);
        assert_eq!(config[22], 3);
        let (hvcc_sample, keyframe) = annex_b_to_hvcc_with_keyframe(&annex_b)?;
        assert!(keyframe);
        let out = hvcc_to_annex_b(&config, &hvcc_sample, false)?;
        assert!(out.ends_with(&[0, 0, 0, 1, 0x26, 0x01, 0x02]));
        assert!(extract_hvcc_from_annex_b(&[0, 0, 1, 0x26, 0x01]).is_none());
        assert_eq!(annex_b_to_hvcc(&annex_b)?.len(), hvcc_sample.len());
        Ok(())
    }

    #[test]
    fn extract_copies_profile_tier_level_without_emulation_bytes() -> Result<(), Error> {
        // SPS: header, one prefix byte, then a 12-byte profile_tier_level
        // whose compatibility flags contain an emulation-prevention byte.
        let mut annex_b = vec![
            0, 0, 1, 0x42, 0x01, 0x01, 0x42, 0x00, 0x00, 0x03, 0xFF, 0xAA, 0x11, 0x22, 0x33, 0x44,
            0x55, 0x66, 0x5A,
        ];
        annex_b.extend_from_slice(&[0, 0, 1, 0x40, 0x01, 0x01, 0x01]);
        annex_b.extend_from_slice(&[0, 0, 1, 0x44, 0x01, 0xC0]);
        let config = extract_hvcc_from_annex_b(&annex_b).ok_or(Error::Invalid("hvcC expected"))?;
        assert_eq!(config[1], 0x42, "general_profile_space/tier/idc");
        assert_eq!(&config[2..6], &[0x00, 0x00, 0xFF, 0xAA]);
        assert_eq!(config[12], 0x5A, "general_level_idc");
        assert_eq!(
            &config[13..23],
            &[0xF0, 0x00, 0xFC, 0xFC, 0xF8, 0xF8, 0x00, 0x00, 0x03, 3]
        );
        // The NALU arrays still carry the raw, unmodified SPS bytes.
        assert!(config.windows(16).any(|w| w
            == [
                0x42, 0x01, 0x01, 0x42, 0x00, 0x00, 0x03, 0xFF, 0xAA, 0x11, 0x22, 0x33, 0x44, 0x55,
                0x66, 0x5A
            ]));
        Ok(())
    }

    #[test]
    fn build_config_writes_real_header_fields() -> Result<(), Error> {
        let header = SpsHeader {
            max_sub_layers_minus1: 2,
            temporal_id_nesting_flag: true,
            ptl: ProfileTierLevel {
                profile_space_tier_idc: 0x01,
                profile_compatibility_flags: [0x60, 0x00, 0x00, 0x00],
                constraint_indicator_flags: [0x90, 0, 0, 0, 0, 0],
                level_idc: 120,
            },
            chroma_format_idc: 1,
            bit_depth_luma_minus8: 2,
            bit_depth_chroma_minus8: 2,
            ..SpsHeader::default()
        };
        let vps: &[&[u8]] = &[&[0x40, 0x01, 0x0C]];
        let sps: &[&[u8]] = &[&[0x42, 0x01, 0x01]];
        let pps: &[&[u8]] = &[&[0x44, 0x01, 0xC0]];
        let config = build_hvcc_config(&header, vps, sps, pps)?;
        assert_eq!(config[0], 1);
        assert_eq!(config[1], 0x01);
        assert_eq!(&config[2..6], &[0x60, 0, 0, 0]);
        assert_eq!(config[6], 0x90);
        assert_eq!(config[12], 120);
        assert_eq!(config[16], 0xFC | 1, "chromaFormat");
        assert_eq!(config[17], 0xF8 | 2, "bitDepthLumaMinus8");
        assert_eq!(config[18], 0xF8 | 2, "bitDepthChromaMinus8");
        // numTemporalLayers=(2+1), temporalIdNested=1, lengthSizeMinusOne=3.
        assert_eq!(config[21], (3 << 3) | (1 << 2) | 3);
        assert_eq!(config[22], 3);
        assert_eq!(config[23], 0x80 | 32, "array completeness + VPS");
        let (length_size, sets) = hvcc_param_sets(&config)?;
        assert_eq!(length_size, 4);
        assert_eq!(sets.len(), 3);
        assert_eq!(sets[1], [0x42, 0x01, 0x01]);
        // The header used for qbus must round-trip through the SPS parser.
        let parsed = parse_sps_header(&crate::nal::rbsp_from_nal(&[0x42, 0x01, 0x01, 0x01, 0x60])?);
        assert!(parsed.is_err(), "truncated SPS header must not parse");
        Ok(())
    }

    #[test]
    fn truncated_records_are_errors() {
        assert!(hvcc_param_sets(&[1, 2, 3]).is_err());
        assert!(hvcc_to_annex_b(&[1_u8; 23], &[0, 0], false).is_err());
    }

    #[test]
    fn truncated_sps_is_not_fabricated_into_hvcc() {
        // 2-byte SPS header only: no room for a profile_tier_level.
        let mut annex_b = vec![0, 0, 1, 0x42, 0x01];
        annex_b.extend_from_slice(&[0, 0, 1, 0x44, 0x01, 0xC0]);
        assert!(extract_hvcc_from_annex_b(&annex_b).is_none());
    }

    #[test]
    fn param_sets_reject_bad_version_and_skip_empty_nals() -> Result<(), Error> {
        let mut record = vec![2_u8];
        record.extend_from_slice(&[0_u8; 20]); // bytes 1..=20
        record.push(3); // lengthSizeMinusOne=3 at 21
        record.push(1); // one array at 22
        record.extend_from_slice(&[32, 0, 2]); // VPS array, count 2
        record.extend_from_slice(&[0, 0]); // zero-length entry
        record.extend_from_slice(&[0, 2, 0x40, 0x01]); // one real 2-byte NAL
        assert!(matches!(hvcc_param_sets(&record), Err(Error::Invalid(_))));
        // Legacy empty entries are skipped (never pushed, so they cannot
        // amplify memory); the usable entry remains available.
        record[0] = 1;
        let (_, sets) = hvcc_param_sets(&record)?;
        assert_eq!(sets, [[0x40, 0x01]]);
        Ok(())
    }

    #[test]
    fn extract_rejects_short_parameter_nals() {
        // Complete SPS (full PTL) followed by a 1-byte PPS header: the
        // extracted record must not be installed as track configuration.
        let mut annex_b = vec![0, 0, 1, 0x42, 0x01, 0x01, 0x60, 0x00, 0x00, 0x00, 0x00];
        annex_b.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x78]);
        annex_b.extend_from_slice(&[0, 0, 1, 0x44]);
        assert!(extract_hvcc_from_annex_b(&annex_b).is_none());
    }

    #[test]
    fn build_config_rejects_out_of_range_header_fields() {
        let mut header = SpsHeader {
            max_sub_layers_minus1: 7,
            chroma_format_idc: 1,
            ..SpsHeader::default()
        };
        let vps: &[&[u8]] = &[&[0x40, 0x01]];
        let sps: &[&[u8]] = &[&[0x42, 0x01]];
        let pps: &[&[u8]] = &[&[0x44, 0x01]];
        assert!(matches!(
            build_hvcc_config(&header, vps, sps, pps),
            Err(Error::Invalid(_))
        ));
        header.max_sub_layers_minus1 = 6;
        header.chroma_format_idc = 4;
        assert!(build_hvcc_config(&header, vps, sps, pps).is_err());
    }
}
