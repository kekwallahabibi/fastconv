//! Integration tests against a committed binary fixture: the VPS/SPS/PPS
//! extracted from a libx265-encoded 320x240 BT.709 limited-range stream
//! (a reference probe of the source stream reports
//! `width=320 height=240 color_space=bt709 color_range=tv
//! color_transfer=bt709 color_primaries=bt709`).
//! These assertions pin the parser to a real encoder's output, not only to
//! synthetic RBSP constructions.

use fc_h265::Error;
use fc_h265::hvcc::{
    annex_b_to_hvcc_with_keyframe, build_hvcc_config, extract_hvcc_from_annex_b, hvcc_param_sets,
    hvcc_to_annex_b,
};
use fc_h265::nal::{annex_b_nalus, hevc_nalu_type, rbsp_from_nal};
use fc_h265::ps::{parse_pps, parse_sps, parse_sps_header, parse_vps};

const PARAM_SETS: &[u8] = include_bytes!("fixtures/libx265_param_sets_320x240.bin");

fn fixture_nals() -> Vec<&'static [u8]> {
    let nalus = annex_b_nalus(PARAM_SETS);
    assert_eq!(nalus.len(), 3, "fixture holds exactly VPS+SPS+PPS");
    nalus
}

#[test]
fn libx265_parameter_sets_parse_to_reference_values() -> Result<(), Error> {
    let nalus = fixture_nals();
    assert_eq!(hevc_nalu_type(nalus[0]), Some(32));
    assert_eq!(hevc_nalu_type(nalus[1]), Some(33));
    assert_eq!(hevc_nalu_type(nalus[2]), Some(34));

    let vps = parse_vps(&rbsp_from_nal(nalus[0])?)?;
    assert_eq!(vps.ptl.profile_idc(), 1, "Main profile");

    let sps = parse_sps(&rbsp_from_nal(nalus[1])?)?;
    assert_eq!((sps.width, sps.height), (320, 240));
    assert_eq!(sps.output_size(), (320, 240));
    assert_eq!(sps.chroma_format_idc, 1, "4:2:0");
    assert_eq!((sps.bit_depth_luma, sps.bit_depth_chroma), (8, 8));
    assert_eq!(sps.ptl.profile_idc(), 1, "Main profile");
    assert_eq!(sps.ptl.profile_space(), 0);
    assert!(!sps.ptl.tier_flag(), "Main tier");
    assert_eq!(sps.ptl.level_idc, 60, "Level-2");

    let vui = sps
        .vui
        .as_ref()
        .ok_or(Error::Invalid("x265 VUI expected"))?;
    assert!(!vui.video_full_range_flag, "limited range (tv)");
    assert!(vui.colour_description_present_flag);
    assert_eq!(
        (
            vui.colour_primaries,
            vui.transfer_characteristics,
            vui.matrix_coeffs
        ),
        (1, 1, 1),
        "BT.709 primaries/transfer/matrix"
    );

    let pps = parse_pps(&rbsp_from_nal(nalus[2])?)?;
    assert_eq!(pps.sps_id, sps.id);
    Ok(())
}

#[test]
fn libx265_hvcc_extract_and_build_round_trip() -> Result<(), Error> {
    let nalus = fixture_nals();

    // extract flavour: raw PTL copy from the same SPS.
    let extracted =
        extract_hvcc_from_annex_b(PARAM_SETS).ok_or(Error::Invalid("extracted hvcC expected"))?;
    let (length_size, sets) = hvcc_param_sets(&extracted)?;
    assert_eq!(length_size, 4);
    assert_eq!(sets.len(), 3);
    assert_eq!(extracted[22], 3, "three arrays");
    assert_eq!(extracted[23], 32, "no completeness bit in extract flavour");

    // build flavour: real fields from the parsed header.
    let header = parse_sps_header(&rbsp_from_nal(nalus[1])?)?;
    let built = build_hvcc_config(&header, &nalus[0..1], &nalus[1..2], &nalus[2..3])?;
    assert_eq!(built[23], 0x80 | 32, "completeness bit in build flavour");
    assert_eq!(built[16], 0xFC | 1, "chromaFormat 4:2:0");
    assert_eq!(built[17], 0xF8, "bitDepthLumaMinus8 = 0");
    assert_eq!(built[18], 0xF8, "bitDepthChromaMinus8 = 0");
    let (built_length_size, built_sets) = hvcc_param_sets(&built)?;
    assert_eq!(built_length_size, 4);
    assert_eq!(built_sets, sets, "both flavours carry identical NAL arrays");

    // Sample conversion round-trips the parameter sets as a sample.
    let (sample, keyframe) = annex_b_to_hvcc_with_keyframe(PARAM_SETS)?;
    assert!(!keyframe, "parameter sets alone are no IRAP picture");
    let back = hvcc_to_annex_b(&extracted, &sample, false)?;
    assert_eq!(annex_b_nalus(&back), nalus);
    let prepended = hvcc_to_annex_b(&extracted, &sample, true)?;
    assert_eq!(
        annex_b_nalus(&prepended),
        nalus,
        "already-present parameter sets are not duplicated"
    );
    Ok(())
}
