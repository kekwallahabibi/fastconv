//! Slice-3 inter prediction, deblocking, SAO, multi-slice, tiles, and
//! WPP+dependent-slice conformance tests for `fc-h265/decoder`.

#![cfg(feature = "decoder")]

use fc_h265::dec::slice::{NalHeader, NalUnitType};
use fc_h265::dec::{DecodeError, DecodeResult, Decoder, Frame};
use fc_h265::nal::{annex_b_nalus, rbsp_from_nal};
use fc_h265::ps::{Pps, Sps, parse_pps, parse_sps};

struct Case {
    name: &'static str,
    bytes: &'static [u8],
    width: usize,
    height: usize,
    bit_depth: u8,
    expected_frames: usize,
    expected_sha256: &'static str,
}

// Reference SHA-256 digests cross-checked bit-for-bit across both
// ffmpeg 6.1.1-3ubuntu5 and rusty_h265 0.8.0 (botop1-HP).
const CASES: &[Case] = &[
    Case {
        name: "libx265_ipb_128x96",
        bytes: include_bytes!("fixtures/libx265_ipb_128x96.bin"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_frames: 6,
        expected_sha256: "7a71d589243e73b193b7e1c2b8345b81db18495e43c1cb15a5e99bd0b07bbccd",
    },
    Case {
        name: "ipb8_128x96_raw",
        bytes: include_bytes!("fixtures/fc_h265_ipb8_128x96_raw.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_frames: 10,
        expected_sha256: "3979ba9a82efc1e884f8b3f6276f89288225da78d19e7cb1438ba0db2fcfe3ee",
    },
    Case {
        name: "ipb8_128x96_dbf",
        bytes: include_bytes!("fixtures/fc_h265_ipb8_128x96_dbf.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_frames: 10,
        expected_sha256: "28749310e4b165a9ff474d9399405572b4ee81d81b4b7343c8eb15b536af6e54",
    },
    Case {
        name: "ipb8_128x96_full",
        bytes: include_bytes!("fixtures/fc_h265_ipb8_128x96_full.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_frames: 12,
        expected_sha256: "09b8f8c76f4778044b2e434f4d7446caca8488f2c02425be113c0726bd29b86c",
    },
    Case {
        name: "ipb10_128x96_main10",
        bytes: include_bytes!("fixtures/fc_h265_ipb10_128x96_main10.h265"),
        width: 128,
        height: 96,
        bit_depth: 10,
        expected_frames: 10,
        expected_sha256: "c01ab694d074909d05ee16092f53e28a783885a33ab93c0f3e89546a263957fe",
    },
    Case {
        name: "ipb8_130x74_crop",
        bytes: include_bytes!("fixtures/fc_h265_ipb8_130x74_crop.h265"),
        width: 130,
        height: 74,
        bit_depth: 8,
        expected_frames: 10,
        expected_sha256: "69df66d530dd4b5b83cf1e7a79c4e6e019c68bfe938886120899319f6ef1c2fd",
    },
    Case {
        name: "ipb8_128x128_slices",
        bytes: include_bytes!("fixtures/fc_h265_ipb8_128x128_slices.h265"),
        width: 128,
        height: 128,
        bit_depth: 8,
        expected_frames: 8,
        expected_sha256: "31baacb288c9c21e5e5289105438a8db9d778b143630703efc311e2b2a869f25",
    },
    Case {
        name: "p8_128x96_weightp",
        bytes: include_bytes!("fixtures/fc_h265_p8_128x96_weightp.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_frames: 8,
        expected_sha256: "9b5c719dd26915ffb0189d1ce4903361e7f47b817edf55b9251a0937cd82bf98",
    },
    Case {
        name: "ipb8_128x96_weightb",
        bytes: include_bytes!("fixtures/fc_h265_ipb8_128x96_weightb.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_frames: 10,
        expected_sha256: "2c2d5a6004435ee88a28c05a8b60506e4a9f549f9034df35ddad24df2804218d",
    },
    Case {
        name: "ipb10_128x96_weightb",
        bytes: include_bytes!("fixtures/fc_h265_ipb10_128x96_weightb.h265"),
        width: 128,
        height: 96,
        bit_depth: 10,
        expected_frames: 10,
        expected_sha256: "09e945ca039fb143dc5e6569fa9ed71b4f41c071931834e7b2d64a447e842598",
    },
    Case {
        name: "tiles_128x64",
        bytes: include_bytes!("fixtures/fc_h265_tiles_128x64.h265"),
        width: 128,
        height: 64,
        bit_depth: 8,
        expected_frames: 1,
        expected_sha256: "c7104478ef72b82ba58210d7e395d5522d40bb956c89cff130df7f959e42ecc9",
    },
    Case {
        name: "wpp_dep_128x128",
        bytes: include_bytes!("fixtures/fc_h265_wpp_dep_128x128.h265"),
        width: 128,
        height: 128,
        bit_depth: 8,
        expected_frames: 1,
        expected_sha256: "86614efa167879bef6d382ebb319ae9e16e191c6f2aa562b4e5b4ff6d784475b",
    },
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_hex(input: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = input.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let (blocks, _) = msg.as_chunks::<64>();
    for chunk in blocks {
        let mut sched = [0_u32; 64];
        for i in 0..16 {
            let b = &chunk[i * 4..i * 4 + 4];
            sched[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = sched[i - 15].rotate_right(7)
                ^ sched[i - 15].rotate_right(18)
                ^ (sched[i - 15] >> 3);
            let s1 = sched[i - 2].rotate_right(17)
                ^ sched[i - 2].rotate_right(19)
                ^ (sched[i - 2] >> 10);
            sched[i] = sched[i - 16]
                .wrapping_add(s0)
                .wrapping_add(sched[i - 7])
                .wrapping_add(s1);
        }
        let [
            mut va,
            mut vb,
            mut vc,
            mut vd,
            mut ve,
            mut vf,
            mut vg,
            mut vh,
        ] = state;
        for i in 0..64 {
            let s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
            let ch = (ve & vf) ^ ((!ve) & vg);
            let temp1 = vh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(sched[i]);
            let s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
            let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
            let temp2 = s0.wrapping_add(maj);
            vh = vg;
            vg = vf;
            vf = ve;
            ve = vd.wrapping_add(temp1);
            vd = vc;
            vc = vb;
            vb = va;
            va = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in state.iter_mut().zip([va, vb, vc, vd, ve, vf, vg, vh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in state {
        for byte in word.to_be_bytes() {
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
    out
}

fn pack_frame(frame: &Frame, bit_depth: u8) -> DecodeResult<Vec<u8>> {
    let pic = frame.picture();
    let (cx, cy) = (pic.crop.0, pic.crop.1);
    let mut out = Vec::new();
    for (comp, plane) in pic.planes.iter().enumerate() {
        let div = if comp == 0 { 1 } else { 2 };
        for y in 0..frame.height / div {
            let row = (cy / div + y) * plane.stride + (cx / div);
            for x in 0..frame.width / div {
                let s = plane.data[row + x];
                if bit_depth == 8 {
                    let byte = u8::try_from(s)
                        .map_err(|_| DecodeError::Invalid("8-bit sample exceeds 255"))?;
                    out.push(byte);
                } else {
                    if s > 1023 {
                        return Err(DecodeError::Invalid("10-bit sample exceeds 1023"));
                    }
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

fn parse_first_sps_pps(bytes: &[u8]) -> DecodeResult<(Sps, Pps)> {
    let mut sps = None;
    let mut pps = None;
    for nalu in annex_b_nalus(bytes) {
        let nh = NalHeader::parse(nalu)?;
        let rbsp = rbsp_from_nal(nalu)?;
        match nh.nal_unit_type {
            NalUnitType::SpsNut => sps = Some(parse_sps(&rbsp)?),
            NalUnitType::PpsNut => pps = Some(parse_pps(&rbsp)?),
            _ => {}
        }
    }
    match (sps, pps) {
        (Some(s), Some(p)) => Ok((s, p)),
        _ => Err(DecodeError::MissingParameterSet),
    }
}

#[test]
fn ipb_matrix_matches_reference_sha256_bit_exactly() -> DecodeResult<()> {
    // Assert every targeted coding-tool flag is genuinely enabled in its fixture.
    let (sps_raw, pps_raw) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb8_128x96_raw.h265"))?;
    assert!(pps_raw.deblocking_filter_disabled);
    assert!(!sps_raw.sao_enabled);
    assert!(!pps_raw.entropy_coding_sync_enabled);

    let (sps_dbf, pps_dbf) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb8_128x96_dbf.h265"))?;
    assert!(!pps_dbf.deblocking_filter_disabled);
    assert!(!sps_dbf.sao_enabled);

    let (sps_full, pps_full) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb8_128x96_full.h265"))?;
    assert!(sps_full.amp_enabled);
    assert!(sps_full.sao_enabled);
    assert!(sps_full.temporal_mvp_enabled);
    assert!(pps_full.weighted_pred);
    assert!(pps_full.weighted_bipred);
    assert!(pps_full.entropy_coding_sync_enabled);
    assert!(!pps_full.deblocking_filter_disabled);

    let (sps_m10, pps_m10) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb10_128x96_main10.h265"))?;
    assert_eq!(sps_m10.bit_depth_luma, 10);
    assert_eq!(sps_m10.bit_depth_chroma, 10);
    assert!(sps_m10.amp_enabled);
    assert!(sps_m10.sao_enabled);
    assert!(pps_m10.weighted_pred);
    assert!(pps_m10.weighted_bipred);

    let (sps_wb10, pps_wb10) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb10_128x96_weightb.h265"))?;
    assert_eq!(sps_wb10.bit_depth_luma, 10);
    assert_eq!(sps_wb10.bit_depth_chroma, 10);
    assert!(pps_wb10.weighted_pred);
    assert!(pps_wb10.weighted_bipred);
    assert!(sps_wb10.sao_enabled);

    let (sps_crop, _) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb8_130x74_crop.h265"))?;
    assert!(sps_crop.conf_win[1] > 0 || sps_crop.conf_win[3] > 0);

    let (_, pps_slices) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_ipb8_128x128_slices.h265"))?;
    assert!(pps_slices.entropy_coding_sync_enabled);
    assert!(!pps_slices.loop_filter_across_slices_enabled);

    let (sps_tiles, pps_tiles) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_tiles_128x64.h265"))?;
    assert!(pps_tiles.tiles_enabled);
    assert!(!pps_tiles.entropy_coding_sync_enabled);
    assert!(!pps_tiles.loop_filter_across_tiles_enabled);
    assert!(!sps_tiles.pcm_loop_filter_disabled);

    let (_, pps_wpp_dep) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_wpp_dep_128x128.h265"))?;
    assert!(pps_wpp_dep.entropy_coding_sync_enabled);
    assert!(pps_wpp_dep.dependent_slice_segments_enabled);
    assert!(!pps_wpp_dep.tiles_enabled);

    for case in CASES {
        let mut dec = Decoder::new();
        dec.push_annexb(case.bytes, Some(0))?;
        dec.flush();
        let mut actual = Vec::new();
        let mut nframes = 0_usize;
        loop {
            match dec.next_frame() {
                Ok(f) => {
                    assert_eq!(
                        (f.width, f.height),
                        (case.width, case.height),
                        "{}",
                        case.name
                    );
                    assert_eq!(f.picture().bit_depth_luma, case.bit_depth, "{}", case.name);
                    if case.name == "tiles_128x64" {
                        let p = f.picture();
                        let s = p.planes[0].stride;
                        // Interior CU boundary is deblocked (40/48 -> 46), while
                        // the tile boundary at x=64 stays sharp (48 | 220).
                        assert_eq!(p.planes[0].data[32], 46);
                        assert_eq!(p.planes[0].data[63], 48);
                        assert_eq!(p.planes[0].data[64], 220);
                        assert_eq!(p.planes[0].data[32 * s + 63], 62);
                        assert_eq!(p.planes[0].data[32 * s + 64], 206);
                    }
                    nframes += 1;
                    actual.extend_from_slice(&pack_frame(&f, case.bit_depth)?);
                }
                Err(DecodeError::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        assert_eq!(
            nframes, case.expected_frames,
            "frame count for {}",
            case.name
        );
        assert_eq!(
            sha256_hex(&actual),
            case.expected_sha256,
            "SHA-256 mismatch for {}",
            case.name
        );
        assert!(!dec.has_unfinished_picture(), "{}", case.name);
    }
    Ok(())
}

#[test]
fn hostile_inter_tiles_and_wpp_rejection() {
    let full = include_bytes!("fixtures/fc_h265_ipb8_128x96_full.h265");
    for cut in [full.len() / 3, full.len() / 2, full.len() - 17] {
        let mut dec = Decoder::new();
        assert!(dec.push_annexb(&full[..cut], Some(0)).is_err());
        assert!(!dec.has_unfinished_picture());
    }

    // Drop the IDR slice (NAL unit 3) so the first P/B slice lacks references.
    let nalus = annex_b_nalus(full);
    let mut missing_ref = Vec::new();
    for (idx, nalu) in nalus.iter().enumerate() {
        if idx == 3 {
            continue;
        }
        missing_ref.extend_from_slice(&[0, 0, 0, 1]);
        missing_ref.extend_from_slice(nalu);
    }
    let mut ref_dec = Decoder::new();
    assert!(matches!(
        ref_dec.push_annexb(&missing_ref, Some(0)),
        Err(DecodeError::Invalid(_))
    ));
    assert!(!ref_dec.has_unfinished_picture());

    // Tight memory budget must reject before allocating picture planes.
    let mut tight = Decoder::new();
    tight.set_memory_budget_bytes(1024);
    assert!(matches!(
        tight.push_annexb(full, Some(0)),
        Err(DecodeError::MemoryLimitExceeded)
    ));
    assert!(!tight.has_unfinished_picture());

    // Truncated second tile must fail cleanly without leaving a pending picture.
    let tiles = include_bytes!("fixtures/fc_h265_tiles_128x64.h265");
    let mut tile_dec = Decoder::new();
    assert!(
        tile_dec
            .push_annexb(&tiles[..tiles.len() - 120], Some(0))
            .is_err()
    );
    assert!(!tile_dec.has_unfinished_picture());

    // Empty continuation slice payload must fail cleanly.
    let wpp_dep = include_bytes!("fixtures/fc_h265_wpp_dep_128x128.h265");
    let wpp_nalus = annex_b_nalus(wpp_dep);
    let mut bad_cont = Vec::new();
    for nalu in &wpp_nalus[..4] {
        bad_cont.extend_from_slice(&[0, 0, 0, 1]);
        bad_cont.extend_from_slice(nalu);
    }
    bad_cont.extend_from_slice(&[0, 0, 0, 1, 0x26, 0x01]);
    let mut cont_dec = Decoder::new();
    assert!(matches!(
        cont_dec.push_annexb(&bad_cont, Some(0)),
        Err(DecodeError::Truncated(_))
    ));
    assert!(!cont_dec.has_unfinished_picture());
}
