//! Slice-2 I-frame conformance tests for `fc-h265/decoder`.
//!
//! Compares packed Y/Cb/Cr raw-plane SHA-256 digests against reference hashes
//! verified bit-exact across both external HEVC decoders (`ffmpeg 6.1.1-3ubuntu5`
//! `hevc` and `rusty_h265 0.8.0`) on committed fixtures covering 8-bit Main,
//! 10-bit Main 10, `signhide`, `strong-intra-smoothing`, conformance-window
//! cropping, `ctu=16` + `transform_skip`, `ctu=32` + `tu-intra-depth=4`,
//! multi-slice WPP row substreams, default scaling lists, per-CU `cu_qp_delta`,
//! lossless `transquant_bypass`, and 4× 8×8 `I_PCM` (`align_for_pcm` + restart).

#![cfg(feature = "decoder")]

use fc_h265::dec::slice::{NalHeader, NalUnitType};
use fc_h265::dec::{DecodeError, DecodeResult, Decoder, Frame};
use fc_h265::nal::{annex_b_nalus, rbsp_from_nal};
use fc_h265::ps::{parse_pps, parse_sps};

struct FixtureCase {
    name: &'static str,
    bytes: &'static [u8],
    width: usize,
    height: usize,
    bit_depth: u8,
    expected_sha256: &'static str,
}

const CASES: &[FixtureCase] = &[
    FixtureCase {
        name: "i8_64x64_basic",
        bytes: include_bytes!("fixtures/fc_h265_i8_64x64_basic.h265"),
        width: 64,
        height: 64,
        bit_depth: 8,
        expected_sha256: "339f46e77a6818713f55ebec0babfe58285929c2e3f55646f3ce361b61386a9a",
    },
    FixtureCase {
        name: "i8_128x96_full",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x96_full.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_sha256: "c6acc89f1cff4524933a05a9ff14e43b1386f7a33ae3f7a6b5c1aaa25a09d2a9",
    },
    FixtureCase {
        name: "i8_130x74_crop",
        bytes: include_bytes!("fixtures/fc_h265_i8_130x74_crop.h265"),
        width: 130,
        height: 74,
        bit_depth: 8,
        expected_sha256: "6596b1ba8e54a547e1d7ed2f95027934967f2702510f45b455fe776a2e87cbeb",
    },
    FixtureCase {
        name: "i8_128x128_ctu16_tskip",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x128_ctu16_tskip.h265"),
        width: 128,
        height: 128,
        bit_depth: 8,
        expected_sha256: "59daa550bb6d54fbc03b8580167ceb15afe47c97fcd932eec841574a15a52490",
    },
    FixtureCase {
        name: "i8_128x128_ctu32_d4",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x128_ctu32_d4.h265"),
        width: 128,
        height: 128,
        bit_depth: 8,
        expected_sha256: "3d0d69fb28f8dac67d661c2c6b7d2b0332bc40b9f6169bd92289a6ce965dbe3f",
    },
    FixtureCase {
        name: "i8_128x128_slices_wpp",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x128_slices_wpp.h265"),
        width: 128,
        height: 128,
        bit_depth: 8,
        expected_sha256: "d89611814cd829da360ec8db2e1c421094bbe33aae8a57a856501242f664d028",
    },
    FixtureCase {
        name: "i8_128x96_tqb",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x96_tqb.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_sha256: "56e52afa30e34107ac278d2cf3e53a4ca3b7e05d547b14df39719905582ea530",
    },
    FixtureCase {
        name: "i10_128x96_main10",
        bytes: include_bytes!("fixtures/fc_h265_i10_128x96_main10.h265"),
        width: 128,
        height: 96,
        bit_depth: 10,
        expected_sha256: "7ec0c3a862b19c9063d8b576e0fac9ee977281fd1f9a38ef4b4dc2df798e9f4a",
    },
    FixtureCase {
        name: "i8_128x96_scale_def",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x96_scale_def.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_sha256: "48a156e90911bb3c7e4642f40ba67b8d95d5d3e549321495af9b9465c3b396a0",
    },
    FixtureCase {
        name: "i8_128x96_cu_qp",
        bytes: include_bytes!("fixtures/fc_h265_i8_128x96_cu_qp.h265"),
        width: 128,
        height: 96,
        bit_depth: 8,
        expected_sha256: "92c4503273edf9cbc3665f7b8a204967a2293a4c660bcb56878e39fdce8d753a",
    },
    FixtureCase {
        name: "i8_16x16_pcm",
        bytes: include_bytes!("fixtures/fc_h265_i8_16x16_pcm.h265"),
        width: 16,
        height: 16,
        bit_depth: 8,
        expected_sha256: "1b287aa7668147d5bd82cc9e1792f1dc878672622ee98bd6ff8c56124d508a1f",
    },
];

fn pack_frame_raw(frame: &Frame, bit_depth: u8) -> DecodeResult<Vec<u8>> {
    let pic = frame.picture();
    let (cx, cy) = (pic.crop.0, pic.crop.1);
    let (w, h) = (frame.width, frame.height);
    let mut out = Vec::new();
    for (comp, plane) in pic.planes.iter().enumerate() {
        let div = if comp == 0 { 1 } else { 2 };
        let pw = w / div;
        let ph = h / div;
        let ox = cx / div;
        let oy = cy / div;
        for y in 0..ph {
            let row = (oy + y) * plane.stride + ox;
            for x in 0..pw {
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
            let bytes = &chunk[i * 4..i * 4 + 4];
            sched[i] = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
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

fn parse_first_sps_pps(bytes: &[u8]) -> DecodeResult<(fc_h265::ps::Sps, fc_h265::ps::Pps)> {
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
fn solid_red_64x64_decodes_exact_yuv() -> DecodeResult<()> {
    let bytes: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x04, 0x08, 0x00, 0x00, 0x03,
        0x00, 0x9f, 0xa8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1e, 0xba, 0x02, 0x40, 0x00, 0x00, 0x00,
        0x01, 0x42, 0x01, 0x01, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9f, 0xa8, 0x00, 0x00, 0x03,
        0x00, 0x00, 0x1e, 0xa0, 0x20, 0x81, 0x05, 0x96, 0xea, 0x49, 0x30, 0xac, 0x05, 0xa0, 0x20,
        0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x03, 0x03, 0xc1, 0x00, 0x00, 0x00, 0x01, 0x44,
        0x01, 0xc0, 0x71, 0x81, 0xa4, 0x80, 0x00, 0x00, 0x01, 0x28, 0x01, 0xad, 0xc0, 0x69, 0x3b,
        0xff, 0xc3, 0x55, 0xff, 0xdd, 0x71, 0x4b, 0xbb, 0x03, 0xa8, 0xa8, 0xf3, 0x80,
    ];
    let mut dec = Decoder::new();
    dec.push_annexb(bytes, Some(42))?;
    dec.flush();
    let frame = dec.next_frame()?;
    assert_eq!(frame.pts, Some(42));
    assert_eq!((frame.width, frame.height), (64, 64));
    let pic = frame.picture();
    for y in 0..64 {
        let row = y * pic.planes[0].stride;
        assert!(pic.planes[0].data[row..row + 64].iter().all(|&v| v == 81));
    }
    for y in 0..32 {
        let u_row = y * pic.planes[1].stride;
        let v_row = y * pic.planes[2].stride;
        assert!(
            pic.planes[1].data[u_row..u_row + 32]
                .iter()
                .all(|&v| v == 90)
        );
        assert!(
            pic.planes[2].data[v_row..v_row + 32]
                .iter()
                .all(|&v| v == 240)
        );
    }
    assert!(matches!(dec.next_frame(), Err(DecodeError::Eof)));
    Ok(())
}

#[test]
fn i_slice_matrix_matches_reference_sha256_bit_exactly() -> DecodeResult<()> {
    // Confirm each targeted coding tool flag is genuinely active in its fixture.
    let (_, pps_tskip) = parse_first_sps_pps(include_bytes!(
        "fixtures/fc_h265_i8_128x128_ctu16_tskip.h265"
    ))?;
    assert!(pps_tskip.transform_skip_enabled);
    let (_, pps_wpp) = parse_first_sps_pps(include_bytes!(
        "fixtures/fc_h265_i8_128x128_slices_wpp.h265"
    ))?;
    assert!(pps_wpp.entropy_coding_sync_enabled);
    let (_, pps_tqb) = parse_first_sps_pps(include_bytes!("fixtures/fc_h265_i8_128x96_tqb.h265"))?;
    assert!(pps_tqb.transquant_bypass_enabled);
    let (sps_scale, _) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_i8_128x96_scale_def.h265"))?;
    assert!(sps_scale.scaling_list_enabled);
    let (_, pps_cu_qp) =
        parse_first_sps_pps(include_bytes!("fixtures/fc_h265_i8_128x96_cu_qp.h265"))?;
    assert!(pps_cu_qp.cu_qp_delta_enabled);
    let (sps_pcm, _) = parse_first_sps_pps(include_bytes!("fixtures/fc_h265_i8_16x16_pcm.h265"))?;
    assert!(sps_pcm.pcm_enabled);

    for case in CASES {
        let mut dec = Decoder::new();
        dec.push_annexb(case.bytes, Some(0))?;
        dec.flush();
        let frame = dec.next_frame()?;
        assert_eq!(frame.width, case.width, "{}", case.name);
        assert_eq!(frame.height, case.height, "{}", case.name);
        assert_eq!(
            frame.picture().bit_depth_luma,
            case.bit_depth,
            "{}",
            case.name
        );
        let raw = pack_frame_raw(&frame, case.bit_depth)?;
        let digest = sha256_hex(&raw);
        assert_eq!(digest, case.expected_sha256, "mismatch for {}", case.name);
        assert!(matches!(dec.next_frame(), Err(DecodeError::Eof)));
    }
    Ok(())
}

#[test]
fn hostile_truncation_and_budget_rejection() {
    let basic = include_bytes!("fixtures/fc_h265_i8_64x64_basic.h265");
    let mut dec = Decoder::new();
    assert!(
        dec.push_annexb(&basic[..basic.len() - 40], Some(0))
            .is_err()
    );
    assert!(!dec.has_unfinished_picture());

    let pcm = include_bytes!("fixtures/fc_h265_i8_16x16_pcm.h265");
    let mut pcm_dec = Decoder::new();
    assert!(matches!(
        pcm_dec.push_annexb(&pcm[..pcm.len() - 10], Some(0)),
        Err(DecodeError::Truncated(_))
    ));
    assert!(!pcm_dec.has_unfinished_picture());

    let mut tight = Decoder::new();
    tight.set_memory_budget_bytes(1024);
    assert!(matches!(
        tight.push_annexb(basic, Some(0)),
        Err(DecodeError::MemoryLimitExceeded)
    ));
    assert!(!tight.has_unfinished_picture());
}
