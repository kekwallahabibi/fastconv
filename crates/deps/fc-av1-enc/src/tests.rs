use crate::bitwriter::BitWriter;
use crate::cdf::CdfContext;
use crate::color;
use crate::ec::{EcWriter, test_dec::SpecEcReader};
use crate::headers::{build_av1c, select_level_idx};
use crate::prelude::*;
use crate::tables::{
    DEFAULT_COEFF_BASE_CDF, DEFAULT_COEFF_BASE_EOB_CDF, DEFAULT_COEFF_BR_CDF, DEFAULT_DC_SIGN_CDF,
    DEFAULT_EOB_EXTRA_CDF, DEFAULT_EOB_PT_16_CDF, DEFAULT_EOB_PT_64_CDF, DEFAULT_EOB_PT_256_CDF,
    DEFAULT_EOB_PT_1024_CDF, DEFAULT_INTRA_FRAME_Y_MODE_CDF, DEFAULT_TXB_SKIP_CDF,
};
use crate::tx::{TxSize, TxType, ftx2d, itx2d};

#[allow(
    clippy::cast_possible_truncation,
    reason = "deterministic PRNG test outputs are intentionally masked/modulo bounded"
)]
#[test]
fn range_coder_roundtrips_5000_symbols_and_exit_symbol() {
    let mut cdf_enc = CdfContext::from_q_idx(80);
    let mut cdf_dec = cdf_enc.clone();
    let mut ec = EcWriter::with_capacity(64, 1 << 20);
    let mut expected = Vec::new();
    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for i in 0..5000_usize {
        let kind = i % 5;
        let disable = (i / 100) % 2 == 1;
        match kind {
            0 => {
                let s = usize::try_from(next_u64() % 13).unwrap_or(0);
                ec.encode_symbol(
                    s,
                    &mut cdf_enc.intra_frame_y_mode[i % 5][(i * 3) % 5],
                    disable,
                );
                expected.push((0_u8, u32::try_from(s).unwrap_or(0)));
            }
            1 => {
                let s = usize::try_from(next_u64() % 10).unwrap_or(0);
                ec.encode_symbol(s, &mut cdf_enc.partition_w32[i % 4], disable);
                expected.push((1_u8, u32::try_from(s).unwrap_or(0)));
            }
            2 => {
                let b = (next_u64() & 1) != 0;
                ec.write_bool(b);
                expected.push((2_u8, u32::from(b)));
            }
            3 => {
                let v = (next_u64() as u32) & 0x1F;
                ec.write_literal(5, v);
                expected.push((3_u8, v));
            }
            _ => {
                let s = usize::try_from(next_u64() % 4).unwrap_or(0);
                ec.encode_symbol(s, &mut cdf_enc.coeff_base[i % 5][i % 2][i % 42], disable);
                expected.push((4_u8, u32::try_from(s).unwrap_or(0)));
            }
        }
    }
    let bytes = ec.finish().unwrap_or_default();
    assert_ne!(bytes.len(), 0);

    let mut dec = SpecEcReader::new(&bytes);
    for (i, &(kind, exp)) in expected.iter().enumerate() {
        let disable = (i / 100) % 2 == 1;
        let got = match kind {
            0 => u32::try_from(
                dec.read_symbol(&mut cdf_dec.intra_frame_y_mode[i % 5][(i * 3) % 5], disable),
            )
            .unwrap_or(u32::MAX),
            1 => u32::try_from(dec.read_symbol(&mut cdf_dec.partition_w32[i % 4], disable))
                .unwrap_or(u32::MAX),
            2 => u32::from(dec.read_bool()),
            3 => dec.read_literal(5),
            _ => u32::try_from(
                dec.read_symbol(&mut cdf_dec.coeff_base[i % 5][i % 2][i % 42], disable),
            )
            .unwrap_or(u32::MAX),
        };
        assert_eq!(got, exp, "mismatch at symbol {i} kind {kind}");
    }
    assert!(dec.exit_ok(), "AV1 exit_symbol trailing bit check failed");
}

#[test]
fn range_coder_handles_all_short_lengths_and_exit_symbol() {
    for len in 0..=32_usize {
        for pat in 0..=3_u8 {
            let mut ec = EcWriter::with_capacity(16, 4096);
            let mut cdf_e = [8192_u16, 20000, 32768, 0];
            let mut cdf_d = cdf_e;
            let mut syms = Vec::new();
            for i in 0..len {
                let s = usize::from(pat.wrapping_add(u8::try_from(i).unwrap_or(0)) % 3);
                ec.encode_symbol(s, &mut cdf_e, false);
                syms.push(s);
            }
            let bytes = ec.finish().unwrap_or_default();
            let mut dec = SpecEcReader::new(&bytes);
            for (i, &exp) in syms.iter().enumerate() {
                assert_eq!(
                    dec.read_symbol(&mut cdf_d, false),
                    exp,
                    "len={len} pat={pat} idx={i}"
                );
            }
            assert!(
                dec.exit_ok(),
                "exit_ok failed for len={len} pat={pat} bytes={bytes:?}"
            );
        }
    }
}

#[test]
fn forward_and_inverse_transforms_invert_cleanly() {
    let mut rng = 0xDEAD_BEEF_CAFE_BABE_u64;
    let mut next_res = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        #[allow(clippy::cast_possible_wrap)]
        let v = ((rng >> 56) as i64) - 128;
        v
    };
    for tx_sz in [
        TxSize::Tx4x4,
        TxSize::Tx8x8,
        TxSize::Tx16x16,
        TxSize::Tx32x32,
    ] {
        let dim = tx_sz.dim();
        let seg = tx_sz.seg_eob();
        let types: &[TxType] = if tx_sz <= TxSize::Tx16x16 {
            &[
                TxType::DctDct,
                TxType::AdstDct,
                TxType::DctAdst,
                TxType::AdstAdst,
            ]
        } else {
            &[TxType::DctDct]
        };
        for &tt in types {
            let input: Vec<i64> = (0..dim * dim).map(|_| next_res()).collect();
            let mut coeffs = vec![0_i64; seg];
            let mut tmp = vec![0_i64; dim * dim];
            let mut recon = vec![0_i64; dim * dim];
            ftx2d(&input, tx_sz, tt, false, &mut tmp, &mut coeffs);
            itx2d(&coeffs, tx_sz, tt, false, &mut recon);
            let max_err = input
                .iter()
                .zip(recon.iter())
                .map(|(a, b)| (a - b).abs())
                .max()
                .unwrap_or(999);
            assert!(
                max_err <= 2,
                "{tx_sz:?} {tt:?}: max roundtrip error {max_err} > 2"
            );
        }
    }
    // Lossless WHT 4x4 must be bit-exact (error == 0).
    let input: Vec<i64> = (0..16).map(|_| next_res()).collect();
    let mut coeffs = vec![0_i64; 16];
    let mut tmp = vec![0_i64; 16];
    let mut recon = vec![0_i64; 16];
    ftx2d(
        &input,
        TxSize::Tx4x4,
        TxType::DctDct,
        true,
        &mut tmp,
        &mut coeffs,
    );
    itx2d(&coeffs, TxSize::Tx4x4, TxType::DctDct, true, &mut recon);
    assert_eq!(input, recon, "lossless 4x4 WHT must be bit-exact");
}

#[test]
fn bitwriter_latches_cap_overflow() {
    let mut bw = BitWriter::with_capacity(2, 2);
    bw.write_bits(24, 0xAB_CDEF);
    assert!(bw.into_bytes().is_err());
}

#[test]
fn av1c_and_level_selection_match_spec() {
    let mut enc = EncoderConfig::with_speed_preset(8);
    enc.width = 1920;
    enc.height = 1080;
    enc.chroma_sampling = ChromaSampling::Cs420;
    assert_eq!(select_level_idx(1920, 1080, 30, 1), 8); // 4.0
    assert_eq!(select_level_idx(3840, 2160, 30, 1), 12); // 5.0
    let av1c = build_av1c(&enc);
    assert_eq!(av1c, vec![0x81, 0x08, 0x0C, 0x00]);
    enc.chroma_sampling = ChromaSampling::Cs444;
    assert_eq!(build_av1c(&enc), vec![0x81, 0x28, 0x00, 0x00]);
    enc.chroma_sampling = ChromaSampling::Cs400;
    assert_eq!(build_av1c(&enc), vec![0x81, 0x08, 0x1C, 0x00]);
}

#[test]
fn rejects_invalid_configurations() {
    let mut enc = EncoderConfig::with_speed_preset(8);
    enc.width = 0;
    enc.height = 16;
    assert_eq!(
        Config::new()
            .with_encoder_config(enc.clone())
            .new_context::<u8>()
            .err(),
        Some(InvalidConfig::ZeroDimension)
    );
    enc.width = 16;
    enc.bit_depth = 10;
    assert_eq!(
        Config::new()
            .with_encoder_config(enc.clone())
            .new_context::<u8>()
            .err(),
        Some(InvalidConfig::UnsupportedBitDepth(10))
    );
    enc.bit_depth = 8;
    enc.chroma_sampling = ChromaSampling::Cs422;
    assert_eq!(
        Config::new()
            .with_encoder_config(enc.clone())
            .new_context::<u8>()
            .err(),
        Some(InvalidConfig::UnsupportedChromaSampling)
    );
    enc.chroma_sampling = ChromaSampling::Cs420;
    enc.quantizer = 256;
    assert_eq!(
        Config::new()
            .with_encoder_config(enc.clone())
            .new_context::<u8>()
            .err(),
        Some(InvalidConfig::InvalidQuantizer(256))
    );
    enc.quantizer = 100;
    enc.error_resilient = true;
    assert_eq!(
        Config::new()
            .with_encoder_config(enc.clone())
            .new_context::<u8>()
            .err(),
        Some(InvalidConfig::UnsupportedErrorResilient)
    );
    enc.error_resilient = false;
    enc.color_description = Some(color::ColorDescription {
        color_primaries: color::ColorPrimaries::BT709,
        transfer_characteristics: color::TransferCharacteristics::SRGB,
        matrix_coefficients: color::MatrixCoefficients::Identity,
    });
    // Identity RGB requires 4:4:4 full-range (enc is still Cs420/limited here).
    assert_eq!(
        Config::new()
            .with_encoder_config(enc)
            .new_context::<u8>()
            .err(),
        Some(InvalidConfig::InvalidColorDescription)
    );
}

#[test]
fn encodes_with_max_min_quantizer_and_bitrate() -> Result<(), Box<dyn std::error::Error>> {
    // Regression: min_quantizer 241..=255 must not invert the rate-control
    // clamp bound (previously capped at 240, panicking in send_frame).
    let mut enc = EncoderConfig::with_speed_preset(8);
    enc.width = 32;
    enc.height = 32;
    enc.quantizer = 255;
    enc.min_quantizer = 255;
    enc.bitrate = 100_000;
    let mut ctx = Config::new().with_encoder_config(enc).new_context::<u8>()?;
    let mut frame = ctx.new_frame();
    for (pi, plane) in frame.planes.iter_mut().enumerate() {
        for (r, row) in plane.rows_iter_mut().enumerate() {
            for (c, px) in row.iter_mut().enumerate() {
                *px = u8::try_from((r * 3 + c * 5 + pi * 60) % 256).unwrap_or(0);
            }
        }
    }
    ctx.send_frame(frame)?;
    ctx.flush();
    assert_ne!(ctx.receive_packet()?.data.len(), 0);
    Ok(())
}

#[test]
fn encodes_identity_rgb_444_still() -> Result<(), Box<dyn std::error::Error>> {
    let mut enc = EncoderConfig::with_speed_preset(8);
    enc.width = 64;
    enc.height = 64;
    enc.chroma_sampling = ChromaSampling::Cs444;
    enc.pixel_range = color::PixelRange::Full;
    enc.still_picture = true;
    enc.quantizer = 64;
    enc.color_description = Some(color::ColorDescription {
        color_primaries: color::ColorPrimaries::BT709,
        transfer_characteristics: color::TransferCharacteristics::SRGB,
        matrix_coefficients: color::MatrixCoefficients::Identity,
    });
    let mut ctx = Config::new().with_encoder_config(enc).new_context::<u8>()?;
    let mut frame = ctx.new_frame();
    for (pi, plane) in frame.planes.iter_mut().enumerate() {
        let ph = plane.cfg.height;
        let pw = plane.cfg.width;
        for (r, row) in plane.rows_iter_mut().take(ph).enumerate() {
            for (c, px) in row.iter_mut().take(pw).enumerate() {
                *px = u8::try_from((r * 3 + c * 5 + pi * 60) % 256).unwrap_or(0);
            }
        }
    }
    ctx.send_frame(frame)?;
    ctx.flush();
    let pkt = ctx.receive_packet()?;
    assert_ne!(pkt.data.len(), 0);
    Ok(())
}

#[test]
fn encodes_still_odd_dimensions_and_all_chroma_modes() -> Result<(), Box<dyn std::error::Error>> {
    for &(w, h) in &[(1, 1), (15, 17), (16, 12), (53, 37), (64, 48), (160, 120)] {
        for chroma in [
            ChromaSampling::Cs420,
            ChromaSampling::Cs444,
            ChromaSampling::Cs400,
        ] {
            let mut enc = EncoderConfig::with_speed_preset(8);
            enc.width = w;
            enc.height = h;
            enc.chroma_sampling = chroma;
            enc.still_picture = true;
            enc.quantizer = 64;
            let mut ctx = Config::new()
                .with_encoder_config(enc)
                .with_threads(2)
                .new_context::<u8>()?;
            let mut frame = ctx.new_frame();
            for (pi, plane) in frame.planes.iter_mut().enumerate() {
                let ph = plane.cfg.height;
                let pw = plane.cfg.width;
                for (r, row) in plane.rows_iter_mut().take(ph).enumerate() {
                    for (c, px) in row.iter_mut().take(pw).enumerate() {
                        *px = u8::try_from((r * 7 + c * 11 + pi * 53) % 256).unwrap_or(0);
                    }
                }
            }
            ctx.send_frame(frame)?;
            ctx.flush();
            let pkt = ctx.receive_packet()?;
            assert_eq!(pkt.frame_type, FrameType::KEY);
            assert_ne!(pkt.data.len(), 0);
            assert_eq!(
                ctx.receive_packet().err(),
                Some(EncoderStatus::LimitReached)
            );
        }
    }
    Ok(())
}

#[test]
fn encodes_inter_video_sequence_with_rate_control() -> Result<(), Box<dyn std::error::Error>> {
    let mut enc = EncoderConfig::with_speed_preset(8);
    enc.width = 64;
    enc.height = 48;
    enc.chroma_sampling = ChromaSampling::Cs420;
    enc.still_picture = false;
    enc.bitrate = 200_000;
    enc.min_key_frame_interval = 4;
    enc.max_key_frame_interval = 4;
    enc.time_base = Rational::new(1, 30);
    let mut ctx = Config::new()
        .with_encoder_config(enc)
        .with_threads(1)
        .new_context::<u8>()?;
    let mut types = Vec::new();
    for fi in 0..8_usize {
        let mut frame = ctx.new_frame();
        for (r, row) in frame.planes[0].rows_iter_mut().take(48).enumerate() {
            for (c, px) in row.iter_mut().take(64).enumerate() {
                *px = u8::try_from((r + c + fi * 4) % 256).unwrap_or(0);
            }
        }
        ctx.send_frame(frame)?;
        let pkt = ctx.receive_packet()?;
        types.push(pkt.frame_type);
        assert_ne!(pkt.data.len(), 0);
    }
    ctx.flush();
    assert_eq!(
        ctx.receive_packet().err(),
        Some(EncoderStatus::LimitReached)
    );
    assert_eq!(types[0], FrameType::KEY);
    assert_eq!(types[1], FrameType::INTER);
    assert_eq!(types[4], FrameType::KEY);
    Ok(())
}

#[test]
fn default_cdfs_end_with_top_and_zero_count() {
    assert_eq!(DEFAULT_INTRA_FRAME_Y_MODE_CDF[0][0][12], 32768);
    assert_eq!(DEFAULT_INTRA_FRAME_Y_MODE_CDF[0][0][13], 0);
    assert_eq!(DEFAULT_TXB_SKIP_CDF[0][0][0][1], 32768);
    assert_eq!(DEFAULT_EOB_PT_16_CDF[0][0][0][4], 32768);
    assert_eq!(DEFAULT_EOB_PT_64_CDF[0][0][0][6], 32768);
    assert_eq!(DEFAULT_EOB_PT_256_CDF[0][0][0][8], 32768);
    assert_eq!(DEFAULT_EOB_PT_1024_CDF[0][0][10], 32768);
    assert_eq!(DEFAULT_EOB_EXTRA_CDF[0][0][0][0][1], 32768);
    assert_eq!(DEFAULT_DC_SIGN_CDF[0][0][0][1], 32768);
    assert_eq!(DEFAULT_COEFF_BASE_EOB_CDF[0][0][0][0][2], 32768);
    assert_eq!(DEFAULT_COEFF_BASE_CDF[0][0][0][0][3], 32768);
    assert_eq!(DEFAULT_COEFF_BR_CDF[0][0][0][0][3], 32768);
}

fn write_ivf(
    path: &std::path::Path,
    w: u16,
    h: u16,
    fps_num: u32,
    fps_den: u32,
    packets: &[Vec<u8>],
) -> std::io::Result<()> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"DKIF");
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf.extend_from_slice(&32_u16.to_le_bytes());
    buf.extend_from_slice(b"AV01");
    buf.extend_from_slice(&w.to_le_bytes());
    buf.extend_from_slice(&h.to_le_bytes());
    buf.extend_from_slice(&fps_num.to_le_bytes());
    buf.extend_from_slice(&fps_den.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(packets.len()).unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    for (i, p) in packets.iter().enumerate() {
        buf.extend_from_slice(&u32::try_from(p.len()).unwrap_or(0).to_le_bytes());
        buf.extend_from_slice(&(i as u64).to_le_bytes());
        buf.extend_from_slice(p);
    }
    std::fs::write(path, buf)
}

type OracleCase = (
    &'static str,
    usize,
    usize,
    ChromaSampling,
    bool,
    usize,
    usize,
    usize,
);

#[allow(
    clippy::too_many_lines,
    reason = "enumerates the external dual-decoder IVF validation matrix"
)]
#[test]
#[ignore = "writes IVF bitstreams to FC_AV1_DUMP_DIR for external decoder validation"]
fn dump_ivf_samples_for_external_oracle() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::var("FC_AV1_DUMP_DIR")?);
    std::fs::create_dir_all(&dir)?;

    let cases: &[OracleCase] = &[
        ("still_420_1x1", 1, 1, ChromaSampling::Cs420, true, 64, 1, 1),
        (
            "still_420_15x17",
            15,
            17,
            ChromaSampling::Cs420,
            true,
            64,
            1,
            1,
        ),
        (
            "still_420_53x37",
            53,
            37,
            ChromaSampling::Cs420,
            true,
            64,
            1,
            1,
        ),
        (
            "still_420_256x256_tiles",
            256,
            256,
            ChromaSampling::Cs420,
            true,
            64,
            4,
            1,
        ),
        (
            "still_444_64x48",
            64,
            48,
            ChromaSampling::Cs444,
            true,
            64,
            1,
            1,
        ),
        (
            "still_444_lossless_64x64",
            64,
            64,
            ChromaSampling::Cs444,
            true,
            0,
            1,
            1,
        ),
        (
            "still_444_128x128",
            128,
            128,
            ChromaSampling::Cs444,
            true,
            40,
            1,
            1,
        ),
        (
            "still_400_53x37",
            53,
            37,
            ChromaSampling::Cs400,
            true,
            64,
            1,
            1,
        ),
        (
            "still_420_lossless_32x32",
            32,
            32,
            ChromaSampling::Cs420,
            true,
            0,
            1,
            1,
        ),
        (
            "still_420_q40_320x240",
            320,
            240,
            ChromaSampling::Cs420,
            true,
            40,
            2,
            1,
        ),
        (
            "still_420_q100_320x240",
            320,
            240,
            ChromaSampling::Cs420,
            true,
            100,
            2,
            1,
        ),
        (
            "still_444_identity_lossless_64x64",
            64,
            64,
            ChromaSampling::Cs444,
            true,
            0,
            1,
            1,
        ),
        (
            "video_420_160x120_12f",
            160,
            120,
            ChromaSampling::Cs420,
            false,
            80,
            1,
            12,
        ),
        (
            "video_420_256x192_tiles_10f",
            256,
            192,
            ChromaSampling::Cs420,
            false,
            90,
            4,
            10,
        ),
    ];

    for &(name, w, h, chroma, still, q, tiles, nframes) in cases {
        let mut enc = EncoderConfig::with_speed_preset(8);
        enc.width = w;
        enc.height = h;
        enc.chroma_sampling = chroma;
        enc.still_picture = still;
        enc.quantizer = q;
        enc.tiles = tiles;
        enc.max_key_frame_interval = 6;
        enc.min_key_frame_interval = 1;
        enc.time_base = Rational::new(1, 30);
        enc.pixel_range = color::PixelRange::Full;
        if !chroma.is_monochrome() {
            // The identity case exercises the implied-full-range
            // `color_config` branch (no `color_range` bit coded); a decoder
            // desync there fails the external-oracle decode/pixel check.
            let matrix = if name == "still_444_identity_lossless_64x64" {
                color::MatrixCoefficients::Identity
            } else {
                color::MatrixCoefficients::BT601
            };
            enc.color_description = Some(color::ColorDescription {
                color_primaries: color::ColorPrimaries::BT709,
                transfer_characteristics: color::TransferCharacteristics::SRGB,
                matrix_coefficients: matrix,
            });
        }
        let mut ctx = Config::new()
            .with_encoder_config(enc)
            .with_threads(tiles.max(1))
            .new_context::<u8>()?;
        let mut pkts = Vec::new();
        for fi in 0..nframes {
            let mut frame = ctx.new_frame();
            for (pi, plane) in frame.planes.iter_mut().enumerate() {
                let ph = plane.cfg.height;
                let pw = plane.cfg.width;
                for (r, row) in plane.rows_iter_mut().take(ph).enumerate() {
                    for (c, px) in row.iter_mut().take(pw).enumerate() {
                        *px = u8::try_from((r * 3 + c * 5 + fi * 4 + pi * 60) % 256).unwrap_or(0);
                    }
                }
            }
            ctx.send_frame(frame)?;
            pkts.push(ctx.receive_packet()?.data);
        }
        ctx.flush();
        write_ivf(
            &dir.join(format!("{name}.ivf")),
            u16::try_from(w)?,
            u16::try_from(h)?,
            30,
            1,
            &pkts,
        )?;
    }
    Ok(())
}
