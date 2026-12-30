//! Self-contained unit tests for `fc-av1-dec` (no external tools or env vars).

use fc_av1_dec::{ColorRange, Decoder, Error, MatrixCoefficients, PixelLayout, Planes, Settings};

const PHOTO_8X8_OBU: &[u8] = &[
    18, 0, 10, 5, 24, 8, 191, 108, 2, 50, 24, 26, 0, 0, 0, 80, 0, 0, 0, 60, 81, 121, 237, 200, 111,
    27, 55, 220, 176, 48, 17, 181, 50, 223, 56,
];

const EXPECTED_8X8_Y: &[u8] = &[
    73, 77, 84, 94, 105, 114, 122, 126, 89, 93, 100, 110, 121, 130, 138, 142, 109, 113, 121, 130,
    141, 150, 158, 162, 123, 127, 134, 144, 154, 164, 172, 176, 147, 151, 158, 168, 179, 188, 196,
    200, 152, 156, 164, 173, 184, 193, 201, 205, 60, 64, 72, 82, 92, 102, 109, 113, 68, 72, 79, 89,
    100, 109, 117, 121,
];

const EXPECTED_8X8_U: &[u8] = &[
    125, 153, 158, 137, 104, 118, 123, 117, 105, 99, 104, 118, 154, 132, 137, 167,
];

const EXPECTED_8X8_V: &[u8] = &[
    114, 134, 163, 183, 92, 112, 142, 161, 71, 91, 120, 140, 124, 144, 174, 194,
];

#[test]
fn decodes_embedded_8x8_keyframe_bit_exact() -> fc_av1_dec::Result<()> {
    let mut decoder = Decoder::new()?;
    let frame = decoder
        .decode(PHOTO_8X8_OBU)?
        .ok_or_else(|| Error::InvalidData("expected decoded 8x8 frame".to_owned()))?;
    assert_eq!(frame.width(), 8);
    assert_eq!(frame.height(), 8);
    assert_eq!(frame.bit_depth(), 8);
    assert_eq!(frame.pixel_layout(), PixelLayout::I420);
    assert_eq!(frame.color_info().color_range, ColorRange::Limited);
    assert_eq!(
        frame.color_info().matrix_coefficients,
        MatrixCoefficients::Unspecified
    );

    let Planes::Depth8(planes) = frame.planes() else {
        return Err(Error::InvalidData("expected 8-bit planes".to_owned()));
    };
    let y = planes.y();
    assert_eq!((y.width(), y.height()), (8, 8));
    assert_eq!(y.row(8), []);
    let mut got_y = Vec::new();
    for row in y.rows() {
        got_y.extend_from_slice(row);
    }
    assert_eq!(got_y, EXPECTED_8X8_Y);

    let u = planes
        .u()
        .ok_or_else(|| Error::InvalidData("missing U plane".to_owned()))?;
    let v = planes
        .v()
        .ok_or_else(|| Error::InvalidData("missing V plane".to_owned()))?;
    let mut got_u = Vec::new();
    let mut got_v = Vec::new();
    for row in u.rows() {
        got_u.extend_from_slice(row);
    }
    for row in v.rows() {
        got_v.extend_from_slice(row);
    }
    assert_eq!(got_u, EXPECTED_8X8_U);
    assert_eq!(got_v, EXPECTED_8X8_V);
    assert!(decoder.get_frame()?.is_none());
    assert!(decoder.flush()?.is_empty());
    Ok(())
}

#[test]
fn empty_and_truncated_inputs_are_safe() -> fc_av1_dec::Result<()> {
    let mut decoder = Decoder::new()?;
    assert!(decoder.decode(&[])?.is_none());
    assert!(decoder.get_frame()?.is_none());
    assert!(decoder.flush()?.is_empty());

    for len in 1..PHOTO_8X8_OBU.len() {
        let mut d = Decoder::new()?;
        // Truncated packet must either return Err or cleanly return None without panicking.
        let _res = d.decode(&PHOTO_8X8_OBU[..len]);
    }
    Ok(())
}

#[test]
fn malformed_obu_size_and_frame_size_limit_rejected() -> fc_av1_dec::Result<()> {
    // OBU with has_size_field=1 claiming 0xFFFF bytes on a 3-byte buffer.
    let mut decoder = Decoder::new()?;
    assert!(matches!(
        decoder.decode(&[0x0A, 0xFF, 0x7F, 0x00]),
        Err(Error::InvalidData(_))
    ));

    // OBU with forbidden bit set (0x80).
    let mut decoder2 = Decoder::new()?;
    assert!(matches!(
        decoder2.decode(&[0x8A, 0x01, 0x00]),
        Err(Error::InvalidData(_))
    ));

    // Enforce frame_size_limit below 8x8 = 64 pixels.
    let settings = Settings {
        threads: 1,
        frame_size_limit: 32,
        max_frame_delay: 1,
        memory_limit_bytes: 0,
    };
    let mut limited = Decoder::with_settings(settings)?;
    assert!(matches!(
        limited.decode(PHOTO_8X8_OBU),
        Err(Error::ResourceLimit(_))
    ));
    Ok(())
}

#[test]
fn settings_threads_zero_accepted_and_max_frame_delay_validated() {
    let auto = Settings {
        threads: 0,
        frame_size_limit: 0,
        max_frame_delay: 1,
        memory_limit_bytes: 0,
    };
    assert!(Decoder::with_settings(auto).is_ok());
    let bad = Settings {
        threads: 1,
        frame_size_limit: 0,
        max_frame_delay: 65,
        memory_limit_bytes: 0,
    };
    assert!(matches!(
        Decoder::with_settings(bad),
        Err(Error::InvalidSettings(_))
    ));
}

#[test]
fn flush_resets_sequence_and_frame_id_length_is_capped() -> fc_av1_dec::Result<()> {
    let mut decoder = Decoder::new()?;
    assert!(decoder.decode(PHOTO_8X8_OBU)?.is_some());
    assert!(decoder.flush()?.is_empty());
    // Frame OBU alone (offset 9: 0x32, size 24) must fail after flush cleared sequence header.
    let frame_only = &PHOTO_8X8_OBU[9..];
    assert_eq!(frame_only[0], 0x32);
    assert!(matches!(
        decoder.decode(frame_only),
        Err(Error::InvalidData(msg)) if msg.contains("sequence header")
    ));

    // SequenceHeader with frame_id_numbers_present_flag=1, delta=15 (17), add=7 (8) -> len=25 > 16.
    // Bits: profile(3)=0, still(1)=0, rsh(1)=0, timing(1)=0, idd(1)=0, op_cnt(5)=0,
    // op_idc(12)=0, level(5)=0, fw_bits(4)=0, fh_bits(4)=0, max_w(1)=0, max_h(1)=0,
    // fid_present(1)=1 (bit 39), delta(4)=15 (bits 40..43), add(3)=7 (bits 44..46).
    let bad_fid = &[0x0A, 0x06, 0x00, 0x00, 0x00, 0x00, 0x01, 0xFE];
    let mut d2 = Decoder::new()?;
    assert!(matches!(
        d2.decode(bad_fid),
        Err(Error::InvalidData(msg)) if msg.contains("frame_id_length")
    ));
    Ok(())
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn decodes_intrabc_256x256_bit_exact_against_libdav1d_and_libaom() -> fc_av1_dec::Result<()> {
    const IBC_OBU: &[u8] = include_bytes!("intrabc_256x256.obu");
    let mut decoder = Decoder::new()?;
    let frame = decoder
        .decode(IBC_OBU)?
        .ok_or_else(|| Error::InvalidData("expected decoded intrabc frame".to_owned()))?;
    assert_eq!((frame.width(), frame.height()), (256, 256));
    assert_eq!(frame.bit_depth(), 8);
    assert_eq!(frame.pixel_layout(), PixelLayout::I420);
    let Planes::Depth8(planes) = frame.planes() else {
        return Err(Error::InvalidData("expected 8-bit planes".to_owned()));
    };
    let mut y = Vec::new();
    for row in planes.y().rows() {
        y.extend_from_slice(row);
    }
    let mut u = Vec::new();
    for row in planes
        .u()
        .ok_or_else(|| Error::InvalidData("missing U plane".to_owned()))?
        .rows()
    {
        u.extend_from_slice(row);
    }
    let mut v = Vec::new();
    for row in planes
        .v()
        .ok_or_else(|| Error::InvalidData("missing V plane".to_owned()))?
        .rows()
    {
        v.extend_from_slice(row);
    }
    // Reference FNV-1a-64 hashes verified identical on libdav1d and libaom-av1 (ffmpeg n9.1).
    assert_eq!(fnv1a_64(&y), 0x91a0_3d29_46fd_c7b1);
    assert_eq!(fnv1a_64(&u), 0x9349_a227_9c5e_e535);
    assert_eq!(fnv1a_64(&v), 0x4f94_94d3_6e1c_e7db);
    Ok(())
}

#[test]
fn decodes_i444_64x64_chroma_tx_clamped_bit_exact_against_libdav1d_and_libaom()
-> fc_av1_dec::Result<()> {
    // Regression for AV1 §5.11.34 get_tx_size(): 4:4:4/4:2:2 chroma blocks
    // with 64-sample sides must clamp transform sizes to 32 (e.g. TX_64X64 ->
    // TX_32X32) instead of decoding a single 64x64 chroma transform block.
    const SOLID_137X95_444_OBU: &[u8] = &[
        0x0a, 0x09, 0x38, 0x1d, 0xa2, 0x2f, 0x36, 0x81, 0x01, 0x00, 0xc8, 0x32, 0x18, 0x11, 0x40,
        0x00, 0x00, 0x12, 0x00, 0x00, 0x10, 0x00, 0xad, 0x38, 0x49, 0x40, 0x9b, 0xb0, 0x3a, 0x7b,
        0xae, 0xd4, 0x2b, 0x22, 0x60, 0xa7, 0xea,
    ];
    let mut decoder = Decoder::new()?;
    let frame = decoder
        .decode(SOLID_137X95_444_OBU)?
        .ok_or_else(|| Error::InvalidData("expected decoded 137x95 I444 frame".to_owned()))?;
    assert_eq!((frame.width(), frame.height()), (137, 95));
    assert_eq!(frame.pixel_layout(), PixelLayout::I444);
    let Planes::Depth8(planes) = frame.planes() else {
        return Err(Error::InvalidData("expected 8-bit planes".to_owned()));
    };
    let mut y = Vec::new();
    for row in planes.y().rows() {
        y.extend_from_slice(row);
    }
    let mut u = Vec::new();
    for row in planes
        .u()
        .ok_or_else(|| Error::InvalidData("missing U plane".to_owned()))?
        .rows()
    {
        u.extend_from_slice(row);
    }
    let mut v = Vec::new();
    for row in planes
        .v()
        .ok_or_else(|| Error::InvalidData("missing V plane".to_owned()))?
        .rows()
    {
        v.extend_from_slice(row);
    }
    assert_eq!(fnv1a_64(&y), 0x2440_841d_5889_9115);
    assert_eq!(fnv1a_64(&u), 0xc2d5_92db_ca81_e309);
    assert_eq!(fnv1a_64(&v), 0x7c15_3a84_d3b6_764d);
    Ok(())
}
