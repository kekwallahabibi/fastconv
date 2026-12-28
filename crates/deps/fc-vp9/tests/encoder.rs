#![cfg(all(feature = "encoder", feature = "decoder"))]
//! Encoder roundtrip: encode synthetic 4:2:0 frames with `Vp9Encoder`
//! and decode them back with `Vp9Decoder`. Lossless (qindex 0) must be
//! bit-exact; lossy must stay within a small mean-absolute-error bound.

use fc_vp9::{Error, Vp9Decoder, Vp9Encoder, Vp9EncoderConfig};

fn synthetic_frame(width: usize, height: usize, phase: usize) -> ([Vec<u8>; 3], [usize; 3]) {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut y = vec![0_u8; width * height];
    for (yy, row) in y.chunks_exact_mut(width).enumerate() {
        for (xx, px) in row.iter_mut().enumerate() {
            let v = 128 + i32::try_from((xx * 3 + yy * 5 + phase * 7) % 61).unwrap_or(0) - 30;
            *px = u8::try_from(v.clamp(0, 255)).unwrap_or(0);
        }
    }
    let mut u = vec![0_u8; cw * ch];
    let mut v = vec![0_u8; cw * ch];
    for (i, (uu, vv)) in u.iter_mut().zip(&mut v).enumerate() {
        *uu = u8::try_from((90 + (i % 37)) % 256).unwrap_or(0);
        *vv = u8::try_from((170 + (i % 53)) % 256).unwrap_or(0);
    }
    ([y, u, v], [width, cw, cw])
}

fn roundtrip(
    width: usize,
    height: usize,
    qindex: u32,
    frames: usize,
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let mut encoder = Vp9Encoder::default();
    encoder.configure(&Vp9EncoderConfig {
        qindex: Some(qindex),
        ..Vp9EncoderConfig::default()
    })?;
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut sources: Vec<Vec<u8>> = Vec::new();
    for f in 0..frames {
        let (planes, strides) = synthetic_frame(width, height, f);
        let mut flat: Vec<u8> = Vec::new();
        for plane in &planes {
            flat.extend_from_slice(plane);
        }
        sources.push(flat);
        encoder.push_frame(
            [&planes[0], &planes[1], &planes[2]],
            strides,
            u32::try_from(width).unwrap_or(0),
            u32::try_from(height).unwrap_or(0),
        )?;
        loop {
            match encoder.next_packet() {
                Ok(packet) => packets.push(packet.data.clone()),
                Err(Error::Again | Error::Eof) => break,
                Err(err) => return Err(format!("encode frame {f}: {err}").into()),
            }
        }
    }
    encoder.flush();
    loop {
        match encoder.next_packet() {
            Ok(packet) => packets.push(packet.data.clone()),
            Err(Error::Again | Error::Eof) => break,
            Err(err) => return Err(format!("encode flush: {err}").into()),
        }
    }
    assert_eq!(packets.len(), frames, "one packet per frame expected");

    let mut decoder = Vp9Decoder::new();
    let mut decoded_frames: Vec<Vec<u8>> = Vec::new();
    for (pkt_idx, packet) in packets.iter().enumerate() {
        decoder.push(packet, Some(i64::try_from(pkt_idx).unwrap_or(0)))?;
        loop {
            match decoder.next_frame() {
                Ok(frame) => {
                    assert_eq!(frame.width as usize, width);
                    assert_eq!(frame.height as usize, height);
                    assert_eq!(frame.bit_depth, 8);
                    let mut flat: Vec<u8> = Vec::new();
                    for plane in &frame.planes {
                        flat.extend_from_slice(plane);
                    }
                    decoded_frames.push(flat);
                }
                Err(Error::Again | Error::Eof) => break,
                Err(err) => return Err(format!("decode frame {pkt_idx}: {err}").into()),
            }
        }
    }
    decoder.flush();
    loop {
        match decoder.next_frame() {
            Ok(frame) => {
                let mut flat: Vec<u8> = Vec::new();
                for plane in &frame.planes {
                    flat.extend_from_slice(plane);
                }
                decoded_frames.push(flat);
            }
            Err(Error::Again | Error::Eof) => break,
            Err(err) => return Err(format!("decode flush: {err}").into()),
        }
    }
    assert_eq!(
        decoded_frames.len(),
        frames,
        "decoded_frames frame count mismatch"
    );
    let _ = sources;
    Ok(decoded_frames)
}

#[test]
fn lossless_roundtrip_is_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (64_usize, 48_usize);
    let decoded_frames = roundtrip(64, 48, 0, 2)?;
    for (f, got) in decoded_frames.iter().enumerate() {
        let (planes, _) = synthetic_frame(width, height, f);
        let mut want: Vec<u8> = Vec::new();
        for plane in &planes {
            want.extend_from_slice(plane);
        }
        assert_eq!(got, &want, "lossless frame {f} must roundtrip bit-exact");
    }
    Ok(())
}

/// Widths above one 64px superblock exercise the tile-left-neighbor state
/// across superblock boundaries (regression: tile start reset per SB).
#[test]
fn lossless_roundtrip_wider_than_one_superblock() -> Result<(), Box<dyn std::error::Error>> {
    for (width, height) in [(72_usize, 48_usize), (128, 96), (192, 64)] {
        let decoded_frames = roundtrip(width, height, 0, 2)?;
        for (f, got) in decoded_frames.iter().enumerate() {
            let (planes, _) = synthetic_frame(width, height, f);
            let mut want: Vec<u8> = Vec::new();
            for plane in &planes {
                want.extend_from_slice(plane);
            }
            assert_eq!(
                got, &want,
                "lossless {width}x{height} frame {f} must roundtrip bit-exact"
            );
        }
    }
    Ok(())
}

#[test]
fn lossy_roundtrip_stays_close() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (64_usize, 48_usize);
    let decoded_frames = roundtrip(64, 48, 80, 2)?;
    for (f, got) in decoded_frames.iter().enumerate() {
        let (planes, _) = synthetic_frame(width, height, f);
        let mut want: Vec<u8> = Vec::new();
        for plane in &planes {
            want.extend_from_slice(plane);
        }
        assert_eq!(got.len(), want.len());
        let mae: f64 = got
            .iter()
            .zip(&want)
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / f64::from(u32::try_from(got.len()).unwrap_or(0));
        assert!(
            mae < 6.0,
            "lossy frame {f} mean abs error {mae} exceeds bound"
        );
    }
    Ok(())
}
