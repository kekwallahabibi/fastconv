#![cfg(feature = "decoder")]
//! Oracle test: decode libvpx-produced IVF streams and compare every frame
//! byte-for-byte against the reference decoder's own decode. Gated on `FC_VP9_ORACLE_DIR`
//! (skipped when unset) so normal `cargo test` stays hermetic.

use fc_vp9::{Error, Vp9Decoder};

fn read_ivf_frames(path: &str) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    if data.len() < 32 {
        return Err("short IVF".into());
    }
    let mut frames = Vec::new();
    let mut pos = 32_usize;
    while pos + 12 <= data.len() {
        let size =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 12;
        if pos + size > data.len() {
            break;
        }
        frames.push(data[pos..pos + size].to_vec());
        pos += size;
    }
    Ok(frames)
}

fn check_file(ivf: &str, yuv: &str, w: usize, h: usize) -> Result<(), Box<dyn std::error::Error>> {
    let frames = read_ivf_frames(ivf)?;
    let reference = std::fs::read(yuv)?;
    let frame_bytes = w * h * 3 / 2;
    if reference.is_empty() || reference.len() % frame_bytes != 0 {
        return Err(format!(
            "reference {yuv} length {} is not a positive multiple of frame size {frame_bytes}",
            reference.len()
        )
        .into());
    }
    let ref_frames = reference.len() / frame_bytes;
    if ref_frames == 0 {
        return Err(format!("reference {yuv} contains no frames").into());
    }
    eprintln!(
        "{ivf}: {} coded frames, {} reference frames",
        frames.len(),
        ref_frames
    );
    let mut decoder = Vp9Decoder::new();
    let mut decoded_frames: Vec<Vec<u8>> = Vec::new();
    for (pkt_idx, frame_data) in frames.iter().enumerate() {
        decoder.push(frame_data, Some(i64::try_from(pkt_idx).unwrap_or(0)))?;
        loop {
            match decoder.next_frame() {
                Ok(frame) => {
                    assert_eq!(frame.width as usize, w);
                    assert_eq!(frame.height as usize, h);
                    let mut bytes = Vec::new();
                    for plane in &frame.planes {
                        bytes.extend_from_slice(plane);
                    }
                    decoded_frames.push(bytes);
                }
                Err(Error::Again | Error::Eof) => break,
                Err(err) => return Err(format!("frame {pkt_idx}: {err}").into()),
            }
        }
    }
    decoder.flush();
    loop {
        match decoder.next_frame() {
            Ok(frame) => {
                let mut bytes = Vec::new();
                for plane in &frame.planes {
                    bytes.extend_from_slice(plane);
                }
                decoded_frames.push(bytes);
            }
            Err(Error::Again | Error::Eof) => break,
            Err(err) => return Err(format!("flush drain: {err}").into()),
        }
    }
    if decoded_frames.is_empty() {
        return Err(format!("no frames decoded from {ivf}").into());
    }
    assert_eq!(
        decoded_frames.len(),
        ref_frames,
        "decoded_frames frame count mismatch for {ivf}"
    );
    for (i, (got, want)) in decoded_frames
        .iter()
        .zip(reference.chunks(frame_bytes))
        .enumerate()
    {
        if got != want {
            let diff: usize = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
            let first = got
                .iter()
                .zip(want.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "decoded_frames frame {i} differs from reference at byte {first} \
                 (got {}, want {}), {diff} differing bytes",
                got[first], want[first]
            )
            .into());
        }
    }
    eprintln!(
        "{ivf}: {} frames bit-exact vs reference",
        decoded_frames.len()
    );
    Ok(())
}

#[test]
fn oracle_corpus() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(dir) = std::env::var("FC_VP9_ORACLE_DIR") else {
        eprintln!("FC_VP9_ORACLE_DIR unset; skipping oracle test");
        return Ok(());
    };
    check_file(
        &format!("{dir}/test320.ivf"),
        &format!("{dir}/ref320.yuv"),
        320,
        240,
    )?;
    Ok(())
}
