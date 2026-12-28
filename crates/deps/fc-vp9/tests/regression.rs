//! Regression tests for the Tier-3 OCR findings on the `fc-vp9` swap:
//! pre-allocation dimension validation, `CS_RGB` rejection on profile 0,
//! encoder multi-tile width rejection, and superframe last-displayable
//! suppression.

use fc_vp9::{Error, Vp9Decoder, Vp9Encoder, Vp9EncoderConfig};

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            nbits: 0,
        }
    }

    fn write(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.cur = (self.cur << 1) | ((value >> i) & 1) as u8;
            self.nbits += 1;
            if self.nbits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.nbits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Minimal profile-0 keyframe uncompressed header (MSB-first fixed bits).
fn keyframe_header(width: u32, height: u32, color_space: u32) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write(2, 2); // frame marker
    bw.write(0, 1); // profile low
    bw.write(0, 1); // profile high
    bw.write(0, 1); // show_existing_frame = 0
    bw.write(0, 1); // frame_type = key
    bw.write(1, 1); // show_frame
    bw.write(0, 1); // error_resilient = 0
    for byte in [0x49_u8, 0x83, 0x42] {
        bw.write(u32::from(byte), 8); // frame sync code
    }
    bw.write(color_space, 3);
    if color_space != 7 {
        bw.write(0, 1); // color_range
    }
    bw.write(width.saturating_sub(1), 16);
    bw.write(height.saturating_sub(1), 16);
    bw.finish()
}

fn decode_first_error(pkt: &[u8]) -> Result<Error, Box<dyn std::error::Error>> {
    let mut decoder = Vp9Decoder::new();
    decoder.push(pkt, None)?;
    match decoder.next_frame() {
        Ok(_) => Err("expected a decode error, got a frame".into()),
        Err(err) => Ok(err),
    }
}

#[test]
fn oversized_keyframe_header_is_rejected_before_allocation()
-> Result<(), Box<dyn std::error::Error>> {
    let pkt = keyframe_header(65535, 65535, 0);
    let err = decode_first_error(&pkt)?;
    assert!(
        matches!(err, Error::InvalidData(_)),
        "expected InvalidData, got {err:?}"
    );
    Ok(())
}

#[test]
fn cs_rgb_on_profile_0_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let pkt = keyframe_header(64, 48, 7);
    let err = decode_first_error(&pkt)?;
    assert!(
        matches!(err, Error::InvalidData(_)),
        "expected InvalidData, got {err:?}"
    );
    Ok(())
}

#[test]
fn encoder_rejects_width_above_single_tile_limit() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (4097_usize, 64_usize);
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let y = vec![128_u8; width * height];
    let u = vec![128_u8; cw * ch];
    let v = vec![128_u8; cw * ch];
    let mut encoder = Vp9Encoder::default();
    encoder.configure(&Vp9EncoderConfig::default())?;
    let result = encoder.push_frame(
        [&y, &u, &v],
        [width, cw, cw],
        u32::try_from(width).unwrap_or(0),
        u32::try_from(height).unwrap_or(0),
    );
    match result {
        Ok(()) => Err("width > 4096 must be rejected until multi-tile emit exists".into()),
        Err(err) => {
            assert!(
                matches!(&err, Error::InvalidData(msg) if msg.contains("4096")),
                "expected the multi-tile InvalidData, got {err:?}"
            );
            Ok(())
        }
    }
}

fn encode_one_packet(phase: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (width, height) = (64_usize, 48_usize);
    let cw = width / 2;
    let ch = height / 2;
    let mut y = vec![0_u8; width * height];
    for (yy, row) in y.chunks_exact_mut(width).enumerate() {
        for (xx, px) in row.iter_mut().enumerate() {
            *px = u8::try_from(100 + ((xx * 3 + yy * 5 + phase * 11) % 61)).unwrap_or(0);
        }
    }
    let u = vec![90_u8; cw * ch];
    let v = vec![170_u8; cw * ch];
    let mut encoder = Vp9Encoder::default();
    encoder.configure(&Vp9EncoderConfig::default())?;
    encoder.push_frame(
        [&y, &u, &v],
        [width, cw, cw],
        u32::try_from(width).unwrap_or(0),
        u32::try_from(height).unwrap_or(0),
    )?;
    match encoder.next_packet() {
        Ok(packet) => Ok(packet.data),
        Err(Error::Again | Error::Eof) => Err("expected an encoded packet".into()),
        Err(err) => Err(format!("encode failed: {err}").into()),
    }
}

#[test]
fn superframe_emits_only_last_shown_layer() -> Result<(), Box<dyn std::error::Error>> {
    let p1 = encode_one_packet(1)?;
    let p2 = encode_one_packet(2)?;
    // Superframe index: 2 frames, 2 size bytes each (little-endian).
    let marker: u8 = 0xC0 | (1 << 3) | 1;
    let mut packet = Vec::new();
    packet.extend_from_slice(&p1);
    packet.extend_from_slice(&p2);
    packet.push(marker);
    packet.extend_from_slice(&u16::try_from(p1.len()).unwrap_or(u16::MAX).to_le_bytes());
    packet.extend_from_slice(&u16::try_from(p2.len()).unwrap_or(u16::MAX).to_le_bytes());
    packet.push(marker);

    let mut decoder = Vp9Decoder::new();
    decoder.push(&packet, Some(7))?;
    let frame = decoder.next_frame()?;
    assert_eq!(frame.width, 64);
    assert_eq!(frame.pts, Some(7));
    match decoder.next_frame() {
        Ok(_) => Err("earlier shown layers must be suppressed".into()),
        Err(err) => {
            assert!(
                matches!(err, Error::Again),
                "expected Again after the single output frame, got {err:?}"
            );
            Ok(())
        }
    }
}
