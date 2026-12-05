//! Headless fixture helpers shared by unit tests (never compiled in release).

#![cfg(test)]

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Write a small valid RGBA PNG with a deterministic opaque/transparent split.
pub fn write_tiny_png(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = fs::File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(&mut writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut encoder = encoder.write_header()?;
    let mut pixels = Vec::with_capacity(usize::try_from(width)? * usize::try_from(height)? * 4);
    for y in 0..height {
        for x in 0..width {
            let alpha = if x < width / 2 { 255 } else { 0 };
            // `% 256` guarantees the value fits in a u8; unwrap_or_default
            // keeps the generator panic-free for any width/height.
            pixels.extend_from_slice(&[
                u8::try_from(x.wrapping_mul(17) % 256).unwrap_or_default(),
                u8::try_from(y.wrapping_mul(23) % 256).unwrap_or_default(),
                96,
                alpha,
            ]);
        }
    }
    encoder.write_image_data(&pixels)?;
    drop(encoder);
    writer.flush()?;
    Ok(())
}

/// Write a small fully-opaque RGB PNG for formats that reject alpha (JPEG).
pub fn write_tiny_opaque_png(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = fs::File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(&mut writer, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut encoder = encoder.write_header()?;
    let mut pixels = Vec::with_capacity(usize::try_from(width)? * usize::try_from(height)? * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                u8::try_from(x.wrapping_mul(17) % 256).unwrap_or_default(),
                u8::try_from(y.wrapping_mul(23) % 256).unwrap_or_default(),
                96,
            ]);
        }
    }
    encoder.write_image_data(&pixels)?;
    drop(encoder);
    writer.flush()?;
    Ok(())
}

/// Write a canonical 44-byte-header 16-bit mono PCM WAV.
pub fn write_tiny_wav(path: &Path, sample_rate: u32, frames: u32) -> Result<(), std::io::Error> {
    let data_bytes = frames.checked_mul(2).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "WAV size overflow")
    })?;
    let mut bytes = Vec::with_capacity(44 + usize::try_from(data_bytes).unwrap_or(0));
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36_u32.checked_add(data_bytes).unwrap_or(36)).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // PCM format tag
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.checked_mul(2).unwrap_or(0).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for frame in 0..frames {
        let sample = if (frame / 100) % 2 == 0 {
            3000_i16
        } else {
            -3000_i16
        };
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes)
}

/// Write a genuine two-frame indexed GIF, suitable for animation-path tests.
pub fn write_tiny_animated_gif(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let file = fs::File::create(path)?;
    let palette = [0_u8, 0, 0, 255, 255, 255];
    let mut encoder = gif::Encoder::new(file, 2, 2, &palette)?;
    encoder.set_repeat(gif::Repeat::Infinite)?;
    for (index, color) in [0_u8, 1_u8].into_iter().enumerate() {
        let mut frame = gif::Frame::from_indexed_pixels(2, 2, vec![color; 4], None);
        frame.delay = 10;
        if index == 1 {
            frame.dispose = gif::DisposalMethod::Background;
        }
        encoder.write_frame(&frame)?;
    }
    Ok(())
}

fn riff_chunk(id: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(payload.len().saturating_add(9));
    chunk.extend_from_slice(&id);
    chunk.extend_from_slice(
        &u32::try_from(payload.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    chunk.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        chunk.push(0);
    }
    chunk
}

fn riff_list(kind: [u8; 4], chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut payload = kind.to_vec();
    for chunk in chunks {
        payload.extend_from_slice(chunk);
    }
    riff_chunk(*b"LIST", &payload)
}

/// Write a minimal AVI with a video stream and 400 frames of mono PCM audio.
/// The test exercises video-to-audio extraction without external encoders.
pub fn write_tiny_av_with_audio(path: &Path) -> Result<(), std::io::Error> {
    let mut main_header = vec![0_u8; 56];
    main_header[0..4].copy_from_slice(&33_333_u32.to_le_bytes());
    main_header[16..20].copy_from_slice(&1_u32.to_le_bytes());
    main_header[24..28].copy_from_slice(&2_u32.to_le_bytes());
    main_header[32..36].copy_from_slice(&2_u32.to_le_bytes());
    main_header[36..40].copy_from_slice(&2_u32.to_le_bytes());
    let main_header = riff_chunk(*b"avih", &main_header);

    let mut video_header = vec![0_u8; 56];
    video_header[0..4].copy_from_slice(b"vids");
    video_header[4..8].copy_from_slice(b"MJPG");
    video_header[20..24].copy_from_slice(&1_u32.to_le_bytes());
    video_header[24..28].copy_from_slice(&30_u32.to_le_bytes());
    video_header[32..36].copy_from_slice(&1_u32.to_le_bytes());
    let video_header = riff_chunk(*b"strh", &video_header);
    let mut bitmap = vec![0_u8; 40];
    bitmap[0..4].copy_from_slice(&40_u32.to_le_bytes());
    bitmap[4..8].copy_from_slice(&2_i32.to_le_bytes());
    bitmap[8..12].copy_from_slice(&2_i32.to_le_bytes());
    bitmap[12..14].copy_from_slice(&1_u16.to_le_bytes());
    bitmap[14..16].copy_from_slice(&24_u16.to_le_bytes());
    bitmap[16..20].copy_from_slice(b"MJPG");
    let video_format = riff_chunk(*b"strf", &bitmap);
    let video_stream = riff_list(*b"strl", &[video_header, video_format]);

    let mut audio_header = vec![0_u8; 56];
    audio_header[0..4].copy_from_slice(b"auds");
    audio_header[20..24].copy_from_slice(&2_u32.to_le_bytes());
    audio_header[24..28].copy_from_slice(&16_000_u32.to_le_bytes());
    audio_header[32..36].copy_from_slice(&400_u32.to_le_bytes());
    let audio_header = riff_chunk(*b"strh", &audio_header);
    let mut wave_format = vec![0_u8; 18];
    wave_format[0..2].copy_from_slice(&1_u16.to_le_bytes());
    wave_format[2..4].copy_from_slice(&1_u16.to_le_bytes());
    wave_format[4..8].copy_from_slice(&8_000_u32.to_le_bytes());
    wave_format[8..12].copy_from_slice(&16_000_u32.to_le_bytes());
    wave_format[12..14].copy_from_slice(&2_u16.to_le_bytes());
    wave_format[14..16].copy_from_slice(&16_u16.to_le_bytes());
    let audio_format = riff_chunk(*b"strf", &wave_format);
    let audio_stream = riff_list(*b"strl", &[audio_header, audio_format]);

    let header = riff_list(*b"hdrl", &[main_header, video_stream, audio_stream]);
    let video_frame = riff_chunk(*b"00db", &[0_u8; 16]);
    let mut pcm = Vec::with_capacity(800);
    for frame in 0..400_u32 {
        let sample = if (frame / 100) % 2 == 0 {
            3_000_i16
        } else {
            -3_000_i16
        };
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    let audio_frame = riff_chunk(*b"01wb", &pcm);
    let media = riff_list(*b"movi", &[video_frame, audio_frame]);
    let mut body = b"AVI ".to_vec();
    body.extend_from_slice(&header);
    body.extend_from_slice(&media);
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(
        &u32::try_from(body.len())
            .map_err(|_| std::io::Error::other("AVI fixture exceeds RIFF size"))?
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&body);
    fs::write(path, bytes)
}
