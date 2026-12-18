//! Headless fixture helpers shared by unit tests (never compiled in release).

#![cfg(test)]

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Write a small valid RGBA PNG with a deterministic opaque/transparent split.
pub fn write_tiny_png(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = fs::File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut encoder = fc_png::Encoder::new(&mut writer, width, height);
    encoder.set_color(fc_png::ColorType::Rgba);
    encoder.set_depth(fc_png::BitDepth::Eight);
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
    let mut encoder = fc_png::Encoder::new(&mut writer, width, height);
    encoder.set_color(fc_png::ColorType::Rgb);
    encoder.set_depth(fc_png::BitDepth::Eight);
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
    let mut encoder = fc_gif::Encoder::new(file, 2, 2, &palette)?;
    encoder.set_repeat(fc_gif::Repeat::Infinite)?;
    for (index, color) in [0_u8, 1_u8].into_iter().enumerate() {
        let mut frame = fc_gif::Frame::from_indexed_pixels(2, 2, vec![color; 4], None);
        frame.delay = 10;
        if index == 1 {
            frame.dispose = fc_gif::DisposalMethod::Background;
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

/// How many name collisions [`TempDir::new`] tolerates before giving up.
///
/// Names mix a random per-process nonce with a monotonic counter, so a
/// collision only happens when a crashed earlier run left directories behind
/// under the same PID *and* the same nonce.
const MAX_CREATE_ATTEMPTS: u64 = 128;

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Random per-process value so a recycled PID cannot collide with leftovers
/// from a previous process.
fn process_nonce() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

/// Exclusively create `path`, owner-only on Unix.
fn create_temp_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)
    }
}

/// Self-cleaning temporary directory for tests, built on plain std only.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Create a fresh, uniquely named directory under [`std::env::temp_dir`].
    ///
    /// # Errors
    ///
    /// Returns the underlying [`std::io::Error`] when the directory cannot be
    /// created, or [`std::io::ErrorKind::AlreadyExists`] when every attempt
    /// collided with an existing directory.
    pub fn new() -> Result<Self, std::io::Error> {
        let base = std::env::temp_dir();
        let nonce = process_nonce();
        for _ in 0..MAX_CREATE_ATTEMPTS {
            let counter = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!(
                "fastconv-cosmic-test-{}-{nonce:x}-{counter}",
                std::process::id()
            ));
            match create_temp_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not create a unique temporary directory",
        ))
    }

    /// Path of the created directory.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // Best effort: `Drop` cannot report failure, and a leftover test
        // directory is harmless compared to a panic during unwinding.
        drop(fs::remove_dir_all(&self.path));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    fn counter_of(dir: &TempDir) -> Result<u64, Box<dyn Error>> {
        let name = dir
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("temp dir name is not valid UTF-8")?;
        let counter = name.rsplit('-').next().unwrap_or_default();
        Ok(counter.parse()?)
    }

    #[test]
    fn new_creates_existing_distinct_directories() -> Result<(), Box<dyn Error>> {
        let first = TempDir::new()?;
        let second = TempDir::new()?;
        assert!(first.path().is_dir());
        assert!(second.path().is_dir());
        assert_ne!(first.path(), second.path());
        assert!(counter_of(&second)? > counter_of(&first)?);
        Ok(())
    }

    #[test]
    fn path_lives_under_temp_dir_and_encodes_pid() -> Result<(), Box<dyn Error>> {
        let dir = TempDir::new()?;
        assert!(dir.path().starts_with(std::env::temp_dir()));
        let name = dir
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("temp dir name is not valid UTF-8")?;
        assert!(name.starts_with("fastconv-cosmic-test-"));
        assert!(name.contains(&std::process::id().to_string()));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn new_creates_owner_only_directory() -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = TempDir::new()?;
        let mode = fs::metadata(dir.path())?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        Ok(())
    }

    #[test]
    fn drop_removes_directory_and_contents() -> Result<(), Box<dyn Error>> {
        let path = {
            let dir = TempDir::new()?;
            let path = dir.path().to_path_buf();
            fs::write(path.join("payload.txt"), b"data")?;
            assert!(path.join("payload.txt").is_file());
            path
        };
        assert!(!path.exists());
        Ok(())
    }
}
