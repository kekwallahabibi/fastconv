//! End-to-end tests for smart `convert` auto-dispatch through the real binary.

use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

const BIN: &str = env!("CARGO_BIN_EXE_fastconv");

fn run(args: &[&str]) -> Result<Output, String> {
    Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv: {err}"))
}

fn success(args: &[&str]) -> Result<String, String> {
    let output = run(args)?;
    if !output.status.success() {
        return Err(format!(
            "fastconv {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    String::from_utf8(output.stdout).map_err(|err| err.to_string())
}

fn failure(args: &[&str]) -> Result<String, String> {
    let output = run(args)?;
    if output.status.success() {
        return Err(format!(
            "fastconv {} unexpectedly succeeded",
            args.join(" ")
        ));
    }
    String::from_utf8(output.stderr).map_err(|err| err.to_string())
}

/// Owns its temporary directory so every test cleans up, including on failure.
/// Exclusive creation prevents a reused PID from inheriting stale fixtures.
struct TempDir {
    path: PathBuf,
}

impl Deref for TempDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path) {
            eprintln!("failed to clean up temp dir {}: {err}", self.path.display());
        }
    }
}

fn temp_root(label: &str) -> Result<TempDir, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|err| err.to_string())?
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "fastconv-smart-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir(&path).map_err(|err| err.to_string())?;
    Ok(TempDir { path })
}

fn str_path(path: &Path) -> Result<&str, String> {
    path.to_str().ok_or_else(|| "non-UTF-8 path".to_owned())
}

fn write_png(path: &Path) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|err| err.to_string())?;
    let mut encoder = fc_png::Encoder::new(file, 8, 8);
    encoder.set_color(fc_png::ColorType::Rgb);
    encoder.set_depth(fc_png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|err| err.to_string())?;
    let pixels = vec![90_u8; 8 * 8 * 3];
    writer
        .write_image_data(&pixels)
        .map_err(|err| err.to_string())?;
    Ok(())
}

fn write_wav(path: &Path) -> Result<(), String> {
    let samples = [0_u8; 16];
    let data_len = u32::try_from(samples.len()).map_err(|err| err.to_string())?;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&(36_u32 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&8000_u32.to_le_bytes());
    bytes.extend_from_slice(&8000_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&8_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    bytes.extend_from_slice(&samples);
    fs::write(path, bytes).map_err(|err| err.to_string())
}

#[test]
fn convert_dispatches_still_images_and_equals_syntax() -> Result<(), String> {
    let root = temp_root("image")?;
    let src = root.join("in.png");
    let dst = root.join("out.webp");
    write_png(&src)?;
    success(&["convert", str_path(&src)?, str_path(&dst)?])?;
    assert!(dst.is_file(), "image route did not write the target");

    let equals_dst = root.join("equals.webp");
    success(&[
        "convert",
        str_path(&src)?,
        str_path(&equals_dst)?,
        "--to=webp",
        "--quality=80",
        "--backend=cpu",
    ])?;
    assert!(
        equals_dst.is_file(),
        "--flag=value route did not write the target"
    );

    let explicit_dst = root.join("explicit.webp");
    success(&[
        "image",
        str_path(&src)?,
        str_path(&explicit_dst)?,
        "--to",
        "webp",
    ])?;
    assert!(
        explicit_dst.is_file(),
        "explicit image did not write the target"
    );
    Ok(())
}

#[test]
fn convert_dispatches_audio_and_rejects_incompatible_targets() -> Result<(), String> {
    let root = temp_root("audio")?;
    let src = root.join("in.wav");
    let dst = root.join("out.flac");
    write_wav(&src)?;
    success(&["convert", str_path(&src)?, str_path(&dst)?])?;
    assert!(dst.is_file(), "audio route did not write the target");

    let png = root.join("in.png");
    write_png(&png)?;
    let error = failure(&["convert", str_path(&png)?, str_path(&root.join("out.mp4"))?])?;
    for command in ["image", "audio", "video", "remux", "frames", "stack"] {
        assert!(
            error.contains(command),
            "error missing `{command}`: {error}"
        );
    }
    let error = failure(&["convert", str_path(&src)?, str_path(&root.join("out.png"))?])?;
    assert!(error.contains("audio"), "error missing route hint: {error}");
    Ok(())
}

#[test]
fn convert_dispatches_directory_batches_and_stacks() -> Result<(), String> {
    let root = temp_root("batch")?;
    let images = root.join("images");
    fs::create_dir_all(&images).map_err(|err| err.to_string())?;
    for index in 0..2 {
        write_png(&images.join(format!("frame_{index:02}.png")))?;
    }
    let out = root.join("out");
    fs::create_dir_all(&out).map_err(|err| err.to_string())?;
    let summary = success(&[
        "convert",
        str_path(&images)?,
        str_path(&out)?,
        "--to",
        "webp",
        "--backend",
        "cpu",
    ])?;
    assert!(
        summary.contains("image(s)"),
        "unexpected batch report: {summary}"
    );
    assert_eq!(
        fs::read_dir(&out).map_err(|err| err.to_string())?.count(),
        2
    );

    let animation = root.join("animation.gif");
    success(&[
        "convert",
        str_path(&images)?,
        str_path(&animation)?,
        "--to",
        "gif",
    ])?;
    assert!(
        animation.is_file(),
        "stack route did not write the animation"
    );

    let first = images.join("frame_00.png");
    let second = images.join("frame_01.png");
    let explicit_stack = root.join("explicit.gif");
    success(&[
        "convert",
        str_path(&first)?,
        str_path(&second)?,
        str_path(&explicit_stack)?,
    ])?;
    assert!(
        explicit_stack.is_file(),
        "multi-source stack did not write output"
    );
    Ok(())
}

#[test]
fn convert_rejects_ambiguous_and_unknown_flags() -> Result<(), String> {
    let root = temp_root("errors")?;
    let png = root.join("in.png");
    write_png(&png)?;
    let wav = root.join("in.wav");
    write_wav(&wav)?;

    let mixed = root.join("mixed");
    fs::create_dir_all(&mixed).map_err(|err| err.to_string())?;
    fs::copy(&png, mixed.join("frame.png")).map_err(|err| err.to_string())?;
    fs::copy(&wav, mixed.join("song.wav")).map_err(|err| err.to_string())?;
    let error = failure(&["convert", str_path(&mixed)?, str_path(&root)?])?;
    assert!(
        error.contains("ambiguous"),
        "expected ambiguity error: {error}"
    );

    let error = failure(&[
        "convert",
        str_path(&png)?,
        str_path(&root.join("out.webp"))?,
        "--vcodec",
        "h264",
    ])?;
    assert!(error.contains("image"), "expected route context: {error}");
    assert!(
        error.contains("unknown flag"),
        "expected flag error: {error}"
    );

    let error = failure(&[
        "convert",
        str_path(&png)?,
        str_path(&root.join("out.webp"))?,
        "--lossless=1",
    ])?;
    assert!(
        error.contains("does not take a value"),
        "unexpected: {error}"
    );

    let error = failure(&["convert", str_path(&png)?, str_path(&root.join("out.psd"))?])?;
    assert!(
        error.contains("remux"),
        "expected explicit subcommand hint: {error}"
    );
    Ok(())
}
