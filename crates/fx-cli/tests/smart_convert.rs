//! Smart `convert` auto-dispatch and spatial-filter forwarding in `fastconv-fx`.

use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");

fn run(args: &[&str]) -> Result<Output, String> {
    Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))
}

fn success(args: &[&str]) -> Result<String, String> {
    let output = run(args)?;
    if !output.status.success() {
        return Err(format!(
            "fastconv-fx {} failed: {}",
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
            "fastconv-fx {} unexpectedly succeeded",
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
        "fastconv-fx-smart-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir(&path).map_err(|err| err.to_string())?;
    Ok(TempDir { path })
}

fn str_path(path: &Path) -> Result<&str, String> {
    path.to_str().ok_or_else(|| "non-UTF-8 path".to_owned())
}

fn write_png(path: &Path, size: u32) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|err| err.to_string())?;
    let mut encoder = fc_png::Encoder::new(file, size, size);
    encoder.set_color(fc_png::ColorType::Rgb);
    encoder.set_depth(fc_png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|err| err.to_string())?;
    let pixels = vec![120_u8; (size * size * 3) as usize];
    writer
        .write_image_data(&pixels)
        .map_err(|err| err.to_string())?;
    Ok(())
}

#[test]
fn convert_forwards_spatial_filters_to_the_image_route() -> Result<(), String> {
    let root = temp_root("spatial")?;
    let src = root.join("in.png");
    let dst = root.join("scaled.webp");
    write_png(&src, 16)?;
    success(&[
        "convert",
        str_path(&src)?,
        str_path(&dst)?,
        "--to=webp",
        "--scale=8x8",
        "--scale-algo=bilinear",
        "--flip=h",
    ])?;
    assert!(dst.is_file(), "spatial convert route did not write output");

    let explicit = root.join("explicit.webp");
    success(&[
        "image",
        str_path(&src)?,
        str_path(&explicit)?,
        "--scale",
        "4x4",
        "--flip",
        "v",
    ])?;
    assert!(
        explicit.is_file(),
        "explicit image with filters did not write output"
    );
    Ok(())
}

#[test]
fn convert_rejects_other_commands_flags_with_actionable_hints() -> Result<(), String> {
    let root = temp_root("rejects")?;
    let src = root.join("in.png");
    write_png(&src, 8)?;

    for args in [
        vec!["convert", "--speed=2"],
        vec!["convert", "--audio-speed=resample"],
        vec!["convert", "--fps=30"],
    ] {
        let error = failure(&args)?;
        assert!(
            error.contains("fastconv-fx video") || error.contains("fastconv-fx audio"),
            "missing actionable hint: {error}"
        );
    }

    let dst = root.join("out.webp");
    let error = failure(&[
        "convert",
        str_path(&src)?,
        str_path(&dst)?,
        "--vcodec",
        "h264",
    ])?;
    assert!(error.contains("`image`"), "missing detected route: {error}");
    assert!(error.contains("unknown flag"), "unexpected error: {error}");
    Ok(())
}

#[test]
fn convert_dispatches_image_directory_batches() -> Result<(), String> {
    let root = temp_root("batch")?;
    let images = root.join("images");
    fs::create_dir_all(&images).map_err(|err| err.to_string())?;
    for index in 0..2 {
        write_png(&images.join(format!("img_{index:02}.png")), 8)?;
    }
    let out = root.join("out");
    fs::create_dir_all(&out).map_err(|err| err.to_string())?;
    let summary = success(&[
        "convert",
        str_path(&images)?,
        str_path(&out)?,
        "--to=webp",
        "--backend=cpu",
    ])?;
    assert!(summary.contains("image(s)"), "unexpected report: {summary}");
    assert_eq!(
        fs::read_dir(&out).map_err(|err| err.to_string())?.count(),
        2
    );
    Ok(())
}
