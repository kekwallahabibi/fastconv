//! Smart `convert` auto-dispatch and spatial-filter forwarding in `fastconv-fx`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");
static COUNTER: AtomicU64 = AtomicU64::new(0);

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

fn temp_root(label: &str) -> Result<PathBuf, String> {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "fastconv-fx-smart-{label}-{}-{id}",
        std::process::id()
    ));
    fs::create_dir_all(&root).map_err(|err| err.to_string())?;
    Ok(root)
}

fn str_path(path: &Path) -> Result<&str, String> {
    path.to_str().ok_or_else(|| "non-UTF-8 path".to_owned())
}

fn write_png(path: &Path, size: u32) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|err| err.to_string())?;
    let mut encoder = png::Encoder::new(file, size, size);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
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
