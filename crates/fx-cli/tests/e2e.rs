//! A real probe + convert run on an in-process generated PNG.

use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");

fn run(args: &[&str]) -> Result<String, String> {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "fastconv-fx {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn as_str(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("non-UTF-8 path: {}", path.display()))
}

fn write_png(path: &Path) -> Result<(), String> {
    let file = File::create(path).map_err(|err| format!("cannot create PNG: {err}"))?;
    let mut encoder = png::Encoder::new(file, 4, 4);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|err| format!("cannot write PNG header: {err}"))?;
    writer
        .write_image_data(&[255_u8; 4 * 4 * 4])
        .map_err(|err| format!("cannot write PNG pixels: {err}"))?;
    drop(writer);
    Ok(())
}

#[test]
fn probe_and_convert_a_real_png() -> Result<(), String> {
    let dir = std::env::temp_dir().join(format!("fastconv-fx-e2e-{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|err| format!("cannot create temp dir: {err}"))?;
    let source = dir.join("input.png");
    let target = dir.join("output.png");
    write_png(&source)?;

    let probe = run(&["probe"])?;
    assert!(
        probe.contains("CPU:"),
        "probe output lacks CPU section: {probe}"
    );
    assert!(
        probe.contains("GPU Adapters"),
        "probe output lacks GPU section: {probe}"
    );

    let convert = run(&["convert", as_str(&source)?, as_str(&target)?])?;
    assert!(
        convert.contains("converted 1 image"),
        "unexpected convert output: {convert}"
    );
    assert!(target.is_file(), "convert did not write the target PNG");
    assert!(
        fs::metadata(&target)
            .map_err(|err| format!("cannot stat output: {err}"))?
            .len()
            > 0,
        "convert produced an empty PNG"
    );

    fs::remove_dir_all(&dir).map_err(|err| format!("cannot clean temp dir: {err}"))?;
    Ok(())
}
