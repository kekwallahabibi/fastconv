//! End-to-end checks that mobile GPU backends fail explicitly on a Linux host.
//!
//! A tiny synthetic GIF is converted once into a real MP4 with the CPU path,
//! then every unsupported backend/decode request is checked for a non-zero
//! exit, a diagnostic naming the backend and no silently produced output file.
//! No `fixtures/` dependency and no external process other than `fastconv`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_fastconv");

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Result<Self, String> {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fastconv-cli-mobile-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).map_err(|err| err.to_string())?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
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

fn run(args: &[&str]) -> Result<Output, String> {
    Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv: {err}"))
}

fn str_path(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("non-UTF-8 path: {}", path.display()))
}

/// A minimal 1x1 `GIF89a`: enough for the CPU video path to produce a real MP4.
fn write_tiny_gif(path: &Path) -> Result<(), String> {
    let gif = [
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xff, 0xff, 0xff, 0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3b,
    ];
    fs::write(path, gif).map_err(|err| err.to_string())
}

/// Creates a small, genuinely probeable MP4 via the CPU video path.
fn synthetic_mp4(dir: &TempDir) -> Result<String, String> {
    let gif = dir.path().join("source.gif");
    let mp4 = dir.path().join("source.mp4");
    write_tiny_gif(&gif)?;
    let output = run(&[
        "video",
        str_path(&gif)?,
        str_path(&mp4)?,
        "--backend",
        "cpu",
    ])?;
    if !output.status.success() {
        return Err(format!(
            "failed to create synthetic MP4: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    str_path(&mp4).map(ToOwned::to_owned)
}

fn assert_rejected(
    source: &str,
    target: &Path,
    needle: &str,
    extra: &[&str],
) -> Result<(), String> {
    let mut args = vec!["video", source, str_path(target)?];
    args.extend_from_slice(extra);
    let output = run(&args)?;
    assert!(
        !output.status.success(),
        "unexpected success for {args:?}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr =
        String::from_utf8(output.stderr).map_err(|err| format!("stderr is not UTF-8: {err}"))?;
    assert!(
        stderr.contains(needle),
        "stderr for {args:?} must mention '{needle}': {stderr}"
    );
    assert!(
        !target.exists(),
        "output was created despite rejection: {}",
        target.display()
    );
    Ok(())
}

#[test]
fn video_backend_mediacodec_fails_explicitly() -> Result<(), String> {
    let dir = TempDir::new("backend-mediacodec")?;
    let source = synthetic_mp4(&dir)?;
    assert_rejected(
        &source,
        &dir.path().join("out.mp4"),
        "mediacodec",
        &["--backend", "mediacodec"],
    )
}

#[test]
fn video_backend_v4l2_fails_explicitly() -> Result<(), String> {
    let dir = TempDir::new("backend-v4l2")?;
    let source = synthetic_mp4(&dir)?;
    assert_rejected(
        &source,
        &dir.path().join("out.mp4"),
        "v4l2",
        &["--backend", "v4l2"],
    )
}

#[test]
fn hwdecode_mediacodec_with_cpu_backend_fails_explicitly() -> Result<(), String> {
    let dir = TempDir::new("hwdecode-mediacodec-cpu")?;
    let source = synthetic_mp4(&dir)?;
    assert_rejected(
        &source,
        &dir.path().join("out.mp4"),
        "mediacodec",
        &["--hwdecode", "mediacodec", "--backend", "cpu"],
    )
}

#[test]
fn hwdecode_v4l2_fails_explicitly() -> Result<(), String> {
    let dir = TempDir::new("hwdecode-v4l2")?;
    let source = synthetic_mp4(&dir)?;
    assert_rejected(
        &source,
        &dir.path().join("out.mp4"),
        "v4l2",
        &["--hwdecode", "v4l2"],
    )
}

#[test]
fn hwdecode_videotoolbox_fails_explicitly() -> Result<(), String> {
    let dir = TempDir::new("hwdecode-videotoolbox")?;
    let source = synthetic_mp4(&dir)?;
    assert_rejected(
        &source,
        &dir.path().join("out.mp4"),
        "videotoolbox",
        &["--hwdecode", "videotoolbox"],
    )
}
