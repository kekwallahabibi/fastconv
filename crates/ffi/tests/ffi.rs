//! Integration coverage for all eight `UniFFI` entry points.
//!
//! Every test builds its own synthetic media in a temp directory. No external
//! converter is spawned and no fixture is committed to the repository.

use std::fs::{self, File, OpenOptions};
use std::io::BufWriter;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use fastconv_ffi::{
    FfiError, FfiExecutionObserver, FfiMediaEndpoint, FfiResourceBudget, convert_audio,
    convert_image, default_resource_budget, extract_frames, probe_hardware, probe_media,
    remux_video, stack_images, transcode_video,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn lock_error<T>(_: std::sync::PoisonError<T>) -> FfiError {
    FfiError::InvalidArgument {
        reason: "observer lock poisoned".to_owned(),
    }
}

type ProgressLog = Arc<Mutex<Vec<(u64, Option<u64>)>>>;

fn temp_dir(label: &str) -> Result<PathBuf, FfiError> {
    let dir = std::env::temp_dir().join(format!(
        "fastconv-ffi-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "synthetic pixel values are explicitly reduced modulo 256"
)]
fn write_png(path: &Path, width: u32, height: u32) -> Result<(), FfiError> {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                (x * 7 % 256) as u8,
                (y * 11 % 256) as u8,
                ((x + y) * 3 % 256) as u8,
            ]);
        }
    }
    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|source| FfiError::Io {
        reason: source.to_string(),
    })?;
    writer
        .write_image_data(&pixels)
        .map_err(|source| FfiError::Io {
            reason: source.to_string(),
        })?;
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "synthetic PCM amplitude is intentionally clamped to i16 range"
)]
fn write_wav(path: &Path) -> Result<(), FfiError> {
    let sample_rate = 44_100_u32;
    let samples: Vec<i16> = (0..4_000)
        .map(|index| ((index as f32 * 0.05).sin() * 12_000.0) as i16)
        .collect();
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

#[derive(Clone, Default)]
struct RecordingObserver {
    progress: ProgressLog,
    cancelled: Arc<Mutex<bool>>,
}

impl FfiExecutionObserver for RecordingObserver {
    fn on_progress(&self, completed: u64, total: Option<u64>) {
        if let Ok(mut values) = self.progress.lock() {
            values.push((completed, total));
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.lock().is_ok_and(|value| *value)
    }
}

#[test]
fn probe_hardware_returns_detected_backends() -> Result<(), FfiError> {
    let info = probe_hardware()?;
    assert_ne!(info.architecture, "");
    Ok(())
}

#[test]
fn probe_media_accepts_path_and_fd_endpoints() -> Result<(), FfiError> {
    let root = temp_dir("probe")?;
    let image = root.join("in.png");
    let wav = root.join("in.wav");
    write_png(&image, 16, 16)?;
    write_wav(&wav)?;

    let by_path = probe_media(FfiMediaEndpoint::Path {
        path: image.to_string_lossy().into_owned(),
    })?;
    assert_eq!(by_path.kind, "image");
    assert_eq!((by_path.width, by_path.height), (16, 16));

    let input = File::open(&image)?;
    let by_fd = probe_media(FfiMediaEndpoint::Fd {
        fd: input.as_raw_fd(),
        display_name: image.to_string_lossy().into_owned(),
    })?;
    assert_eq!(by_fd.kind, "image");
    assert_eq!((by_fd.width, by_fd.height), (16, 16));

    let audio = probe_media(FfiMediaEndpoint::Path {
        path: wav.to_string_lossy().into_owned(),
    })?;
    assert_eq!(audio.kind, "audio");
    Ok(())
}

#[test]
fn convert_image_supports_path_and_fd_io() -> Result<(), FfiError> {
    let root = temp_dir("image")?;
    let source = root.join("in.png");
    let by_path = root.join("by-path.webp");
    let by_fd = root.join("by-fd.webp");
    write_png(&source, 32, 32)?;

    convert_image(
        FfiMediaEndpoint::Path {
            path: source.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: by_path.to_string_lossy().into_owned(),
        },
        Some("webp".to_owned()),
        Some(75),
        false,
        default_resource_budget(),
        None,
    )?;
    assert!(fs::metadata(&by_path)?.len() > 0);

    let input = File::open(&source)?;
    let output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&by_fd)?;
    convert_image(
        FfiMediaEndpoint::Fd {
            fd: input.as_raw_fd(),
            display_name: "in.png".to_owned(),
        },
        FfiMediaEndpoint::Fd {
            fd: output.as_raw_fd(),
            display_name: "by-fd.webp".to_owned(),
        },
        Some("webp".to_owned()),
        None,
        false,
        default_resource_budget(),
        None,
    )?;
    drop(output);
    assert!(fs::metadata(&by_fd)?.len() > 0);
    Ok(())
}

#[test]
fn convert_audio_supports_path_and_fd_io() -> Result<(), FfiError> {
    let root = temp_dir("audio")?;
    let source = root.join("in.wav");
    let by_path = root.join("by-path.wav");
    let by_fd = root.join("by-fd.wav");
    write_wav(&source)?;

    convert_audio(
        FfiMediaEndpoint::Path {
            path: source.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: by_path.to_string_lossy().into_owned(),
        },
        Some("wav".to_owned()),
        None,
        None,
        default_resource_budget(),
        None,
    )?;
    assert!(fs::metadata(&by_path)?.len() > 0);

    let input = File::open(&source)?;
    let output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&by_fd)?;
    convert_audio(
        FfiMediaEndpoint::Fd {
            fd: input.as_raw_fd(),
            display_name: "in.wav".to_owned(),
        },
        FfiMediaEndpoint::Fd {
            fd: output.as_raw_fd(),
            display_name: "by-fd.wav".to_owned(),
        },
        Some("wav".to_owned()),
        None,
        None,
        default_resource_budget(),
        None,
    )?;
    drop(output);
    assert!(fs::metadata(&by_fd)?.len() > 0);
    Ok(())
}

fn make_video(root: &Path) -> Result<PathBuf, FfiError> {
    let first = root.join("frame-0.png");
    let second = root.join("frame-1.png");
    write_png(&first, 64, 48)?;
    write_png(&second, 64, 48)?;
    let target = root.join("clip.mp4");
    stack_images(
        vec![
            first.to_string_lossy().into_owned(),
            second.to_string_lossy().into_owned(),
        ],
        target.to_string_lossy().into_owned(),
        2.0,
        Some("mp4".to_owned()),
        Some("h264".to_owned()),
        None,
        "cpu".to_owned(),
        default_resource_budget(),
        None,
    )?;
    if fs::metadata(&target)?.len() == 0 {
        return Err(FfiError::Pipeline {
            reason: "stack_images produced an empty mp4".to_owned(),
        });
    }
    Ok(target)
}

#[test]
fn stack_remux_transcode_and_extract_frames() -> Result<(), FfiError> {
    let root = temp_dir("video")?;
    let video = make_video(&root)?;

    let remuxed = root.join("remuxed.mkv");
    remux_video(
        FfiMediaEndpoint::Path {
            path: video.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: remuxed.to_string_lossy().into_owned(),
        },
        Some("mkv".to_owned()),
        default_resource_budget(),
        None,
    )?;
    assert!(fs::metadata(&remuxed)?.len() > 0);

    let transcoded = root.join("transcoded.mp4");
    transcode_video(
        FfiMediaEndpoint::Path {
            path: video.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: transcoded.to_string_lossy().into_owned(),
        },
        Some("mp4".to_owned()),
        None,
        None,
        None,
        None,
        "cpu".to_owned(),
        "cpu".to_owned(),
        default_resource_budget(),
        None,
    )?;
    assert!(fs::metadata(&transcoded)?.len() > 0);

    let frames = root.join("frames");
    extract_frames(
        FfiMediaEndpoint::Path {
            path: video.to_string_lossy().into_owned(),
        },
        frames.to_string_lossy().into_owned(),
        Some("png".to_owned()),
        None,
        None,
        0,
        None,
        default_resource_budget(),
        None,
    )?;
    assert!(
        !frames.is_empty() && assert_frames(&frames)? > 0,
        "{frames:?}"
    );
    Ok(())
}

fn assert_frames(dir: &Path) -> Result<usize, FfiError> {
    Ok(fs::read_dir(dir)?
        .filter(|entry| entry.as_ref().is_ok_and(|e| e.path().is_file()))
        .count())
}

#[test]
fn observer_progress_and_cancellation_are_forwarded() -> Result<(), FfiError> {
    let root = temp_dir("observer")?;
    let source = root.join("in.png");
    let target = root.join("out.webp");
    write_png(&source, 32, 32)?;

    let observer = RecordingObserver::default();
    convert_image(
        FfiMediaEndpoint::Path {
            path: source.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: target.to_string_lossy().into_owned(),
        },
        Some("webp".to_owned()),
        None,
        false,
        default_resource_budget(),
        Some(Box::new(observer.clone())),
    )?;
    assert!(!observer.progress.lock().map_err(lock_error)?.is_empty());

    *observer.cancelled.lock().map_err(lock_error)? = true;
    let cancelled_target = root.join("cancelled.webp");
    let result = convert_image(
        FfiMediaEndpoint::Path {
            path: source.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: cancelled_target.to_string_lossy().into_owned(),
        },
        Some("webp".to_owned()),
        None,
        false,
        default_resource_budget(),
        Some(Box::new(observer)),
    );
    // Cancellation has its own FFI variant so callers can distinguish it from
    // an ordinary pipeline failure without parsing the reason string.
    assert!(matches!(result, Err(FfiError::Cancelled)));
    Ok(())
}

#[test]
fn invalid_and_alias_fd_endpoints_are_rejected() -> Result<(), FfiError> {
    let err = duplicate_fd_probe(-1);
    assert!(matches!(err, Err(FfiError::InvalidArgument { .. })));

    let root = temp_dir("fd-alias")?;
    let source = root.join("in.png");
    write_png(&source, 16, 16)?;
    let file = OpenOptions::new().read(true).write(true).open(&source)?;
    // The same descriptor for input and output must be rejected as an alias.
    let result = convert_image(
        FfiMediaEndpoint::Fd {
            fd: file.as_raw_fd(),
            display_name: source.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Fd {
            fd: file.as_raw_fd(),
            display_name: source.to_string_lossy().into_owned(),
        },
        Some("webp".to_owned()),
        None,
        false,
        default_resource_budget(),
        None,
    );
    assert!(matches!(result, Err(FfiError::Probe { .. })));
    Ok(())
}

fn duplicate_fd_probe(fd: i32) -> Result<(), FfiError> {
    probe_media(FfiMediaEndpoint::Fd {
        fd,
        display_name: "in.png".to_owned(),
    })
    .map(|_| ())
}

#[test]
fn mediacodec_backend_fails_explicitly_on_this_host() -> Result<(), FfiError> {
    let budget: FfiResourceBudget = default_resource_budget();
    budget.validate()?;
    let error = backend("mediacodec", "mediacodec");
    assert!(error.is_err(), "requesting MediaCodec must fail explicitly");
    Ok(())
}

fn backend(backend_name: &str, hwdecode: &str) -> Result<(), FfiError> {
    let root = temp_dir("mediacodec")?;
    let video = make_video(&root)?;
    transcode_video(
        FfiMediaEndpoint::Path {
            path: video.to_string_lossy().into_owned(),
        },
        FfiMediaEndpoint::Path {
            path: root.join("out.mp4").to_string_lossy().into_owned(),
        },
        Some("mp4".to_owned()),
        None,
        None,
        None,
        None,
        backend_name.to_owned(),
        hwdecode.to_owned(),
        default_resource_budget(),
        None,
    )
    .map(|_| ())
}
