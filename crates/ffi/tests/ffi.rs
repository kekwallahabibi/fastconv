//! Integration coverage for every `UniFFI` entry point.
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
    FfiAudioBitDepth, FfiAudioFilter, FfiAudioOptions, FfiChromaSubsampling, FfiCompressionLevel,
    FfiConvertAudioRequest, FfiCrop, FfiError, FfiExecutionObserver, FfiExtractFramesRequest,
    FfiImageOptions, FfiMediaEndpoint, FfiPad, FfiResourceBudget, FfiRgbColor, FfiScale,
    FfiScaleFit, FfiSpatialFilter, FfiStackImagesRequest, FfiTemporalFilter, FfiTiffCompression,
    FfiTranscodeVideoRequest, FfiVideoOptions, compiled_capabilities, convert_audio, convert_image,
    default_resource_budget, extract_frames, probe_hardware, probe_media, remux_video,
    stack_images, transcode_video,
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

fn path_endpoint(path: &Path) -> FfiMediaEndpoint {
    FfiMediaEndpoint::Path {
        path: path.to_string_lossy().into_owned(),
    }
}

fn fd_endpoint(fd: i32, display_name: &str) -> FfiMediaEndpoint {
    FfiMediaEndpoint::Fd {
        fd,
        display_name: display_name.to_owned(),
    }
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
    let mut encoder = fc_png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(fc_png::ColorType::Rgb);
    encoder.set_depth(fc_png::BitDepth::Eight);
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

fn read_png(path: &Path) -> Result<(u32, u32, Vec<u8>), FfiError> {
    let decoder = fc_png::Decoder::new(std::io::BufReader::new(File::open(path)?));
    let mut reader = decoder.read_info().map_err(|source| FfiError::Io {
        reason: source.to_string(),
    })?;
    let mut buffer = vec![
        0_u8;
        reader.output_buffer_size().ok_or_else(|| FfiError::Io {
            reason: "PNG output buffer size is unrepresentable".to_owned(),
        })?
    ];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|source| FfiError::Io {
            reason: source.to_string(),
        })?;
    buffer.truncate(info.buffer_size());
    Ok((info.width, info.height, buffer))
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

/// `(channels, sample rate, bits per sample, format tag)` of a canonical WAV.
fn wav_header(bytes: &[u8]) -> Option<(u16, u32, u16, u16)> {
    let u16_at = |range: std::ops::Range<usize>| -> Option<u16> {
        Some(u16::from_le_bytes(bytes.get(range)?.try_into().ok()?))
    };
    let u32_at = |range: std::ops::Range<usize>| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(range)?.try_into().ok()?))
    };
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WAVE" || bytes.get(12..16)? != b"fmt " {
        return None;
    }
    Some((
        u16_at(22..24)?,
        u32_at(24..28)?,
        u16_at(34..36)?,
        u16_at(20..22)?,
    ))
}

fn read_wav(path: &Path) -> Result<(u16, u32, u16, u16), FfiError> {
    let bytes = fs::read(path)?;
    wav_header(&bytes).ok_or_else(|| FfiError::Probe {
        reason: format!("{} is not a canonical WAV", path.display()),
    })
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
    assert_eq!(
        info.mediacodec_encode_codecs,
        fastconv_pipeline::gpu::mediacodec::probe_hardware_encode_codecs()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn compiled_capabilities_report_the_compiled_profile() {
    let capabilities = compiled_capabilities();
    assert!(
        [
            "all-codecs",
            "mobile-99-jxl",
            "mobile-99",
            "mobile-99-hw",
            "custom"
        ]
        .contains(&capabilities.profile_name.as_str()),
        "unknown profile {}",
        capabilities.profile_name
    );
    for format in ["png", "jpeg", "webp", "gif"] {
        assert!(capabilities.image_inputs.contains(&format.to_owned()));
        assert!(capabilities.image_outputs.contains(&format.to_owned()));
    }
    for format in ["wav", "flac", "mp3", "ogg", "opus", "aac", "m4a"] {
        assert!(capabilities.audio_inputs.contains(&format.to_owned()));
        assert!(capabilities.audio_outputs.contains(&format.to_owned()));
    }
    for container in ["mp4", "mkv", "webm", "mov"] {
        assert!(
            capabilities
                .video_containers
                .contains(&container.to_owned())
        );
    }
    for output in ["gif", "webp", "apng"] {
        assert!(capabilities.animated_outputs.contains(&output.to_owned()));
    }
    assert!(
        capabilities
            .video_decode_codecs
            .contains(&"mjpeg".to_owned())
    );
    assert!(
        capabilities
            .video_encode_codecs
            .contains(&"mjpeg".to_owned())
    );
    // Default test builds enable `all-codecs` and neither hardware backend.
    if cfg!(feature = "all-codecs") {
        assert_eq!(capabilities.profile_name, "all-codecs");
        for format in ["bmp", "qoi", "tiff", "jxl", "avif", "heic", "ico", "pnm"] {
            assert!(capabilities.image_inputs.contains(&format.to_owned()));
            assert!(capabilities.image_outputs.contains(&format.to_owned()));
        }
        for format in ["aiff", "alac"] {
            assert!(capabilities.audio_inputs.contains(&format.to_owned()));
            assert!(capabilities.audio_outputs.contains(&format.to_owned()));
        }
        for container in ["avi", "ts"] {
            assert!(
                capabilities
                    .video_containers
                    .contains(&container.to_owned())
            );
        }
        for codec in ["h264", "hevc", "av1", "vp9"] {
            assert!(capabilities.video_decode_codecs.contains(&codec.to_owned()));
        }
        for codec in ["h264", "av1", "vp9"] {
            assert!(capabilities.video_encode_codecs.contains(&codec.to_owned()));
        }
        for output in ["jxl", "avif", "heic"] {
            assert!(capabilities.animated_outputs.contains(&output.to_owned()));
        }
    }
    assert_eq!(
        capabilities.mediacodec_compiled,
        cfg!(all(target_os = "android", feature = "mediacodec"))
    );
    assert_eq!(
        capabilities.mediacodec_video_output_supported,
        cfg!(all(target_os = "android", feature = "mediacodec"))
    );
    assert_eq!(capabilities.nvenc_compiled, cfg!(feature = "nvenc"));
}

#[test]
fn probe_media_accepts_path_and_fd_endpoints() -> Result<(), FfiError> {
    let root = temp_dir("probe")?;
    let image = root.join("in.png");
    let wav = root.join("in.wav");
    write_png(&image, 16, 16)?;
    write_wav(&wav)?;

    let by_path = probe_media(path_endpoint(&image))?;
    assert_eq!(by_path.kind, "image");
    assert_eq!((by_path.width, by_path.height), (16, 16));
    assert_eq!(by_path.video_codec, None);
    assert_eq!(by_path.audio_codec, None);

    let input = File::open(&image)?;
    let by_fd = probe_media(fd_endpoint(input.as_raw_fd(), &image.to_string_lossy()))?;
    assert_eq!(by_fd.kind, "image");
    assert_eq!((by_fd.width, by_fd.height), (16, 16));
    assert_eq!(by_fd.video_codec, None);
    assert_eq!(by_fd.audio_codec, None);

    let audio = probe_media(path_endpoint(&wav))?;
    assert_eq!(audio.kind, "audio");
    assert_eq!(audio.video_codec, None);
    // The 16-bit integer mono WAV written above is described exactly.
    assert_eq!(audio.audio_codec.as_deref(), Some("pcm_s16le"));
    assert_eq!((audio.width, audio.height), (0, 0));

    let video = make_video(&root)?;
    let video_info = probe_media(path_endpoint(&video))?;
    assert_eq!(video_info.kind, "video");
    assert_eq!(video_info.video_codec.as_deref(), Some("H.264"));
    assert_eq!(video_info.audio_codec, None);
    assert_eq!((video_info.width, video_info.height), (64, 48));

    let video_file = File::open(&video)?;
    let video_fd = probe_media(fd_endpoint(
        video_file.as_raw_fd(),
        &video.to_string_lossy(),
    ))?;
    assert_eq!(video_fd.kind, "video");
    assert_eq!(video_fd.video_codec.as_deref(), Some("H.264"));
    assert_eq!((video_fd.width, video_fd.height), (64, 48));
    Ok(())
}

#[test]
fn ffi_errors_hide_staging_paths_and_cargo_instructions() -> Result<(), FfiError> {
    use fastconv_pipeline::PipelineError;

    let staging_input = "/data/user/0/com.fastconv/cache/fastconv-staging/job-42/input-clip.mp4";
    let staging_output =
        "/data/user/0/com.fastconv/cache/fastconv-staging/job-42/output-rendered.mp4";
    for (raw, expected) in [
        (staging_input, "clip.mp4"),
        (staging_output, "rendered.mp4"),
        ("/data/user/0/com.fastconv/cache/tmp/blob.bin", "blob.bin"),
        ("/data/data/com.fastconv/files/blob.bin", "blob.bin"),
    ] {
        let error = FfiError::from(PipelineError::Io {
            path: PathBuf::from(raw),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        });
        let FfiError::Pipeline { reason } = error else {
            return Err(FfiError::InvalidArgument {
                reason: format!("unexpected error variant for {raw}"),
            });
        };
        assert!(reason.contains(expected), "{reason} must name {expected}");
        for leaked in ["/data/user/", "/data/data/", "fastconv-staging", "job-42"] {
            assert!(
                !reason.contains(leaked),
                "{reason} leaks the internal path fragment {leaked}"
            );
        }
    }

    // A user-chosen path stays fully visible, even with a `cache` component.
    let user = FfiError::from(PipelineError::Io {
        path: PathBuf::from("/home/user/cache/movie.mp4"),
        source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
    });
    let FfiError::Pipeline { reason } = user else {
        return Err(FfiError::InvalidArgument {
            reason: "user IO errors must keep the Pipeline variant".to_owned(),
        });
    };
    assert!(reason.contains("/home/user/cache/movie.mp4"), "{reason}");

    let disabled = FfiError::from(PipelineError::FeatureDisabled {
        path: PathBuf::from(staging_input),
        component: "H.264 decoding",
        feature: "video-cpu-h264-dec",
    });
    let FfiError::FeatureDisabled { feature, reason } = disabled else {
        return Err(FfiError::InvalidArgument {
            reason: "feature-disabled pipelines must keep their FFI variant".to_owned(),
        });
    };
    assert_eq!(feature, "video-cpu-h264-dec");
    assert!(reason.contains("not compiled into this build"), "{reason}");
    assert!(reason.contains("clip.mp4"), "{reason}");
    assert!(!reason.contains("rebuild"), "{reason}");
    assert!(!reason.contains("/data/user/"), "{reason}");
    assert!(!reason.contains("fastconv-staging"), "{reason}");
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
        path_endpoint(&source),
        path_endpoint(&by_path),
        Some("webp".to_owned()),
        Some(75),
        false,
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
    convert_image(
        fd_endpoint(input.as_raw_fd(), "in.png"),
        fd_endpoint(output.as_raw_fd(), "by-fd.webp"),
        Some("webp".to_owned()),
        None,
        false,
        None,
        None,
        default_resource_budget(),
        None,
    )?;
    drop(output);
    assert!(fs::metadata(&by_fd)?.len() > 0);
    Ok(())
}

fn spatial(
    scale: Option<FfiScale>,
    crop: Option<FfiCrop>,
    pad: Option<FfiPad>,
    rotate_degrees: Option<u16>,
    flip_h: bool,
    flip_v: bool,
) -> FfiSpatialFilter {
    FfiSpatialFilter {
        scale,
        crop,
        pad,
        rotate_degrees,
        flip_h,
        flip_v,
    }
}

fn exact(width: u32, height: u32) -> FfiScale {
    FfiScale {
        width: Some(width),
        height: Some(height),
        fit: FfiScaleFit::Exact,
    }
}

fn padded(width: u32, height: u32) -> FfiPad {
    FfiPad {
        width,
        height,
        x: None,
        y: None,
        color_hex: None,
        color_rgb: Some(FfiRgbColor { r: 8, g: 9, b: 10 }),
    }
}

/// Runs `convert_image` for one filter over both endpoint kinds and returns
/// the probed dimensions of each output.
type Dimensions = (u32, u32);

fn filtered_dimensions(filter: FfiSpatialFilter) -> Result<(Dimensions, Dimensions), FfiError> {
    let root = temp_dir("spatial")?;
    let source = root.join("in.png");
    write_png(&source, 32, 24)?;
    let by_path = root.join("by-path.png");
    convert_image(
        path_endpoint(&source),
        path_endpoint(&by_path),
        Some("png".to_owned()),
        None,
        true,
        None,
        Some(filter.clone()),
        default_resource_budget(),
        None,
    )?;
    let path_info = probe_media(path_endpoint(&by_path))?;

    let by_fd = root.join("by-fd.png");
    let input = File::open(&source)?;
    let output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&by_fd)?;
    convert_image(
        fd_endpoint(input.as_raw_fd(), "in.png"),
        fd_endpoint(output.as_raw_fd(), "by-fd.png"),
        Some("png".to_owned()),
        None,
        true,
        None,
        Some(filter),
        default_resource_budget(),
        None,
    )?;
    drop(output);
    let fd_file = File::open(&by_fd)?;
    let fd_info = probe_media(fd_endpoint(fd_file.as_raw_fd(), "by-fd.png"))?;
    Ok((
        (path_info.width, path_info.height),
        (fd_info.width, fd_info.height),
    ))
}

#[test]
fn convert_image_spatial_filters_apply_to_path_and_fd() -> Result<(), FfiError> {
    for (filter, expected) in [
        (
            spatial(Some(exact(16, 12)), None, None, None, false, false),
            (16, 12),
        ),
        (
            spatial(
                None,
                Some(FfiCrop {
                    width: 10,
                    height: 8,
                    x: 2,
                    y: 2,
                }),
                None,
                None,
                false,
                false,
            ),
            (10, 8),
        ),
        (
            spatial(None, None, Some(padded(40, 30)), None, false, false),
            (40, 30),
        ),
        (spatial(None, None, None, Some(0), false, false), (32, 24)),
        (spatial(None, None, None, Some(90), false, false), (24, 32)),
        (spatial(None, None, None, Some(180), false, false), (32, 24)),
        (spatial(None, None, None, Some(270), false, false), (24, 32)),
        (spatial(None, None, None, None, true, false), (32, 24)),
        (spatial(None, None, None, None, false, true), (32, 24)),
        (spatial(None, None, None, None, true, true), (32, 24)),
    ] {
        let (by_path, by_fd) = filtered_dimensions(filter.clone())?;
        assert_eq!(by_path, expected, "path dimensions for {filter:?}");
        assert_eq!(by_fd, expected, "FD dimensions for {filter:?}");
    }
    Ok(())
}

#[test]
fn convert_image_double_flip_matches_rotate_180() -> Result<(), FfiError> {
    let root = temp_dir("flip-equivalence")?;
    let source = root.join("in.png");
    write_png(&source, 17, 11)?;
    let rotated = root.join("rotated.png");
    let flipped = root.join("flipped.png");
    for (target, filter) in [
        (&rotated, spatial(None, None, None, Some(180), false, false)),
        (&flipped, spatial(None, None, None, None, true, true)),
    ] {
        convert_image(
            path_endpoint(&source),
            path_endpoint(target),
            Some("png".to_owned()),
            None,
            true,
            None,
            Some(filter),
            default_resource_budget(),
            None,
        )?;
    }
    let (rotated_width, rotated_height, rotated_pixels) = read_png(&rotated)?;
    let (flipped_width, flipped_height, flipped_pixels) = read_png(&flipped)?;
    assert_eq!(
        (rotated_width, rotated_height),
        (flipped_width, flipped_height)
    );
    assert_eq!(
        rotated_pixels, flipped_pixels,
        "flip_h + flip_v must equal a 180-degree rotation"
    );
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
        FfiConvertAudioRequest {
            source: path_endpoint(&source),
            target: path_endpoint(&by_path),
            format: Some("wav".to_owned()),
            codec: None,
            quality: None,
            options: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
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
        FfiConvertAudioRequest {
            source: fd_endpoint(input.as_raw_fd(), "in.wav"),
            target: fd_endpoint(output.as_raw_fd(), "by-fd.wav"),
            format: Some("wav".to_owned()),
            codec: None,
            quality: None,
            options: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    drop(output);
    assert!(fs::metadata(&by_fd)?.len() > 0);
    Ok(())
}

#[test]
fn convert_audio_fx_and_advanced_options_on_path_and_fd() -> Result<(), FfiError> {
    let root = temp_dir("audio-fx")?;
    let source = root.join("in.wav");
    write_wav(&source)?;
    let options = FfiAudioOptions {
        sample_rate: Some(22_050),
        channels: Some(2),
        bit_depth: Some(FfiAudioBitDepth::Int16),
        bitrate_kbps: None,
        track_index: None,
    };
    let filter = FfiAudioFilter {
        start_ms: Some(0),
        end_ms: Some(50),
        speed: Some(2.0),
        volume_db: Some(-6.0),
    };

    let by_path = root.join("by-path.wav");
    convert_audio(
        FfiConvertAudioRequest {
            source: path_endpoint(&source),
            target: path_endpoint(&by_path),
            format: Some("wav".to_owned()),
            codec: None,
            quality: None,
            options: Some(options),
            audio_filter: Some(filter),
            budget: default_resource_budget(),
        },
        None,
    )?;
    let (channels, rate, bits, _) = read_wav(&by_path)?;
    assert_eq!((channels, rate, bits), (2, 22_050, 16));

    let by_fd = root.join("by-fd.wav");
    let input = File::open(&source)?;
    let output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&by_fd)?;
    convert_audio(
        FfiConvertAudioRequest {
            source: fd_endpoint(input.as_raw_fd(), "in.wav"),
            target: fd_endpoint(output.as_raw_fd(), "by-fd.wav"),
            format: Some("wav".to_owned()),
            codec: None,
            quality: None,
            options: Some(options),
            audio_filter: Some(filter),
            budget: default_resource_budget(),
        },
        None,
    )?;
    drop(output);
    let (channels, rate, bits, _) = read_wav(&by_fd)?;
    assert_eq!((channels, rate, bits), (2, 22_050, 16));

    // Bitrate is a path-only lossy option: FD audio always encodes WAV.
    let mp3 = root.join("out.mp3");
    convert_audio(
        FfiConvertAudioRequest {
            source: path_endpoint(&source),
            target: path_endpoint(&mp3),
            format: Some("mp3".to_owned()),
            codec: None,
            quality: None,
            options: Some(FfiAudioOptions {
                bitrate_kbps: Some(128),
                ..FfiAudioOptions::default()
            }),
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(fs::metadata(&mp3)?.len() > 0);
    Ok(())
}

#[test]
fn convert_audio_rejects_conflicting_quality_and_bitrate() {
    let target = PathBuf::from("unused.wav");
    let result = convert_audio(
        FfiConvertAudioRequest {
            source: path_endpoint(Path::new("unused.wav")),
            target: path_endpoint(&target),
            format: Some("wav".to_owned()),
            codec: None,
            quality: Some(80),
            options: Some(FfiAudioOptions {
                bitrate_kbps: Some(128),
                ..FfiAudioOptions::default()
            }),
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    );
    assert!(matches!(result, Err(FfiError::InvalidArgument { .. })));
}

#[test]
fn convert_audio_aiff_and_alac_on_path_and_fd() -> Result<(), FfiError> {
    let root = temp_dir("audio-aiff-alac")?;
    let source = root.join("in.wav");
    write_wav(&source)?;

    // (format, codec, file name) — ALAC must be accepted as an encoder codec
    // for both the `alac` container and an explicit `m4a` + `alac` pair.
    for (format, codec, name) in [
        ("aiff", None, "out.aiff"),
        ("alac", None, "out.alac"),
        ("alac", Some("alac"), "out2.alac"),
        ("m4a", Some("alac"), "out.m4a"),
        ("aiff", Some("pcm"), "out-pcm.aiff"),
    ] {
        let by_path = root.join(name);
        convert_audio(
            FfiConvertAudioRequest {
                source: path_endpoint(&source),
                target: path_endpoint(&by_path),
                format: Some(format.to_owned()),
                codec: codec.map(str::to_owned),
                quality: None,
                options: None,
                audio_filter: None,
                budget: default_resource_budget(),
            },
            None,
        )?;
        assert!(
            fs::metadata(&by_path)?.len() > 0,
            "{format}/{codec:?} path output must be non-empty"
        );
        assert_eq!(probe_media(path_endpoint(&by_path))?.kind, "audio");

        // FD branch: the codec parse must succeed here too (the historical
        // bug rejected `alac` before the pipeline saw it). The pipeline FD
        // audio encoder is WAV-only today (`fd.rs` rejects non-WAV modes
        // explicitly before truncation), so a non-WAV FD request must fail
        // with that explicit unavailability — never with a codec rejection
        // and never silently.
        let by_fd = root.join(format!("fd-{name}"));
        let input = File::open(&source)?;
        let output = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&by_fd)?;
        let fd_result = convert_audio(
            FfiConvertAudioRequest {
                source: fd_endpoint(input.as_raw_fd(), "in.wav"),
                target: fd_endpoint(output.as_raw_fd(), name),
                format: Some(format.to_owned()),
                codec: codec.map(str::to_owned),
                quality: None,
                options: None,
                audio_filter: None,
                budget: default_resource_budget(),
            },
            None,
        );
        drop(output);
        match fd_result {
            Ok(_) => {
                assert!(
                    fs::metadata(&by_fd)?.len() > 0,
                    "{format}/{codec:?} FD output must be non-empty"
                );
            }
            Err(FfiError::Pipeline { reason }) => {
                assert!(
                    reason.contains("not available on the file-descriptor path"),
                    "{format}/{codec:?} FD failure must be the explicit pipeline \
                     limitation, got: {reason}"
                );
            }
            Err(other) => {
                return Err(FfiError::InvalidArgument {
                    reason: format!("{format}/{codec:?} FD must not fail codec parsing: {other:?}"),
                });
            }
        }
    }

    // Stream-selection words are not encoders: rejected with the exact
    // historical reason before any file is touched, on both branches.
    for codec in ["copy", "none", " Copy "] {
        let result = convert_audio(
            FfiConvertAudioRequest {
                source: path_endpoint(&source),
                target: path_endpoint(&root.join("never.wav")),
                format: Some("alac".to_owned()),
                codec: Some(codec.to_owned()),
                quality: None,
                options: None,
                audio_filter: None,
                budget: default_resource_budget(),
            },
            None,
        );
        assert!(
            matches!(result, Err(FfiError::InvalidArgument { ref reason }) if reason == "audio codec must name an encoder, not copy or none"),
            "{codec:?} -> {result:?}"
        );
    }
    Ok(())
}

#[test]
fn convert_image_options_on_path_and_fd() -> Result<(), FfiError> {
    let root = temp_dir("image-options")?;
    let source = root.join("in.png");
    write_png(&source, 32, 32)?;

    // Valid: PNG compression level, TIFF deflate+level, JPEG chroma.
    for (format, options, name) in [
        (
            "png",
            FfiImageOptions {
                compression_level: Some(FfiCompressionLevel::Fast),
                ..FfiImageOptions::default()
            },
            "out.png",
        ),
        (
            "tiff",
            FfiImageOptions {
                compression_level: Some(FfiCompressionLevel::Best),
                tiff_compression: Some(FfiTiffCompression::Deflate),
                ..FfiImageOptions::default()
            },
            "out.tiff",
        ),
        (
            "jpeg",
            FfiImageOptions {
                chroma: Some(FfiChromaSubsampling::Yuv444),
                ..FfiImageOptions::default()
            },
            "out.jpg",
        ),
    ] {
        let by_path = root.join(name);
        convert_image(
            path_endpoint(&source),
            path_endpoint(&by_path),
            Some(format.to_owned()),
            None,
            format == "png" || format == "tiff",
            Some(options),
            None,
            default_resource_budget(),
            None,
        )?;
        assert!(fs::metadata(&by_path)?.len() > 0, "{format} path output");

        let by_fd = root.join(format!("fd-{name}"));
        let input = File::open(&source)?;
        let output = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&by_fd)?;
        convert_image(
            fd_endpoint(input.as_raw_fd(), "in.png"),
            fd_endpoint(output.as_raw_fd(), name),
            Some(format.to_owned()),
            None,
            format == "png" || format == "tiff",
            Some(options),
            None,
            default_resource_budget(),
            None,
        )?;
        drop(output);
        assert!(fs::metadata(&by_fd)?.len() > 0, "{format} FD output");
    }
    Ok(())
}

#[test]
fn convert_image_rejects_invalid_options_with_unsupported() -> Result<(), FfiError> {
    let root = temp_dir("image-options-invalid")?;
    let source = root.join("in.png");
    write_png(&source, 32, 32)?;
    // Invalid combinations are rejected on the path branch (option
    // validation happens during planning) with a typed Unsupported error.
    for (format, lossless, options) in [
        (
            "png",
            true,
            FfiImageOptions {
                tiff_compression: Some(FfiTiffCompression::Deflate),
                ..FfiImageOptions::default()
            },
        ),
        (
            "tiff",
            true,
            FfiImageOptions {
                compression_level: Some(FfiCompressionLevel::Fast),
                tiff_compression: Some(FfiTiffCompression::Lzw),
                ..FfiImageOptions::default()
            },
        ),
        (
            "jpeg",
            false,
            FfiImageOptions {
                compression_level: Some(FfiCompressionLevel::Fast),
                ..FfiImageOptions::default()
            },
        ),
        (
            "heic",
            false,
            FfiImageOptions {
                compression_level: Some(FfiCompressionLevel::Fast),
                ..FfiImageOptions::default()
            },
        ),
        (
            "png",
            true,
            FfiImageOptions {
                chroma: Some(FfiChromaSubsampling::Yuv420),
                ..FfiImageOptions::default()
            },
        ),
    ] {
        let extension = if format == "jpeg" { "jpg" } else { format };
        let result = convert_image(
            path_endpoint(&source),
            path_endpoint(&root.join(format!("never.{extension}"))),
            Some(format.to_owned()),
            None,
            lossless,
            Some(options),
            None,
            default_resource_budget(),
            None,
        );
        assert!(
            matches!(result, Err(FfiError::Unsupported { .. })),
            "{format} invalid options must be Unsupported: {result:?}"
        );
    }
    Ok(())
}

fn make_video(root: &Path) -> Result<PathBuf, FfiError> {
    let first = root.join("frame-0.png");
    let second = root.join("frame-1.png");
    write_png(&first, 64, 48)?;
    write_png(&second, 64, 48)?;
    let target = root.join("clip.mp4");
    stack_images(
        FfiStackImagesRequest {
            sources: vec![
                first.to_string_lossy().into_owned(),
                second.to_string_lossy().into_owned(),
            ],
            target: target.to_string_lossy().into_owned(),
            fps: 2.0,
            format: Some("mp4".to_owned()),
            vcodec: Some("h264".to_owned()),
            quality: None,
            loop_count: None,
            spatial_filter: None,
            backend_name: "cpu".to_owned(),
            budget: default_resource_budget(),
        },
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
        path_endpoint(&video),
        path_endpoint(&remuxed),
        Some("mkv".to_owned()),
        default_resource_budget(),
        None,
    )?;
    assert!(fs::metadata(&remuxed)?.len() > 0);

    let transcoded = root.join("transcoded.mp4");
    transcode_video(
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&transcoded),
            format: Some("mp4".to_owned()),
            vcodec: None,
            acodec: None,
            quality: None,
            vbitrate: None,
            backend_name: "cpu".to_owned(),
            hwdecode: "cpu".to_owned(),
            video_options: None,
            spatial_filter: None,
            temporal_filter: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(fs::metadata(&transcoded)?.len() > 0);

    let frames = root.join("frames");
    extract_frames(
        FfiExtractFramesRequest {
            source: path_endpoint(&video),
            output_dir: frames.to_string_lossy().into_owned(),
            format: Some("png".to_owned()),
            quality: None,
            every: None,
            fps: None,
            start: 0,
            end: None,
            spatial_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(
        !frames.is_empty() && assert_frames(&frames)? > 0,
        "{frames:?}"
    );
    Ok(())
}

/// Probes an animation's canonical canvas dimensions.
fn probed_dimensions(path: &Path) -> Result<(u32, u32), FfiError> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| FfiError::Probe {
        reason: err.to_string(),
    })?;
    let stream = probed.streams.first().ok_or_else(|| FfiError::Probe {
        reason: format!("{} has no stream", path.display()),
    })?;
    let width = stream.width().ok_or_else(|| FfiError::Probe {
        reason: format!("{} has no width", path.display()),
    })?;
    let height = stream.height().ok_or_else(|| FfiError::Probe {
        reason: format!("{} has no height", path.display()),
    })?;
    Ok((width.get(), height.get()))
}

/// Probes an animation and asserts its recorded loop count matches the request.
fn assert_animation_loop(path: &Path, label: &str, loop_count: u16) -> Result<(), FfiError> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| FfiError::Probe {
        reason: err.to_string(),
    })?;
    let actual = probed
        .streams
        .iter()
        .find_map(fastconv_domain::VideoStreamInfo::animation)
        .map(fastconv_domain::AnimationMeta::loop_count)
        .ok_or_else(|| FfiError::Probe {
            reason: format!("{label} output carries no animation metadata"),
        })?;
    let expected = if loop_count == 0 {
        fastconv_domain::AnimationLoop::Infinite
    } else {
        fastconv_domain::AnimationLoop::Times(std::num::NonZeroU16::new(loop_count).ok_or_else(
            || FfiError::InvalidArgument {
                reason: "non-zero loop count".to_owned(),
            },
        )?)
    };
    assert_eq!(actual, expected, "loop count in {label} animation");
    Ok(())
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one flat sequence of transcode scenarios sharing one synthetic source"
)]
fn transcode_video_applies_fx_and_advanced_options() -> Result<(), FfiError> {
    let root = temp_dir("video-fx")?;
    let video = make_video(&root)?;

    // Spatial scale + rotate.
    let spatial_out = root.join("spatial.mp4");
    transcode_video(
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&spatial_out),
            format: Some("mp4".to_owned()),
            vcodec: None,
            acodec: None,
            quality: None,
            vbitrate: None,
            backend_name: "cpu".to_owned(),
            hwdecode: "cpu".to_owned(),
            video_options: None,
            spatial_filter: Some(spatial(None, None, None, Some(90), false, false)),
            temporal_filter: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(fs::metadata(&spatial_out)?.len() > 0);

    // Temporal trim + fps + speed.
    let temporal_out = root.join("temporal.mp4");
    transcode_video(
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&temporal_out),
            format: Some("mp4".to_owned()),
            vcodec: None,
            acodec: None,
            quality: None,
            vbitrate: None,
            backend_name: "cpu".to_owned(),
            hwdecode: "cpu".to_owned(),
            video_options: None,
            spatial_filter: None,
            temporal_filter: Some(FfiTemporalFilter {
                start_ms: Some(0),
                end_ms: Some(500),
                fps: Some(4.0),
                speed: Some(1.5),
            }),
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(fs::metadata(&temporal_out)?.len() > 0);

    // Audio encode overrides are validated even for a silent source.
    let audio_out = root.join("audio.mp4");
    transcode_video(
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&audio_out),
            format: Some("mp4".to_owned()),
            vcodec: None,
            acodec: Some("aac".to_owned()),
            quality: None,
            vbitrate: None,
            backend_name: "cpu".to_owned(),
            hwdecode: "cpu".to_owned(),
            video_options: Some(FfiVideoOptions {
                audio_bitrate_kbps: Some(96),
                audio_sample_rate: Some(44_100),
                audio_channels: Some(2),
                loop_count: None,
            }),
            spatial_filter: None,
            temporal_filter: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(fs::metadata(&audio_out)?.len() > 0);

    // Animation loop count on GIF and WebP outputs.
    for (extension, format) in [("gif", "gif"), ("webp", "webp")] {
        for loop_count in [0_u16, 3] {
            let animation = root.join(format!("loop-{loop_count}.{extension}"));
            transcode_video(
                FfiTranscodeVideoRequest {
                    source: path_endpoint(&video),
                    target: path_endpoint(&animation),
                    format: Some(format.to_owned()),
                    vcodec: None,
                    acodec: None,
                    quality: None,
                    vbitrate: None,
                    backend_name: "cpu".to_owned(),
                    hwdecode: "cpu".to_owned(),
                    video_options: Some(FfiVideoOptions {
                        loop_count: Some(loop_count),
                        ..FfiVideoOptions::default()
                    }),
                    spatial_filter: None,
                    temporal_filter: None,
                    audio_filter: None,
                    budget: default_resource_budget(),
                },
                None,
            )?;
            assert!(
                fs::metadata(&animation)?.len() > 0,
                "empty {extension} animation for loop {loop_count}"
            );
            assert_animation_loop(&animation, extension, loop_count)?;
        }
    }
    Ok(())
}

#[test]
fn transcode_video_rejects_loop_count_on_non_animation() -> Result<(), FfiError> {
    let root = temp_dir("video-loop-reject")?;
    let video = make_video(&root)?;
    let result = transcode_video(
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&root.join("out.mp4")),
            format: Some("mp4".to_owned()),
            vcodec: None,
            acodec: None,
            quality: None,
            vbitrate: None,
            backend_name: "cpu".to_owned(),
            hwdecode: "cpu".to_owned(),
            video_options: Some(FfiVideoOptions {
                loop_count: Some(2),
                ..FfiVideoOptions::default()
            }),
            spatial_filter: None,
            temporal_filter: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    );
    assert!(
        matches!(result, Err(FfiError::InvalidArgument { .. })),
        "loop count on .mp4 must be rejected as an invalid combination: {result:?}"
    );
    Ok(())
}

#[test]
fn extract_frames_supports_fps_and_spatial_filter() -> Result<(), FfiError> {
    let root = temp_dir("frames-fx")?;
    let video = make_video(&root)?;

    let fps_dir = root.join("fps");
    extract_frames(
        FfiExtractFramesRequest {
            source: path_endpoint(&video),
            output_dir: fps_dir.to_string_lossy().into_owned(),
            format: Some("png".to_owned()),
            quality: None,
            every: None,
            fps: Some(1.0),
            start: 0,
            end: None,
            spatial_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(assert_frames(&fps_dir)? > 0);

    let scaled_dir = root.join("scaled");
    extract_frames(
        FfiExtractFramesRequest {
            source: path_endpoint(&video),
            output_dir: scaled_dir.to_string_lossy().into_owned(),
            format: Some("png".to_owned()),
            quality: None,
            every: None,
            fps: None,
            start: 0,
            end: None,
            spatial_filter: Some(spatial(Some(exact(32, 24)), None, None, None, false, false)),
            budget: default_resource_budget(),
        },
        None,
    )?;
    let first = fs::read_dir(&scaled_dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_file())
        .ok_or_else(|| FfiError::Io {
            reason: "no extracted frame".to_owned(),
        })?;
    let (width, height, _) = read_png(&first)?;
    assert_eq!((width, height), (32, 24));

    let conflicting = extract_frames(
        FfiExtractFramesRequest {
            source: path_endpoint(&video),
            output_dir: root.join("conflict").to_string_lossy().into_owned(),
            format: Some("png".to_owned()),
            quality: None,
            every: Some(1),
            fps: Some(2.0),
            start: 0,
            end: None,
            spatial_filter: None,
            budget: default_resource_budget(),
        },
        None,
    );
    assert!(matches!(conflicting, Err(FfiError::InvalidArgument { .. })));
    Ok(())
}

#[test]
fn stack_images_supports_loop_count_and_spatial_filter() -> Result<(), FfiError> {
    let root = temp_dir("stack-fx")?;
    let first = root.join("a.png");
    let second = root.join("b.png");
    write_png(&first, 16, 12)?;
    write_png(&second, 16, 12)?;
    let target = root.join("out.gif");
    stack_images(
        FfiStackImagesRequest {
            sources: vec![
                first.to_string_lossy().into_owned(),
                second.to_string_lossy().into_owned(),
            ],
            target: target.to_string_lossy().into_owned(),
            fps: 10.0,
            format: Some("gif".to_owned()),
            vcodec: None,
            quality: None,
            loop_count: Some(2),
            spatial_filter: Some(spatial(Some(exact(8, 6)), None, None, None, false, false)),
            backend_name: "cpu".to_owned(),
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert!(fs::metadata(&target)?.len() > 0);

    // A loop count on a video container is rejected, not silently dropped.
    let video_target = root.join("out.mp4");
    let rejected = stack_images(
        FfiStackImagesRequest {
            sources: vec![first.to_string_lossy().into_owned()],
            target: video_target.to_string_lossy().into_owned(),
            fps: 10.0,
            format: Some("mp4".to_owned()),
            vcodec: Some("h264".to_owned()),
            quality: None,
            loop_count: Some(2),
            spatial_filter: None,
            backend_name: "cpu".to_owned(),
            budget: default_resource_budget(),
        },
        None,
    );
    assert!(rejected.is_err());
    Ok(())
}

#[test]
fn stack_images_accepts_odd_dimensions_without_a_filter() -> Result<(), FfiError> {
    let root = temp_dir("stack-odd")?;
    let first = root.join("a.png");
    let second = root.join("b.png");
    write_png(&first, 33, 27)?;
    write_png(&second, 33, 27)?;
    for (extension, format) in [("gif", "gif"), ("webp", "webp")] {
        let target = root.join(format!("odd.{extension}"));
        stack_images(
            FfiStackImagesRequest {
                sources: vec![
                    first.to_string_lossy().into_owned(),
                    second.to_string_lossy().into_owned(),
                ],
                target: target.to_string_lossy().into_owned(),
                fps: 10.0,
                format: Some(format.to_owned()),
                vcodec: None,
                quality: None,
                loop_count: None,
                spatial_filter: None,
                backend_name: "cpu".to_owned(),
                budget: default_resource_budget(),
            },
            None,
        )?;
        assert_eq!(
            probed_dimensions(&target)?,
            (33, 27),
            "odd-dimension {extension} stack"
        );
    }
    Ok(())
}

#[test]
fn stack_images_normalizes_mixed_aspect_frames_with_fit_width() -> Result<(), FfiError> {
    let root = temp_dir("stack-mixed")?;
    let wide = root.join("wide.png");
    let tall = root.join("tall.png");
    write_png(&wide, 64, 32)?;
    write_png(&tall, 32, 64)?;
    let target = root.join("mixed.gif");
    stack_images(
        FfiStackImagesRequest {
            sources: vec![
                wide.to_string_lossy().into_owned(),
                tall.to_string_lossy().into_owned(),
            ],
            target: target.to_string_lossy().into_owned(),
            fps: 10.0,
            format: Some("gif".to_owned()),
            vcodec: None,
            quality: None,
            loop_count: None,
            spatial_filter: Some(spatial(
                Some(FfiScale {
                    width: Some(64),
                    height: None,
                    fit: FfiScaleFit::FitWidth,
                }),
                None,
                None,
                None,
                false,
                false,
            )),
            backend_name: "cpu".to_owned(),
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert_eq!(probed_dimensions(&target)?, (64, 32));
    Ok(())
}

#[test]
fn stack_images_resolves_crop_and_rotation_before_scale_limits() -> Result<(), FfiError> {
    let root = temp_dir("stack-crop-rotate")?;
    let wide = root.join("wide.png");
    let tall = root.join("tall.png");
    write_png(&wide, 64, 32)?;
    write_png(&tall, 32, 64)?;
    let target = root.join("crop-rotate.gif");
    // Mixed native sizes with crop + rotation + aspect-preserving scale: the
    // geometry must be resolved before the canvas limits are checked.
    stack_images(
        FfiStackImagesRequest {
            sources: vec![
                wide.to_string_lossy().into_owned(),
                tall.to_string_lossy().into_owned(),
            ],
            target: target.to_string_lossy().into_owned(),
            fps: 10.0,
            format: Some("gif".to_owned()),
            vcodec: None,
            quality: None,
            loop_count: None,
            spatial_filter: Some(spatial(
                Some(FfiScale {
                    width: Some(16),
                    height: None,
                    fit: FfiScaleFit::FitWidth,
                }),
                Some(FfiCrop {
                    width: 16,
                    height: 16,
                    x: 0,
                    y: 0,
                }),
                None,
                Some(90),
                false,
                false,
            )),
            backend_name: "cpu".to_owned(),
            budget: default_resource_budget(),
        },
        None,
    )?;
    assert_eq!(probed_dimensions(&target)?, (16, 16));
    Ok(())
}

#[test]
fn convert_image_fd_failure_preserves_existing_output() -> Result<(), FfiError> {
    let root = temp_dir("image-fd-preserve")?;
    let source = root.join("in.png");
    write_png(&source, 32, 32)?;
    let target = root.join("out.png");
    let sentinel = b"KEEP_ME";
    fs::write(&target, sentinel)?;

    let input = File::open(&source)?;
    let output = OpenOptions::new()
        .write(true)
        .truncate(false)
        .open(&target)?;
    let result = convert_image(
        fd_endpoint(input.as_raw_fd(), "in.png"),
        fd_endpoint(output.as_raw_fd(), "out.png"),
        Some("png".to_owned()),
        None,
        false,
        None,
        Some(spatial(
            None,
            Some(FfiCrop {
                width: 100,
                height: 100,
                x: 0,
                y: 0,
            }),
            None,
            None,
            false,
            false,
        )),
        default_resource_budget(),
        None,
    );
    drop(output);
    assert!(result.is_err(), "out-of-bounds crop must fail: {result:?}");
    assert_eq!(
        fs::read(&target)?,
        sentinel,
        "output was truncated on failure"
    );
    Ok(())
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one flat table of invalid inputs keeps each rejection reason next to its case"
)]
fn validation_errors_are_explicit() -> Result<(), FfiError> {
    let root = temp_dir("validation")?;
    let source = root.join("in.png");
    write_png(&source, 8, 8)?;
    let image_target = PathBuf::from("unused.png");
    let image = |filter: FfiSpatialFilter| {
        convert_image(
            path_endpoint(&source),
            path_endpoint(&image_target),
            Some("png".to_owned()),
            None,
            true,
            None,
            Some(filter),
            default_resource_budget(),
            None,
        )
    };
    for filter in [
        spatial(None, None, None, Some(45), false, false),
        spatial(Some(exact(0, 8)), None, None, None, false, false),
        spatial(
            None,
            Some(FfiCrop {
                width: 0,
                height: 4,
                x: 0,
                y: 0,
            }),
            None,
            None,
            false,
            false,
        ),
        spatial(None, None, Some(padded(0, 4)), None, false, false),
    ] {
        assert!(
            matches!(image(filter.clone()), Err(FfiError::InvalidArgument { .. })),
            "spatial filter {filter:?} must be rejected"
        );
    }

    let audio_source = root.join("in.wav");
    write_wav(&audio_source)?;
    let audio_target = PathBuf::from("unused.wav");
    let audio = |filter: FfiAudioFilter| {
        convert_audio(
            FfiConvertAudioRequest {
                source: path_endpoint(&audio_source),
                target: path_endpoint(&audio_target),
                format: Some("wav".to_owned()),
                codec: None,
                quality: None,
                options: None,
                audio_filter: Some(filter),
                budget: default_resource_budget(),
            },
            None,
        )
    };
    for filter in [
        FfiAudioFilter {
            start_ms: Some(100),
            end_ms: Some(100),
            ..FfiAudioFilter::default()
        },
        FfiAudioFilter {
            start_ms: Some(200),
            end_ms: Some(100),
            ..FfiAudioFilter::default()
        },
        FfiAudioFilter {
            speed: Some(f64::NAN),
            ..FfiAudioFilter::default()
        },
        FfiAudioFilter {
            speed: Some(f64::INFINITY),
            ..FfiAudioFilter::default()
        },
        FfiAudioFilter {
            speed: Some(65.0),
            ..FfiAudioFilter::default()
        },
        FfiAudioFilter {
            volume_db: Some(f64::NAN),
            ..FfiAudioFilter::default()
        },
        FfiAudioFilter {
            volume_db: Some(41.0),
            ..FfiAudioFilter::default()
        },
    ] {
        assert!(
            matches!(audio(filter), Err(FfiError::InvalidArgument { .. })),
            "audio filter {filter:?} must be rejected"
        );
    }

    let temporal = |filter: FfiTemporalFilter| {
        extract_frames(
            FfiExtractFramesRequest {
                source: path_endpoint(&source),
                output_dir: root.join("frames").to_string_lossy().into_owned(),
                format: Some("png".to_owned()),
                quality: None,
                every: None,
                fps: Some(filter.fps.unwrap_or(1.0)),
                start: 0,
                end: None,
                spatial_filter: None,
                budget: default_resource_budget(),
            },
            None,
        )
    };
    for fps in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert!(
            matches!(
                temporal(FfiTemporalFilter {
                    fps: Some(fps),
                    ..FfiTemporalFilter::default()
                }),
                Err(FfiError::InvalidArgument { .. })
            ),
            "fps {fps} must be rejected"
        );
    }

    // A filter combined with a video stream copy has no execution path.
    let video = make_video(&root)?;
    let copy = transcode_video(
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&root.join("copy.mp4")),
            format: Some("mp4".to_owned()),
            vcodec: Some("copy".to_owned()),
            acodec: None,
            quality: None,
            vbitrate: None,
            backend_name: "cpu".to_owned(),
            hwdecode: "cpu".to_owned(),
            video_options: None,
            spatial_filter: Some(spatial(Some(exact(32, 24)), None, None, None, false, false)),
            temporal_filter: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    );
    assert!(matches!(copy, Err(FfiError::InvalidArgument { .. })));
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
        path_endpoint(&source),
        path_endpoint(&target),
        Some("webp".to_owned()),
        None,
        false,
        None,
        None,
        default_resource_budget(),
        Some(Box::new(observer.clone())),
    )?;
    assert!(!observer.progress.lock().map_err(lock_error)?.is_empty());

    *observer.cancelled.lock().map_err(lock_error)? = true;
    let cancelled_target = root.join("cancelled.webp");
    let result = convert_image(
        path_endpoint(&source),
        path_endpoint(&cancelled_target),
        Some("webp".to_owned()),
        None,
        false,
        None,
        None,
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
        fd_endpoint(file.as_raw_fd(), &source.to_string_lossy()),
        fd_endpoint(file.as_raw_fd(), &source.to_string_lossy()),
        Some("webp".to_owned()),
        None,
        false,
        None,
        None,
        default_resource_budget(),
        None,
    );
    assert!(matches!(result, Err(FfiError::Probe { .. })));
    Ok(())
}

fn duplicate_fd_probe(fd: i32) -> Result<(), FfiError> {
    probe_media(fd_endpoint(fd, "in.png")).map(|_| ())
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
        FfiTranscodeVideoRequest {
            source: path_endpoint(&video),
            target: path_endpoint(&root.join("out.mp4")),
            format: Some("mp4".to_owned()),
            vcodec: None,
            acodec: None,
            quality: None,
            vbitrate: None,
            backend_name: backend_name.to_owned(),
            hwdecode: hwdecode.to_owned(),
            video_options: None,
            spatial_filter: None,
            temporal_filter: None,
            audio_filter: None,
            budget: default_resource_budget(),
        },
        None,
    )
    .map(|_| ())
}
