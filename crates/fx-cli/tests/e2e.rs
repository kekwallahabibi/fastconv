//! Real `fastconv-fx` runs on generated fixtures: every pixel goes through
//! probe → domain → pipeline with no `ffmpeg`/`ffprobe` in the test process.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use fastconv_domain::ScaleSpec;

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");
const FORMS: [&str; 4] = ["16x12", "16x?", "?x12", "fit:16x16"];
const ALGOS: [&str; 3] = ["bilinear", "bicubic", "lanczos3"];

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

fn run_failure(args: &[&str]) -> Result<String, String> {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
    if output.status.success() {
        return Err(format!(
            "fastconv-fx {} unexpectedly succeeded: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stderr).into_owned())
}

fn as_str(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("non-UTF-8 path: {}", path.display()))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Result<Self, String> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fastconv-fx-scale-e2e-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).map_err(|err| format!("cannot create temp dir: {err}"))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.path).ok();
    }
}

fn write_png(path: &Path, width: u32, height: u32, alpha: bool) -> Result<(), String> {
    let file = File::create(path).map_err(|err| format!("cannot create PNG: {err}"))?;
    let mut encoder = fc_png::Encoder::new(BufWriter::new(file), width, height);
    if alpha {
        encoder.set_color(fc_png::ColorType::Rgba);
    } else {
        encoder.set_color(fc_png::ColorType::Rgb);
    }
    encoder.set_depth(fc_png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|err| format!("cannot write PNG header: {err}"))?;
    let channels = if alpha { 4_usize } else { 3 };
    let count = (u64::from(width) * u64::from(height) * channels as u64)
        .try_into()
        .map_err(|_| "PNG buffer too large".to_owned())?;
    let mut pixels = Vec::with_capacity(count);
    for y in 0..height {
        for x in 0..width {
            let red = u8::try_from((x * 17 + y * 3) % 256).unwrap_or(0);
            let green = u8::try_from((x * 5 + y * 11) % 256).unwrap_or(0);
            let blue = u8::try_from((x * 31 + y * 7) % 256).unwrap_or(0);
            pixels.push(red);
            pixels.push(green);
            pixels.push(blue);
            if alpha {
                // A visible opaque half and a fully transparent half make alpha
                // loss easy to detect after a resize.
                pixels.push(if x * 2 < width { 255 } else { 0 });
            }
        }
    }
    writer
        .write_image_data(&pixels)
        .map_err(|err| format!("cannot write PNG pixels: {err}"))
}

fn png_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let decoder = fc_png::Decoder::new(BufReader::new(
        File::open(path).map_err(|err| format!("cannot open PNG: {err}"))?,
    ));
    let reader = decoder
        .read_info()
        .map_err(|err| format!("cannot read PNG header: {err}"))?;
    Ok((reader.info().width, reader.info().height))
}

fn png_has_opaque_and_transparent(path: &Path) -> Result<bool, String> {
    let decoder = fc_png::Decoder::new(BufReader::new(
        File::open(path).map_err(|err| format!("cannot open PNG: {err}"))?,
    ));
    let mut reader = decoder
        .read_info()
        .map_err(|err| format!("cannot read PNG header: {err}"))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| "cannot size PNG buffer".to_owned())?;
    let mut buffer = vec![0_u8; size];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|err| format!("cannot decode PNG: {err}"))?;
    if info.color_type != fc_png::ColorType::Rgba || info.bit_depth != fc_png::BitDepth::Eight {
        return Ok(false);
    }
    let mut saw_opaque = false;
    let mut saw_transparent = false;
    for pixel in buffer[..info.buffer_size()].as_chunks::<4>().0 {
        match pixel[3] {
            0 => saw_transparent = true,
            255 => saw_opaque = true,
            _ => {}
        }
    }
    Ok(saw_opaque && saw_transparent)
}

fn probe_image_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let probed = fastconv_probe::probe_image(path).map_err(|err| err.to_string())?;
    Ok((
        probed.dimensions.width().get(),
        probed.dimensions.height().get(),
    ))
}

/// The still-image probe deliberately rejects animated GIFs, so read the
/// logical-screen descriptor directly for animation outputs.
fn gif_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let bytes = fs::read(path).map_err(|err| format!("cannot open GIF: {err}"))?;
    let signature = bytes
        .get(..6)
        .ok_or_else(|| "GIF header is too short".to_owned())?;
    if signature != b"GIF87a" && signature != b"GIF89a" {
        return Err(format!("{} is not a GIF", path.display()));
    }
    let width = u16::from_le_bytes([bytes[6], bytes[7]]);
    let height = u16::from_le_bytes([bytes[8], bytes[9]]);
    Ok((u32::from(width), u32::from(height)))
}

fn probe_video_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| err.to_string())?;
    probed
        .streams
        .iter()
        .find_map(|stream| {
            stream
                .width()
                .zip(stream.height())
                .map(|(width, height)| (width.get(), height.get()))
        })
        .ok_or_else(|| format!("no video stream with dimensions in {}", path.display()))
}

fn expected_dimensions(form: &str, width: u32, height: u32) -> Result<(u32, u32), String> {
    let scale = ScaleSpec::parse(form).map_err(|err| err.to_string())?;
    let resolved = scale
        .resolve(width, height, 1, u32::MAX)
        .map_err(|err| err.to_string())?;
    Ok((resolved.width().get(), resolved.height().get()))
}

fn generate_video(dir: &TempDir, name: &str, width: u32, height: u32) -> Result<PathBuf, String> {
    let first = dir.path().join("source-a.png");
    let second = dir.path().join("source-b.png");
    write_png(&first, width, height, false)?;
    write_png(&second, width, height, false)?;
    let target = dir.path().join(name);
    let extension = target
        .extension()
        .and_then(|ext| ext.to_str())
        .ok_or_else(|| "video fixture needs an extension".to_owned())?;
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&target)?,
        "--to",
        extension,
        "--backend",
        "cpu",
    ])?;
    Ok(target)
}

#[test]
fn probe_and_convert_a_real_png() -> Result<(), String> {
    let dir = TempDir::new("plain")?;
    let source = dir.path().join("input.png");
    let target = dir.path().join("output.png");
    write_png(&source, 4, 4, true)?;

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
    Ok(())
}

#[test]
fn convert_scales_png_with_every_form_and_algorithm_preserving_alpha() -> Result<(), String> {
    let dir = TempDir::new("convert-png")?;
    let source = dir.path().join("source.png");
    write_png(&source, 32, 24, true)?;
    for form in FORMS {
        for algo in ALGOS {
            let target = dir
                .path()
                .join(format!("scaled-{form}-{algo}.png").replace(':', "_"));
            run(&[
                "convert",
                as_str(&source)?,
                as_str(&target)?,
                "--scale",
                form,
                "--scale-algo",
                algo,
            ])?;
            assert_eq!(
                png_dimensions(&target)?,
                expected_dimensions(form, 32, 24)?,
                "convert --scale {form} --scale-algo {algo}"
            );
            assert!(
                png_has_opaque_and_transparent(&target)?,
                "alpha was lost for {form}/{algo}"
            );
        }
    }
    // `--flag=value` syntax must be equivalent to the spaced form.
    let inline = dir.path().join("inline.png");
    run(&[
        "convert",
        as_str(&source)?,
        as_str(&inline)?,
        &format!("--scale={}", FORMS[0]),
        "--scale-algo=bicubic",
    ])?;
    assert_eq!(
        png_dimensions(&inline)?,
        expected_dimensions(FORMS[0], 32, 24)?
    );
    Ok(())
}

#[test]
fn convert_scales_webp_and_rejects_format_dimension_limits() -> Result<(), String> {
    let dir = TempDir::new("convert-limits")?;
    let source = dir.path().join("source.png");
    write_png(&source, 32, 24, false)?;

    let webp = dir.path().join("scaled.webp");
    run(&[
        "convert",
        as_str(&source)?,
        as_str(&webp)?,
        "--scale",
        "16x12",
    ])?;
    assert_eq!(probe_image_dimensions(&webp)?, (16, 12));

    for (form, extension, limit) in [
        ("16384x10", "webp", "16383"),
        ("65536x10", "gif", "65535"),
        ("300x300", "ico", "256"),
    ] {
        let target = dir.path().join(format!("too-big-{limit}.{extension}"));
        let message = run_failure(&[
            "convert",
            as_str(&source)?,
            as_str(&target)?,
            "--scale",
            form,
        ])?;
        assert!(
            message.contains(limit),
            "missing {limit} limit in diagnostic: {message}"
        );
        assert!(
            !target.exists(),
            "validation failure still created {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn convert_rejects_invalid_scale_requests_without_writing_output() -> Result<(), String> {
    let dir = TempDir::new("convert-errors")?;
    let source = dir.path().join("source.png");
    write_png(&source, 32, 24, false)?;
    for args in [
        vec!["--scale-algo", "bicubic"],
        vec!["--scale", "0x0"],
        vec!["--scale", "16x12", "--scale", "8x6"],
        vec!["--scale=16x12", "--scale-algo", "nearest"],
    ] {
        let target = dir.path().join(format!("bad-{}.png", args.len()));
        let mut full = vec!["convert", as_str(&source)?, as_str(&target)?];
        full.extend(args.iter().copied());
        let message = run_failure(&full)?;
        assert!(!message.is_empty(), "missing diagnostic for {args:?}");
        assert!(
            !target.exists(),
            "invalid request created {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn stack_normalizes_mixed_resolution_images_to_gif_and_apng() -> Result<(), String> {
    let dir = TempDir::new("stack-anim")?;
    let first = dir.path().join("a.png");
    let second = dir.path().join("b.png");
    write_png(&first, 32, 24, false)?;
    write_png(&second, 16, 12, true)?;

    let gif = dir.path().join("mixed.gif");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&gif)?,
        "--scale",
        "16x12",
        "--backend",
        "cpu",
    ])?;
    assert_eq!(gif_dimensions(&gif)?, (16, 12));

    let apng = dir.path().join("mixed.png");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&apng)?,
        "--to",
        "apng",
        "--scale=16x12",
        "--scale-algo=bicubic",
        "--backend",
        "cpu",
    ])?;
    assert_eq!(png_dimensions(&apng)?, (16, 12));
    Ok(())
}

#[test]
fn stack_without_scale_rejects_mixed_resolution_inputs() -> Result<(), String> {
    let dir = TempDir::new("stack-mismatch")?;
    let first = dir.path().join("a.png");
    let second = dir.path().join("b.png");
    write_png(&first, 32, 24, false)?;
    write_png(&second, 16, 12, true)?;
    let target = dir.path().join("unscaled.gif");

    let message = run_failure(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&target)?,
        "--backend",
        "cpu",
    ])?;
    assert!(
        message.contains("stack frame") || message.contains("dimension"),
        "missing mismatch diagnostic: {message}"
    );
    assert!(
        !target.exists(),
        "failed stack still created {}",
        target.display()
    );
    Ok(())
}

#[test]
fn stack_normalizes_mixed_resolution_images_to_mp4_and_mkv() -> Result<(), String> {
    let dir = TempDir::new("stack-video")?;
    let first = dir.path().join("a.png");
    let second = dir.path().join("b.png");
    write_png(&first, 64, 48, false)?;
    write_png(&second, 32, 24, true)?;
    for (name, form, expected) in [
        ("mixed.mp4", "32x24", (32, 24)),
        ("mixed.mkv", "fit:32x32", (32, 24)),
    ] {
        let target = dir.path().join(name);
        run(&[
            "stack",
            as_str(&first)?,
            as_str(&second)?,
            as_str(&target)?,
            "--scale",
            form,
            "--backend",
            "cpu",
        ])?;
        assert_eq!(probe_video_dimensions(&target)?, expected, "stack {form}");
    }
    Ok(())
}

#[test]
fn video_scales_mp4_and_mkv_from_generated_stack_input() -> Result<(), String> {
    let dir = TempDir::new("video-scale")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    for (name, form, expected) in [
        ("exact.mp4", "32x24", (32, 24)),
        ("width.mp4", "32x?", (32, 24)),
        ("fit.mp4", "fit:48x48", (48, 36)),
        ("height.mkv", "?x24", (32, 24)),
    ] {
        let target = dir.path().join(name);
        run(&[
            "video",
            as_str(&source)?,
            as_str(&target)?,
            "--scale",
            form,
            "--acodec",
            "none",
        ])?;
        assert_eq!(
            probe_video_dimensions(&target)?,
            expected,
            "video --scale {form}"
        );
    }
    Ok(())
}

#[test]
fn video_scaling_rejections_leave_no_output_file() -> Result<(), String> {
    let dir = TempDir::new("video-errors")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    for (name, extra, fragment) in [
        (
            "odd.mp4",
            vec!["--scale", "15x24", "--acodec", "none"],
            "aligned",
        ),
        (
            "copy.mp4",
            vec!["--vcodec", "copy", "--scale", "32x24"],
            "stream-copied",
        ),
        (
            "nvdec.mp4",
            vec![
                "--hwdecode",
                "nvdec",
                "--scale",
                "32x24",
                "--acodec",
                "none",
            ],
            "--hwdecode cpu",
        ),
    ] {
        let target = dir.path().join(name);
        let mut args = vec!["video", as_str(&source)?, as_str(&target)?];
        args.extend(extra);
        let message = run_failure(&args)?;
        assert!(
            message.contains(fragment),
            "missing '{fragment}' in diagnostic: {message}"
        );
        assert!(
            !target.exists(),
            "rejected video request created {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn video_to_animation_and_animation_to_video_scaling() -> Result<(), String> {
    let dir = TempDir::new("video-anim")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;

    let animation = dir.path().join("scaled.gif");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&animation)?,
        "--scale",
        "32x24",
        "--acodec",
        "none",
    ])?;
    assert_eq!(gif_dimensions(&animation)?, (32, 24));

    let first = dir.path().join("anim-a.png");
    let second = dir.path().join("anim-b.png");
    write_png(&first, 64, 48, false)?;
    write_png(&second, 64, 48, false)?;
    let anim_source = dir.path().join("source.gif");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&anim_source)?,
        "--backend",
        "cpu",
    ])?;
    let from_anim = dir.path().join("from-anim.mp4");
    run(&[
        "video",
        as_str(&anim_source)?,
        as_str(&from_anim)?,
        "--scale",
        "32x24",
        "--acodec",
        "none",
    ])?;
    assert_eq!(probe_video_dimensions(&from_anim)?, (32, 24));
    Ok(())
}

#[test]
fn frames_extraction_scales_video_and_gif_sources() -> Result<(), String> {
    let dir = TempDir::new("frames-scale")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    let output = dir.path().join("frames");
    run(&[
        "frames",
        as_str(&source)?,
        as_str(&output)?,
        "--to",
        "png",
        "--scale",
        "32x24",
    ])?;
    let first_frame = output.join("frame_000001.png");
    assert!(first_frame.is_file(), "no frame was extracted");
    assert_eq!(png_dimensions(&first_frame)?, (32, 24));

    let first = dir.path().join("anim-a.png");
    let second = dir.path().join("anim-b.png");
    write_png(&first, 64, 48, false)?;
    write_png(&second, 64, 48, false)?;
    let gif = dir.path().join("source.gif");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&gif)?,
        "--backend",
        "cpu",
    ])?;
    let gif_frames = dir.path().join("gif-frames");
    run(&[
        "frames",
        as_str(&gif)?,
        as_str(&gif_frames)?,
        "--to",
        "png",
        "--scale=16x12",
        "--scale-algo=bilinear",
    ])?;
    assert_eq!(
        png_dimensions(&gif_frames.join("frame_000001.png"))?,
        (16, 12)
    );
    Ok(())
}

#[test]
fn frames_webp_dimension_limit_leaves_no_output_directory() -> Result<(), String> {
    let dir = TempDir::new("frames-limit")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    let output = dir.path().join("frames");
    let message = run_failure(&[
        "frames",
        as_str(&source)?,
        as_str(&output)?,
        "--to",
        "webp",
        "--scale",
        "16384x10",
    ])?;
    assert!(message.contains("16383"), "missing WebP limit: {message}");
    assert!(
        !output.exists(),
        "failed extraction created the output directory"
    );
    Ok(())
}

/// Minimal valid 16-bit mono PCM WAV with `frames` samples. Audio fixtures are
/// generated locally so the E2E suite never needs an external encoder.
fn write_wav(path: &Path, sample_rate: u32, frames: usize) -> Result<(), String> {
    let data_len =
        u32::try_from(frames.saturating_mul(2)).map_err(|_| "WAV data is too large".to_owned())?;
    let mut bytes = Vec::with_capacity(44 + frames * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36_u32.saturating_add(data_len)).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.saturating_mul(2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for index in 0..frames {
        let value = i16::try_from(index % 1_001).unwrap_or(0).wrapping_sub(500);
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|err| format!("cannot write WAV: {err}"))
}

fn generate_video_at_fps(
    dir: &TempDir,
    name: &str,
    width: u32,
    height: u32,
    fps: &str,
    count: usize,
) -> Result<PathBuf, String> {
    let mut sources = Vec::with_capacity(count);
    for index in 0..count {
        let path = dir.path().join(format!("{name}-frame-{index:03}.png"));
        write_png(&path, width, height, false)?;
        sources.push(path);
    }
    let target = dir.path().join(name);
    let mut args = vec!["stack"];
    for path in &sources {
        args.push(as_str(path)?);
    }
    args.extend_from_slice(&[as_str(&target)?, "--fps", fps, "--backend", "cpu"]);
    run(&args)?;
    Ok(target)
}

fn generate_video_with_audio(
    dir: &TempDir,
    name: &str,
    fps: &str,
    count: usize,
) -> Result<PathBuf, String> {
    let silent = generate_video_at_fps(dir, "silent.mp4", 64, 48, fps, count)?;
    let wav = dir.path().join("tone.wav");
    write_wav(&wav, 48_000, 48_000)?;
    let target = dir.path().join(name);
    run(&[
        "video",
        as_str(&silent)?,
        as_str(&target)?,
        "--vcodec",
        "copy",
        "--add-audio",
        as_str(&wav)?,
    ])?;
    Ok(target)
}

/// Counts decoded frames through the CLI's own extraction path, with no
/// `ffmpeg`/`ffprobe` and no dependence on container sample-table details.
fn count_frames(path: &Path) -> Result<usize, String> {
    let dir = TempDir::new("frame-count")?;
    run(&["frames", as_str(path)?, as_str(dir.path())?, "--to", "png"])?;
    let mut frames = 0;
    for entry in fs::read_dir(dir.path()).map_err(|err| format!("cannot list frames: {err}"))? {
        let entry = entry.map_err(|err| format!("cannot read frame entry: {err}"))?;
        if entry.path().extension().and_then(|ext| ext.to_str()) == Some("png") {
            frames += 1;
        }
    }
    Ok(frames)
}

/// Presentation duration in microseconds. Every probed stream's timebase is
/// `num/den` seconds per tick, which covers both microsecond video tracks and
/// the centisecond/millisecond animation tracks.
fn video_duration_us(path: &Path) -> Result<u64, String> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| err.to_string())?;
    let stream = probed
        .streams
        .iter()
        .find(|stream| stream.codec().is_video())
        .ok_or_else(|| format!("no video stream in {}", path.display()))?;
    let ticks = stream.duration().unwrap_or(0);
    let (num, den) = stream.timebase();
    let micros = u128::from(ticks)
        .checked_mul(u128::from(num))
        .and_then(|value| value.checked_mul(1_000_000))
        .map_or(u128::from(u64::MAX), |value| value / u128::from(den).max(1));
    u64::try_from(micros).map_err(|_| "video duration overflows u64".to_owned())
}

fn audio_duration_us(path: &Path) -> Result<u64, String> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| err.to_string())?;
    let stream = probed
        .streams
        .iter()
        .find(|stream| stream.codec().is_audio())
        .ok_or_else(|| format!("no audio stream in {}", path.display()))?;
    let ticks = stream.duration().unwrap_or(0);
    let (num, den) = stream.timebase();
    let micros = u128::from(ticks)
        .checked_mul(u128::from(num))
        .and_then(|value| value.checked_mul(1_000_000))
        .map_or(u128::from(u64::MAX), |value| value / u128::from(den).max(1));
    u64::try_from(micros).map_err(|_| "audio duration overflows u64".to_owned())
}

/// Reads the PCM data length from a canonical 16-bit WAV header.
fn wav_duration_us(path: &Path) -> Result<u64, String> {
    let bytes = fs::read(path).map_err(|err| format!("cannot open WAV: {err}"))?;
    let header = bytes
        .get(..44)
        .ok_or_else(|| "WAV header is too short".to_owned())?;
    if &header[..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err("not a RIFF WAV file".to_owned());
    }
    let sample_rate = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
    let block_align = u64::from(u16::from_le_bytes([header[32], header[33]]));
    let data_len = u64::from(u32::from_le_bytes([
        header[40], header[41], header[42], header[43],
    ]));
    if sample_rate == 0 || block_align == 0 {
        return Err("invalid WAV rate or block align".to_owned());
    }
    let frames = data_len / block_align;
    Ok(frames
        .saturating_mul(1_000_000)
        .checked_div(u64::from(sample_rate))
        .unwrap_or(0))
}

fn has_audio(path: &Path) -> Result<bool, String> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| err.to_string())?;
    Ok(probed
        .streams
        .iter()
        .any(|stream| stream.codec().is_audio()))
}

fn assert_near(actual: u64, expected: u64, tolerance: u64, label: &str) {
    let difference = actual.abs_diff(expected);
    assert!(
        difference <= tolerance,
        "{label}: got {actual}, expected {expected} (+-{tolerance})"
    );
}

#[test]
fn temporal_video_fps_resample_preserves_duration_and_audio() -> Result<(), String> {
    let dir = TempDir::new("temporal-resample")?;
    let source = generate_video_with_audio(&dir, "source.mp4", "30", 40)?;
    let source_frames = count_frames(&source)?;
    let source_duration = video_duration_us(&source)?;
    assert!(
        source_frames >= 30,
        "source has too few frames: {source_frames}"
    );
    assert!(has_audio(&source)?, "fixture has no audio track");
    for (name, extra) in [
        ("encoded-audio.mp4", Vec::new()),
        ("copied-audio.mp4", vec!["--acodec", "copy"]),
    ] {
        let target = dir.path().join(name);
        let mut args = vec!["video", as_str(&source)?, as_str(&target)?, "--fps", "24"];
        args.extend(extra);
        run(&args)?;
        let frames = count_frames(&target)?;
        assert_near(
            frames as u64,
            source_frames as u64 * 24 / 30,
            2,
            "resampled frame count",
        );
        assert_near(
            video_duration_us(&target)?,
            source_duration,
            100_000,
            "resampled duration",
        );
        assert!(has_audio(&target)?, "resample lost the audio track: {name}");
    }
    Ok(())
}

#[test]
fn temporal_video_conform_keeps_every_frame_and_doubles_duration() -> Result<(), String> {
    let dir = TempDir::new("temporal-conform")?;
    let source = generate_video_at_fps(&dir, "source.mp4", 64, 48, "30", 40)?;
    let source_frames = count_frames(&source)?;
    let source_duration = video_duration_us(&source)?;
    let target = dir.path().join("conform.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--fps",
        "15",
        "--fps-mode",
        "conform",
        "--acodec",
        "none",
    ])?;
    assert_eq!(
        count_frames(&target)?,
        source_frames,
        "conform must keep every source frame"
    );
    assert_near(
        video_duration_us(&target)?,
        source_duration.saturating_mul(2),
        100_000,
        "conform duration",
    );
    Ok(())
}

#[test]
fn temporal_video_speed_two_halves_frame_count_duration_and_keeps_source_fps() -> Result<(), String>
{
    let dir = TempDir::new("temporal-speed")?;
    let source = generate_video_at_fps(&dir, "source.mp4", 64, 48, "30", 40)?;
    let source_frames = count_frames(&source)?;
    let source_duration = video_duration_us(&source)?;
    let target = dir.path().join("speed.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--speed",
        "2",
        "--acodec",
        "none",
    ])?;
    let frames = count_frames(&target)?;
    let duration = video_duration_us(&target)?;
    assert_near(
        frames as u64,
        source_frames as u64 / 2,
        2,
        "speed 2 frame count",
    );
    assert_near(duration, source_duration / 2, 100_000, "speed 2 duration");
    let source_fps = fastconv_domain::u64_to_f64(u64::try_from(source_frames).unwrap_or(u64::MAX))
        / (fastconv_domain::u64_to_f64(source_duration) / 1_000_000.0);
    let output_fps = fastconv_domain::u64_to_f64(u64::try_from(frames).unwrap_or(u64::MAX))
        / (fastconv_domain::u64_to_f64(duration) / 1_000_000.0);
    assert!(
        (output_fps - source_fps).abs() <= 1.0,
        "source fps {source_fps}, output fps {output_fps}"
    );
    Ok(())
}

#[test]
fn temporal_video_speed_with_fps_pins_output_rate_in_both_directions() -> Result<(), String> {
    let dir = TempDir::new("temporal-speed-fps")?;
    let source = generate_video_at_fps(&dir, "source.mp4", 64, 48, "30", 40)?;
    let source_frames = count_frames(&source)?;
    let source_duration = video_duration_us(&source)?;

    let up = dir.path().join("up.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&up)?,
        "--speed",
        "2",
        "--fps",
        "60",
        "--acodec",
        "none",
    ])?;
    assert_eq!(
        count_frames(&up)?,
        source_frames,
        "speed 2 at 60 fps keeps every source frame"
    );
    assert_near(
        video_duration_us(&up)?,
        source_duration / 2,
        100_000,
        "speed 2 at 60 fps duration",
    );

    let down = dir.path().join("down.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&down)?,
        "--speed",
        "2",
        "--fps",
        "15",
        "--acodec",
        "none",
    ])?;
    assert_near(
        count_frames(&down)? as u64,
        source_frames as u64 / 4,
        2,
        "speed 2 at 15 fps frame count",
    );
    assert_near(
        video_duration_us(&down)?,
        source_duration / 2,
        100_000,
        "speed 2 at 15 fps duration",
    );
    Ok(())
}

#[test]
fn video_speed_and_scale_apply_temporal_then_spatial_filters() -> Result<(), String> {
    let dir = TempDir::new("temporal-scale")?;
    let source = generate_video_at_fps(&dir, "source.mp4", 320, 240, "30", 40)?;
    let source_frames = count_frames(&source)?;
    let source_duration = video_duration_us(&source)?;
    let target = dir.path().join("scaled.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--speed",
        "2",
        "--scale",
        "160x90",
        "--acodec",
        "none",
    ])?;
    assert_near(
        count_frames(&target)? as u64,
        source_frames as u64 / 2,
        2,
        "speed 2 with scale frame count",
    );
    assert_near(
        video_duration_us(&target)?,
        source_duration / 2,
        100_000,
        "speed 2 with scale duration",
    );
    assert_eq!(
        probe_video_dimensions(&target)?,
        (160, 90),
        "spatial filter did not resize"
    );
    Ok(())
}

#[test]
fn temporal_video_speed_syncs_encoded_audio_and_rejects_copied_audio() -> Result<(), String> {
    let dir = TempDir::new("temporal-audio-safety")?;
    let source = generate_video_with_audio(&dir, "source.mp4", "30", 20)?;
    let target = dir.path().join("synced.mp4");
    run(&["video", as_str(&source)?, as_str(&target)?, "--speed", "2"])?;
    assert!(target.is_file(), "video --speed did not write the output");
    assert!(
        has_audio(&target)?,
        "encoded audio must be kept and retimed"
    );
    let video_us = video_duration_us(&target)?;
    let audio_us = audio_duration_us(&target)?;
    assert_near(video_us, audio_us, 400_000, "A/V duration sync");
    assert!(
        video_us < video_duration_us(&source)? / 2 + 200_000,
        "video was not sped up"
    );

    let copy = dir.path().join("copy.mp4");
    let message = run_failure(&[
        "video",
        as_str(&source)?,
        as_str(&copy)?,
        "--speed",
        "2",
        "--acodec",
        "copy",
    ])?;
    assert!(
        message.contains("--acodec none") || message.contains("re-encode"),
        "copy diagnostic lacks a fix hint: {message}"
    );
    assert!(!copy.exists(), "rejected request wrote copy.mp4");

    let target = dir.path().join("dropped-audio.mp4");
    assert!(!target.exists(), "success target must be fresh: {target:?}");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--speed",
        "2",
        "--acodec",
        "none",
    ])?;
    assert!(target.is_file(), "--acodec none did not write the output");
    assert!(!has_audio(&target)?, "--acodec none kept the audio track");
    Ok(())
}

#[test]
fn convert_and_remux_reject_temporal_flags() -> Result<(), String> {
    let dir = TempDir::new("temporal-reject")?;
    let video = generate_video_at_fps(&dir, "source.mp4", 32, 24, "30", 2)?;
    for command in ["convert", "remux"] {
        for (flag, value) in [
            ("--speed", "2"),
            ("--fps", "30"),
            ("--fps-mode", "resample"),
            ("--fps-mode", "conform"),
        ] {
            let target = dir.path().join(format!(
                "{command}-{}-{value}.out",
                flag.trim_start_matches('-')
            ));
            let message = run_failure(&[command, as_str(&video)?, as_str(&target)?, flag, value])?;
            assert!(
                message.contains("fastconv-fx video"),
                "{command} {flag} {value} diagnostic: {message}"
            );
            assert!(
                !target.exists(),
                "{command} {flag} {value} wrote an output file"
            );
        }
    }
    Ok(())
}

#[test]
fn temporal_video_speed_to_gif_reduces_frames_and_duration() -> Result<(), String> {
    let dir = TempDir::new("temporal-animation")?;
    let source = generate_video_at_fps(&dir, "source.mp4", 64, 48, "30", 40)?;
    let source_frames = count_frames(&source)?;
    let source_duration = video_duration_us(&source)?;
    let target = dir.path().join("out.gif");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--speed",
        "2",
        "--acodec",
        "none",
    ])?;
    assert_eq!(gif_dimensions(&target)?, (64, 48));
    assert_near(
        count_frames(&target)? as u64,
        source_frames as u64 / 2,
        2,
        "animated frame count",
    );
    assert_near(
        video_duration_us(&target)?,
        source_duration / 2,
        100_000,
        "animated duration",
    );
    Ok(())
}

#[test]
fn temporal_anim_to_video_speed_two_reduces_frames_and_duration() -> Result<(), String> {
    let dir = TempDir::new("temporal-anim-to-video")?;
    let mut sources = Vec::new();
    for index in 0..12 {
        let path = dir.path().join(format!("frame-{index:03}.png"));
        write_png(&path, 64, 48, false)?;
        sources.push(path);
    }
    let gif = dir.path().join("source.gif");
    let mut args = vec!["stack"];
    for path in &sources {
        args.push(as_str(path)?);
    }
    args.extend_from_slice(&[as_str(&gif)?, "--fps", "30", "--backend", "cpu"]);
    run(&args)?;
    let source_frames = count_frames(&gif)?;
    let source_duration = video_duration_us(&gif)?;

    let target = dir.path().join("speed.mp4");
    run(&[
        "video",
        as_str(&gif)?,
        as_str(&target)?,
        "--speed",
        "2",
        "--acodec",
        "none",
    ])?;
    assert_eq!(probe_video_dimensions(&target)?, (64, 48));
    assert_near(
        count_frames(&target)? as u64,
        source_frames as u64 / 2,
        2,
        "anim->video speed 2 frame count",
    );
    assert_near(
        video_duration_us(&target)?,
        source_duration / 2,
        100_000,
        "anim->video speed 2 duration",
    );
    Ok(())
}

#[cfg(feature = "nvenc")]
/// NVIDIA link libraries can be installed without a usable GPU (e.g. a CI
/// container); the nvenc feature guard only checks libraries, not devices.
/// Skip when no CUDA device node is exposed; every conversion error below
/// stays fatal once a device is present.
fn cuda_device_available() -> bool {
    let Ok(entries) = fs::read_dir("/dev") else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name.strip_prefix("nvidia")
            .is_some_and(|index| !index.is_empty() && index.chars().all(|c| c.is_ascii_digit()))
    })
}

#[cfg(feature = "nvenc")]
#[test]
fn temporal_video_nvenc_nvdec_zero_copy_speed_e2e() -> Result<(), String> {
    if !cuda_device_available() {
        return Ok(());
    }
    let dir = TempDir::new("temporal-nvenc")?;
    // NVENC rejects tiny frames; 320x240 is above the hardware minimum.
    let source = generate_video_at_fps(&dir, "source.mp4", 320, 240, "30", 40)?;
    let source_frames = count_frames(&source)?;
    let target = dir.path().join("nvenc.mp4");
    let output = run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--backend",
        "nvenc",
        "--hwdecode",
        "nvdec",
        "--speed",
        "2",
        "--acodec",
        "none",
    ])?;
    assert!(
        output.contains("nvdec"),
        "CLI did not report the NVDEC decode path: {output}"
    );
    assert!(
        output.contains("nvenc"),
        "CLI did not report the NVENC encode path: {output}"
    );
    assert_near(
        count_frames(&target)? as u64,
        source_frames as u64 / 2,
        2,
        "NVENC temporal frame count",
    );
    Ok(())
}

#[test]
fn remux_and_audio_reject_scale_flags_e2e() -> Result<(), String> {
    let dir = TempDir::new("no-scale")?;
    let video = generate_video(&dir, "source.mp4", 32, 24)?;
    let audio_source = dir.path().join("tone.wav");
    // A minimal valid PCM WAV header with no samples is enough: flag rejection
    // happens before any file is probed.
    let wav_header = [
        b'R', b'I', b'F', b'F', 36, 0, 0, 0, b'W', b'A', b'V', b'E', b'f', b'm', b't', b' ', 16, 0,
        0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 8, 0, b'd', b'a', b't', b'a', 0, 0, 0, 0,
    ];
    fs::write(&audio_source, wav_header).map_err(|err| format!("cannot write WAV: {err}"))?;

    let remux_target = dir.path().join("out.mkv");
    let audio_target = dir.path().join("out.flac");
    for (command, source, target) in [
        ("remux", as_str(&video)?, as_str(&remux_target)?),
        ("audio", as_str(&audio_source)?, as_str(&audio_target)?),
    ] {
        for flag in ["--scale", "--scale-algo"] {
            let message = run_failure(&[command, source, target, flag, "16x12"])?;
            assert!(
                message.contains("--scale"),
                "{command} {flag} diagnostic: {message}"
            );
            assert!(
                message.contains(command),
                "{command} {flag} diagnostic: {message}"
            );
        }
    }
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Expected frames come from a fixed 1-second 48 kHz fixture and a finite domain-validated speed"
)]
fn scaled_frame_expectation(speed: f64) -> u64 {
    (48_000.0 / speed).round() as u64
}

#[test]
fn audio_speed_preserve_pitch_and_resample_scale_duration() -> Result<(), String> {
    let dir = TempDir::new("audio-speed")?;
    let source = dir.path().join("tone.wav");
    write_wav(&source, 48_000, 48_000)?;
    for (mode, speed) in [
        ("preserve-pitch", "2"),
        ("resample", "2"),
        ("preserve-pitch", "0.5"),
    ] {
        let target = dir.path().join(format!("{mode}-{speed}.wav"));
        run(&[
            "audio",
            as_str(&source)?,
            as_str(&target)?,
            "--to",
            "wav",
            "--speed",
            speed,
            "--audio-speed",
            mode,
        ])?;
        let frames = fastconv_probe::probe_audio(&target)
            .map_err(|err| err.to_string())?
            .stream
            .total_samples()
            .ok_or_else(|| "output WAV has no frame count".to_owned())?;
        let expected =
            scaled_frame_expectation(speed.parse::<f64>().map_err(|err| err.to_string())?);
        assert_near(frames, expected, 2_048, "{mode} {speed} duration");
    }
    Ok(())
}

#[test]
fn audio_speed_flags_reject_orphan_and_duplicates() -> Result<(), String> {
    let dir = TempDir::new("audio-speed-flags")?;
    let source = dir.path().join("tone.wav");
    write_wav(&source, 48_000, 4_800)?;
    let target = dir.path().join("out.wav");
    for args in [
        vec![
            "audio",
            as_str(&source)?,
            as_str(&target)?,
            "--audio-speed",
            "resample",
        ],
        vec![
            "audio",
            as_str(&source)?,
            as_str(&target)?,
            "--speed",
            "2",
            "--speed",
            "3",
        ],
        vec![
            "video",
            as_str(&source)?,
            as_str(&target)?,
            "--audio-speed",
            "resample",
        ],
    ] {
        let message = run_failure(&args)?;
        assert!(
            message.contains("--audio-speed") || message.contains("--speed"),
            "unhelpful diagnostic: {message}"
        );
    }
    Ok(())
}

#[test]
fn video_conform_and_replace_audio_sync_audio_stream() -> Result<(), String> {
    let dir = TempDir::new("conform-audio")?;
    let source = generate_video_with_audio(&dir, "source.mp4", "30", 30)?;
    let conformed = dir.path().join("conformed.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&conformed)?,
        "--fps",
        "60",
        "--fps-mode",
        "conform",
    ])?;
    assert!(has_audio(&conformed)?, "conform must keep encoded audio");
    assert_near(
        audio_duration_us(&conformed)?,
        video_duration_us(&conformed)?,
        400_000,
        "conform A/V sync",
    );

    let wav = dir.path().join("extra.wav");
    write_wav(&wav, 48_000, 48_000)?;
    let replaced = dir.path().join("replaced.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&replaced)?,
        "--speed",
        "2",
        "--add-audio",
        as_str(&wav)?,
        "--replace-audio",
    ])?;
    assert!(has_audio(&replaced)?, "replacement audio must be kept");
    assert_near(
        audio_duration_us(&replaced)?,
        video_duration_us(&replaced)?,
        400_000,
        "replace-audio A/V sync",
    );
    Ok(())
}

#[test]
fn convert_applies_every_spatial_stage_in_order() -> Result<(), String> {
    let dir = TempDir::new("spatial-order")?;
    let source = dir.path().join("input.png");
    let target = dir.path().join("output.png");
    write_png(&source, 32, 24, false)?;
    // crop 16x16 -> rotate 90 keeps 16x16 -> flip h -> scale 20x20 ->
    // pad 24x24. The final canvas must be exactly the pad target.
    run(&[
        "convert",
        as_str(&source)?,
        as_str(&target)?,
        "--crop",
        "16x16+8+4",
        "--rotate",
        "90",
        "--flip",
        "h",
        "--scale",
        "20x20",
        "--scale-algo",
        "bilinear",
        "--pad",
        "24x24:2:2:#336699",
    ])?;
    assert_eq!(probe_image_dimensions(&target)?, (24, 24));
    Ok(())
}

#[test]
fn convert_rejects_malformed_spatial_requests_without_output() -> Result<(), String> {
    let dir = TempDir::new("spatial-errors")?;
    let source = dir.path().join("input.png");
    write_png(&source, 32, 24, false)?;
    for (flag, value, target) in [
        ("--crop", "64x64+0+0", "crop-out.png"),
        ("--rotate", "45", "rotate-out.png"),
        ("--flip", "diagonal", "flip-out.png"),
        ("--pad", "8x8", "pad-out.png"),
    ] {
        let output = dir.path().join(target);
        let message = run_failure(&["convert", as_str(&source)?, as_str(&output)?, flag, value])?;
        assert!(!message.is_empty(), "missing diagnostic for {flag} {value}");
        assert!(!output.exists(), "failed filter left an output file");
    }
    Ok(())
}

#[test]
fn audio_trim_and_volume_shorten_and_scale_samples() -> Result<(), String> {
    let dir = TempDir::new("audio-extra")?;
    let source = dir.path().join("input.wav");
    let trimmed = dir.path().join("trimmed.wav");
    write_wav(&source, 48_000, 48_000)?;
    run(&[
        "audio",
        as_str(&source)?,
        as_str(&trimmed)?,
        "--trim",
        "0.1..0.3",
        "--volume",
        "-6dB",
    ])?;
    let duration = wav_duration_us(&trimmed)?;
    assert!(
        (170_000..=230_000).contains(&duration),
        "trim duration {duration} µs is not about 200 ms"
    );

    let muted = dir.path().join("muted.wav");
    let empty = run_failure(&[
        "audio",
        as_str(&source)?,
        as_str(&muted)?,
        "--trim",
        "10..11",
    ])?;
    assert!(empty.contains("trim") || empty.contains("audio"), "{empty}");
    assert!(!muted.exists());
    Ok(())
}

#[test]
fn video_combines_trim_speed_and_the_full_spatial_chain() -> Result<(), String> {
    let dir = TempDir::new("video-combined")?;
    let source = generate_video_at_fps(&dir, "source.mp4", 64, 48, "10", 40)?;
    let target = dir.path().join("filtered.mp4");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&target)?,
        "--crop",
        "32x32+16+8",
        "--rotate",
        "90",
        "--flip",
        "v",
        "--scale",
        "16x16",
        "--scale-algo",
        "bilinear",
        "--pad",
        "24x24",
        "--trim",
        "1..3",
        "--speed",
        "2",
    ])?;
    assert_eq!(probe_video_dimensions(&target)?, (24, 24));
    let duration = video_duration_us(&target)?;
    assert!(
        (800_000..=1_200_000).contains(&duration),
        "trimmed+speed duration {duration} µs is not about 1 second"
    );
    Ok(())
}

#[test]
fn filter_flags_are_rejected_on_commands_that_do_not_implement_them() -> Result<(), String> {
    let dir = TempDir::new("flag-rejections")?;
    let image = dir.path().join("input.png");
    write_png(&image, 32, 24, false)?;
    let wav = dir.path().join("input.wav");
    write_wav(&wav, 48_000, 4_800)?;
    let remux_source = generate_video(&dir, "remux-source.mp4", 32, 24)?;

    for (args, flag) in [
        (vec!["convert", "in", "out", "--trim", "0..1"], "--trim"),
        (vec!["audio", "in", "out", "--crop", "2x2+0+0"], "--crop"),
        (vec!["remux", "in", "out", "--volume", "2"], "--volume"),
        (vec!["probe", "--rotate", "90"], "--rotate"),
    ] {
        let message = run_failure(&args)?;
        assert!(message.contains(flag), "missing '{flag}' in: {message}");
    }
    assert!(remux_source.exists());
    assert!(wav.exists());
    assert!(image.exists());
    Ok(())
}

#[test]
fn frames_and_stack_apply_crop_rotate_scale_and_pad() -> Result<(), String> {
    let dir = TempDir::new("frames-stack")?;
    let video = generate_video_at_fps(&dir, "source.mp4", 32, 32, "5", 4)?;
    let frames = dir.path().join("frames");
    run(&[
        "frames",
        as_str(&video)?,
        as_str(&frames)?,
        "--crop",
        "16x16+8+8",
        "--rotate",
        "90",
        "--scale",
        "20x20",
        "--pad",
        "24x24",
    ])?;
    let first = fs::read_dir(&frames)
        .map_err(|err| err.to_string())?
        .next()
        .ok_or_else(|| "no extracted frames".to_owned())?
        .map_err(|err| err.to_string())?
        .path();
    assert_eq!(png_dimensions(&first)?, (24, 24));

    let image_dir = dir.path().join("images");
    fs::create_dir_all(&image_dir).map_err(|err| err.to_string())?;
    write_png(&image_dir.join("a.png"), 32, 32, false)?;
    write_png(&image_dir.join("b.png"), 32, 32, false)?;
    let stack = dir.path().join("stack.gif");
    run(&[
        "stack",
        as_str(&image_dir)?,
        as_str(&stack)?,
        "--crop",
        "16x16+8+8",
        "--flip",
        "h",
        "--scale",
        "20x20",
        "--pad",
        "24x24",
    ])?;
    assert_eq!(gif_dimensions(&stack)?, (24, 24));
    Ok(())
}
