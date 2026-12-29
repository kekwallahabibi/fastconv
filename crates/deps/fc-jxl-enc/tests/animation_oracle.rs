//! Dual-oracle conformance tests for `fc-jxl-enc` multi-frame animation.
//!
//! Every case validates emitted codestreams with:
//! 1. External libjxl `jxlinfo` (animation header, dimensions, loop/timing metadata).
//! 2. External libjxl `djxl --output_frames` (decoded per-frame PPM/PGM/PAM pixels).
//! 3. In-tree `fc-jxl-dec` (`scan_frames_only` + full decode: exact metadata,
//!    frame durations, `is_last`, pixel equality for Modular lossless, and
//!    source PSNR + cross-decoder agreement for `VarDCT` lossy).

use std::env;
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};

use fc_jxl_dec::api::{
    Event, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
    JxlPixelFormat,
};
use fc_jxl_enc::{
    AnimationFrame, AnimationParams, EncodeConfig, EncodeError, PixelFormat, Speed,
    distance_from_quality, encode_animation,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn ensure(cond: bool, msg: impl Into<String>) -> Result<(), Box<dyn Error>> {
    if cond { Ok(()) } else { Err(msg.into().into()) }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(bytes)?;
    }
    #[cfg(not(unix))]
    {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        f.write_all(bytes)?;
    }
    Ok(())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fc-jxl-enc-anim-{tag}-{}-{id}", process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
        #[cfg(not(unix))]
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!("warning: failed to remove {}: {err}", self.0.display());
        }
    }
}

fn tool_available(name: &str) -> bool {
    Command::new(name).arg("--version").output().is_ok()
        || Command::new("which")
            .arg(name)
            .output()
            .is_ok_and(|o| o.status.success())
}

struct DecodedPnm {
    width: usize,
    height: usize,
    depth: usize,
    pixels: Vec<u8>,
}

fn is_pnm_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn read_pnm_token(data: &[u8], mut pos: usize) -> Result<(String, usize), Box<dyn Error>> {
    while pos < data.len() {
        if is_pnm_ws(data[pos]) {
            pos += 1;
        } else if data[pos] == b'#' {
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
        } else {
            break;
        }
    }
    let start = pos;
    while pos < data.len() && !is_pnm_ws(data[pos]) && data[pos] != b'#' {
        pos += 1;
    }
    ensure(pos > start, "unexpected EOF in PNM header")?;
    Ok((std::str::from_utf8(&data[start..pos])?.to_owned(), pos))
}

fn parse_pnm(bytes: &[u8]) -> Result<DecodedPnm, Box<dyn Error>> {
    let (magic, mut pos) = read_pnm_token(bytes, 0)?;
    if magic == "P7" {
        let mut width = 0usize;
        let mut height = 0usize;
        let mut depth = 0usize;
        let mut maxval = 0usize;
        loop {
            let (tok, next) = read_pnm_token(bytes, pos)?;
            pos = next;
            if tok == "ENDHDR" {
                break;
            }
            let (val, next_val) = read_pnm_token(bytes, pos)?;
            pos = next_val;
            match tok.as_str() {
                "WIDTH" => width = val.parse()?,
                "HEIGHT" => height = val.parse()?,
                "DEPTH" => depth = val.parse()?,
                "MAXVAL" => maxval = val.parse()?,
                _ => {}
            }
        }
        ensure(
            width > 0 && height > 0 && (depth == 2 || depth == 4 || depth == 3 || depth == 1),
            format!("unsupported PAM geometry {width}x{height} depth={depth}"),
        )?;
        ensure(maxval == 255, format!("unexpected PAM maxval {maxval}"))?;
        ensure(
            pos < bytes.len() && is_pnm_ws(bytes[pos]),
            "missing PAM header delimiter",
        )?;
        pos += 1;
        let expected = width * height * depth;
        ensure(
            bytes.len() - pos == expected,
            format!(
                "PAM payload mismatch: expected {expected}, got {}",
                bytes.len() - pos
            ),
        )?;
        return Ok(DecodedPnm {
            width,
            height,
            depth,
            pixels: bytes[pos..].to_vec(),
        });
    }

    let depth = match magic.as_str() {
        "P5" => 1,
        "P6" => 3,
        _ => return Err(format!("unsupported PNM magic '{magic}'").into()),
    };
    let (w_str, p1) = read_pnm_token(bytes, pos)?;
    let (h_str, p2) = read_pnm_token(bytes, p1)?;
    let (m_str, p3) = read_pnm_token(bytes, p2)?;
    let width: usize = w_str.parse()?;
    let height: usize = h_str.parse()?;
    let maxval: usize = m_str.parse()?;
    ensure(maxval == 255, format!("unexpected PNM maxval {maxval}"))?;
    ensure(
        p3 < bytes.len() && is_pnm_ws(bytes[p3]),
        "missing PNM header delimiter",
    )?;
    let data = &bytes[p3 + 1..];
    let expected = width * height * depth;
    ensure(
        data.len() == expected,
        format!(
            "PNM payload mismatch: expected {expected}, got {}",
            data.len()
        ),
    )?;
    Ok(DecodedPnm {
        width,
        height,
        depth,
        pixels: data.to_vec(),
    })
}

fn pnm_ext(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::Gray8 => "pgm",
        PixelFormat::Rgb8 => "ppm",
        PixelFormat::GrayAlpha8 | PixelFormat::Rgba8 => "pam",
    }
}

fn scan_with_fc(
    encoded: &[u8],
    expected_anim: &AnimationParams,
    expected_durations: &[u32],
) -> Result<(), Box<dyn Error>> {
    let mut scan_opts = JxlDecoderOptions::default();
    scan_opts.scan_frames_only = true;
    let mut scan_dec = JxlDecoder::new(scan_opts);
    let mut scan_in = encoded;
    let mut scan_info = None;
    loop {
        match scan_dec.process(&mut scan_in, None, None)? {
            Event::BasicInfo => scan_info = scan_dec.basic_info().cloned(),
            Event::FrameHeader | Event::FrameComplete { .. } => {}
            Event::NeedMoreInput { .. } => {
                ensure(!scan_in.is_empty(), "truncated stream in scan_frames_only")?;
            }
            Event::Complete => break,
        }
    }
    let scan_basic = scan_info.ok_or("missing BasicInfo in scan_frames_only")?;
    let scan_anim = scan_basic
        .animation
        .as_ref()
        .ok_or("missing animation metadata in scan_frames_only")?;
    ensure(
        scan_anim.tps_numerator == expected_anim.tps_numerator
            && scan_anim.tps_denominator == expected_anim.tps_denominator
            && scan_anim.num_loops == expected_anim.num_loops
            && !scan_anim.have_timecodes,
        format!("animation header mismatch: got {scan_anim:?}, expected {expected_anim:?}"),
    )?;
    let scanned_frames = scan_dec.scanned_frames();
    ensure(
        scanned_frames.len() == expected_durations.len(),
        format!(
            "scanned frame count mismatch: got {}, expected {}",
            scanned_frames.len(),
            expected_durations.len()
        ),
    )?;
    for (i, (sf, &exp_dur)) in scanned_frames
        .iter()
        .zip(expected_durations.iter())
        .enumerate()
    {
        ensure(
            sf.duration_ticks == exp_dur,
            format!(
                "frame {i} duration_ticks mismatch: got {}, expected {exp_dur}",
                sf.duration_ticks
            ),
        )?;
        ensure(
            sf.is_last == (i + 1 == expected_durations.len()),
            format!("frame {i} is_last mismatch: got {}", sf.is_last),
        )?;
    }
    Ok(())
}

fn decode_with_fc(
    encoded: &[u8],
    format: PixelFormat,
    expected_anim: &AnimationParams,
    expected_durations: &[u32],
) -> Result<Vec<Vec<u8>>, Box<dyn Error>> {
    scan_with_fc(encoded, expected_anim, expected_durations)?;
    let mut opts = JxlDecoderOptions::default();
    opts.alpha_mode = fc_jxl_dec::api::AlphaMode::Unpremultiplied;
    let mut dec = JxlDecoder::new(opts);
    let mut input = encoded;
    let mut frames_out = Vec::new();
    let mut buf = Vec::new();
    let mut out_holder: Option<[JxlOutputBuffer<'_>; 1]> = None;
    let (mut w, mut h) = (0usize, 0usize);
    let color_type = match format {
        PixelFormat::Gray8 => JxlColorType::Grayscale,
        PixelFormat::GrayAlpha8 => JxlColorType::GrayscaleAlpha,
        PixelFormat::Rgb8 => JxlColorType::Rgb,
        PixelFormat::Rgba8 => JxlColorType::Rgba,
    };
    let channels = format.channels();
    loop {
        let out = out_holder.as_mut().map(|b| &mut b[..]);
        match dec.process(&mut input, out, None)? {
            Event::BasicInfo => {
                out_holder = None;
                let info = dec.basic_info().ok_or("missing BasicInfo")?;
                (w, h) = info.size;
                buf = vec![0u8; w * h * channels];
                dec.set_pixel_format(JxlPixelFormat {
                    color_type,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![None; info.extra_channels.len()],
                })?;
            }
            Event::FrameHeader => {
                out_holder = Some([JxlOutputBuffer::new(&mut buf, h, w * channels)]);
            }
            Event::FrameComplete { has_more_frames } => {
                out_holder = None;
                frames_out.push(buf.clone());
                if !has_more_frames {
                    break;
                }
            }
            Event::NeedMoreInput { .. } => {
                ensure(!input.is_empty(), "truncated stream in full decode")?;
            }
            Event::Complete => break,
        }
    }
    ensure(
        frames_out.len() == expected_durations.len(),
        format!(
            "decoded frame count mismatch: got {}, expected {}",
            frames_out.len(),
            expected_durations.len()
        ),
    )?;
    Ok(frames_out)
}

fn decode_with_djxl(
    dir: &Path,
    jxl_path: &Path,
    format: PixelFormat,
    expected_frames: usize,
) -> Result<Vec<DecodedPnm>, Box<dyn Error>> {
    let ext = pnm_ext(format);
    let out_base = dir.join(format!("decoded.{ext}"));
    let output = Command::new("djxl")
        .arg(jxl_path)
        .arg(&out_base)
        .arg("--output_frames")
        .arg("--bits_per_sample=8")
        .output()?;
    ensure(
        output.status.success(),
        format!(
            "djxl failed ({}): stdout={} stderr={}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
    )?;
    // Collect `decoded-N.<ext>` (or `decoded.<ext>` for single-frame output).
    let prefix = format!("decoded.{ext}-");
    let suffix = format!(".{ext}");
    let mut all_files: Vec<String> = Vec::new();
    let mut matches: Vec<(usize, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        all_files.push(name.clone());
        if name == format!("decoded.{ext}") {
            matches.push((0, entry.path()));
        } else if let Some(rest) = name.strip_prefix(&prefix)
            && let Some(idx_str) = rest.strip_suffix(&suffix)
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            matches.push((idx, entry.path()));
        }
    }
    all_files.sort();
    matches.sort_by_key(|(idx, _)| *idx);
    ensure(
        matches.len() == expected_frames,
        format!(
            "djxl emitted {} frame files (expected {expected_frames}), dir contents: {all_files:?}",
            matches.len()
        ),
    )?;
    let mut decoded = Vec::new();
    for (_, path) in matches {
        let raw = fs::read(path)?;
        decoded.push(parse_pnm(&raw)?);
    }
    Ok(decoded)
}

fn check_jxlinfo(
    jxl_path: &Path,
    width: usize,
    height: usize,
    anim: &AnimationParams,
    durations: &[u32],
) -> Result<(), Box<dyn Error>> {
    let output = Command::new("jxlinfo").arg(jxl_path).output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure(
        output.status.success(),
        format!(
            "jxlinfo failed ({}): stdout={stdout} stderr={stderr}",
            output.status
        ),
    )?;
    let dims = format!("{width}x{height}");
    ensure(
        stdout.contains(&dims),
        format!("jxlinfo missing dimensions {dims}: {stdout}"),
    )?;
    ensure(
        stdout.contains("Animated") || stdout.contains("animation") || stdout.contains("tps"),
        format!("jxlinfo did not report animation: {stdout}"),
    )?;
    let frame_lines = stdout.lines().filter(|l| l.starts_with("Frame:")).count();
    ensure(
        frame_lines == durations.len(),
        format!(
            "jxlinfo frame line count {frame_lines} != {}: {stdout}",
            durations.len()
        ),
    )?;
    if anim.num_loops > 0 {
        // `jxlinfo` reports `Animation length: <total_s> seconds` which equals
        // `num_loops * sum(frame_durations) * tps_denominator / tps_numerator`.
        let length_line = stdout
            .lines()
            .find_map(|l| l.strip_prefix("Animation length: "))
            .and_then(|s| s.strip_suffix(" seconds"))
            .ok_or_else(|| format!("jxlinfo missing animation length: {stdout}"))?;
        let reported_s: f64 = length_line.parse()?;
        let total_ticks: u32 = durations.iter().copied().fold(0u32, u32::saturating_add);
        let expected_s = f64::from(total_ticks) * f64::from(anim.tps_denominator)
            / f64::from(anim.tps_numerator)
            * f64::from(anim.num_loops);
        ensure(
            (reported_s - expected_s).abs() <= expected_s.max(1.0) * 1e-3,
            format!("jxlinfo animation length {reported_s}s != expected {expected_s}s: {stdout}"),
        )?;
    }
    Ok(())
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sample_count = f64::from(u32::try_from(a.len()).unwrap_or(u32::MAX));
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / sample_count;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
    }
}

fn make_frame_pixels(
    width: usize,
    height: usize,
    format: PixelFormat,
    frame_idx: usize,
) -> Vec<u8> {
    let ch = format.channels();
    let mut out = vec![0u8; width * height * ch];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * ch;
            let shift = u8::try_from((frame_idx * 47) & 0xff).unwrap_or(0);
            let r = u8::try_from(((x * 255) / width.max(1)) & 0xff).unwrap_or(0) ^ shift;
            let g = u8::try_from(((y * 255) / height.max(1)) & 0xff).unwrap_or(0);
            let b = u8::try_from((x.wrapping_mul(3) + y.wrapping_mul(5) + frame_idx * 31) & 0xff)
                .unwrap_or(0);
            let a = u8::try_from(64 + ((x + y * 2 + frame_idx * 43) % 192)).unwrap_or(0);
            match format {
                PixelFormat::Gray8 => out[idx] = r,
                PixelFormat::GrayAlpha8 => {
                    out[idx] = r;
                    out[idx + 1] = a;
                }
                PixelFormat::Rgb8 => {
                    out[idx] = r;
                    out[idx + 1] = g;
                    out[idx + 2] = b;
                }
                PixelFormat::Rgba8 => {
                    out[idx] = r;
                    out[idx + 1] = g;
                    out[idx + 2] = b;
                    out[idx + 3] = a;
                }
            }
        }
    }
    out
}

fn run_dual_oracle(
    tag: &str,
    (width, height): (usize, usize),
    format: PixelFormat,
    durations: &[u32],
    anim: &AnimationParams,
    config: &EncodeConfig,
    min_psnr_db: Option<f64>,
) -> Result<(), Box<dyn Error>> {
    let raw_frames: Vec<Vec<u8>> = (0..durations.len())
        .map(|i| make_frame_pixels(width, height, format, i))
        .collect();
    let frames: Vec<AnimationFrame<'_>> = raw_frames
        .iter()
        .zip(durations.iter())
        .map(|(px, &duration)| AnimationFrame {
            pixels: px.as_slice(),
            duration,
        })
        .collect();

    let encoded = encode_animation(&frames, width, height, format, anim, config)?;
    ensure(!encoded.is_empty(), format!("{tag}: empty codestream"))?;

    // In-tree oracle (always runs).
    let fc_frames = decode_with_fc(&encoded, format, anim, durations)?;
    for (i, (got, exp)) in fc_frames.iter().zip(raw_frames.iter()).enumerate() {
        match min_psnr_db {
            None => ensure(
                got == exp,
                format!("{tag} frame {i}: fc-jxl-dec lossless mismatch"),
            )?,
            Some(min_db) => {
                let score = psnr(got, exp);
                ensure(
                    score >= min_db,
                    format!("{tag} frame {i}: fc-jxl-dec PSNR {score:.2} dB < {min_db:.2} dB"),
                )?;
            }
        }
    }

    // External libjxl oracle (`jxlinfo` + `djxl`).
    let has_jxlinfo = tool_available("jxlinfo");
    let has_djxl = tool_available("djxl");
    if has_jxlinfo && has_djxl {
        let dir = TempDir::new(tag)?;
        let jxl_path = dir.path().join("anim.jxl");
        write_new(&jxl_path, &encoded)?;
        check_jxlinfo(&jxl_path, width, height, anim, durations)?;
        let djxl_frames = decode_with_djxl(dir.path(), &jxl_path, format, durations.len())?;
        for (i, (decoded, exp)) in djxl_frames.iter().zip(raw_frames.iter()).enumerate() {
            ensure(
                (decoded.width, decoded.height, decoded.depth)
                    == (width, height, format.channels()),
                format!(
                    "{tag} frame {i}: djxl geometry {}x{}x{} != {width}x{height}x{}",
                    decoded.width,
                    decoded.height,
                    decoded.depth,
                    format.channels()
                ),
            )?;
            match min_psnr_db {
                None => ensure(
                    &decoded.pixels == exp,
                    format!("{tag} frame {i}: djxl lossless pixel mismatch"),
                )?,
                Some(min_db) => {
                    let src_score = psnr(&decoded.pixels, exp);
                    ensure(
                        src_score >= min_db,
                        format!("{tag} frame {i}: djxl PSNR {src_score:.2} dB < {min_db:.2} dB"),
                    )?;
                    let cross = psnr(&decoded.pixels, &fc_frames[i]);
                    ensure(
                        cross >= 32.0,
                        format!("{tag} frame {i}: djxl vs fc-jxl-dec PSNR {cross:.2} dB < 32 dB"),
                    )?;
                }
            }
        }
    } else {
        eprintln!(
            "skipping external jxlinfo/djxl oracle for {tag} (jxlinfo={has_jxlinfo}, djxl={has_djxl})"
        );
    }
    Ok(())
}

#[test]
fn modular_lossless_animation_all_formats() -> Result<(), Box<dyn Error>> {
    let cfg = EncodeConfig {
        lossless: true,
        distance: 0.0,
        speed: Speed::Medium,
        num_threads: 2,
        ..EncodeConfig::default()
    };
    let anim = AnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops: 0,
    };
    for (tag, fmt) in [
        ("mod-gray", PixelFormat::Gray8),
        ("mod-ga", PixelFormat::GrayAlpha8),
        ("mod-rgb", PixelFormat::Rgb8),
        ("mod-rgba", PixelFormat::Rgba8),
    ] {
        run_dual_oracle(tag, (33, 25), fmt, &[100, 250, 40], &anim, &cfg, None)?;
    }
    Ok(())
}

#[test]
fn modular_lossless_animation_multigroup_loops_and_ntsc_tps() -> Result<(), Box<dyn Error>> {
    let cfg_slow = EncodeConfig {
        lossless: true,
        distance: 0.0,
        speed: Speed::Slow,
        num_threads: 2,
        ..EncodeConfig::default()
    };
    let anim_loops = AnimationParams {
        tps_numerator: 30_000,
        tps_denominator: 1_001,
        num_loops: 70_000,
    };
    run_dual_oracle(
        "mod-mg-rgba",
        (320, 32),
        PixelFormat::Rgba8,
        &[1001, 2002],
        &anim_loops,
        &cfg_slow,
        None,
    )?;

    let cfg_fast = EncodeConfig {
        lossless: true,
        distance: 0.0,
        speed: Speed::Fastest,
        num_threads: 1,
        ..EncodeConfig::default()
    };
    let anim_single = AnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops: 3,
    };
    run_dual_oracle(
        "mod-single",
        (16, 16),
        PixelFormat::Rgb8,
        &[120],
        &anim_single,
        &cfg_fast,
        None,
    )?;
    Ok(())
}

#[test]
fn vardct_lossy_animation_all_formats_and_speeds() -> Result<(), Box<dyn Error>> {
    let anim = AnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops: 2,
    };
    let cfg_med = EncodeConfig {
        lossless: false,
        distance: distance_from_quality(80.0),
        speed: Speed::Medium,
        num_threads: 2,
        ..EncodeConfig::default()
    };
    for (tag, fmt) in [
        ("vdc-gray", PixelFormat::Gray8),
        ("vdc-ga", PixelFormat::GrayAlpha8),
        ("vdc-rgb", PixelFormat::Rgb8),
        ("vdc-rgba", PixelFormat::Rgba8),
    ] {
        run_dual_oracle(
            tag,
            (64, 48),
            fmt,
            &[100, 250, 40],
            &anim,
            &cfg_med,
            Some(25.0),
        )?;
    }
    let cfg_fast = EncodeConfig {
        speed: Speed::Fastest,
        ..cfg_med
    };
    run_dual_oracle(
        "vdc-fast-huff",
        (48, 32),
        PixelFormat::Rgb8,
        &[50, 150],
        &anim,
        &cfg_fast,
        Some(24.0),
    )?;
    Ok(())
}

#[test]
fn vardct_lossy_animation_multigroup_rgba() -> Result<(), Box<dyn Error>> {
    let cfg = EncodeConfig {
        lossless: false,
        distance: 1.0,
        speed: Speed::Slow,
        num_threads: 2,
        ..EncodeConfig::default()
    };
    let anim = AnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops: 1,
    };
    run_dual_oracle(
        "vdc-mg-rgba",
        (320, 32),
        PixelFormat::Rgba8,
        &[80, 160],
        &anim,
        &cfg,
        Some(25.0),
    )
}

#[test]
fn animation_rejects_invalid_inputs_and_enforces_cumulative_caps() -> Result<(), Box<dyn Error>> {
    let anim = AnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops: 0,
    };
    let cfg = EncodeConfig {
        lossless: true,
        distance: 0.0,
        ..EncodeConfig::default()
    };
    let f0 = make_frame_pixels(8, 8, PixelFormat::Rgb8, 0);
    let f1 = make_frame_pixels(8, 8, PixelFormat::Rgb8, 1);
    let valid_frames = [
        AnimationFrame {
            pixels: &f0,
            duration: 100,
        },
        AnimationFrame {
            pixels: &f1,
            duration: 100,
        },
    ];

    assert!(matches!(
        encode_animation(&[], 8, 8, PixelFormat::Rgb8, &anim, &cfg),
        Err(EncodeError::InvalidConfig(_))
    ));
    let zero_num = AnimationParams {
        tps_numerator: 0,
        ..anim
    };
    assert!(matches!(
        encode_animation(&valid_frames, 8, 8, PixelFormat::Rgb8, &zero_num, &cfg),
        Err(EncodeError::UnrepresentableValue(_))
    ));
    let zero_den = AnimationParams {
        tps_denominator: 0,
        ..anim
    };
    assert!(matches!(
        encode_animation(&valid_frames, 8, 8, PixelFormat::Rgb8, &zero_den, &cfg),
        Err(EncodeError::UnrepresentableValue(_))
    ));
    let mismatched = [
        AnimationFrame {
            pixels: &f0,
            duration: 100,
        },
        AnimationFrame {
            pixels: &f1[..10],
            duration: 100,
        },
    ];
    assert!(matches!(
        encode_animation(&mismatched, 8, 8, PixelFormat::Rgb8, &anim, &cfg),
        Err(EncodeError::InvalidBufferLength { .. })
    ));

    // Cumulative max_output_bytes: 1 frame fits, 2 frames must fail.
    let one = encode_animation(&valid_frames[..1], 8, 8, PixelFormat::Rgb8, &anim, &cfg)?;
    let tight_out = EncodeConfig {
        max_output_bytes: one.len(),
        ..cfg
    };
    assert!(matches!(
        encode_animation(&valid_frames, 8, 8, PixelFormat::Rgb8, &anim, &tight_out),
        Err(EncodeError::LimitExceeded(_))
    ));

    // VarDCT cumulative max_output_bytes as well.
    let vcfg = EncodeConfig {
        lossless: false,
        distance: 1.5,
        ..EncodeConfig::default()
    };
    let vone = encode_animation(&valid_frames[..1], 8, 8, PixelFormat::Rgb8, &anim, &vcfg)?;
    let tight_vardct_out = EncodeConfig {
        max_output_bytes: vone.len(),
        ..vcfg
    };
    assert!(matches!(
        encode_animation(
            &valid_frames,
            8,
            8,
            PixelFormat::Rgb8,
            &anim,
            &tight_vardct_out
        ),
        Err(EncodeError::LimitExceeded(_))
    ));
    Ok(())
}

#[test]
fn modular_animation_enforces_live_frame_plus_output_working_cap() -> Result<(), Box<dyn Error>> {
    // 65 distinct pseudo-random 128x128 Gray8 noise frames with lossless Fastest
    // and a 2 MiB working cap previously grew `out` to 2 MiB while `frame_bytes`
    // (~18 KiB) remained live. It must now fail with LimitExceeded.
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut frame_bufs = Vec::with_capacity(65);
    for _ in 0..65 {
        let mut px = vec![0u8; 128 * 128];
        for byte in &mut px {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = u8::try_from(state & 0xff).unwrap_or(0);
        }
        frame_bufs.push(px);
    }
    let frames: Vec<AnimationFrame<'_>> = frame_bufs
        .iter()
        .map(|px| AnimationFrame {
            pixels: px.as_slice(),
            duration: 10,
        })
        .collect();
    let anim = AnimationParams {
        tps_numerator: 1_000,
        tps_denominator: 1,
        num_loops: 0,
    };
    let cfg = EncodeConfig {
        lossless: true,
        distance: 0.0,
        speed: Speed::Fastest,
        num_threads: 1,
        max_output_bytes: 4 * 1024 * 1024,
        max_working_bytes: 2_097_152,
    };
    let encoded = encode_animation(&frames, 128, 128, PixelFormat::Gray8, &anim, &cfg)?;
    assert!(encoded.len() <= cfg.max_working_bytes);

    // When max_working_bytes fits the final output alone but cannot hold the
    // output plus the still-live frame buffer, encoding must fail cleanly.
    let tight_work = EncodeConfig {
        max_working_bytes: encoded.len().saturating_add(100),
        ..cfg
    };
    assert!(matches!(
        encode_animation(&frames, 128, 128, PixelFormat::Gray8, &anim, &tight_work),
        Err(EncodeError::LimitExceeded(_))
    ));
    Ok(())
}
