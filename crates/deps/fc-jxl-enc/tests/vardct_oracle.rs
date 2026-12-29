//! Dual-oracle conformance and `cjxl` PSNR/size parity tests for `fc-jxl-enc` `VarDCT`.
//!
//! Every case checks:
//! 1. External libjxl `jxlinfo` (container/header metadata sanity).
//! 2. External libjxl `djxl` (lossy decode to PPM/PGM/PAM raw pixels).
//! 3. In-tree `fc-jxl-dec` (cross-check that decoder and encoder match).
//! 4. Parity test comparing `fc-jxl-enc` vs `cjxl -d <d>` bytes and PSNR on
//!    smooth gradient and textured `320x240` inputs at `d = 1.0`, `1.9`, `4.0`.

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
    EncodeConfig, EncodeError, PixelFormat, Speed, VardctOptions, encode_vardct,
    encode_vardct_with_options,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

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
        let dir = env::temp_dir().join(format!("fc-jxl-enc-vardct-{tag}-{}-{id}", process::id()));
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

fn ensure(cond: bool, msg: impl Into<String>) -> Result<(), Box<dyn Error>> {
    if cond { Ok(()) } else { Err(msg.into().into()) }
}

fn make_gradient(width: usize, height: usize, format: PixelFormat) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * format.channels());
    let wm = width.saturating_sub(1).max(1);
    let hm = height.saturating_sub(1).max(1);
    for y in 0..height {
        for x in 0..width {
            let r = u8::try_from((x * 255) / wm).unwrap_or(255);
            let g = u8::try_from((y * 255) / hm).unwrap_or(255);
            let b = u8::try_from(((x + y) * 255) / (wm + hm)).unwrap_or(255);
            let a = match (x, y) {
                (0, _) => 0,
                (vx, _) if vx + 1 == width => 255,
                _ => u8::try_from((x * 190 / wm) + 32).unwrap_or(128),
            };
            match format {
                PixelFormat::Gray8 => out.push(r),
                PixelFormat::GrayAlpha8 => {
                    out.push(r);
                    out.push(a);
                }
                PixelFormat::Rgb8 => {
                    out.push(r);
                    out.push(g);
                    out.push(b);
                }
                PixelFormat::Rgba8 => {
                    out.push(r);
                    out.push(g);
                    out.push(b);
                    out.push(a);
                }
            }
        }
    }
    out
}

fn make_textured(width: usize, height: usize, format: PixelFormat) -> Vec<u8> {
    // Deterministic smooth-plus-texture synthetic photo (waves + soft edges + subtle noise).
    let mut out = Vec::with_capacity(width * height * format.channels());
    for y in 0..height {
        #[allow(clippy::cast_precision_loss, reason = "bounded test coordinates")]
        let yf = y as f32;
        for x in 0..width {
            #[allow(clippy::cast_precision_loss, reason = "bounded test coordinates")]
            let xf = x as f32;
            let wave1 = (xf * 0.08).sin() * (yf * 0.06).cos();
            let wave2 = (xf * 0.27 + yf * 0.19).sin() * 0.4;
            let ring = (((xf - 140.0).hypot(yf - 110.0)) * 0.15).cos() * 0.35;
            let hash = ((x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263)))
                ^ (x.wrapping_mul(y)))
                & 0xff;
            #[allow(clippy::cast_precision_loss, reason = "bounded 0..255 hash")]
            let grain = (hash as f32 / 255.0 - 0.5) * 0.06;
            let to_u8 = |v: f32| -> u8 {
                let c = (v.clamp(0.0, 1.0) * 255.0).round();
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to 0.0..=255.0"
                )]
                {
                    c as u8
                }
            };
            #[allow(clippy::cast_precision_loss, reason = "bounded test dimensions")]
            let r = to_u8(0.48 + 0.28 * wave1 + 0.18 * ring + grain + 0.12 * (xf / width as f32));
            #[allow(clippy::cast_precision_loss, reason = "bounded test dimensions")]
            let g = to_u8(0.44 + 0.25 * wave2 + 0.22 * (yf / height as f32) + grain);
            let b = to_u8(0.50 - 0.26 * wave1 + 0.20 * wave2 - 0.15 * ring + grain);
            let a = if (x + y) % 17 == 0 {
                0
            } else if (x * 3 + y) % 19 == 0 {
                255
            } else {
                to_u8(0.5 + 0.4 * wave1)
            };
            match format {
                PixelFormat::Gray8 => out.push(r),
                PixelFormat::GrayAlpha8 => {
                    out.push(r);
                    out.push(a);
                }
                PixelFormat::Rgb8 => {
                    out.push(r);
                    out.push(g);
                    out.push(b);
                }
                PixelFormat::Rgba8 => {
                    out.push(r);
                    out.push(g);
                    out.push(b);
                    out.push(a);
                }
            }
        }
    }
    out
}

fn psnr_db(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / u32::try_from(a.len()).map_or(1.0, f64::from);
    if mse <= 1e-12 {
        99.9
    } else {
        10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
    }
}

fn psnr_channel_db(a: &[u8], b: &[u8], stride: usize, ch: usize) -> f64 {
    if a.len() != b.len() || stride == 0 || ch >= stride {
        return 0.0;
    }
    let count = a.len() / stride;
    if count == 0 {
        return 0.0;
    }
    let mse: f64 = (0..count)
        .map(|i| {
            let d = f64::from(a[i * stride + ch]) - f64::from(b[i * stride + ch]);
            d * d
        })
        .sum::<f64>()
        / u32::try_from(count).map_or(1.0, f64::from);
    if mse <= 1e-12 {
        99.9
    } else {
        10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
    }
}

fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn decode_fc_jxl_dec(
    bytes: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let stride = width * format.channels();
    let mut out = vec![0u8; height * stride];
    let mut dec = JxlDecoder::new(JxlDecoderOptions::default());
    let mut input = bytes;
    let mut buffers: Option<[JxlOutputBuffer<'_>; 1]> = None;
    loop {
        let slice = buffers.as_mut().map(|b| &mut b[..]);
        match dec.process(&mut input, slice, None) {
            Ok(Event::BasicInfo) => {
                let color_type = match format {
                    PixelFormat::Gray8 => JxlColorType::Grayscale,
                    PixelFormat::GrayAlpha8 => JxlColorType::GrayscaleAlpha,
                    PixelFormat::Rgb8 => JxlColorType::Rgb,
                    PixelFormat::Rgba8 => JxlColorType::Rgba,
                };
                let fmt = JxlPixelFormat {
                    color_type,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![],
                };
                dec.set_pixel_format(fmt)
                    .map_err(|e| format!("fc-jxl-dec set_pixel_format: {e:?}"))?;
                buffers = Some([JxlOutputBuffer::new(&mut out, height, stride)]);
            }
            Ok(Event::Complete) => return Ok(out),
            Ok(_) => {}
            Err(e) => return Err(format!("fc-jxl-dec decode failed: {e:?}").into()),
        }
    }
}

fn read_token(bytes: &[u8], pos: &mut usize) -> Result<String, Box<dyn Error>> {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    while *pos < bytes.len() && bytes[*pos] == b'#' {
        while *pos < bytes.len() && bytes[*pos] != b'\n' {
            *pos += 1;
        }
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    Ok(String::from_utf8(bytes[start..*pos].to_vec())?)
}

fn parse_pnm_or_pam(
    bytes: &[u8],
    expected_ch: usize,
) -> Result<(usize, usize, Vec<u8>), Box<dyn Error>> {
    let mut pos = 0usize;
    let magic = read_token(bytes, &mut pos)?;
    if magic == "P7" {
        let mut width = 0usize;
        let mut height = 0usize;
        let mut depth = 0usize;
        loop {
            let key = read_token(bytes, &mut pos)?;
            if key == "ENDHDR" {
                break;
            }
            match key.as_str() {
                "WIDTH" => width = read_token(bytes, &mut pos)?.parse()?,
                "HEIGHT" => height = read_token(bytes, &mut pos)?.parse()?,
                "DEPTH" => depth = read_token(bytes, &mut pos)?.parse()?,
                "MAXVAL" => {
                    let mv: usize = read_token(bytes, &mut pos)?.parse()?;
                    ensure(mv == 255, format!("expected MAXVAL 255, got {mv}"))?;
                }
                "TUPLTYPE" => {
                    let tupl = read_token(bytes, &mut pos)?;
                    ensure(!tupl.is_empty(), "empty TUPLTYPE")?;
                }
                other => return Err(format!("unexpected PAM key {other}").into()),
            }
        }
        ensure(
            depth == expected_ch,
            format!("PAM depth mismatch: got {depth}, want {expected_ch}"),
        )?;
        pos += 1;
        let pixels = bytes[pos..].to_vec();
        ensure(
            pixels.len() == width * height * depth,
            format!(
                "PAM length mismatch: got {}, want {}",
                pixels.len(),
                width * height * depth
            ),
        )?;
        return Ok((width, height, pixels));
    }
    let want_magic = if expected_ch == 1 { "P5" } else { "P6" };
    ensure(
        magic == want_magic,
        format!("PNM magic mismatch: got {magic}, want {want_magic}"),
    )?;
    let width: usize = read_token(bytes, &mut pos)?.parse()?;
    let height: usize = read_token(bytes, &mut pos)?.parse()?;
    let maxval: usize = read_token(bytes, &mut pos)?.parse()?;
    ensure(maxval == 255, format!("expected maxval 255, got {maxval}"))?;
    pos += 1;
    let pixels = bytes[pos..].to_vec();
    ensure(
        pixels.len() == width * height * expected_ch,
        format!(
            "PNM length mismatch: got {}, want {}",
            pixels.len(),
            width * height * expected_ch
        ),
    )?;
    Ok((width, height, pixels))
}

fn encode_pnm_bytes(width: usize, height: usize, format: PixelFormat, pixels: &[u8]) -> Vec<u8> {
    let header = match format {
        PixelFormat::Gray8 => format!("P5\n{width} {height}\n255\n"),
        PixelFormat::Rgb8 => format!("P6\n{width} {height}\n255\n"),
        PixelFormat::GrayAlpha8 => format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n"
        ),
        PixelFormat::Rgba8 => format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
        ),
    };
    let mut out = Vec::with_capacity(header.len() + pixels.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(pixels);
    out
}

fn have_libjxl_tools() -> bool {
    Command::new("djxl").arg("--version").output().is_ok()
        && Command::new("jxlinfo").arg("--version").output().is_ok()
        && Command::new("cjxl").arg("--version").output().is_ok()
}

fn decode_djxl(
    dir: &TempDir,
    label: &str,
    jxl: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<Option<Vec<u8>>, Box<dyn Error>> {
    if !have_libjxl_tools() {
        eprintln!("warning: libjxl tools unavailable; external leg skipped for {label}");
        return Ok(None);
    }
    let ext = match format {
        PixelFormat::Gray8 => "pgm",
        PixelFormat::Rgb8 => "ppm",
        PixelFormat::GrayAlpha8 | PixelFormat::Rgba8 => "pam",
    };
    let jxl_path = dir.path().join(format!("{label}.jxl"));
    let out_path = dir.path().join(format!("{label}.{ext}"));
    write_new(&jxl_path, jxl)?;

    let info = Command::new("jxlinfo").arg(&jxl_path).output()?;
    ensure(
        info.status.success(),
        format!(
            "jxlinfo failed for {label}: {}",
            String::from_utf8_lossy(&info.stderr)
        ),
    )?;
    let stdout = String::from_utf8_lossy(&info.stdout);
    ensure(
        stdout.contains(&format!("{width}x{height}")),
        format!("jxlinfo missing {width}x{height} for {label}: {stdout}"),
    )?;

    let dec = Command::new("djxl")
        .arg(&jxl_path)
        .arg(&out_path)
        .output()?;
    ensure(
        dec.status.success(),
        format!(
            "djxl failed for {label}: {}",
            String::from_utf8_lossy(&dec.stderr)
        ),
    )?;
    let raw = fs::read(&out_path)?;
    let (dw, dh, px) = parse_pnm_or_pam(&raw, format.channels())?;
    ensure(
        (dw, dh) == (width, height),
        format!("djxl dim mismatch for {label}: got {dw}x{dh}, want {width}x{height}"),
    )?;
    Ok(Some(px))
}

#[allow(
    clippy::too_many_arguments,
    reason = "oracle test helper takes image dimensions, format, config, options, and PSNR gate explicitly"
)]
fn check_dual_oracle(
    dir: &TempDir,
    label: &str,
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    options: VardctOptions,
    min_psnr_db: f64,
) -> Result<(usize, f64), Box<dyn Error>> {
    let jxl = encode_vardct_with_options(pixels, width, height, format, config, options)?;
    // External libjxl oracle FIRST (R-CODEC-01: avoid mirrored-oracle blind spots).
    let djxl_opt = decode_djxl(dir, label, &jxl, width, height, format)?;
    let fc_px = decode_fc_jxl_dec(&jxl, width, height, format)?;
    let psnr_fc = psnr_db(pixels, &fc_px);

    let mut report_psnr = psnr_fc;
    if let Some(djxl_px) = djxl_opt {
        let psnr_djxl = psnr_db(pixels, &djxl_px);
        let cross_psnr = psnr_db(&djxl_px, &fc_px);
        let cross_max = max_abs_diff(&djxl_px, &fc_px);
        eprintln!(
            "{label}: {} bytes | djxl_psnr={psnr_djxl:.2} dB | fc_psnr={psnr_fc:.2} dB | cross_psnr={cross_psnr:.2} dB (max_diff={cross_max})",
            jxl.len()
        );
        ensure(
            psnr_djxl >= min_psnr_db,
            format!("{label}: djxl PSNR {psnr_djxl:.2} dB < {min_psnr_db:.2} dB"),
        )?;
        // Small float/EPF rounding drift between djxl and fc-jxl-dec is allowed; large drift flags wire bugs.
        ensure(
            cross_psnr >= 38.0,
            format!(
                "{label}: djxl vs fc-jxl-dec mismatch cross_psnr={cross_psnr:.2} dB (max={cross_max})"
            ),
        )?;
        report_psnr = psnr_djxl;
    } else {
        eprintln!("{label}: {} bytes | fc_psnr={psnr_fc:.2} dB", jxl.len());
    }
    ensure(
        psnr_fc >= min_psnr_db,
        format!("{label}: fc-jxl-dec PSNR {psnr_fc:.2} dB < {min_psnr_db:.2} dB"),
    )?;
    Ok((jxl.len(), report_psnr))
}

#[test]
fn vardct_multigroup_gradient_and_global_coords() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("grad320")?;
    let (w, h) = (320, 240);
    let src = make_gradient(w, h, PixelFormat::Rgb8);
    let cfg = EncodeConfig {
        distance: 1.0,
        speed: Speed::Medium,
        ..EncodeConfig::default()
    };
    let jxl = encode_vardct(&src, w, h, PixelFormat::Rgb8, &cfg)?;
    let djxl_opt = decode_djxl(&dir, "grad_320x240", &jxl, w, h, PixelFormat::Rgb8)?;
    let fc_px = decode_fc_jxl_dec(&jxl, w, h, PixelFormat::Rgb8)?;

    // Explicitly prove right-group (x >= 256) uses global block coordinates rather than group 0 DCs.
    let check_right_group = |name: &str, decoded: &[u8]| -> Result<(), Box<dyn Error>> {
        let mut sum_src_r = 0u64;
        let mut sum_dec_r = 0u64;
        let mut cnt = 0u64;
        for y in 0..h {
            for x in 256..w {
                let idx = (y * w + x) * 3;
                sum_src_r += u64::from(src[idx]);
                sum_dec_r += u64::from(decoded[idx]);
                cnt += 1;
            }
        }
        #[allow(clippy::cast_precision_loss, reason = "small bounded sums")]
        let mean_src = sum_src_r as f64 / cnt as f64;
        #[allow(clippy::cast_precision_loss, reason = "small bounded sums")]
        let mean_dec = sum_dec_r as f64 / cnt as f64;
        ensure(
            (mean_src - mean_dec).abs() < 4.0,
            format!("{name} right-group R mean drift: src={mean_src:.2}, dec={mean_dec:.2}"),
        )?;
        Ok(())
    };
    check_right_group("fc-jxl-dec", &fc_px)?;
    let psnr_fc = psnr_db(&src, &fc_px);
    ensure(psnr_fc >= 36.0, format!("fc PSNR {psnr_fc:.2} dB < 36.0"))?;
    if let Some(djxl_px) = djxl_opt {
        check_right_group("djxl", &djxl_px)?;
        let psnr_djxl = psnr_db(&src, &djxl_px);
        let cross = psnr_db(&djxl_px, &fc_px);
        eprintln!(
            "grad_320x240: {} bytes | djxl={psnr_djxl:.2} dB | fc={psnr_fc:.2} dB | cross={cross:.2} dB",
            jxl.len()
        );
        ensure(
            psnr_djxl >= 36.0,
            format!("djxl PSNR {psnr_djxl:.2} < 36.0"),
        )?;
        ensure(cross >= 40.0, format!("cross PSNR {cross:.2} < 40.0"))?;
    }
    Ok(())
}

#[test]
fn vardct_textured_single_and_multigroup() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("tex")?;
    for &(w, h, label) in &[(256, 256, "tex_256x256"), (320, 240, "tex_320x240")] {
        let src = make_textured(w, h, PixelFormat::Rgb8);
        let cfg = EncodeConfig {
            distance: 1.5,
            speed: Speed::Medium,
            ..EncodeConfig::default()
        };
        let _ = check_dual_oracle(
            &dir,
            label,
            &src,
            w,
            h,
            PixelFormat::Rgb8,
            &cfg,
            VardctOptions::for_config(&cfg),
            30.0,
        )?;
    }
    Ok(())
}

#[test]
fn vardct_rgba_and_gray_alpha_single_and_multigroup() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("alpha")?;
    let cases = [
        (128, 96, PixelFormat::Rgba8, "rgba_128x96"),
        (300, 200, PixelFormat::Rgba8, "rgba_300x200"),
        (128, 96, PixelFormat::Gray8, "gray_128x96"),
        (300, 200, PixelFormat::Gray8, "gray_300x200"),
        (128, 96, PixelFormat::GrayAlpha8, "ga_128x96"),
        (300, 200, PixelFormat::GrayAlpha8, "ga_300x200"),
    ];
    for &(w, h, fmt, label) in &cases {
        let src = make_gradient(w, h, fmt);
        let cfg = EncodeConfig {
            distance: 1.5,
            speed: Speed::Medium,
            ..EncodeConfig::default()
        };
        let jxl = encode_vardct(&src, w, h, fmt, &cfg)?;
        let djxl_opt = decode_djxl(&dir, label, &jxl, w, h, fmt)?;
        let fc_px = decode_fc_jxl_dec(&jxl, w, h, fmt)?;
        let psnr_fc = psnr_db(&src, &fc_px);
        if let Some(ref djxl_px) = djxl_opt {
            let psnr_djxl = psnr_db(&src, djxl_px);
            let cross = psnr_db(djxl_px, &fc_px);
            eprintln!(
                "{label}: {} bytes | djxl={psnr_djxl:.2} dB | fc={psnr_fc:.2} dB | cross={cross:.2} dB",
                jxl.len()
            );
            ensure(
                psnr_djxl >= 30.0,
                format!("{label}: djxl PSNR {psnr_djxl:.2} < 30.0"),
            )?;
            ensure(
                cross >= 38.0,
                format!("{label}: cross PSNR {cross:.2} < 38.0"),
            )?;
        }
        ensure(
            psnr_fc >= 30.0,
            format!("{label}: fc PSNR {psnr_fc:.2} < 30.0"),
        )?;
        if fmt.has_alpha() {
            let ch = fmt.channels();
            let a_off = ch - 1;
            let check_alpha = |name: &str, dec: &[u8]| -> Result<(), Box<dyn Error>> {
                let a_psnr = psnr_channel_db(&src, dec, ch, a_off);
                ensure(
                    a_psnr >= 35.0,
                    format!("{label}/{name} alpha PSNR {a_psnr:.2} < 35.0"),
                )?;
                for i in 0..w * h {
                    let s = src[i * ch + a_off];
                    if s == 0 || s == 255 {
                        ensure(
                            dec[i * ch + a_off] == s,
                            format!(
                                "{label}/{name} alpha endpoint changed at px {i}: want {s}, got {}",
                                dec[i * ch + a_off]
                            ),
                        )?;
                    }
                }
                Ok(())
            };
            check_alpha("fc-jxl-dec", &fc_px)?;
            if let Some(ref djxl_px) = djxl_opt {
                check_alpha("djxl", djxl_px)?;
            }
        }
    }
    Ok(())
}

#[test]
fn vardct_tiny_and_odd_dimensions() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("odd")?;
    for &(w, h, label) in &[
        (1, 1, "odd_1x1"),
        (7, 5, "odd_7x5"),
        (17, 13, "odd_17x13"),
        (257, 19, "odd_257x19"),
    ] {
        let src = make_gradient(w, h, PixelFormat::Rgb8);
        let cfg = EncodeConfig {
            distance: 1.0,
            speed: Speed::Medium,
            ..EncodeConfig::default()
        };
        let _ = check_dual_oracle(
            &dir,
            label,
            &src,
            w,
            h,
            PixelFormat::Rgb8,
            &cfg,
            VardctOptions::for_config(&cfg),
            28.0,
        )?;
    }
    Ok(())
}

#[test]
fn vardct_feature_toggles_and_entropy_modes() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("toggles")?;
    let (w, h) = (160, 120);
    let src = make_textured(w, h, PixelFormat::Rgb8);
    let cfg_med = EncodeConfig {
        distance: 1.5,
        speed: Speed::Medium,
        ..EncodeConfig::default()
    };
    let cfg_slow = EncodeConfig {
        distance: 1.5,
        speed: Speed::Slow,
        ..EncodeConfig::default()
    };
    let cases = [
        (
            "huffman_minimal",
            &cfg_med,
            VardctOptions {
                use_ans: false,
                adaptive_quant: false,
                use_cfl: false,
                use_epf: false,
                force_global_scale: None,
                alpha_quant_step: None,
            },
        ),
        (
            "ans_no_cfl_epf",
            &cfg_med,
            VardctOptions {
                use_ans: true,
                adaptive_quant: true,
                use_cfl: false,
                use_epf: false,
                force_global_scale: None,
                alpha_quant_step: None,
            },
        ),
        (
            "ans_full_slow_ep1",
            &cfg_slow,
            VardctOptions::for_config(&cfg_slow),
        ),
    ];
    for (label, cfg, opts) in cases {
        let _ = check_dual_oracle(&dir, label, &src, w, h, PixelFormat::Rgb8, cfg, opts, 29.0)?;
    }
    Ok(())
}

#[test]
fn vardct_cjxl_psnr_and_size_parity_table() -> Result<(), Box<dyn Error>> {
    if !have_libjxl_tools() {
        eprintln!("warning: libjxl tools unavailable; cjxl parity test skipped");
        return Ok(());
    }
    let dir = TempDir::new("parity")?;
    let (w, h) = (320, 240);
    let images = [
        ("gradient", make_gradient(w, h, PixelFormat::Rgb8)),
        ("textured", make_textured(w, h, PixelFormat::Rgb8)),
    ];
    let distances = [1.0f32, 1.9, 4.0];

    eprintln!("=== fc-jxl-enc VarDCT vs cjxl v0.13.0 parity (320x240 RGB8) ===");
    let mut parity_failures = Vec::new();
    for (name, src) in &images {
        let src_ppm = dir.path().join(format!("{name}.ppm"));
        write_new(&src_ppm, &encode_pnm_bytes(w, h, PixelFormat::Rgb8, src))?;
        for &d in &distances {
            let cfg = EncodeConfig {
                distance: d,
                speed: Speed::Medium,
                ..EncodeConfig::default()
            };
            let fc_jxl = encode_vardct(src, w, h, PixelFormat::Rgb8, &cfg)?;
            let fc_decoded = decode_djxl(
                &dir,
                &format!("fc_{name}_d{d}"),
                &fc_jxl,
                w,
                h,
                PixelFormat::Rgb8,
            )?
            .ok_or("expected djxl output")?;
            let fc_psnr = psnr_db(src, &fc_decoded);

            let cjxl_path = dir.path().join(format!("cjxl_{name}_d{d}.jxl"));
            let cjxl_out = Command::new("cjxl")
                .arg(&src_ppm)
                .arg(&cjxl_path)
                .arg("-d")
                .arg(format!("{d}"))
                .output()?;
            ensure(
                cjxl_out.status.success(),
                format!(
                    "cjxl failed for {name} d={d}: {}",
                    String::from_utf8_lossy(&cjxl_out.stderr)
                ),
            )?;
            let cjxl_bytes = fs::read(&cjxl_path)?;
            let cjxl_djxl = decode_djxl(
                &dir,
                &format!("cjxl_dec_{name}_d{d}"),
                &cjxl_bytes,
                w,
                h,
                PixelFormat::Rgb8,
            )?
            .ok_or("expected djxl output for cjxl")?;
            let cjxl_psnr = psnr_db(src, &cjxl_djxl);
            #[allow(clippy::cast_precision_loss, reason = "bounded file sizes")]
            let size_ratio = fc_jxl.len() as f64 / cjxl_bytes.len().max(1) as f64;
            eprintln!(
                "  {name:8} d={d:.1}: fc={} B ({fc_psnr:.2} dB) | cjxl={} B ({cjxl_psnr:.2} dB) | ratio={size_ratio:.2}x | psnr_delta={:+.2} dB",
                fc_jxl.len(),
                cjxl_bytes.len(),
                fc_psnr - cjxl_psnr
            );
            // AGENTS #9 fairness bounds: keep output reasonably sized and PSNR competitive.
            if size_ratio > 3.5 {
                parity_failures.push(format!(
                    "{name} d={d}: output bloated {size_ratio:.2}x vs cjxl"
                ));
            }
            if fc_psnr < cjxl_psnr - 4.0 {
                parity_failures.push(format!(
                    "{name} d={d}: PSNR {fc_psnr:.2} lags cjxl {cjxl_psnr:.2} by > 4 dB"
                ));
            }
        }
    }
    ensure(parity_failures.is_empty(), parity_failures.join("; "))?;
    Ok(())
}

#[test]
fn vardct_validates_budgets_and_bad_inputs() -> Result<(), Box<dyn Error>> {
    let rgb = vec![128u8; 16 * 16 * 3];
    let bad_dim = encode_vardct(&[], 0, 16, PixelFormat::Rgb8, &EncodeConfig::default());
    ensure(bad_dim.is_err(), "zero width must fail")?;

    let nan_cfg = EncodeConfig {
        distance: f32::NAN,
        ..EncodeConfig::default()
    };
    ensure(
        encode_vardct(&rgb, 16, 16, PixelFormat::Rgb8, &nan_cfg).is_err(),
        "NaN distance must fail",
    )?;

    let tiny_work = EncodeConfig {
        max_working_bytes: 128,
        ..EncodeConfig::default()
    };
    ensure(
        matches!(
            encode_vardct(&rgb, 16, 16, PixelFormat::Rgb8, &tiny_work),
            Err(EncodeError::LimitExceeded(_))
        ),
        "tight max_working_bytes must fail",
    )?;

    let tiny_out = EncodeConfig {
        max_output_bytes: 16,
        ..EncodeConfig::default()
    };
    ensure(
        matches!(
            encode_vardct(&rgb, 16, 16, PixelFormat::Rgb8, &tiny_out),
            Err(EncodeError::LimitExceeded(_))
        ),
        "tight max_output_bytes must fail",
    )?;

    // Reject lossless=true before lossy encoding on both public entry points.
    let rgba_127 = vec![127u8; 8 * 8 * 4];
    let lossless_cfg = EncodeConfig {
        lossless: true,
        distance: 1.5,
        ..EncodeConfig::default()
    };
    ensure(
        matches!(
            encode_vardct(&rgba_127, 8, 8, PixelFormat::Rgba8, &lossless_cfg),
            Err(EncodeError::InvalidConfig(_))
        ),
        "encode_vardct must reject lossless=true",
    )?;
    ensure(
        matches!(
            encode_vardct_with_options(
                &rgba_127,
                8,
                8,
                PixelFormat::Rgba8,
                &lossless_cfg,
                VardctOptions::for_config(&lossless_cfg),
            ),
            Err(EncodeError::InvalidConfig(_))
        ),
        "encode_vardct_with_options must reject lossless=true",
    )?;

    // 8x8 RGB8 with 1536-byte cap fits only XYB (768) + DCT (768), leaving no room for maps/tokens.
    let rgb_8 = vec![128u8; 8 * 8 * 3];
    let exact_plane_cap = EncodeConfig {
        max_working_bytes: 1536,
        ..EncodeConfig::default()
    };
    ensure(
        matches!(
            encode_vardct(&rgb_8, 8, 8, PixelFormat::Rgb8, &exact_plane_cap),
            Err(EncodeError::LimitExceeded(_))
        ),
        "cap leaving no room beyond XYB + DCT must fail",
    )?;
    // 4096-byte cap passes preflight (1537 B) and exercises the live WorkingBudget
    // accountant when charging the single-cluster ANS table (9216 B).
    let live_budget_cap = EncodeConfig {
        max_working_bytes: 4096,
        ..EncodeConfig::default()
    };
    ensure(
        matches!(
            encode_vardct(&rgb_8, 8, 8, PixelFormat::Rgb8, &live_budget_cap),
            Err(EncodeError::LimitExceeded(_))
        ),
        "4096-byte cap must fail inside live WorkingBudget accounting",
    )?;
    // Control: the same 8x8 RGB8 image succeeds under the default working budget.
    ensure(
        encode_vardct(&rgb_8, 8, 8, PixelFormat::Rgb8, &EncodeConfig::default()).is_ok(),
        "default working budget must succeed for 8x8 RGB8",
    )?;
    Ok(())
}

#[test]
fn vardct_high_frequency_noise_exercises_fallible_ac_growth() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("noise")?;
    let (w, h) = (16, 16);
    let mut src = Vec::with_capacity(w * h * 3);
    let mut state = 0x9e37_79b9_u32;
    for _ in 0..(w * h * 3) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        src.push(u8::try_from(state & 0xff).unwrap_or(0));
    }
    let cfg = EncodeConfig {
        distance: 0.1,
        speed: Speed::Medium,
        ..EncodeConfig::default()
    };
    // Default options signal gab=false (epf_iters=0 at d=0.1), so high-frequency
    // detail is not blurred; verify parity against use_epf=false as well.
    let (_default_len, default_psnr) = check_dual_oracle(
        &dir,
        "noise_16x16_d01_default",
        &src,
        w,
        h,
        PixelFormat::Rgb8,
        &cfg,
        VardctOptions::for_config(&cfg),
        33.0,
    )?;
    let no_epf = VardctOptions {
        use_epf: false,
        ..VardctOptions::for_config(&cfg)
    };
    let (_no_epf_len, no_epf_psnr) = check_dual_oracle(
        &dir,
        "noise_16x16_d01_no_epf",
        &src,
        w,
        h,
        PixelFormat::Rgb8,
        &cfg,
        no_epf,
        33.0,
    )?;
    ensure(
        (default_psnr - no_epf_psnr).abs() < 0.1,
        format!(
            "default ({default_psnr:.2} dB) diverged from use_epf=false ({no_epf_psnr:.2} dB) at d=0.1"
        ),
    )?;
    Ok(())
}
