//! Dual-oracle conformance tests for the `fc-jxl-enc` Modular encoder.
//!
//! Every test case validates emitted codestreams with:
//! 1. External libjxl `jxlinfo` (container/header metadata sanity).
//! 2. External libjxl `djxl` (decoded to lossless PPM/PGM/PAM raw pixels).
//! 3. In-tree `fc-jxl-dec` (cross-check against fastconv's own decoder).
//!
//! When `djxl`/`jxlinfo` are absent the external-oracle leg is skipped
//! visibly (stderr note); the in-tree leg always runs.

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};

use fc_jxl_dec::api::{
    Event, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
    JxlPixelFormat,
};
use fc_jxl_enc::{
    EncodeConfig, EncodeError, EntropyMode, ModularOptions, PixelFormat, Predictor, RctChoice,
    Speed, encode_modular, encode_modular_with_options,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    use std::io::Write;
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
        let dir = env::temp_dir().join(format!("fc-jxl-enc-mod-{tag}-{}-{id}", process::id()));
        // Exclusive creation with owner-only mode (mirrors core_oracle.rs).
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

fn make_image(width: usize, height: usize, format: PixelFormat) -> Vec<u8> {
    let ch = format.channels();
    let mut out = Vec::with_capacity(width * height * ch);
    for y in 0..height {
        for x in 0..width {
            let r = u8::try_from((x * 13 + y * 5 + ((x ^ y) * 3)) % 256).unwrap_or(0);
            let g = u8::try_from((y * 17 + x * 2 + 37) % 256).unwrap_or(0);
            let b = u8::try_from(((x * 7) ^ ((y * 11) + 91)) % 256).unwrap_or(0);
            let a = u8::try_from((x * 3 + y * 19 + 11) % 256).unwrap_or(255);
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
                    assert_eq!(mv, 255);
                }
                "TUPLTYPE" => {
                    let _ = read_token(bytes, &mut pos)?;
                }
                other => return Err(format!("unexpected PAM key {other}").into()),
            }
        }
        assert_eq!(depth, expected_ch);
        pos += 1;
        let pixels = bytes[pos..].to_vec();
        assert_eq!(pixels.len(), width * height * depth);
        return Ok((width, height, pixels));
    }
    let want_magic = if expected_ch == 1 { "P5" } else { "P6" };
    assert_eq!(magic, want_magic);
    let width: usize = read_token(bytes, &mut pos)?.parse()?;
    let height: usize = read_token(bytes, &mut pos)?.parse()?;
    let maxval: usize = read_token(bytes, &mut pos)?.parse()?;
    assert_eq!(maxval, 255);
    pos += 1;
    let pixels = bytes[pos..].to_vec();
    assert_eq!(pixels.len(), width * height * expected_ch);
    Ok((width, height, pixels))
}

fn decode_djxl(
    dir: &TempDir,
    label: &str,
    jxl: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<Option<Vec<u8>>, Box<dyn Error>> {
    if Command::new("djxl").arg("--version").output().is_err()
        || Command::new("jxlinfo").arg("--version").output().is_err()
    {
        eprintln!("warning: djxl/jxlinfo unavailable; external-oracle leg skipped for {label}");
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
    assert!(
        info.status.success(),
        "jxlinfo failed for {label}: {}",
        String::from_utf8_lossy(&info.stderr)
    );
    let stdout = String::from_utf8_lossy(&info.stdout);
    assert!(
        stdout.contains(&format!("{width}x{height}")),
        "jxlinfo missing {width}x{height} for {label}: {stdout}"
    );

    let dec = Command::new("djxl")
        .arg(&jxl_path)
        .arg(&out_path)
        .output()?;
    assert!(
        dec.status.success(),
        "djxl failed for {label}: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let (dw, dh, pixels) = parse_pnm_or_pam(&fs::read(&out_path)?, format.channels())?;
    assert_eq!((dw, dh), (width, height), "djxl dims mismatch for {label}");
    Ok(Some(pixels))
}

fn assert_lossless_dual_oracle(
    dir: &TempDir,
    label: &str,
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    jxl: &[u8],
) -> Result<(), Box<dyn Error>> {
    if let Some(dec_ext) = decode_djxl(dir, label, jxl, width, height, format)?
        && dec_ext != pixels
    {
        let ch = format.channels();
        let mismatches: Vec<(usize, usize, usize, u8, u8)> = dec_ext
            .iter()
            .zip(pixels.iter())
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(10)
            .map(|(i, (a, b))| {
                let px = i / ch;
                (px % width, px / width, i % ch, *a, *b)
            })
            .collect();
        let total = dec_ext
            .iter()
            .zip(pixels.iter())
            .filter(|(a, b)| a != b)
            .count();
        return Err(format!("{label} djxl mismatch count={total} first={mismatches:?}").into());
    }
    let dec_in = decode_fc_jxl_dec(jxl, width, height, format)
        .map_err(|e| format!("{label} fc-jxl-dec failed: {e}"))?;
    if dec_in != pixels {
        let ch = format.channels();
        let total = dec_in
            .iter()
            .zip(pixels.iter())
            .filter(|(a, b)| a != b)
            .count();
        let first: Vec<(usize, usize, usize, u8, u8)> = dec_in
            .iter()
            .zip(pixels.iter())
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(5)
            .map(|(i, (a, b))| {
                let px = i / ch;
                (px % width, px / width, i % ch, *a, *b)
            })
            .collect();
        return Err(format!("{label} fc-jxl-dec mismatch count={total} first={first:?}").into());
    }
    Ok(())
}

fn psnr_db(orig: &[u8], dec: &[u8]) -> f64 {
    assert_eq!(orig.len(), dec.len());
    let mse: f64 = orig
        .iter()
        .zip(dec.iter())
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / usize_to_f64(orig.len());
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "test pixel counts are well below 2^52"
)]
const fn usize_to_f64(n: usize) -> f64 {
    n as f64
}

#[test]
fn all_formats_and_speeds_lossless_dual_oracle() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("formats")?;
    for speed in [Speed::Fastest, Speed::Medium, Speed::Slow] {
        for format in [
            PixelFormat::Gray8,
            PixelFormat::GrayAlpha8,
            PixelFormat::Rgb8,
            PixelFormat::Rgba8,
        ] {
            let (w, h) = (23, 19);
            let pixels = make_image(w, h, format);
            let cfg = EncodeConfig {
                lossless: true,
                speed,
                ..EncodeConfig::default()
            };
            let jxl = encode_modular(&pixels, w, h, format, &cfg)?;
            assert_lossless_dual_oracle(
                &dir,
                &format!("{speed:?}_{format:?}"),
                &pixels,
                w,
                h,
                format,
                &jxl,
            )?;
        }
    }
    Ok(())
}

#[test]
fn sizes_including_tiny_boundary_and_multigroup_match_both_oracles() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("sizes")?;
    let cfg = EncodeConfig {
        lossless: true,
        speed: Speed::Medium,
        num_threads: 4,
        ..EncodeConfig::default()
    };
    for (w, h) in [(1, 1), (7, 5), (8, 8), (256, 256), (320, 240), (520, 270)] {
        let pixels = make_image(w, h, PixelFormat::Rgb8);
        let jxl = encode_modular(&pixels, w, h, PixelFormat::Rgb8, &cfg)?;
        assert_lossless_dual_oracle(
            &dir,
            &format!("rgb_{w}x{h}"),
            &pixels,
            w,
            h,
            PixelFormat::Rgb8,
            &jxl,
        )?;
    }
    // Check deterministic byte-identical output for threads=1 vs threads=4 on multi-group.
    let big = make_image(520, 270, PixelFormat::Rgba8);
    let mut cfg1 = cfg;
    cfg1.num_threads = 1;
    let jxl1 = encode_modular(&big, 520, 270, PixelFormat::Rgba8, &cfg1)?;
    let jxl4 = encode_modular(&big, 520, 270, PixelFormat::Rgba8, &cfg)?;
    assert_eq!(jxl1, jxl4, "parallel group encode must be deterministic");
    assert_lossless_dual_oracle(
        &dir,
        "rgba_520x270",
        &big,
        520,
        270,
        PixelFormat::Rgba8,
        &jxl4,
    )?;
    Ok(())
}

#[test]
fn rct_palette_squeeze_and_all_predictors_match_both_oracles() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("transforms")?;
    let cfg = EncodeConfig {
        lossless: true,
        speed: Speed::Medium,
        ..EncodeConfig::default()
    };
    let rgb = make_image(37, 29, PixelFormat::Rgb8);
    for rct in [RctChoice::Identity, RctChoice::YCoCgR, RctChoice::GreenSub] {
        for entropy in [EntropyMode::Huffman, EntropyMode::Ans] {
            let opts = ModularOptions {
                rct,
                entropy,
                use_palette: Some(false),
                ..ModularOptions::default()
            };
            let jxl = encode_modular_with_options(&rgb, 37, 29, PixelFormat::Rgb8, &cfg, opts)?;
            assert_lossless_dual_oracle(
                &dir,
                &format!("rct_{rct:?}_{entropy:?}"),
                &rgb,
                37,
                29,
                PixelFormat::Rgb8,
                &jxl,
            )?;
        }
    }

    // Palette cases: 1-color solid, 2-color, 16-color, 256-color RGBA with alpha=0..255.
    for (label, w, h, format, ncolors) in [
        ("pal_1", 16, 16, PixelFormat::Rgb8, 1usize),
        ("pal_2", 24, 18, PixelFormat::Rgb8, 2),
        ("pal_16", 32, 32, PixelFormat::Rgb8, 16),
        ("pal_256_rgba", 32, 32, PixelFormat::Rgba8, 256),
    ] {
        let mut pixels = Vec::with_capacity(w * h * format.channels());
        for i in 0..w * h {
            let idx = i % ncolors;
            pixels.push(u8::try_from((idx * 37 + 13) % 256)?);
            pixels.push(u8::try_from((idx * 73 + 29) % 256)?);
            pixels.push(u8::try_from((idx * 19 + 7) % 256)?);
            if format.has_alpha() {
                pixels.push(u8::try_from((idx * 53) % 256)?);
            }
        }
        let opts = ModularOptions {
            use_palette: Some(true),
            entropy: EntropyMode::Ans,
            ..ModularOptions::default()
        };
        let jxl = encode_modular_with_options(&pixels, w, h, format, &cfg, opts)?;
        assert_lossless_dual_oracle(&dir, label, &pixels, w, h, format, &jxl)?;
    }

    // Squeeze (even single-group, odd single-group, and multi-group >256x256).
    for (label, w, h) in [
        ("sq_64x48", 64, 48),
        ("sq_65x49", 65, 49),
        ("sq_600x300", 600, 300),
    ] {
        let pixels = make_image(w, h, PixelFormat::Rgb8);
        let opts = ModularOptions {
            rct: RctChoice::YCoCgR,
            use_palette: Some(false),
            force_squeeze: true,
            entropy: EntropyMode::Ans,
            ..ModularOptions::default()
        };
        let jxl = encode_modular_with_options(&pixels, w, h, PixelFormat::Rgb8, &cfg, opts)?;
        assert_lossless_dual_oracle(&dir, label, &pixels, w, h, PixelFormat::Rgb8, &jxl)?;
    }

    // Exercise all 14 normative predictors explicitly (including Weighted & AverageAll).
    for pred in Predictor::ALL {
        let opts = ModularOptions {
            rct: RctChoice::YCoCgR,
            use_palette: Some(false),
            force_predictor: Some(pred),
            entropy: EntropyMode::Huffman,
            ..ModularOptions::default()
        };
        let jxl = encode_modular_with_options(&rgb, 37, 29, PixelFormat::Rgb8, &cfg, opts)?;
        assert_lossless_dual_oracle(
            &dir,
            &format!("pred_{pred:?}"),
            &rgb,
            37,
            29,
            PixelFormat::Rgb8,
            &jxl,
        )?;
    }
    Ok(())
}

#[test]
fn lossy_modular_quantizes_and_decodes_in_both_oracles() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("lossy")?;
    let (w, h) = (64, 48);
    let pixels = make_image(w, h, PixelFormat::Rgb8);
    let lossless = encode_modular(
        &pixels,
        w,
        h,
        PixelFormat::Rgb8,
        &EncodeConfig {
            lossless: true,
            speed: Speed::Medium,
            ..EncodeConfig::default()
        },
    )?;
    let lossy = encode_modular(
        &pixels,
        w,
        h,
        PixelFormat::Rgb8,
        &EncodeConfig {
            lossless: false,
            distance: 2.0,
            speed: Speed::Medium,
            ..EncodeConfig::default()
        },
    )?;
    assert!(
        lossy.len() < lossless.len(),
        "lossy ({}) should shrink below lossless ({})",
        lossy.len(),
        lossless.len()
    );
    let dec_in = decode_fc_jxl_dec(&lossy, w, h, PixelFormat::Rgb8)?;
    let p_in = psnr_db(&pixels, &dec_in);
    assert!(p_in > 30.0, "lossy fc-jxl-dec PSNR too low: {p_in:.2} dB");
    if let Some(dec_ext) = decode_djxl(&dir, "lossy_d2", &lossy, w, h, PixelFormat::Rgb8)? {
        assert_eq!(dec_ext, dec_in, "lossy djxl and fc-jxl-dec should match");
    }
    Ok(())
}

#[test]
fn budget_and_validation_errors_fire_before_allocating() {
    let pixels = vec![12u8; 16 * 16 * 3];
    let mut cfg = EncodeConfig {
        lossless: true,
        max_working_bytes: 100,
        ..EncodeConfig::default()
    };
    assert!(matches!(
        encode_modular(&pixels, 16, 16, PixelFormat::Rgb8, &cfg),
        Err(EncodeError::LimitExceeded(_))
    ));
    cfg.max_working_bytes = 1024 * 1024;
    cfg.max_output_bytes = 8;
    assert!(matches!(
        encode_modular(&pixels, 16, 16, PixelFormat::Rgb8, &cfg),
        Err(EncodeError::LimitExceeded(_))
    ));
}

#[test]
fn squeeze_257_boundary_matches_both_oracles() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("squeeze257")?;
    let pixels = make_image(257, 257, PixelFormat::Rgb8);
    let cfg = EncodeConfig {
        lossless: true,
        speed: Speed::Medium,
        ..EncodeConfig::default()
    };
    let opts = ModularOptions {
        rct: RctChoice::YCoCgR,
        force_squeeze: true,
        ..ModularOptions::default()
    };
    let jxl = encode_modular_with_options(&pixels, 257, 257, PixelFormat::Rgb8, &cfg, opts)?;
    assert_lossless_dual_oracle(
        &dir,
        "sq_257x257",
        &pixels,
        257,
        257,
        PixelFormat::Rgb8,
        &jxl,
    )?;
    Ok(())
}

#[test]
fn lossy_rgba_force_squeeze_keeps_alpha_exact() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("lossy_alpha")?;
    let (w, h) = (64, 48);
    let pixels = make_image(w, h, PixelFormat::Rgba8);
    let cfg = EncodeConfig {
        lossless: false,
        distance: 2.0,
        speed: Speed::Medium,
        ..EncodeConfig::default()
    };
    let opts = ModularOptions {
        force_squeeze: true,
        ..ModularOptions::default()
    };
    let jxl = encode_modular_with_options(&pixels, w, h, PixelFormat::Rgba8, &cfg, opts)?;
    let dec_in = decode_fc_jxl_dec(&jxl, w, h, PixelFormat::Rgba8)?;
    for i in (3..pixels.len()).step_by(4) {
        assert_eq!(dec_in[i], pixels[i], "alpha byte {i} must stay lossless");
    }
    if let Some(dec_ext) = decode_djxl(&dir, "lossy_rgba_sq", &jxl, w, h, PixelFormat::Rgba8)? {
        assert_eq!(dec_ext, dec_in, "lossy djxl and fc-jxl-dec should match");
    }
    Ok(())
}

#[test]
fn working_budget_boundary_is_exact() {
    // Charged peak: 32 bytes/sample + fixed overhead + per-context overhead
    // for at most 5x channels contexts (RGB: 15 contexts).
    let overhead = fc_jxl_enc::modular::WORKING_FIXED_OVERHEAD_BYTES
        + 15 * fc_jxl_enc::modular::WORKING_PER_CONTEXT_OVERHEAD_BYTES;
    let pixels = vec![12u8; 16 * 16 * 3];
    let charged = 768 * 32 + overhead;
    let mut cfg = EncodeConfig {
        lossless: true,
        max_working_bytes: charged - 1,
        ..EncodeConfig::default()
    };
    assert!(matches!(
        encode_modular(&pixels, 16, 16, PixelFormat::Rgb8, &cfg),
        Err(EncodeError::LimitExceeded(_))
    ));
    cfg.max_working_bytes = charged;
    assert!(encode_modular(&pixels, 16, 16, PixelFormat::Rgb8, &cfg).is_ok());
    // Below the mandatory working set (entropy tables alone exceed 96 bytes)
    // admission must fail before allocating.
    let tiny = vec![7u8, 8, 9];
    let tiny_cfg = EncodeConfig {
        lossless: true,
        speed: Speed::Medium,
        max_working_bytes: 96,
        ..EncodeConfig::default()
    };
    assert!(matches!(
        encode_modular(&tiny, 1, 1, PixelFormat::Rgb8, &tiny_cfg),
        Err(EncodeError::LimitExceeded(_))
    ));
    // At exactly the mandatory budget a tiny image encodes (optional palette
    // simply does not fit and falls back to plain coding).
    let exact_cfg = EncodeConfig {
        max_working_bytes: 3 * 32 + overhead,
        ..tiny_cfg
    };
    assert!(encode_modular(&tiny, 1, 1, PixelFormat::Rgb8, &exact_cfg).is_ok());
}
