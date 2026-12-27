//! External-oracle smoke test for `fc-jxl-enc` PR 1 core modules.
//!
//! Assembles valid single-group Modular RGB8 JXL codestreams directly from
//! `headers`, `frame_header`, `toc`, and `entropy` (both canonical Huffman and
//! rANS paths), then validates them against libjxl (`jxlinfo` and `djxl`).

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};

use fc_jxl_enc::api::{DEFAULT_MAX_OUTPUT_BYTES, PixelFormat};
use fc_jxl_enc::bit_writer::{BitWriter, pack_signed};
use fc_jxl_enc::entropy::{
    HybridUintConfig, PreparedAns, PreparedHuffman, Token, encode_tokens_ans, encode_tokens_huffman,
};
use fc_jxl_enc::frame_header::FrameHeader;
use fc_jxl_enc::headers::{ImageMetadata, SizeHeader, write_file_header};
use fc_jxl_enc::toc::write_toc;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    use std::io::Write;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(bytes)?;
    Ok(())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fc-jxl-enc-core-{tag}-{}-{id}", process::id()));
        // Exclusive creation with owner-only mode so djxl/jxlinfo output files
        // inside cannot be pre-planted via symlinks by another local user.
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

fn build_minimal_modular_jxl(
    width: usize,
    height: usize,
    rgb: &[u8],
    use_ans: bool,
) -> Result<Vec<u8>, Box<dyn Error>> {
    assert_eq!(rgb.len(), width * height * PixelFormat::Rgb8.channels());
    let mut bw = BitWriter::new(DEFAULT_MAX_OUTPUT_BYTES);
    let size = SizeHeader {
        width: u32::try_from(width)?,
        height: u32::try_from(height)?,
    };
    let meta = ImageMetadata::still(false, false, false);
    write_file_header(size, &meta, &mut bw)?;

    let fh = FrameHeader::modular_still();
    fh.write(&meta, &mut bw)?;

    // Build single frame section: LF global prefix + global modular header + residuals.
    let mut sec = BitWriter::new(DEFAULT_MAX_OUTPUT_BYTES);
    // lf_quant_factors: all_default = true
    sec.write_bool(true);
    // has_global_tree = true
    sec.write_bool(true);

    // Single-leaf MA tree: predictor = Left (1), offset = 0, mul = 1.
    let tree_tokens = [
        Token {
            context: 1,
            value: 0,
        }, // leaf
        Token {
            context: 2,
            value: 1,
        }, // predictor Left
        Token {
            context: 3,
            value: 0,
        }, // offset 0
        Token {
            context: 4,
            value: 0,
        }, // mul_log 0
        Token {
            context: 5,
            value: 0,
        }, // mul_bits 0
    ];
    let uint_cfg = HybridUintConfig::default();
    let tree_ctx_map = [0u8; 6];
    if use_ans {
        encode_tokens_ans(&tree_tokens, 6, &tree_ctx_map, &[uint_cfg], &mut sec)?;
    } else {
        encode_tokens_huffman(&tree_tokens, 6, &tree_ctx_map, &[uint_cfg], &mut sec)?;
    }

    // Modular channel samples coded channel-by-channel (R, G, B), Left predictor.
    let mut tokens = Vec::with_capacity(width * height * 3);
    for c in 0..3 {
        for y in 0..height {
            for x in 0..width {
                let sample = i32::from(rgb[(y * width + x) * 3 + c]);
                let pred = if x > 0 {
                    i32::from(rgb[(y * width + (x - 1)) * 3 + c])
                } else if y > 0 {
                    i32::from(rgb[((y - 1) * width) * 3 + c])
                } else {
                    0
                };
                tokens.push(Token {
                    context: 0,
                    value: pack_signed(sample - pred),
                });
            }
        }
    }

    // Tree residual histogram header sits inside global_tree, BEFORE GroupHeader.
    if use_ans {
        let prepared = PreparedAns::write_header(&tokens, 1, &[0], &[uint_cfg], &mut sec)?;
        // Global modular group header: use_global_tree=true, wp default=true, num_transforms=0.
        sec.write_bool(true);
        sec.write_bool(true);
        sec.write_bits(0, 2);
        prepared.write_tokens(&tokens, &mut sec)?;
    } else {
        let prepared = PreparedHuffman::write_header(&tokens, 1, &[0], &[uint_cfg], &mut sec)?;
        sec.write_bool(true);
        sec.write_bool(true);
        sec.write_bits(0, 2);
        prepared.write_tokens(&tokens, &mut sec)?;
    }

    let section_bytes = sec.into_bytes()?;
    write_toc(&mut bw, &[section_bytes.len()])?;
    bw.append_aligned_bytes(&section_bytes);
    Ok(bw.into_bytes()?)
}

fn parse_ppm_p6(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), Box<dyn Error>> {
    let mut pos = 0usize;
    let mut header_tokens: Vec<String> = Vec::new();
    while header_tokens.len() < 4 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        header_tokens.push(String::from_utf8(bytes[start..pos].to_vec())?);
    }
    assert_eq!(header_tokens[0], "P6");
    let width: usize = header_tokens[1].parse()?;
    let height: usize = header_tokens[2].parse()?;
    let maxval: usize = header_tokens[3].parse()?;
    assert_eq!(maxval, 255);
    pos += 1; // single whitespace separator after maxval
    let expected = width * height * 3;
    let pixels = bytes[pos..].to_vec();
    assert_eq!(pixels.len(), expected);
    Ok((width, height, pixels))
}

#[test]
fn minimal_modular_huffman_and_ans_match_djxl_bit_exactly() -> Result<(), Box<dyn Error>> {
    if Command::new("djxl").arg("--version").output().is_err() {
        return Ok(());
    }
    let dir = TempDir::new("oracle")?;
    let width = 16usize;
    let height = 16usize;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            rgb.push(u8::try_from((x * 16 + y * 3) % 256)?);
            rgb.push(u8::try_from((y * 15 + 17) % 256)?);
            rgb.push(u8::try_from(((x * 7) ^ ((y * 13) + 41)) % 256)?);
        }
    }

    for (label, use_ans) in [("huffman", false), ("ans", true)] {
        let jxl = build_minimal_modular_jxl(width, height, &rgb, use_ans)?;
        let jxl_path = dir.path().join(format!("{label}.jxl"));
        let ppm_path = dir.path().join(format!("{label}.ppm"));
        write_new(&jxl_path, &jxl)?;

        let info = Command::new("jxlinfo").arg(&jxl_path).output()?;
        assert!(
            info.status.success(),
            "jxlinfo failed for {label}: {}",
            String::from_utf8_lossy(&info.stderr)
        );

        let dec = Command::new("djxl")
            .arg(&jxl_path)
            .arg(&ppm_path)
            .output()?;
        assert!(
            dec.status.success(),
            "djxl failed for {label}: {}",
            String::from_utf8_lossy(&dec.stderr)
        );

        let (dw, dh, decoded) = parse_ppm_p6(&fs::read(&ppm_path)?)?;
        assert_eq!((dw, dh), (width, height), "{label} dimensions mismatch");
        assert_eq!(
            decoded, rgb,
            "{label} pixels did not roundtrip bit-exactly via djxl"
        );
    }

    // Sparse-alphabet Huffman case: residuals jump between tiny diffs and
    // +-255, leaving >=13 unused token symbols between active ones in the
    // complex Huffman length table (exercises the code-17 zero-run path).
    {
        let (sw, sh) = (32usize, 8usize);
        let row: [u8; 32] = [
            0, 0, 1, 0, 2, 0, 255, 0, 1, 0, 2, 0, 128, 0, 255, 0, 0, 1, 0, 2, 0, 255, 0, 1, 0, 2,
            0, 128, 0, 255, 0, 0,
        ];
        let mut srgb = Vec::with_capacity(sw * sh * 3);
        for _ in 0..sh {
            for &v in &row {
                srgb.extend_from_slice(&[v, v, v]);
            }
        }
        let jxl = build_minimal_modular_jxl(sw, sh, &srgb, false)?;
        let jxl_path = dir.path().join("sparse_huffman.jxl");
        let ppm_path = dir.path().join("sparse_huffman.ppm");
        write_new(&jxl_path, &jxl)?;
        let dec = Command::new("djxl")
            .arg(&jxl_path)
            .arg(&ppm_path)
            .output()?;
        assert!(
            dec.status.success(),
            "djxl failed for sparse_huffman: {}",
            String::from_utf8_lossy(&dec.stderr)
        );
        let (dw, dh, decoded) = parse_ppm_p6(&fs::read(&ppm_path)?)?;
        assert_eq!((dw, dh), (sw, sh), "sparse_huffman dimensions mismatch");
        assert_eq!(
            decoded, srgb,
            "sparse_huffman pixels did not roundtrip bit-exactly via djxl"
        );
    }

    Ok(())
}

#[test]
fn non_default_headers_parse_in_jxlinfo() -> Result<(), Box<dyn Error>> {
    if Command::new("jxlinfo").arg("--version").output().is_err() {
        return Ok(());
    }
    let dir = TempDir::new("headers")?;
    for (name, width, height, gray, alpha) in [
        ("rgb_large", 321usize, 137usize, false, false),
        ("gray_small", 32usize, 24usize, true, false),
        ("rgba_odd", 17usize, 9usize, false, true),
    ] {
        let mut bw = BitWriter::new(DEFAULT_MAX_OUTPUT_BYTES);
        let size = SizeHeader {
            width: u32::try_from(width)?,
            height: u32::try_from(height)?,
        };
        let meta = ImageMetadata::still(gray, alpha, false);
        write_file_header(size, &meta, &mut bw)?;
        let jxl_path = dir.path().join(format!("{name}.jxl"));
        write_new(&jxl_path, &bw.into_bytes()?)?;
        let info = Command::new("jxlinfo").arg(&jxl_path).output()?;
        let stdout = String::from_utf8_lossy(&info.stdout);
        assert!(
            stdout.contains(&format!("{width}x{height}")),
            "jxlinfo missing {width}x{height} for {name}: stdout={stdout} stderr={}",
            String::from_utf8_lossy(&info.stderr)
        );
    }
    Ok(())
}
