# Mobile binary-size audit (exact, `x86_64-unknown-linux-gnu`)

All numbers below are **measured**, not estimated: each binary was built with the
exact command shown, then sized with `stat -c%s` and confirmed stripped with `file`
(every line ends in `stripped`). Builds were run **serially** — never concurrently —
on a single host to avoid optimiser/CPU contention skewing results.

## Host and toolchain

- Host triple: `x86_64-unknown-linux-gnu` (`rustc --print host-tuple`)
- `rustc 1.100.0 (0ef1bc386 2026-11-09)`, LLVM 23.1.5
- Binary: `crates/cli` → `target/release/fastconv` / `target/release-mobile/fastconv`
- `1 MiB = 1048576 bytes`; MiB values are `bytes / 1048576` rounded to 2 decimals.

Profiles (`Cargo.toml`):

| Profile | Settings |
| :-- | :-- |
| `release` | `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = true` |
| `release-mobile` | inherits `release`; `opt-level = "s"` globally, with all **25** hot-codec packages pinned back to `opt-level = 3` via `[profile.release-mobile.package.*]` overrides: image resize/YUV/JPEG/PNG/zlib/WebP (`fast_image_resize`, `yuv`, `zune-jpeg`, `jpeg-encoder`, `png`, `fdeflate`, `flate2`, `zlib-rs`, `zenwebp`), AV1/AVIF (`rav1d-safe`, `rav1e`), HEIC (`heifer`, `heifer-hevc-dec`, `heifer-hevc-enc`), H.264/H.265/VP9 (`rusty_h264`, `rusty_h264-decoder`, `rusty_h264-encoder`, `rusty_h265`, `rusty_vp9`), and audio Opus/AAC/MP3/FLAC/Vorbis/Symphonia (`opus-pure`, `rusty_aac`, `rusty_mp3`, `flacenc`, `vorbis-enc`, `symphonia`) |

Exact build commands (one at a time; `--no-default-features` means `core-only`):

```sh
cargo build --release -p fastconv-cli
cargo build --profile release-mobile -p fastconv-cli --no-default-features --features all-codecs
cargo build --profile release-mobile -p fastconv-cli --no-default-features --features mobile-99-jxl
cargo build --profile release-mobile -p fastconv-cli --no-default-features --features mobile-99
cargo build --profile release-mobile -p fastconv-cli --no-default-features --features mobile-99-hw
cargo build --profile release-mobile -p fastconv-cli --no-default-features
# per-format deltas: same command with --features mobile-99,<feature> (or the listed preset)
# per-codec deltas: same command with --features <base>,<feature> as named in Table 3
```

## Table 1 — Profile and composite preset comparison

| Build | Bytes | MiB | Δ vs `mobile-99` (release-mobile) | Δ % |
| :-- | --: | --: | --: | --: |
| `all-codecs` (`--profile release`) | 35,905,192 | 34.24 | — | — |
| `all-codecs` (`--profile release-mobile`) | 27,917,808 | 26.62 | +7,444,408 | +36.36% |
| `mobile-99-jxl` (`--profile release-mobile`) | 27,312,080 | 26.05 | +6,838,680 | +33.40% |
| `mobile-99` (`--profile release-mobile`) | 20,473,400 | 19.52 | — | — |
| `mobile-99-hw` (`--profile release-mobile`) | 14,947,392 | 14.25 | -5,526,008 | -26.99% |
| `core-only` (`--profile release-mobile`) | 8,326,096 | 7.94 | -12,147,304 | -59.33% |

`all-codecs (release-mobile) - mobile-99 (release-mobile)` = **+7,444,408 bytes**
(`+7.10 MiB`, `+36.36%`).

The sum of the individual Table 2 deltas is `+7,449,016 bytes`; it differs
from the combined delta because fat LTO can share code and metadata across codecs
in one binary: overlapping helpers (pixel conversion, ISOBMFF box writing,
Symphonia codec support) are paid for once, not once per feature. Removing an
individual feature also lets dead-code elimination drop only its unique code.

## Table 2 — Per-format desktop-drop delta (all `release-mobile`, base = `mobile-99`)

Each row is `size(mobile-99 + feature) - size(mobile-99)` with the same profile and LTO settings.

| Dropped format | Bytes | MiB | Base bytes | Δ bytes | Δ % |
| :-- | --: | --: | --: | --: | --: |
| img-ico | 20,526,416 | 19.58 | 20,473,400 | +53,016 | +0.26% |
| img-bmp | 20,514,048 | 19.56 | 20,473,400 | +40,648 | +0.20% |
| img-pnm | 20,501,560 | 19.55 | 20,473,400 | +28,160 | +0.14% |
| img-tiff | 20,740,504 | 19.78 | 20,473,400 | +267,104 | +1.30% |
| img-qoi | 20,487,224 | 19.54 | 20,473,400 | +13,824 | +0.07% |
| audio-aiff | 20,522,424 | 19.57 | 20,473,400 | +49,024 | +0.24% |
| audio-alac | 20,533,880 | 19.58 | 20,473,400 | +60,480 | +0.30% |
| container-avi | 20,510,936 | 19.56 | 20,473,400 | +37,536 | +0.18% |
| container-mpegts | 20,533,944 | 19.58 | 20,473,400 | +60,544 | +0.30% |
| img-jxl (`jxl` + `jxl-encoder` + `jixel`) | 27,312,080 | 26.05 | 20,473,400 | +6,838,680 | +33.40% |

## Table 3 — Per-codec heavy video / HEIC / AVIF breakdown (all `release-mobile`)

| Component | Bytes | MiB | Base bytes | Δ bytes | Δ % |
| :-- | --: | --: | --: | --: | --: |
| rav1e (`video-cpu-av1-enc`) on `mobile-99-hw` | 16,457,384 | 15.69 | 14,947,392 | +1,509,992 | +10.10% |
| `img-avif-enc` (`avif-serialize` + `rav1e`) on `mobile-99-hw` | 16,530,376 | 15.76 | 14,947,392 | +1,582,984 | +10.59% |
| heifer decoder (`img-heic-dec`) on `core-only` | 9,091,480 | 8.67 | 8,326,096 | +765,384 | +9.19% |
| heifer encoder (`heifer-hevc-enc`) on `core-only` | 9,459,072 | 9.02 | 9,091,480 | +367,592 | +4.04% |
| heifer total (`img-heic`) on `core-only` | 9,459,072 | 9.02 | 8,326,096 | +1,132,976 | +13.61% |
| `rusty_h264` (`video-cpu-h264`) on `mobile-99-hw` | 17,229,800 | 16.43 | 14,947,392 | +2,282,408 | +15.27% |
| `rusty_h265` (`video-cpu-h265`) on `mobile-99-hw` | 15,443,024 | 14.73 | 14,947,392 | +495,632 | +3.32% |
| `rusty_vp9` (`video-cpu-vp9`) on `mobile-99-hw` | 15,664,368 | 14.94 | 14,947,392 | +716,976 | +4.80% |
| `zenavif` + `rav1d-safe` (`img-avif-dec`) on `core-only` | 14,150,712 | 13.50 | 8,326,096 | +5,824,616 | +69.96% |

## Takeaway for Android packaging

- `release-mobile` alone cuts the full build from `35,905,192` to
  `27,917,808` bytes (`-22.25%`) with the same codec set.
- `core-only` is `8,326,096` bytes —
  `-70.18%` vs `all-codecs (release-mobile)` — and keeps
  PNG/JPEG/WebP/GIF, WAV/PCM/FLAC/MP3/AAC/M4A/Opus/Vorbis and MP4/MOV/MKV/WebM remux.
- `mobile-99` adds the heavy native codecs back for `20,473,400` bytes
  (`19.52 MiB`); `mobile-99-hw` (decode-only) is `14,947,392`
  bytes (`14.25 MiB`), saving
  `5,526,008` bytes by dropping CPU encoders.
- The single largest optional format is `img-jxl` at **+6,838,680 B (+6.52 MiB,
  +33.40%)**; it dominates the per-format costs in Table 2.
- The remaining nine desktop-only formats (`ico`, `bmp`, `pnm`, `tiff`, `qoi`,
  `aiff`, `alac`, `avi`, `mpegts`) together add only **+610,336 B (+0.58 MiB)** —
  comparatively small next to `img-jxl` and the heavy native codecs (`rav1e`/
  AVIF, `heifer`/HEIC, pure-Rust H.264/H.265/VP9) in Table 3.

## Reproducibility

All measurements were taken with `stat -c%s target/[release|release-mobile]/fastconv`
immediately after each build and `file <binary>` confirming `stripped`. No preset
cheating: every profile keeps `strip = true`, fat LTO and one codegen unit, and the
mobile profile only reduces global `opt-level` while pinning codec hot paths to `3`.
