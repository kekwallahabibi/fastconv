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
| `release-mobile` | inherits `release`; `opt-level = "s"` globally, with all **35** hot-codec packages pinned back to `opt-level = 3` via `[profile.release-mobile.package.*]` overrides: images (resize/YUV/JPEG/PNG/WebP/TIFF/GIF) `fc-resize`, `fc-yuv`, `fc-jpeg-dec`, `fc-jpeg-enc`, `fc-png`, `fc-avif-parse`, `fdeflate`, `flate2`, `zlib-rs`, `fc-webp`, `fc-tiff`, `fc-gif`; AV1/AVIF/JPEG XL `rav1d-safe`, `rav1e`, `jxl`, `jxl-encoder`, `jixel`; HEIC `heifer`, `heifer-hevc-dec`, `heifer-hevc-enc`; H.264/H.265/VP9 `rusty_h264`, `rusty_h264-decoder`, `rusty_h264-encoder`, `rusty_h265`, `fc-vp9`; audio `opus-pure`, `fc-aac`, `fc-mp3`, `fc-flac`, `fc-vorbis`, `symphonia`, `fc-resample`; codec helpers `fc-alac`, `fc-lzw`, `fc-deflate` |

> The size tables below were measured with `vorbis-enc 0.1.1`. The in-tree
> `fc-vorbis` replacement keeps the same `release-mobile` profile override, but
> these sizes have not been re-measured with it.
>
> The size tables were also measured with `zenwebp 0.4.6`. The in-tree
> `fc-webp` replacement keeps the same `release-mobile` profile override, but
> these sizes have not been re-measured with it.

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
| `rusty_vp9` (historical, `video-cpu-vp9`) on `mobile-99-hw` | 15,664,368 | 14.94 | 14,947,392 | +716,976 | +4.80% |
| `zenavif` + `rav1d-safe` (`img-avif-dec`) on `core-only` | 14,150,712 | 13.50 | 8,326,096 | +5,824,616 | +69.96% |

The `rusty_vp9` rows above and below are historical measurements of the
replaced crate; the in-tree `fc-vp9` size has not been measured yet.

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

## FFI shared library (`libfastconv_ffi.so`, UniFFI `cdylib`)

Build and Kotlin-binding instructions for the FFI library live in
[`android-ffi.md`](android-ffi.md).

Measured on the same host/toolchain under the same `release-mobile` profile, on
`crates/ffi/target/release-mobile/libfastconv_ffi.so` (`crate-type = ["cdylib", "rlib"]`).
Every row was sized with `stat -c%s` and confirmed stripped with `file -b`; every
`file -b` output ends in `stripped`. All 23 builds ran **serially**, one command at
a time, never in the background and never concurrently. `--no-default-features`
means `core-only`; `1 MiB = 1048576 bytes`, MiB values rounded to 2 decimals.

Exact build commands — Table FFI-1 (composite presets):

```sh
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile --no-default-features --features all-codecs
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile --no-default-features --features mobile-99-jxl
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile --no-default-features --features mobile-99
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile --no-default-features --features mobile-99-hw
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile --no-default-features --features mobile-99-hw,mediacodec
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile --no-default-features
```

Table FFI-2 uses the same command with `--features mobile-99,<feature>` (and
`--features mobile-99-jxl` for `img-jxl`); Table FFI-3 uses `--features <base>,<feature>`

### Table FFI-1 — Composite presets

Δ vs `mobile-99` is `size(preset) - 23,159,512` bytes. Δ vs `fastconv` CLI compares
each preset to the matching CLI row of Table 1; for `mobile-99-hw,mediacodec` the
CLI reference is the CLI `mobile-99-hw` build (the CLI has no mediacodec feature).

| Build | Bytes | MiB | Δ vs `mobile-99` bytes | Δ % | Δ vs `fastconv` CLI bytes | Δ % |
| :-- | --: | --: | --: | --: | --: | --: |
| `all-codecs` | 32,167,064 | 30.68 | +9,007,552 | +38.89% | +4,249,256 | +15.22% |
| `mobile-99-jxl` | 31,391,448 | 29.94 | +8,231,936 | +35.54% | +4,079,368 | +14.94% |
| `mobile-99` | 23,159,512 | 22.09 | — | — | +2,686,112 | +13.12% |
| `mobile-99-hw` | 17,828,584 | 17.00 | -5,330,928 | -23.02% | +2,881,192 | +19.28% |
| `mobile-99-hw,mediacodec` | 17,828,472 | 17.00 | -5,331,040 | -23.02% | +2,881,080 | +19.27% |
| `core-only` | 10,016,688 | 9.55 | -13,142,824 | -56.75% | +1,690,592 | +20.30% |

`all-codecs - mobile-99` = **+9,007,552 B (+8.59 MiB, +38.89%)**. The sum of the
Table FFI-2 deltas is `+9,016,696 B`; fat LTO shares overlapping helpers across
codecs, so the combined binary is slightly smaller than the sum of isolated
additions. `mobile-99-hw,mediacodec` is only 112 B below `mobile-99-hw` on this
host: `mediacodec` is an Android-NDK-only, dynamically loaded backend and its
non-Android stub contributes no meaningful code here.

### Table FFI-2 — Per-format desktop-drop delta (all `release-mobile`, base = `mobile-99`)

Each row is `size(mobile-99 + feature) - size(mobile-99)`; `img-jxl` uses
`size(mobile-99-jxl)` as in the CLI Table 2.

| Dropped format | Bytes | MiB | Base bytes | Δ bytes | Δ % |
| :-- | --: | --: | --: | --: | --: |
| img-ico | 23,234,040 | 22.16 | 23,159,512 | +74,528 | +0.32% |
| img-bmp | 23,209,896 | 22.13 | 23,159,512 | +50,384 | +0.22% |
| img-pnm | 23,193,640 | 22.12 | 23,159,512 | +34,128 | +0.15% |
| img-tiff | 23,537,392 | 22.45 | 23,159,512 | +377,880 | +1.63% |
| img-qoi | 23,175,320 | 22.10 | 23,159,512 | +15,808 | +0.07% |
| audio-aiff | 23,209,816 | 22.13 | 23,159,512 | +50,304 | +0.22% |
| audio-alac | 23,225,912 | 22.15 | 23,159,512 | +66,400 | +0.29% |
| container-avi | 23,203,752 | 22.13 | 23,159,512 | +44,240 | +0.19% |
| container-mpegts | 23,230,600 | 22.15 | 23,159,512 | +71,088 | +0.31% |
| img-jxl (`jxl` + `jxl-encoder` + `jixel`) | 31,391,448 | 29.94 | 23,159,512 | +8,231,936 | +35.54% |

### Table FFI-3 — Per-codec heavy video / HEIC / AVIF breakdown (all `release-mobile`)

Layout matches the CLI Table 3: the heifer encoder row uses the decoder build as
its base, since `img-heic` = decoder + encoder and no encoder-only FFI build was
requested.

| Component | Bytes | MiB | Base bytes | Δ bytes | Δ % |
| :-- | --: | --: | --: | --: | --: |
| rav1e (`video-cpu-av1-enc`) on `mobile-99-hw` | 19,541,840 | 18.64 | 17,828,584 | +1,713,256 | +9.61% |
| `img-avif-enc` (`avif-serialize` + `rav1e`) on `mobile-99-hw` | 19,627,168 | 18.72 | 17,828,584 | +1,798,584 | +10.09% |
| heifer decoder (`img-heic-dec`) on `core-only` | 10,963,240 | 10.46 | 10,016,688 | +946,552 | +9.45% |
| heifer encoder (`img-heic` − `img-heic-dec`) on `core-only` | 11,374,192 | 10.85 | 10,963,240 | +410,952 | +3.75% |
| heifer total (`img-heic`) on `core-only` | 11,374,192 | 10.85 | 10,016,688 | +1,357,504 | +13.55% |
| `rusty_h264` (`video-cpu-h264`) on `mobile-99-hw` | 19,667,640 | 18.76 | 17,828,584 | +1,839,056 | +10.32% |
| `rusty_h265` (`video-cpu-h265`) on `mobile-99-hw` | 18,385,712 | 17.53 | 17,828,584 | +557,128 | +3.12% |
| `rusty_vp9` (historical, `video-cpu-vp9`) on `mobile-99-hw` | 18,581,928 | 17.72 | 17,828,584 | +753,344 | +4.23% |
| `zenavif` + `rav1d-safe` (`img-avif-dec`) on `core-only` | 16,855,552 | 16.07 | 10,016,688 | +6,838,864 | +68.27% |

### Phase 4 Android packaging takeaway

- The UniFFI `cdylib` adds a consistent PIC + scaffolding overhead over the
  `release-mobile` CLI binary at every preset: `all-codecs` is
  `32,167,064 B (30.68 MiB)` vs `27,917,808 B` (`+4,249,256 B, +15.22%`);
  `mobile-99` is `23,159,512 B (22.09 MiB)` vs `20,473,400 B` (`+2,686,112 B,
  +13.12%`); `core-only` is `10,016,688 B (9.55 MiB)` vs `8,326,096 B`
  (`+1,690,592 B, +20.30%`).
- `mobile-99-hw` is `17,828,584 B (17.00 MiB)`, `5,330,928 B (-23.02%)` below
  `mobile-99`: dropping CPU video encoders remains the largest safe APK saving.
- Enabling `mediacodec` on top of `mobile-99-hw` shifts size by only `-112 B` on
  this host (within ELF alignment noise — the Android build loads
  `libmediandk.so`/`libandroid.so` dynamically); it is an opt-in, and
  HEIF/container writing is not wired yet, so the path fails explicitly instead
  of falling back to CPU.
- `img-jxl` is again the biggest single optional format (`+8,231,936 B, +35.54%`);
  the nine smaller desktop-only formats together add just `+784,760 B (+0.75 MiB)`.
- Heavy video codecs dominate the remaining budget: H.264 `+1,839,056 B`, AVIF
  encoding `+1,798,584 B`, AV1 `+1,713,256 B`, VP9 `+753,344 B`, H.265 `+557,128 B`
  on `mobile-99-hw`. Ship decode-only `mobile-99-hw` by default and add encoders
  only in a full-feature APK.

## Android ABI and APK sizes (measured 2026-12-15, `botop2-MD`)

Measured on the Android cross-compile path, not the host CLI: NDK
`28.2.13676358`, API level 26, `release-mobile` profile, `rustc 1.100.1`,
Gradle 8.11.1 and JDK 21. Builds ran **serially** (`CARGO_BUILD_JOBS=2`,
`--no-daemon`, `-Dorg.gradle.workers.max=2`, `-Dorg.gradle.jvmargs="-Xmx1536m"`).
Every `.so` was sized with `stat -c%s` and every `file` output ends in
`stripped`. `1 MiB = 1048576 bytes`, MiB rounded to 2 decimals.

Exact profile selection (`apps/android/scripts/build-native.sh`):

```sh
# Default (and --full alias): all-codecs,mediacodec
bash apps/android/scripts/build-native.sh --abi all
# Slim: mobile-99-hw,mediacodec
bash apps/android/scripts/build-native.sh --abi all --slim
```

### Table ABI-1 — `libfastconv_ffi.so` per Android ABI

| ABI | `--slim` bytes | MiB | Default bytes | MiB | Δ default − slim bytes | Δ MiB | `file` |
| :-- | --: | --: | --: | --: | --: | --: | :-- |
| `arm64-v8a` | 15,545,304 | 14.83 | 27,832,760 | 26.54 | +12,287,456 | +11.72 | `ELF 64-bit ... ARM aarch64 ... stripped` |
| `x86_64` | 21,221,696 | 20.24 | 37,531,352 | 35.79 | +16,309,656 | +15.55 | `ELF 64-bit ... x86-64 ... stripped` |

### Table ABI-2 — APK size (one ABI packaged per APK)

| APK | `--slim` bytes | MiB | Default bytes | MiB | Δ default − slim bytes | Δ MiB |
| :-- | --: | --: | --: | --: | --: | --: |
| `arm64-v8a` release (unsigned) | 18,129,528 | 17.29 | 30,417,528 | 29.01 | +12,288,000 | +11.72 |
| `x86_64` debug | 34,490,296 | 32.89 | 72,038,063 | 68.70 | +37,547,767 | +35.81 |

The slim refers to `mobile-99-hw,mediacodec` (hardware decode/encode only where
the device provides it, no CPU video encoders, no JXL/AVIF/HEIC encoders); the
default is full desktop format parity (`all-codecs,mediacodec`). The release APK
has no signing config and is written as `app-release-unsigned.apk`. The debug
APK is unminified, which is why its absolute size is roughly twice the release
APK; the debug artifacts above are `/tmp/fastconv-e2e-slim-x86_64.apk` and
`/tmp/fastconv-e2e-full-x86_64.apk` for the emulator end-to-end runs.
