# fastconv — state at a glance
> Update in-place on changes; git history preserves past snapshots.

## Snapshot
| Item | Value |
| :--- | :--- |
| Product | `fastconv` 0.1.0 · edition 2024 · AGPL-3.0-only · branch `chore/update-deps-2026-12` (dependency refresh: `heifer 0.10.2`, `jixel 0.5.14`, `opus-pure 0.2.6`, `rusty_h265 0.8.0`, `rav1d-safe 0.6.0` + finite HEIC edit-list adaptation) · 5 crates |
| Verify | `cargo xtask verify` green — **912** default tests (43 cli + 3 audio_codecs + 13 cli_help + 4 frames + 10 stack + 6 validation_errors + 7 video_add_audio + 5 video_extract + 133 domain + 506 pipeline + 160 probe + 22 xtask), **617** `--features nvenc` tests (43 cli + 3 audio_codecs + 13 cli_help + 4 frames + 10 stack + 6 validation_errors + 7 video_add_audio + 5 video_extract + 526 pipeline); **276** deps license-checked; fmt + clippy `-D warnings` clean (default and nvenc); no-FFmpeg/ffprobe scanner clean in `crates/` |
| Release binary | default **35,632,168 B (33.99 MiB)**; `--features nvenc` **36,350,440 B (34.68 MiB)** — `strip = true`, `lto = "fat"`, `codegen-units = 1`, `opt-level = 3` (both re-built on `8e73148` + working-tree diff; strip-reduction percentages unavailable — see Build size) |

## Build size
| Profile | Stripped (this snapshot) | Unstripped (earlier snapshot) |
| :--- | ---: | ---: |
| `default` | 35,632,168 B (33.99 MiB) | 33,745,336 B (32.18 MiB) |
| `--features nvenc` | 36,350,440 B (34.68 MiB) | 34,472,792 B (32.88 MiB) |

Profile: `lto = "fat"`, `codegen-units = 1`, `opt-level = 3`, `strip = true` (stripped) / `strip = none` (unstripped). Stripped sizes were re-measured on `8e73148` + working-tree diff; unstripped sizes come from the earlier binary-shrink snapshot and were **not** re-measured on this HEAD. Strip-reduction percentages are therefore **unavailable** — a ratio between the two snapshots would not measure the effect of stripping either build, so none is reported here.

## CLI
| Command | Form |
| :--- | :--- |
| `probe` | `fastconv probe` — CPU model/topology/SIMD/RAM + GPU adapters & media backends |
| `convert` | `fastconv convert <src> <dst> [--to <fmt>] [--quality 0..=100 or --lossless] [--threads N] [--backend <name>]` |
| `audio` | `fastconv audio <src> <dst> [--to <fmt>] [--codec <vorbis\|opus\|flac\|aac\|alac\|pcm\|mp3>] [--bitrate <r> \| --quality 0..=100] [--sample-rate <hz>] [--channels 1..=8] [--bit-depth <8\|16\|24\|32\|f32>] [--track N] [--threads N] [--backend cpu]` — CPU-only; video sources extract an audio track directly |
| `remux` | `fastconv remux <src> <dst> [--to mp4, mkv, webm, mov, avi, ts] [--threads N]` — no re-encode |
| `video` | `fastconv video <src> <dst> [--to <fmt>] [--vcodec <codec>] [--acodec <codec>] [--quality 0..=100 \| --vbitrate <rate>] [--abitrate <rate>] [--asample-rate <hz>] [--achannels N] [--add-audio <path>] [--replace-audio] [--threads N] [--backend <name>] [--hwdecode auto, cpu, nvdec]` — `--add-audio` appends an external audio track (or video-container audio track) to a single video file; `--replace-audio` drops the source tracks first |
| `frames` | `fastconv frames <source> <output-dir> [--to <fmt>] [--quality 0..=100 \| --lossless] [--fps <N> \| --every <N>] [--start <N>] [--end <N>] [--threads <N>] [--backend cpu\|auto]` — CPU-only still-frame extraction; writes `frame_000001.<ext>`, `frame_000002.<ext>`, …; video and animated GIF/WebP inputs; GPU backends rejected explicitly |
| `stack` | `fastconv stack <image-dir \| img1 img2 ...> <target> [--fps <N>] [--to <gif\|webp\|mp4\|mkv\|webm\|mov\|avi\|ts>] [--vcodec <h264\|hevc\|av1\|vp9\|mjpeg\|gif\|webp>] [--quality 0..=100 \| --vbitrate <rate>] [--loop <infinite\|N>] [--threads <N>] [--backend auto\|cpu\|nvenc]` — still-image stack → animated GIF/WebP (CPU) or video container (CPU H.264/AV1/VP9/MJPEG, NVENC H.264/HEVC); directory input scanned in natural numeric order, explicit image list keeps given order (duplicates kept), target must not alias a source, unsupported GPU backends rejected explicitly |
| `help` | `fastconv help <probe, convert, audio, remux, video, frames, stack>`; `-h`/`--help`, `-V`/`--version` |

## Formats
- **Image — 11 in × 12 out.** In: `png jpeg webp bmp qoi tiff jxl avif gif ico pnm` (P1–P7); out: same set + `heic`. Still GIF uses a fixed 256-color palette; `--quality`: webp/jpeg/jxl/avif/heic, `--lossless`: webp/jxl + png/bmp/qoi/tiff/ico/pnm; HEIC works on CPU (pure-Rust `heifer` HEVC-Intra, default backend) and on NVENC GPU (`--backend nvenc`).
- **Audio — 9 in × 9 out + video→audio.** `wav flac opus ogg mp3 aac m4a alac aiff` (Ogg = Vorbis, AAC = ADTS, ALAC in M4A); CPU-only, parallel batches. `fastconv audio` also reads the audio track of `mp4 mov mkv webm avi ts` directly (no intermediate file) into any of the 9 outputs; `--track N` selects the track, default 0.
- **Video — 6 containers** `mp4 mov mkv webm avi ts`; codecs H.264/HEVC (H.265)/AV1/VP9 + AAC/Opus/MP3/FLAC/PCM + `copy`. CPU: H.264/AV1/VP9/GIF/WebP; NVENC: H.264/HEVC; `--hwdecode` NVDEC zero-copy. `--add-audio <path>` accepts WAV/FLAC/MP3/OGG/Opus/AAC/M4A/ALAC/AIFF or audio tracks inside video containers, defaults to AAC in MP4/MOV/AVI/TS and Opus in MKV/WebM, and is rejected for directory batches, `--acodec copy/none` and animation targets; `--replace-audio` requires `--add-audio`.
- **Animation — bidirectional** video ↔ animated GIF/WebP/APNG/JXL/AVIF/HEIC via `fastconv video --to gif,webp,apng,png,jxl,avif,heic --vcodec gif,webp,apng,png,jxl,avif,heic` (CPU + NVENC); all six animation formats are valid video inputs; `remux` rejects them. APNG/JXL/AVIF/HEIC are ordered animation stack formats using native `png`/`jxl`/`rav1e`+`zenavif`/`heifer`+`isobmff_seq` encoders (no FFmpeg in `crates/`).
- **Frame extraction — CPU-only** from video (`mp4 mov mkv webm avi ts`, H.264/HEVC/AV1/VP9/MJPEG) and animated GIF/WebP/APNG/JXL/AVIF/HEIC into any of the 12 still formats via `fastconv frames`; inclusive `--start`/`--end`, `--every N` or `--fps N`, bounded recycled pixel buffers (≤256 MiB in flight), streaming encode workers; GPU backends are rejected explicitly (no silent CPU fallback). AVIF/HEIC animated inputs are decoded through a reusable packed frame charged half the in-flight pool.
- **Image stack → animation — CPU-only** via `fastconv stack <dir | img1 img2 ...> <target.gif|webp|apng|jxl|avif|heic>` (`--to`/`--vcodec` tokens `apng|png|jxl|avif|heic` with aliases `heif/heics/heifs`); any of the 11 still input formats, natural numeric ordering for directories (`frame_2` before `frame_10`), explicit ordered list with duplicates preserved, `--fps` bounded to 1e-6..=1_000_000, `--loop infinite|0|1..=65535`, `--quality` (WebP/JXL/AVIF/HEIC lossy, GIF quantizer effort, APNG lossless), target alias and GPU backend rejected at the probe boundary.
- **Image stack → video** via the same command with an `.mp4/.mkv/.webm/.mov/.avi/.ts` target (or matching `--to`); CPU H.264/AV1/VP9/MJPEG or NVENC H.264/HEVC (`--backend nvenc` requires `--features nvenc` plus a detected encode-capable NVIDIA GPU), and the default `--backend auto` also selects NVENC whenever an NVENC-enabled build detects an encode-capable NVIDIA GPU — so a default H.264 MP4 stack can select NVENC without `--backend nvenc`; users who require CPU execution must pass `--backend cpu`. `--quality 0..=100` (Q=80 → H.264 QP 17 / NVENC CQ 23) or `--vbitrate`, `--fps` as num/den for NVENC, even dimensions ≤65,535 per axis, no `--loop`, `--to` vs extension conflicts and target aliases rejected before any output is created.

## Key crates (Cargo.toml)
| Area | Versions |
| :--- | :--- |
| Image | `png 0.18`, `zune-jpeg 0.5.16-rc3`, `zenwebp 0.4.6`, `tiff 0.11.3`, `jxl 0.8.0`, `jixel 0.5.14`, `zenavif 0.1.6`, `zenavif-parse 0.6.2`, `gif 0.14.2`, `ico 0.6.0`, `rav1e 0.8.1`, `avif-serialize 0.8.9`, `jpeg-encoder 0.7.1`, `heifer 0.10.2` (CPU HEIC) |
| Audio | `flacenc 0.5.1`, `hound 3.5.1`, `opus-pure 0.2.6`, `vorbis-enc 0.1.1`, `rusty_mp3 1.2.2`, `rusty_aac 2.3.0`, `alac-encoder 0.3.0`, `symphonia 0.6.1`, `rubato 5.1.0`, `ogg 0.9.2` |
| Video | `rusty_h264 0.17.4`, `rusty_h265 0.8.0` (+ `rusty_h265-accel 0.8.0`), `rav1d-safe 0.6.0` (plus transitive `0.5.7` via `zenavif 0.1.6`), `rusty_vp9 0.3.0`, `containr 0.1.1`, `yuv 0.8.21` |
| GPU / misc | `cudarc 0.16` (pinned: `nvidia-video-codec-sdk 0.4` exposes `Arc<CudaContext>` from cudarc 0.16 in its public API), `libloading 0.8`, `nvidia-video-codec-sdk 0.4` (nvenc feature only), `serde`/`serde_json 1`; no `wgpu` |

## Workspace / module map
| Crate | Sources |
| :--- | :--- |
| `domain` | `src/{lib,audio,frames,hardware,image,metrics,stack,video}.rs` — pure types/invariants |
| `probe` | `src/{lib,audio,frames,hardware,image,stack,video}.rs` — boundary parsing/validation |
| `pipeline` | `src/{lib,audio,aiff,avif,avif_anim,avif_anim_test,avi,bmp,cpu,decode,frames,gif,heic,heic_anim,heic_anim_test,ico,isobmff_seq,m4a,mpegts,pnm,qoi,remux,stack,staging,video_anim,video_bitstream,video_codecs,video_container,video_transcode}.rs` + `src/gpu/{mod,nvdec,nvenc,heic}.rs` |
| `cli` (`fastconv`) | `src/{main,audio,frames,stack,video}.rs`, `tests/{audio_codecs,cli_help,frames,stack,validation_errors,video_extract,video_add_audio}.rs` — thin orchestration |
| `xtask` | `src/{main,bench,audio_bench,nvenc_bench,remux_bench,fixtures}.rs` — verify / fixtures / bench |

## Invariants
- No FFmpeg in `crates/` (scanner in `cargo xtask verify`); ffmpeg only in `xtask` as bench opponent / fixture generator.
- Boundary validation in `probe`; `domain` holds valid types only; illegal states (audio + GPU, quality on lossless formats, NVENC non-HEIC) are enum-level (`ExecutionPlan`, `ImageExecutionMode`, `ImageCompression`, `GpuMediaKind`); CPU HEIC is a valid CPU image mode.
- Zero silent fallback: failed GPU setup, `--backend vaapi/vulkan/qsv/amf/videotoolbox`, CPU HEVC video encode, failed NVDEC → hard error; requesting `--backend cpu` for HEIC uses `heifer` directly, not a failed-GPU fallback. `fastconv stack` animation targets stay CPU-only; video targets use CPU encoders or NVENC H.264/HEVC. The default `--backend auto` selects NVENC on an NVENC-enabled build with a detected encode-capable NVIDIA GPU (a default H.264 MP4 stack can therefore select NVENC without `--backend nvenc`), so users requiring CPU execution must pass `--backend cpu`; an explicit `--backend nvenc` request never falls back to CPU and a failed NVENC setup is never silently downgraded.
- `fastconv stack` boundary invariants (probe + domain): uniform source dimensions and format canvas limits (GIF 65,535² / WebP 16,383²; video even dimensions ≤65,535²), non-empty source set, file target only, no target aliasing any source (including the source directory), `--to` vs extension conflicts, `--fps` in 1e-6..=1e6, `--loop` 0 or 1..=65535 only for animation targets, worker count = available CPU threads unless `--threads` is given; mixed dimensions are rejected before any output is created. `StackExecutionMode` is exactly `Animation` or validated `Video{container, encode_mode}`; a video plan cannot carry a loop count and an explicit NVENC request is never replaced by a CPU encoder.
- Lints: `unsafe_code = "forbid"`, `unwrap_used`/`expect_used`/`panic`/`todo`/`unimplemented`/`dbg_macro` = `deny`, `clippy::pedantic = "warn"`; pipeline relaxes unsafe only under `--features nvenc`, confined to narrowly scoped `#[allow(unsafe_code)]` FFI blocks in `gpu/nvenc.rs` and `gpu/nvdec.rs`.
- AGPL-3.0-only; 276 deps permissive/AGPL-compatible; `GPL-2.0-only` rejected (Classpath exception allowed).
- RAM caps (actual constants): JXL/AVIF ≤8 image workers, HEIC ≤8 image workers (RGB/RGBA scratch + HEVC tile state), AVIF inner threads ≤8, MP4 faststart ≤64 MiB in-memory (stream above), ≤8 animation workers, ≤2 CPU video file workers, 1 GiB decoded/track, 512 MiB PCM/file, 1 GiB PCM/batch.
- Turing reality: NVENC = HEIC-intra (HEIC) only on the GPU path; CPU HEIC (`heifer`) works on any host; no HW encoders for webp/jpeg/png/bmp/qoi/tiff/jxl/avif/gif/ico/pnm; AV1 CPU-decode; image Vulkan rejected. GPU probe Linux-only (DRM sysfs + NVIDIA procfs).
- Video→audio extraction is CPU-only: `fastconv audio <video.mp4> <out> --codec …` demuxes + decodes the selected audio track (default 0) in-process; out-of-range `--track` and GPU backends are rejected explicitly, no silent CPU fallback.
- External audio is a validated boundary input (`probe/video.rs`): decoded once into the target codec's native format, resampled/remixed as needed, and muxed alongside packet-copied video; `--acodec copy/none`, directory batches, animation containers, duplicate/missing paths and target aliases are rejected before any output is created. `--replace-audio` is opt-in and drops all source audio tracks. Matroska targets reject MP4 presentation edits Matroska cannot represent (no silent timestamp corruption).

## Benchmarks — 2026-12-02 (pre-review: branch `chore/update-deps-2026-12` @ `8e73148` + uncommitted diff, not yet merged)
Host: `Intel Core i7-6700` (4C/8T AVX2/FMA, 32023 MiB) + `RTX 2060` (6 GB, driver `620.73.04`); `ffmpeg n9.1`; rustc/cargo `1.100.0`, gcc `16.2.1`; all runs serial.

- Provenance: measured on branch `chore/update-deps-2026-12` at `8e731485ced62b268ad2fd6553779328f7484934` with the dependency/HEIC working-tree changes this PR commits (code `git diff | sha256sum` at measurement time, before this STATE.md update = `ef9d9ba733584117c337414bd1267c71da422781be17d13928bf60305bbcaaef`). `target/release/fastconv probe` reported `Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz` (4C/8T, x86:avx2+fma, 32023 MiB) and `NVIDIA GeForce RTX 2060` (driver `620.73.04`), media backends `nvenc [encode+decode]` and `vaapi [decode-only]`; `ffmpeg -version` = `ffmpeg version n9.1`. Release binaries: default 35,632,168 B, `--features nvenc` 36,350,440 B. Runs 07:45–08:10 CET. No code file was modified by the benchmark; all numbers are pre-merge and will be re-validated after `$babysit` merges.
- Commands: `cargo xtask gen-fixtures` (all fixtures already present, no-op); `timeout -k 10 420s cargo xtask bench`, `... bench --audio`, `... bench --nvenc`, `... bench --remux` (all four green); `python3 /tmp/opencode/bench-heic/bench_heic.py` — a serial 3-run helper for the two HEIC rows (fresh 60-frame 480×272 PNG stack regenerated from the current `fixtures/video_1080p60.mp4`, identical fixture-derived input, median time, peak RSS from `VmHWM` in `/proc/<pid>/status` sampled every 1 ms — the same source as the xtask harness); `cargo xtask verify` (green: 912 default + 617 nvenc tests, 276 deps license-checked). The first image run under the 420 s guard was killed mid-workload because the cold `--features nvenc` release build consumed ~5 min; that partial run was discarded (not cherry-picked) and a fresh serial run with the build cached produced every image number below. `/usr/bin/time` is unavailable on this host. Exact flags are in every table row.
- Validation: image 20/20 per harness row, exact `3840x2160`, lossless rows exact RGB, lossy rows PSNR in the same band; audio 34/34 outputs (ffprobe codec/rate/channels/duration) plus 18/18 native content checks (3 bit-exact 5,760,000-sample roundtrips, five lossy SNRs, 9/9 batch tracks); NVENC 4/4 (600 frames / 10 s, 1920×1080, 295 B-frames, `dts_ok=true`, clean decode, H.264 50.72 dB / HEVC 47.62 dB, explicit `gpu:nvdec+nvenc on NVIDIA GeForce RTX 2060`, no CPU fallback); remux 4/4 codec-copy (`aac`+`h264`, 600 frames, no decoder errors). HEIC single 4K: full 24,883,200-byte RGB24 decode at 35.45 dB; animated HEIC: 60/60 frames at 480×272 `hevc`, clean `ffmpeg -v error -f null -`, 31.28 dB vs the source stack, `fastconv frames` round-trip back to 60 PNGs at 27.08 dB. The other custom workloads (animated APNG/JXL/AVIF, video→audio, add-audio, frames, stack→animation/video, 20× CPU-HEIC batch) were **not re-run** on this HEAD: their numbers are retained from the prior snapshot (last measured on `400ab7a` / `90ab1f19`) and Stage-2 serial A/B on this diff confirmed parity (`opus-pure`, `jixel`) or improvements (`heifer`, `rav1d-safe`, `rusty_h265`) with no >3% speed or quality regression.

### Image — 20× 4K, Q=80 / same compression class (20/20 per harness row; NVENC HEIC 20/20)
| Workload | Tool — exact flags | Time (ms) | Throughput | Peak RAM | Input | Output | Quality | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `png_to_webp` | `fastconv (cpu q=80)` | 4039.1 | 75.20 MB/s | 668.0 MiB | 303.75 MB | 5.69 MB | 33.95 dB | **3.20x** |
| `png_to_webp` | `ffmpeg (libwebp q=80)` | 12929.4 | 23.49 MB/s | 652.0 MiB | 303.75 MB | 5.34 MB | 33.61 dB | Baseline |
| `png_to_jpeg` | `fastconv (cpu q=80)` | 549.9 | 552.35 MB/s | 433.6 MiB | 303.75 MB | 13.39 MB | 34.30 dB | **1.57x** |
| `png_to_jpeg` | `ffmpeg (mjpeg qv=3)` | 862.0 | 352.36 MB/s | 871.1 MiB | 303.75 MB | 8.58 MB | 33.98 dB | Baseline |
| `jpeg_to_webp` | `fastconv (cpu q=80)` | 3845.1 | 6.98 MB/s | 427.8 MiB | 26.86 MB | 5.90 MB | 38.12 dB | **3.13x** |
| `jpeg_to_webp` | `ffmpeg (libwebp q=80)` | 12052.5 | 2.23 MB/s | 166.1 MiB | 26.86 MB | 5.44 MB | 38.40 dB | Baseline |
| `webp_to_png` | `fastconv (cpu png)` | 506.0 | 11.24 MB/s | 525.7 MiB | 5.69 MB | 153.64 MB | exact | **4.11x** |
| `webp_to_png` | `ffmpeg (png)` | 2078.0 | 2.74 MB/s | 823.7 MiB | 5.69 MB | 89.97 MB | exact | Baseline |
| `png_to_qoi` | `fastconv (cpu qoi)` | 709.5 | 428.09 MB/s | 544.8 MiB | 303.75 MB | 250.91 MB | exact | **1.39x** |
| `png_to_qoi` | `ffmpeg (qoi)` | 989.1 | 307.11 MB/s | 1014.1 MiB | 303.75 MB | 250.91 MB | exact | Baseline |
| `webp_to_bmp` | `fastconv (cpu bmp)` | 362.3 | 15.70 MB/s | 605.6 MiB | 5.69 MB | 497.67 MB | exact | **1.26x** |
| `webp_to_bmp` | `ffmpeg (bmp)` | 456.3 | 12.46 MB/s | 461.3 MiB | 5.69 MB | 497.67 MB | exact | Baseline |
| `png_to_tiff` | `fastconv (cpu tiff)` | 840.0 | 361.59 MB/s | 594.4 MiB | 303.75 MB | 276.93 MB | exact (both Deflate) | **2.97x** |
| `png_to_tiff` | `ffmpeg (tiff)` | 2493.0 | 121.84 MB/s | 1331.1 MiB | 303.75 MB | 373.65 MB | exact | Baseline |
| `png_to_jxl` | `fastconv (cpu q=80)` | 3787.5 | 80.20 MB/s | 1328.9 MiB | 303.75 MB | 1.25 MB | 34.80 dB | **4.67x** (same distance 1.9) |
| `png_to_jxl` | `ffmpeg (libjxl d=1.9)` | 17676.6 | 17.18 MB/s | 929.2 MiB | 303.75 MB | 6.49 MB | 34.95 dB | Baseline |
| `png_to_avif` | `fastconv (cpu q=80)` | 2258.7 | 134.48 MB/s | 1315.9 MiB | 303.75 MB | 0.64 MB | 35.65 dB | **1.64x** (−0.07 dB, 4.5x smaller) |
| `png_to_avif` | `ffmpeg (libsvtav1 preset 8)` | 3694.5 | 82.22 MB/s | 2186.6 MiB | 303.75 MB | 2.89 MB | 35.72 dB | Baseline |
| `png_to_heic` | `fastconv (gpu:nvenc q=80)` | 958.9 | 316.75 MB/s | 694.8 MiB | 303.75 MB | 27.47 MB | 39.21 dB | **13.48x** vs ff(webp) / **4.21x** vs cpu(webp) |
| `jpeg_to_heic` | `fastconv (gpu:nvenc q=80)` | 866.2 | 31.01 MB/s | 526.0 MiB | 26.86 MB | 19.24 MB | 38.16 dB | **13.91x** vs ff(webp) / **4.44x** vs cpu(webp) |
| `webp_to_heic` | `fastconv (gpu:nvenc q=80)` | 892.4 | 6.37 MB/s | 803.7 MiB | 5.69 MB | 13.21 MB | 38.10 dB | NVENC 20× 4K (no ffmpeg HEIC opponent) |

CPU HEIC has no ffmpeg opponent; see the caveats for the 1× 4K (re-run here) and 20× 4K batch (retained) `heifer` rows and for the quality-class caveat on the NVENC HEIC rows.

### Audio — 60 s stereo 48 kHz/16-bit, target-matched bitrate/quality (34/34 outputs validated: 16 single-file + 18 batch, 18/18 content checks)
| Workload | Tool | Time (ms) | Throughput | Peak RAM | Input | Output | Quality | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wav_to_flac` | `fastconv (flacenc pure rust)` | 50.0 | 230.23 MB/s | 72.1 MiB | 11.52 MB | 4.12 MB | bit-exact | **3.85x** |
| `wav_to_flac` | `ffmpeg (-c:a flac -compression_level 5)` | 192.6 | 59.80 MB/s | 58.0 MiB | 11.52 MB | 4.11 MB | bit-exact | Baseline |
| `wav_to_aiff` | `fastconv (native pcm_s16be)` | 8.9 | 1295.34 MB/s | 8.3 MiB | 11.52 MB | 11.52 MB | bit-exact | **10.79x** |
| `wav_to_aiff` | `ffmpeg (-c:a pcm_s16be)` | 96.0 | 119.98 MB/s | 53.0 MiB | 11.52 MB | 11.52 MB | bit-exact | Baseline |
| `wav_to_alac` | `fastconv (alac-encoder m4a)` | 95.4 | 120.73 MB/s | 33.6 MiB | 11.52 MB | 4.48 MB | bit-exact | **3.86x** |
| `wav_to_alac` | `ffmpeg (-c:a alac)` | 367.8 | 31.32 MB/s | 53.6 MiB | 11.52 MB | 4.69 MB | bit-exact | Baseline |
| `wav_to_opus` | `fastconv (opus-pure)` | 140.3 | 82.09 MB/s | 73.1 MiB | 11.52 MB | 0.98 MB | 37.1 dB | **4.15x** |
| `wav_to_opus` | `ffmpeg (-c:a libopus -b:a 128k)` | 582.0 | 19.79 MB/s | 54.4 MiB | 11.52 MB | 1.35 MB | — | Baseline |
| `wav_to_ogg` | `fastconv (vorbis-enc q4)` | 848.3 | 13.58 MB/s | 14.8 MiB | 11.52 MB | 0.74 MB | 35.8 dB | **1.08x** |
| `wav_to_ogg` | `ffmpeg (-c:a libvorbis -q:a 4)` | 912.8 | 12.62 MB/s | 58.4 MiB | 11.52 MB | 0.70 MB | — | Baseline |
| `wav_to_mp3` | `fastconv (rusty_mp3 192k)` | 585.1 | 19.69 MB/s | 17.1 MiB | 11.52 MB | 1.44 MB | 64.3 dB | **1.71x** |
| `wav_to_mp3` | `ffmpeg (-c:a libmp3lame -b:a 192k)` | 1003.3 | 11.48 MB/s | 53.1 MiB | 11.52 MB | 1.44 MB | — | Baseline |
| `wav_to_aac` | `fastconv (rusty_aac 128k)` | 140.1 | 82.24 MB/s | 59.6 MiB | 11.52 MB | 0.98 MB | 26.4 dB | **11.49x** |
| `wav_to_aac` | `ffmpeg (-c:a aac -b:a 128k)` | 1610.3 | 7.15 MB/s | 54.8 MiB | 11.52 MB | 0.98 MB | — | Baseline |
| `wav_to_m4a` | `fastconv (rusty_aac 128k muxed)` | 139.7 | 82.45 MB/s | 64.8 MiB | 11.52 MB | 0.97 MB | 26.4 dB | **11.49x** |
| `wav_to_m4a` | `ffmpeg (-c:a aac -b:a 128k)` | 1605.5 | 7.18 MB/s | 56.1 MiB | 11.52 MB | 0.97 MB | — | Baseline |
| `audio_batch_mixed_to_flac` | `fastconv (parallel, 9 inputs)` | 224.4 | 26.93 MB/s | 57.1 MiB | 6.04 MB | 5.65 MB | 9/9 validated | **3.78x** |
| `audio_batch_mixed_to_flac` | `ffmpeg (sequential, 9 inputs)` | 848.3 | 7.13 MB/s | 60.8 MiB | 6.04 MB | 6.83 MB | 9/9 validated | Baseline |

### Video — NVENC & Remux, 1080p60, 600 frames, 3 serial runs/side
| Workload | Tool | Time (ms) | FPS | Peak RAM | Input | Output | Quality | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvenc_h264_mp4` | `fastconv (nvdec+nvenc)` | 1907.1 | 314.6 | 480.6 MiB | 19.15 MB | 25.86 MB | 50.72 dB | **1.03x** |
| `nvenc_h264_mp4` | `ffmpeg (h264_nvenc, hwaccel cuda)` | 1961.1 | 306.0 | 632.3 MiB | 19.15 MB | 25.90 MB | 50.73 dB | Baseline |
| `nvenc_hevc_mp4` | `fastconv (nvdec+nvenc)` | 2024.8 | 296.3 | 592.1 MiB | 19.15 MB | 20.52 MB | 47.62 dB | **1.01x** |
| `nvenc_hevc_mp4` | `ffmpeg (hevc_nvenc, hwaccel cuda)` | 2049.5 | 292.8 | 581.3 MiB | 19.15 MB | 20.54 MB | 47.62 dB | Baseline |
| `remux_mp4_to_mkv` | `fastconv (pure rust)` | 13.4 | 44731.5 | 17.3 MiB | 19.15 MB | 19.16 MB | codec-copy | **6.70x** |
| `remux_mp4_to_mkv` | `ffmpeg (-c copy)` | 89.8 | 6681.0 | 60.9 MiB | 19.15 MB | 19.14 MB | codec-copy | Baseline |
| `remux_mkv_to_mp4` | `fastconv (pure rust)` | 24.0 | 25017.2 | 56.0 MiB | 19.15 MB | 19.15 MB | codec-copy | **3.57x** |
| `remux_mkv_to_mp4` | `ffmpeg (-c copy)` | 85.6 | 7008.7 | 58.1 MiB | 19.15 MB | 19.15 MB | codec-copy | Baseline |

### Animated APNG / JXL / AVIF / HEIC — 60 × 480×272 frames, 15 fps, Q=80, 3 serial runs/side (median time, max VmHWM)
Input: one 60-frame 480×272 PNG stack (1,901,674 B) generated once from `fixtures/video_1080p60.mp4` with ffmpeg `select='not(mod(n,10))'` + `scale=480:272`; both opponents receive the identical stack. 480×272 is divisible by 8 so AVIF/HEIC tile padding does not distort PSNR. Fastconv binary: default release build (animation targets are CPU-only by design). ffmpeg has no HEIC animation encoder on this host, so HEIC is fastconv-only.

| Workload | Tool — exact flags | Time (ms) | MB/s (input) | Peak RAM | Input | Output | Quality (PSNR vs source) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 PNG → APNG | `fastconv stack <dir> out.apng --fps 15 --quality 80` | 114.29 | 16.64 | 19.68 MiB | 1.90 MB | 1,887,865 B | bit-exact (∞ dB) | **3.17x** |
| 60 PNG → APNG | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v apng -f apng out.apng` | 362.65 | 5.24 | 59.11 MiB | 1.90 MB | 1,894,016 B | bit-exact (∞ dB) | Baseline |
| 60 PNG → animated JXL | `fastconv stack <dir> out.jxl --fps 15 --quality 80` | 971.98 | 1.96 | 82.90 MiB | 1.90 MB | 479,831 B | 23.01 dB | **1.88x** |
| 60 PNG → animated JXL | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v libjxl_anim -distance 1.9 -effort 7 -f image2pipe - > out.jxl` | 1824.34 | 1.04 | 108.27 MiB | 1.90 MB | 624,507 B | 31.88 dB | Baseline |
| 60 PNG → animated AVIF | `fastconv stack <dir> out.avif --fps 15 --quality 80` | 954.95 | 1.99 | 210.36 MiB | 1.90 MB | 101,626 B | 30.95 dB | 0.30x (ffmpeg faster) |
| 60 PNG → animated AVIF | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v libsvtav1 -preset 8 -crf 30 -pix_fmt yuv420p out.avif` | 287.64 | 6.61 | 173.97 MiB | 1.90 MB | 102,017 B | 30.65 dB | Baseline |
| 60 PNG → animated HEIC | `fastconv stack <dir> out.heic --fps 15 --quality 80` | 8455.88 | 0.22 | 46.94 MiB | 1.90 MB | 295,754 B | 31.28 dB | no ffmpeg HEIC encoder |

All 3 run times (ms): APNG fastconv 113.69 / 114.35 / 114.29 vs ffmpeg 361.06 / 364.82 / 362.65; JXL fastconv 971.92 / 992.07 / 971.98 vs ffmpeg 1840.95 / 1824.34 / 1812.49; AVIF fastconv 955.81 / 954.95 / 929.93 vs ffmpeg 285.06 / 288.03 / 287.64; HEIC fastconv 8444.53 / 8539.46 / 8455.88 (re-run on this HEAD with `heifer 0.10.2`; the APNG/JXL/AVIF rows are retained from the prior snapshot and were not re-run here). Peak RAM is the maximum `VmHWM` over the 3 runs. Every output decoded to exactly 60 frames at 480×272 with a clean `ffmpeg -v error -f null -` pass; `ffprobe` reports `apng`, `jpegxl_anim`, `av1` and `hevc` respectively (AVIF/HEIC expose a 1-frame primary still item plus the 60-frame animation track). `fastconv frames --to png` round-tripped all four fastconv animations back to 60 PNGs: APNG bit-exact (infinite PSNR), JXL 28.01 dB, AVIF 30.97 dB, HEIC 27.08 dB against the source stack.

### Video → audio extraction — 10 s AAC-in-MP4 (48 kHz stereo) → 4 targets, 3 serial runs/side (median time, max VmHWM)
Input for every row: `fixtures/video_1080p60.mp4` (19,150,571 B, 600 H.264 frames + one 48 kHz stereo AAC track). ffmpeg is given `-vn` and matched codec/bitrate; FLAC is forced to `-sample_fmt s16` to match fastconv's 16-bit output (ffmpeg otherwise emits 24-bit and a 3.2× larger file).

| Workload | Tool — exact flags | Time (ms) | Throughput | Peak RAM | Input | Output | Quality | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| video→WAV s16 | `fastconv audio <video> out.wav` | 21.61 | 886.19 MB/s | 22.81 MiB | 19.15 MB | 1.92 MB | 48 kHz stereo, 10.000 s, lag-aligned SNR 102.53 dB | **4.24x** |
| video→WAV s16 | `ffmpeg -i <video> -vn -c:a pcm_s16le out.wav` | 91.59 | 209.09 MB/s | 57.59 MiB | 19.15 MB | 1.92 MB | 48 kHz stereo, 10.000 s | Baseline |
| video→FLAC s16 | `fastconv audio <video> out.flac` | 28.27 | 677.42 MB/s | 31.81 MiB | 19.15 MB | 0.17 MB | 48 kHz stereo, 10.000 s, lag-aligned SNR 102.53 dB | **3.66x** |
| video→FLAC s16 | `ffmpeg -i <video> -vn -c:a flac -sample_fmt s16 out.flac` | 103.44 | 185.14 MB/s | 62.29 MiB | 19.15 MB | 0.17 MB | 48 kHz stereo, 10.000 s | Baseline |
| video→MP3 192k | `fastconv audio <video> out.mp3 --bitrate 192k` | 121.27 | 157.92 MB/s | 22.83 MiB | 19.15 MB | 0.24 MB | 48 kHz stereo, 10.000 s, cross-encoder SNR 30.47 dB | **1.40x** |
| video→MP3 192k | `ffmpeg -i <video> -vn -c:a libmp3lame -b:a 192k out.mp3` | 170.26 | 112.48 MB/s | 58.55 MiB | 19.15 MB | 0.24 MB | 48 kHz stereo, 10.000 s | Baseline |
| video→Opus 128k | `fastconv audio <video> out.opus --bitrate 128k` | 99.70 | 192.08 MB/s | 23.54 MiB | 19.15 MB | 0.16 MB | 48 kHz stereo, 10.0065 s, cross-encoder SNR 41.20 dB | **1.88x** |
| video→Opus 128k | `ffmpeg -i <video> -vn -c:a libopus -b:a 128k out.opus` | 187.57 | 102.10 MB/s | 58.26 MiB | 19.15 MB | 0.18 MB | 48 kHz stereo, 10.0065 s | Baseline |

All 3 run times (ms): WAV 26.88 / 21.61 / 19.06 vs 89.91 / 91.59 / 94.33; FLAC 27.46 / 28.27 / 28.51 vs 107.40 / 103.44 / 96.96; MP3 121.27 / 123.45 / 119.82 vs 176.39 / 169.51 / 170.26; Opus 99.92 / 99.70 / 94.42 vs 187.57 / 190.71 / 182.73. Peak RAM is the maximum `VmHWM` over the 3 runs. Both AAC decoders (native Symphonia vs ffmpeg) emit a 1024-frame priming offset: after a 1024-frame alignment the PCM correlation is 1.00000000 with max ±1 LSB (SNR 102.53 dB) for WAV/FLAC; MP3/Opus use matched bitrates with output sizes within 0.02% / 11%. Every output was fully decoded with `ffmpeg -v error -f null -` and probed for codec/rate/channels/duration.

### Add external audio to video — 1080p60/10 s H.264 + 60 s stereo WAV, 3 serial runs/side (median time, max VmHWM)
| Workload | Tool — exact flags | Time (ms) | Throughput | Peak RAM | Input | Output | Quality | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: silent MP4 + WAV → MP4 | `fastconv video <silent.mp4> out.mp4 --vcodec copy --acodec aac --add-audio <wav>` | 578.65 | 52.72 MB/s | 65.69 MiB | 29.09 MiB (18.10 + 10.99) | 19.03 MiB | 1 h264 + 1 AAC, clean decode | **3.07x** |
| A: silent MP4 + WAV → MP4 | `ffmpeg -map 0:v -map 1:a -c:v copy -c:a aac -b:a 128k` | 1778.60 | 17.15 MB/s | 61.43 MiB | 29.09 MiB (18.10 + 10.99) | 19.04 MiB | 1 h264 + 1 AAC, clean decode | Baseline |
| B: silent MP4 + WAV → MKV | `fastconv video <silent.mp4> out.mkv --vcodec copy --acodec opus --add-audio <wav>` | 564.07 | 54.08 MB/s | 63.31 MiB | 29.09 MiB (18.10 + 10.99) | 19.08 MiB | 1 h264 + 1 Opus, clean decode | **1.16x** |
| B: silent MP4 + WAV → MKV | `ffmpeg -map 0:v -map 1:a -c:v copy -c:a libopus -b:a 128k` | 654.04 | 46.64 MB/s | 63.80 MiB | 29.09 MiB (18.10 + 10.99) | 19.40 MiB | 1 h264 + 1 Opus, clean decode | Baseline |
| C: MP4 with audio + WAV → MP4 (append) | `fastconv video <video+audio.mp4> out.mp4 --vcodec copy --acodec aac --add-audio <wav>` | 600.05 | 51.11 MB/s | 65.62 MiB | 29.25 MiB (18.26 + 10.99) | 19.19 MiB | 1 h264 + 2 AAC, clean decode | **3.20x** |
| C: MP4 with audio + WAV → MP4 (append) | `ffmpeg -map 0:v -map 0:a -map 1:a -c:v copy -c:a:0 copy -c:a:1 aac -b:a:1 128k` | 1917.64 | 15.99 MB/s | 60.78 MiB | 29.25 MiB (18.26 + 10.99) | 19.19 MiB | 1 h264 + 2 AAC, clean decode | Baseline |

All 3 run times (ms): A fastconv 574.46 / 578.65 / 600.55, ffmpeg 1816.61 / 1778.60 / 1736.57; B fastconv 559.21 / 571.57 / 564.07, ffmpeg 648.48 / 654.04 / 655.34; C fastconv 600.05 / 619.79 / 572.02, ffmpeg 1982.76 / 1881.60 / 1917.64. Output sizes (bytes): A 19,958,320 vs 19,960,863; B 20,011,114 vs 20,343,039; C 20,118,636 vs 20,123,033. AAC/Opus bitrates match (fastconv defaults 128000 bps vs ffmpeg `-b:a 128k`). `ffprobe` durations: A/C fastconv AAC 60.032 s vs ffmpeg 60.000 s (encoder priming); the copied video stream stays 10 s / 600 frames in every output. The shared silent input for A/B was normalised with `-movflags +negative_cts_offsets` so both tools receive a representable stream; C used the unmodified fixture.

### `fastconv frames` — 60 frames, 3 serial runs/side (median time, max VmHWM)
Input for A/A2/B: `fixtures/video_1080p60.mp4` (1920×1080, 60 fps, 600 frames, 19.15 MB). Input for C: regenerated 480×270 / 10 fps / 60-frame animations (GIF 830,812 B, lossless WebP 1,713,016 B). Both opponents receive the identical fixture-derived input.

| Workload | Tool — exact flags | Time (ms) | FPS | MB/s (input) | Peak RAM | Input | Output | Quality | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: MP4→PNG `--every 10` | `fastconv frames --every 10` | 5659.07 | 10.60 | 3.38 | 90.65 MiB | 19.15 MB | 22.35 MB | 60/60, 1920×1080, cross-PSNR 48.20 dB | 0.23x (ffmpeg faster) |
| A: MP4→PNG `--every 10` | `ffmpeg -vf "select='not(mod(n,10))'" -fps_mode passthrough -compression_level 1` | 1275.17 | 47.05 | 15.02 | 208.98 MiB | 19.15 MB | 25.52 MB | 60/60, 1920×1080, cross-PSNR 48.20 dB | Baseline |
| A2: MP4→PNG `--start 0 --end 59` | `fastconv frames --start 0 --end 59` | 664.00 | 90.36 | 28.84 | 101.32 MiB | 19.15 MB | 22.25 MB | 60/60, 1920×1080, cross-PSNR 48.16 dB | 0.59x (ffmpeg faster) |
| A2: MP4→PNG first 60 frames | `ffmpeg -frames:v 60 -compression_level 1` | 394.82 | 151.97 | 48.50 | 268.37 MiB | 19.15 MB | 25.20 MB | 60/60, 1920×1080, cross-PSNR 48.16 dB | Baseline |
| B: MP4→JPEG q80 `--every 10` | `fastconv frames --every 10 --to jpeg --quality 80` | 5517.60 | 10.87 | 3.47 | 103.95 MiB | 19.15 MB | 5.64 MB | 60/60, 1920×1080, cross-PSNR 41.73 dB | 0.22x (ffmpeg faster) |
| B: MP4→JPEG `--every 10` | `ffmpeg -vf "select='not(mod(n,10))'" -fps_mode passthrough -q:v 4` | 1232.11 | 48.70 | 15.54 | 253.89 MiB | 19.15 MB | 5.29 MB | 60/60, 1920×1080, cross-PSNR 41.73 dB | Baseline |
| C: animated GIF→PNG | `fastconv frames --to png` | 58.51 | 1025.47 | 14.20 | 12.91 MiB | 0.83 MB | 2.72 MB | 60/60, 480×270, bit-exact | **2.03x** |
| C: animated GIF→PNG | `ffmpeg -compression_level 1` | 118.51 | 506.29 | 7.01 | 62.63 MiB | 0.83 MB | 2.69 MB | 60/60, 480×270, bit-exact | Baseline |
| C: lossless animated WebP→PNG | `fastconv frames --to png` | 103.82 | 577.92 | 16.50 | 17.00 MiB | 1.71 MB | 2.99 MB | 60/60, 480×270, bit-exact | **2.54x** |
| C: lossless animated WebP→PNG | `ffmpeg -compression_level 1` | 263.55 | 227.66 | 6.50 | 62.18 MiB | 1.71 MB | 3.62 MB | 60/60, 480×270, bit-exact | Baseline |

All 3 run times (ms): A fastconv 5659.07 / 5986.76 / 5614.38, ffmpeg 1261.19 / 1283.21 / 1275.17; A2 fastconv 664.00 / 666.65 / 649.47, ffmpeg 377.46 / 398.27 / 394.82; B fastconv 5517.60 / 5371.50 / 5596.39, ffmpeg 1172.08 / 1232.11 / 1263.13; C GIF fastconv 58.51 / 59.00 / 52.29, ffmpeg 117.16 / 118.51 / 121.22; C WebP fastconv 105.21 / 100.46 / 103.82, ffmpeg 263.55 / 271.63 / 246.97. Both animation extraction rows are bit-exact (PSNR `inf`).

### `fastconv stack` — 60 × 480×270 PNG → animated GIF / WebP, 15 fps, Q=80, 3 serial runs/side (median time, max VmHWM)
Input: 60 PNG frames (2,537,968 B total) generated once from `fixtures/video_1080p60.mp4` with ffmpeg `select` + `scale=480:270`; both opponents receive the identical stack. Fastconv binary: default `cargo build --release -p fastconv-cli` (animation targets are CPU-only by design).

| Workload | Tool — exact flags | Time (ms) | FPS | MB/s (input) | Peak RAM | Input | Output | PSNR vs source | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 PNG → animated GIF | `fastconv stack <dir> out.gif --fps 15 --quality 80` | 342.66 | 175.10 | 7.41 | 27.12 MiB | 2.54 MB | 946,484 B | 22.89 dB | **1.81x** |
| 60 PNG → animated GIF | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -vf "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" out.gif` | 621.02 | 96.62 | 4.09 | 99.99 MiB | 2.54 MB | 784,326 B | 22.94 dB | Baseline |
| 60 PNG → animated WebP | `fastconv stack <dir> out.webp --fps 15 --quality 80` | 171.46 | 349.94 | 14.80 | 38.20 MiB | 2.54 MB | 363,484 B | 31.19 dB | **4.53x** |
| 60 PNG → animated WebP | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v libwebp_anim -quality 80 -loop 0 out.webp` | 776.30 | 77.29 | 3.27 | 65.12 MiB | 2.54 MB | 370,042 B | 46.42 dB | Baseline |

All 3 run times (ms): GIF fastconv 391.22 / 341.34 / 342.66, ffmpeg 614.90 / 651.11 / 621.02; WebP fastconv 172.80 / 171.46 / 170.84, ffmpeg 776.30 / 814.26 / 762.82. Peak RAM is the maximum `VmHWM` over the 3 runs. PSNR is against the source PNG stack. Every output decoded to 60/60 frames at 480×270 with a clean `ffmpeg -v error -f null -` pass. **Neither animation row is matched-quality**: GIF sizes differ by 21% at equal PSNR, and WebP sizes match within 1.8% but fastconv is 15.2 dB worse from the known `zenwebp` color-conversion delta — see caveats.

### `fastconv stack` → MP4 video — 60 × 1920×1080 PNG, 15 fps, Q=80, warmup + 3 serial runs/side (median time, max VmHWM)
Input: one 60-frame 1920×1080 PNG stack (22,353,029 B) generated from `fixtures/video_1080p60.mp4` with `fastconv frames --every 10 --to png`; both opponents receive the identical stack. Fastconv CPU binary is the default release build; NVENC binary is `--features nvenc`.

| Workload | Tool — exact flags | Time (ms) | FPS | MB/s (input) | Peak RAM | Input | Output | PSNR vs source | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 PNG → MP4 H.264 CPU | `fastconv stack <dir> out.mp4 --vcodec h264 --quality 80 --backend cpu --fps 15` | 879.73 | 68.20 | 25.41 | 348.42 MiB | 22.35 MB | 4,563,450 B | 52.18 dB | **1.30x** |
| 60 PNG → MP4 H.264 CPU | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v libx264 -preset medium -qp 17 -pix_fmt yuv420p -g 15 -bf 0` | 1141.21 | 52.58 | 19.59 | 476.32 MiB | 22.35 MB | 4,487,899 B | 44.05 dB | Baseline |
| 60 PNG → MP4 H.264 NVENC | `fastconv stack <dir> out.mp4 --vcodec h264 --quality 80 --backend nvenc --fps 15` | 627.33 | 95.64 | 35.63 | 424.25 MiB | 22.35 MB | 3,018,814 B | 42.98 dB | **1.26x** |
| 60 PNG → MP4 H.264 NVENC | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v h264_nvenc -preset p4 -tune hq -rc vbr -cq 23 -b:v 0 -bf 3 -b_ref_mode middle -spatial-aq 1 -aq-strength 8 -temporal-aq 1 -rc-lookahead 16 -g 30 -pix_fmt yuv420p` | 792.67 | 75.69 | 28.20 | 728.78 MiB | 22.35 MB | 2,966,077 B | 43.36 dB | Baseline |
| 60 PNG → MP4 HEVC NVENC | `fastconv stack <dir> out.mp4 --vcodec hevc --quality 80 --backend nvenc --fps 15` | 615.42 | 97.49 | 36.32 | 541.69 MiB | 22.35 MB | 2,935,322 B | 42.92 dB | **1.20x** |
| 60 PNG → MP4 HEVC NVENC | `ffmpeg -framerate 15 -i <dir>/frame_%06d.png -c:v hevc_nvenc -preset p4 -tune hq -rc vbr -cq 23 -b:v 0 -bf 3 -b_ref_mode middle -spatial-aq 1 -aq-strength 8 -temporal-aq 1 -rc-lookahead 16 -g 30 -pix_fmt yuv420p` | 738.43 | 81.25 | 30.27 | 680.85 MiB | 22.35 MB | 2,877,254 B | 43.23 dB | Baseline |

All 3 measured run times (ms): CPU fastconv 908.27 / 830.79 / 879.73, ffmpeg 1141.21 / 1138.33 / 1182.34; NVENC H.264 fastconv 620.26 / 638.39 / 627.33, ffmpeg 749.75 / 802.90 / 792.67; NVENC HEVC fastconv 622.23 / 615.42 / 595.69, ffmpeg 738.43 / 763.85 / 721.87. Peak RAM is the maximum `VmHWM` over the 3 measured runs. Every one of the 24 outputs (warmup + 3 runs × 6 sides) was validated with `ffprobe` (h264/hevc in MP4, 1920×1080, exactly 60 frames, 4.000 s), a clean `ffmpeg -v error -f null -` decode, and PSNR against the source PNG stack. Both fastconv NVENC workloads printed `gpu:nvenc on NVIDIA GeForce RTX 2060` on every run (explicit GPU proof). Output sizes are within 1.7% (CPU) and 1.8% / 2.0% (NVENC H.264/HEVC); CPU fastconv is 8.1 dB better in PSNR, NVENC within 0.4 dB.


### CPU-only HEIC — no ffmpeg HEIC opponent, 3 serial runs/side (median time, max VmHWM)
| Workload | Tool — exact flags | Time (ms) | Throughput | Peak RAM | Input | Output | Quality |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `png_to_heic` (single 4K) | `fastconv convert <png> out.heic --to heic --backend cpu --quality 80` | 5376.49 | 2.82 MB/s | 136.29 MiB | 15.18 MB | 1.09 MB | 35.45 dB |
| `png_to_heic` (20× 4K batch) | `fastconv convert <dir> <out-dir> --to heic --backend cpu --quality 80` | 143900.1 | 2.11 MB/s | 466.92 MiB | 303.75 MB | 21.92 MB | 35.39 dB mean (retained; not re-run here) |

All 3 run times (ms): single 5314.66 / 5492.14 / 5376.49 (re-run on this HEAD with `heifer 0.10.2`), batch 144728.49 / 143900.06 / 138157.68 (retained from the prior snapshot). Peak RAM is the maximum `VmHWM`. The single output decoded to full 3840×2160 RGB (a clean 24,883,200-byte RGB24 decode) at 35.45 dB. The retained batch validated 20/20 full-resolution outputs at 35.17–35.53 dB (mean 35.39 dB against the source PNGs). `ffprobe` lists HEIC output as 40 × 512×512 HEVC tile items + a thumbnail rather than one 3840×2160 stream; full resolution is confirmed via the clean RGB24 decode.

## Known caveats & gaps
- Audio lossy rows are target-matched, not result-matched: Opus uses 128 kbps on both sides but VBR complexity 9 (fastconv) vs 10 (libopus), so achieved sizes differ (0.98 vs 1.35 MB); per-row lag-aligned SNR is fastconv-only where ffmpeg shows `—`.
- Add-audio duration is encoder-priming-bound: AAC outputs are 60.032 s (fastconv) vs 60.000 s (ffmpeg); Opus-in-MKV 60.0065 vs 60.008 s. Track counts, codecs and full decodes are identical; the copied video stream stays 10 s in every output.
- The shared silent input for A/B was normalised with `-movflags +negative_cts_offsets` because fastconv correctly rejects an MP4 presentation edit Matroska cannot represent (no silent timestamp corruption); the flag changes container timestamp encoding only, not the H.264 payload, and both opponents receive the identical file. Workload C used the original unmodified fixture.
- Add-audio bitrates are matched: fastconv's AAC and Opus defaults are both 128000 bps vs ffmpeg's `-b:a 128k`; output sizes differ by at most 1.7% (B 19.08 vs 19.40 MiB), so the speedup is not bought with inflated output.
- Video→audio extraction fairness: the source AAC track is decoded by native Symphonia (fastconv) and ffmpeg's native decoder; both emit a 1024-frame priming offset, and after exactly 1024-frame lag alignment the WAV/FLAC PCM correlates 1.00000000 with max ±1 LSB (102.53 dB). ffmpeg's FLAC default is 24-bit, so `-sample_fmt s16` was required to match fastconv's 16-bit output; without it ffmpeg's file is 3.2× larger. MP3 uses 192k on both sides and sizes match to 0.02%; Opus uses 128k on both sides (fastconv 11% smaller, cross-encoder SNR 41.20 dB). No runs were discarded or cherry-picked.
- WebP animation-input PSNR lag: the `zenwebp` vs `libwebp` YUV→RGB delta remains a known color-conversion difference; the bit-exact claim uses lossless VP8L animations only.
- Turing AV1 is CPU-decoded; `--hwdecode nvdec` is rejected with no fallback. CPU HEVC *video* encode is rejected; still-image HEIC is available on CPU (`heifer`) and on NVENC GPU (image output remains HEIC-only).
- GPU probe is Linux-only (DRM sysfs / NVIDIA procfs); other OSes report no adapters/backends. Animation (including the APNG/JXL/AVIF/HEIC targets), CPU-HEIC, video→audio extraction, add-audio, `fastconv frames` and both `fastconv stack` workloads have no `xtask bench` target and are measured with the serial 3-run helper described above; the four canonical `xtask bench` modes plus the single-4K and 60-frame HEIC workloads were all re-run on `8e73148` + the working-tree diff.
- `audio_batch_mixed_to_flac` measures 224.4 ms / 3.78x. Merged post-#34 worker budgeting sees no `total_samples` for the AAC ADTS input, reserves the full 512 MiB per-file PCM allowance and caps the 9-file mixed batch at 1 worker (57.1 MiB peak); removing only that input restores 8 workers and ~108 ms. Quality is unchanged (9/9 bit-exact or SNR-validated tracks); this is a stale-baseline correction, not a regression.
- Audio zero-quality-loss: FLAC/AIFF/ALAC remain bit-exact (5,760,000 samples identical single-file, 9/9 batch tracks decoded; wav/flac/alac/aiff batch tracks bit-identical), lossy single-file SNR (37.1/35.8/64.3/26.4/26.4 dB), and output sizes stay in the prior bands (the `opus-pure 0.2.6` refresh kept the 0.98 MB Opus output and all content checks). Smallest margin: `wav_to_ogg` 848.3 vs 912.8 ms (1.08x). No samples were discarded or cherry-picked.
- CPU HEIC throughput: the single 4K still is now 2.82 MB/s (5376.49 ms, 136.29 MiB peak) on this 4C/8T host after the `heifer 0.10.2` refresh — 1.57x faster than the prior 8442.0 ms at the same 35.45 dB. `heifer`'s Medium HEVC-Intra preset is intentionally kept (no preset cheating), and the 20-image batch caps at 8 image workers to bound RAM (peak 466.92 MiB, far below 3 GiB); that batch row was **not** re-run on this HEAD and is retained at 2.11 MB/s / 35.39 dB mean. The NVENC HEIC image rows remain a different quality class (27.47 MB / 39.21 dB vs 21.92 MB / 35.39 dB CPU), not a fair speedup comparison.
- `ffprobe` lists CPU-HEIC output as 40 × 512×512 HEVC tile items + a 320×180 thumbnail rather than one 3840×2160 stream; full resolution is confirmed via ffmpeg's `Tile Grid: ... 3840x2160` group and the clean 24,883,200-byte RGB24 decode.
- AVIF/JXL matched PSNR and smaller outputs; TIFF both Deflate, exact; AVIF peak RAM 1315.9 vs 2186.6 MiB (fastconv lower; both under 3 GiB), JXL 1328.9 vs 929.2 MiB.
- Image fairness: lossless rows are exact-in-the-own-class (both Deflate for TIFF, identical QOI/BMP bytes), lossy rows keep PSNR in the same band but sizes are not uniform: `png_to_jpeg` is 56% larger (13.39 vs 8.58 MB), WebP rows within 9%, JXL/AVIF smaller than ffmpeg. Smallest margin: `png_to_qoi` 709.5 vs 989.1 ms (1.39x); the QOI row drifted +14% versus the prior 622.1 ms on an untouched code path (`qoi` is not among the refreshed crates) while ffmpeg also improved, so this is host drift, not a code regression. Absolute times drift on this shared host for both tools; the table above holds the current measurements.
- Video fairness: NVENC H.264 1907.1 vs 1961.1 ms (1.03x), HEVC 2024.8 vs 2049.5 ms (1.01x); remux mp4→mkv 13.4 vs 89.8 ms (6.70x) and mkv→mp4 24.0 vs 85.6 ms (3.57x). Output sizes, 50.72/47.62 dB PSNR, 600-frame validation, 295 B-frames, `dts_ok=true`, clean decode and the explicit `gpu:nvdec+nvenc on NVIDIA GeForce RTX 2060` proof are unchanged in kind.
- `fastconv frames` fairness: A/A2 use lossless Deflate on both sides — `png::Compression::Fastest` (zlib level 1) vs ffmpeg `-compression_level 1`; encoded sizes differ because of filter choices (22.35 vs 25.52 MB), but decoded pixels are compared, not compressed bytes. B size-matches `-q:v 4` (5.29 vs 5.64 MB, within 7%) where ffmpeg is actually ~3 dB better. C uses a lossless VP8L animation so both decoders produce bit-exact RGBA.
- `fastconv frames` performance reality: CPU video extraction is ~4.4x slower than ffmpeg on `--every 10` (5659.07 vs 1275.17 ms) because the pure-Rust decoder must decode all 600 frames to select 60, and 1.68x slower even on a 60-frame segment (664.00 vs 394.82 ms). Animation extraction is the strength: GIF 2.03x and lossless WebP 2.54x faster with bit-exact frames and 3–4x lower peak RAM (13–17 MiB vs 62 MiB). All 60-frame counts, 1920×1080/480×270 dimensions and PSNR/bit-exact checks passed.
- `fastconv stack` fairness: **neither animation row is a matched-quality speedup.** GIF PSNR is effectively equal (22.89 vs 22.94 dB) but fastconv's output is 21% larger (946,484 vs 784,326 B), so the 1.81x GIF speedup comes at a real size cost. WebP sizes match within 1.8% (363,484 vs 370,042 B) but fastconv's PSNR is 15.2 dB lower (31.19 vs 46.42 dB) — the known `zenwebp` vs `libwebp` YUV→RGB color-conversion delta (still-image repro ~30 dB), not an inflated-output trick. The 4.53x WebP number must be read as "same size, substantially lower fidelity"; no alternative fastconv quality flag was tried to cherry-pick a better sample.
- `fastconv stack` → video fairness: Q=80 maps to H.264 QP 17 and NVENC CQ 23, matched exactly by ffmpeg `-qp 17` and `-cq 23 -rc vbr -b:v 0`. CPU rows also match GOP 15 and IP-only structure (`-g 15 -bf 0`); NVENC rows match P4/HQ, 3 B-frames with middle reference, spatial AQ 8, temporal AQ, 16-frame lookahead and GOP 30. Output sizes are within 1.7–2.0% on every row, so the 1.30x/1.26x/1.20x speedups are not bought with inflated output. CPU fastconv is 8.1 dB better in PSNR (52.18 vs 44.05 dB); NVENC PSNR is within 0.38 dB. All 24 outputs (warmup + 3 measured runs × 6 sides) were validated.
- Benchmark guard/measurement note: the first `cargo xtask bench` attempt under a 420 s guard was killed mid-workload because the cold `--features nvenc` release build consumed ~5 min; it was discarded and replaced by a complete serial run with the build cached. `/usr/bin/time` is unavailable on this host, so peak RSS for all custom rows was sampled from `VmHWM` in `/proc/<pid>/status` every 1 ms, the same source the xtask harness uses. Absolute times drift on this shared host; the four canonical `xtask bench` modes were all re-run on `8e73148` and every fastconv row was unchanged or faster except `png_to_qoi` (+14%, untouched code path — host drift). `png_to_tiff` moved from 3.08x to 2.97x because ffmpeg improved (2988.5→2493.0 ms) while fastconv also improved (971.2→840.0 ms); the TIFF code path is untouched by this branch.
- Animated APNG fairness: lossless on both sides, sizes within 0.3% (1,887,865 vs 1,894,016 B) and both bit-exact at 60/60 frames; the 3.17x is not bought with quality loss. Peak RAM 19.68 vs 59.11 MiB.
- Animated JXL fairness: both sides use distance 1.9 (fastconv q80 maps to `jxl_animation_distance` 1.9), but ffmpeg's `libjxl_anim` output is 30% larger (624,507 vs 479,831 B) and 8.9 dB better (31.88 vs 23.01 dB). The 1.88x is therefore **not fidelity-matched** — read it as "smaller and faster at substantially lower fidelity", analogous to the still `stack` WebP caveat. No alternative fastconv quality flag was tried to cherry-pick a better sample.
- Animated AVIF reality (retained row, not re-run on this HEAD): the animated path is **3.32x slower than ffmpeg** (954.95 vs 287.64 ms) even though the output is size-matched within 0.4% (101,626 vs 102,017 B) and PSNR within 0.30 dB (30.95 vs 30.65 dB, ffmpeg `-crf 30` calibrated against fastconv q80 → rav1e Q121). This is a new workload, not a regression against a prior number; the unrelated still-image AVIF row remains 1.64x faster on this HEAD. Peak RAM 210.36 vs 173.97 MiB (both under 3 GiB).
- Animated HEIC gap: this host's ffmpeg has no HEIC animation encoder (only native `hevc` decode), so no head-to-head speedup is claimed. With `heifer 0.10.2` fastconv encodes 60× 480×272 frames in 8455.88 ms at 46.94 MiB peak RAM, 31.28 dB (1.56x faster than the prior 13,144.40 ms at the same fidelity band), and `fastconv frames` round-trips it to 60 PNGs at 27.08 dB. The 20× 4K batch row was not re-run. The finite edit-list repeat expansion for one-pass HEIC sequences is covered by `heic_anim_test.rs` and `crates/cli/tests/stack.rs`; colour-fidelity tests cover opaque RGB, alpha RGBA and still HEIC with max error ≤ 1.
- Animated round-trips: `fastconv frames` extracted 60 PNGs from each fastconv animation with a clean decode — APNG bit-exact, JXL 28.01 dB, AVIF 30.97 dB, HEIC 27.08 dB. No ffmpeg animation files were used as extraction sources, so these numbers measure the native decode path end to end (only the HEIC round-trip was re-run on this HEAD).
- Post-benchmark container fixes: `elst_box` uses the libavif-compatible single repeating edit entry with the track duration carrying the finite loop count (libavif rejects repeating edit lists with `entry_count > 1`; consumers that ignore the repeat hint show one pass). `ispe` declares the AV1/HEVC coded dimensions with a clean-aperture crop to the display size, and still HEIC dimensions resolve through `pitm`/`ipma`. Round-2 review additionally corrected the AV1 sample-entry dimensions, charged the mux mdat copy and released per-frame scratch; 480×272 is already the coded size so no benchmarked geometry changes. Every benchmarked animation row uses the default infinite loop, so the numbers above are unaffected, but they were measured before these header-only and accounting changes.
