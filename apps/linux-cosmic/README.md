# fastconv — COSMIC desktop GUI (Linux)

A native COSMIC-styled desktop front-end for `fastconv`. The binary and package
are named **`fastconv-cosmic`** (library crate: `fastconv_cosmic`). It calls
`fastconv-domain`, `fastconv-probe`, `fastconv-pipeline`, and `fastconv-filters`
directly in Rust: no `ffmpeg`, `ffprobe`, or `fastconv` subprocess is ever
spawned.

The crate is a **standalone workspace** (it has its own `[workspace]` table and
is `exclude`d from the root workspace) so its iced/wgpu dependency tree never
touches the root `Cargo.lock`.

## Workspaces

The left rail has six entries. Only the active one is highlighted; clicking a
filter entry returns to Convert with that filter, clicking Frames or Stack opens
the dedicated workspace.

| Rail entry | Workspace | What it does |
| :--- | :--- | :--- |
| Queue / Video / Images / Audio | **Convert** | The job queue, category filters, all output formats, encoding options and FX filters. |
| Frames | **Frames** | Extract still images from one or more videos or animated sources. |
| Stack | **Stack** | Assemble an ordered image sequence into a video or animation. |

Drag-and-drop is routed by the active workspace: files dropped on Convert go to
the job queue, videos/animated files dropped on Frames become extraction
sources, and images or folders dropped on Stack are appended to the ordered
frame list (folders are scanned in natural numeric order, skipping hidden files
and subdirectories).

### Convert (100% CLI parity)

- All 33 output targets: 12 still images (PNG, WebP, JPEG, AVIF, JXL, TIFF,
  BMP, QOI, GIF, ICO, HEIC, PNM), 9 audio formats (WAV, FLAC, Opus, Ogg
  Vorbis, MP3, AAC, M4A, ALAC, AIFF), 6 video containers (MP4, MKV, WebM, MOV,
  AVI, TS) and 6 animation formats (GIF, WebP, APNG, JXL, AVIF, HEIC).
- Full encoding drawer: per-format compression levels, TIFF compression, chroma
  subsampling, audio codec/rate/bit-depth/channels, video codec, rate control,
  hardware decode, stream copy, external audio and worker count.
- FX drawer: scale, crop, pad, trim, FPS + FPS mode, speed + audio-speed mode,
  volume, algorithm, rotation and flips — validated live against the CLI's
  `fastconv-fx` parser.
- Hardware Probe inspector: CPU model/topology/SIMD, GPU adapters and media
  backends, compilation flags and the honest NVENC/CPU badge.

### Frames

Mirrors `fastconv frames` exactly:

- Multiple video/animated sources with Remove/Clear, output-folder picker and a
  per-video subfolder toggle (also applied automatically for multiple sources,
  with numeric suffixes for repeated stems in the same batch. A later extraction
  into the same folder replaces existing `frame_NNNNNN` files, so use a new
  output folder for each run).
- All 12 image output formats, with domain-legal compression: quality and
  lossless on WebP/JXL, lossy quality on JPEG/AVIF/HEIC, lossless on
  PNG/BMP/QOI/TIFF/ICO/PNM, and no explicit compression on GIF.
- Frame selection `All` / `Target FPS` / `Every Nth frame` plus an inclusive
  zero-based `--start`/`--end` frame range.
- CPU-only backend (`Auto` and `CPU` both resolve to the CPU encoder; GPU
  backends are rejected with no silent fallback) and Auto/Fixed worker count.
- Completion report: frames extracted, dimensions, format, output folder,
  bytes, elapsed time and throughput.

### Stack

Mirrors `fastconv stack` exactly:

- Ordered image list with Move Up / Move Down / Remove / Clear (explicit
  duplicates are preserved), or a folder scan in natural numeric order
  (`frame_2.png` before `frame_10.png`; hidden entries, subdirectories and
  non-images are skipped). The scan inspects at most 4096 directory entries in
  iteration order — skipped entries count toward that cap — and only then sorts
  the retained images, so earlier-numbered frames can be omitted. The frame list
  itself is capped at 4096 images.
- Output file picker (`Save As`), folder picker (suggests `stack.<ext>`) and an
  editable path; the extension is synchronized with the selected container.
- All 12 containers: 6 video containers and 6 animation formats. Codecs are
  filtered to `container.supported_video_codecs()` and clamped to the container
  default on change; `copy` is never offered.
- Quality vs. bitrate rate control: bitrate is only available for H.264/HEVC/
  AV1/VP9 and is hidden/clamped for every animation format and for MJPEG.
- Animation-only loop control (`Infinite` or `1..=65535` times); video
  containers always pass no loop. FPS is validated in `1e-6..=1_000_000`,
  including the AVI microsecond frame-duration header bound.
- Auto / CPU / NVENC backend with honest preflight: an unavailable NVENC build
  or host, or an incompatible codec/container, is an explicit error — never a
  silent CPU fallback. Auto/Fixed worker count.
- Completion report: frames encoded, dimensions, container, codec, FPS,
  backend, output path, bytes, elapsed time and throughput.

## Build & run

```sh
# From this directory
cargo build --release
cargo run --release

# Queue files or folders on launch (same bounded intake as a drop)
cargo run --release -- video.mp4 photos/ audio.flac

# Native NVENC path (requires an encoding-capable GPU and the pipeline's
# `nvenc` feature; the GUI never silently falls back to CPU):
cargo run --release --bin fastconv-cosmic --features nvenc
```

The produced executable is `target/release/fastconv-cosmic`.

### Install (including the Wayland taskbar icon)

```sh
cargo build --release
./install.sh
```

`PREFIX` and `XDG_DATA_HOME` must be absolute paths. `install.sh` places the
binary in `$PREFIX/bin` (default `$HOME/.local/bin`) and installs the official
`com.fastconv.Fastconv.desktop` entry plus the 128×128 `fastconv-icon.png`
under `$XDG_DATA_HOME` (default `$HOME/.local/share`). The branding module
embeds the official 256×256 PNG header logo (`assets/fastconv.png`) and the
derived 128×128 square `assets/fastconv-icon.png` taskbar/window icon: the
mark's transparent margins are trimmed, the result is scaled aspect-preserving
and centered on a transparent canvas. A `currentColor` SVG mark in
`src/icons.rs` is the vector fallback for the header logo when its embedded
PNG cannot be decoded; a failed taskbar icon decode leaves the window icon
unset. Wayland ignores a winit window icon: the compositor matches the
taskbar entry by the `com.fastconv.Fastconv` application ID set in
`window_settings()`, so the desktop entry and icon file must use that same
name. On X11, iced passes that one ID as both the `WM_CLASS` instance and
class, so the desktop entry declares `StartupWMClass=com.fastconv.Fastconv`
to keep the window and its launcher a single taskbar entry.

File dialogs use the XDG Desktop Portal through the in-tree D-Bus client
in `src/file_dialog.rs` (std-only session-bus wire protocol, no GTK C
dependencies). Drag-and-drop is supported via Wayland/X11 window events.

## Test & lint

```sh
# Standalone GUI crate
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo check --features nvenc

# Root workspace (from the repository root)
cargo xtask verify
```

The tests are fully headless: they cover design-token invariants, honest
hardware-badge derivation, FX parsing/validation, observer cancellation and
progress monotonicity, bounded queue semantics, all Frames/Stack option
legality matrices, workspace navigation and drag-and-drop routing, plus real
conversions through the production pipeline — including a Stack → GIF → Frames
round-trip that verifies the numbered `frame_000001.*` files on disk.

## Backend honesty

The hardware badge reports `NVENC` only when host hardware video encoding is
detected **and** the pipeline is compiled with NVENC support. Otherwise it
reports `CPU` with the concrete reason. Selecting NVENC in the task toolbar or
the Stack tab passes `HardwareBackend::Gpu(GpuBackend::Nvenc)` straight to the
pipeline; a failed GPU setup is an error, never a silent CPU fallback. Frame
extraction has no GPU path and rejects every GPU backend explicitly.
