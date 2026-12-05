# fastconv — COSMIC desktop GUI (Linux)

A native COSMIC-styled desktop front-end for `fastconv`. The binary and package
are named **`fastconv-cosmic`** (library crate: `fastconv_cosmic`). It calls
`fastconv-domain`, `fastconv-probe`, `fastconv-pipeline`, and `fastconv-filters`
directly in Rust: no `ffmpeg`, `ffprobe`, or `fastconv` subprocess is ever
spawned.

The crate is a **standalone workspace** (it has its own `[workspace]` table and
is `exclude`d from the root workspace) so its iced/wgpu dependency tree never
touches the root `Cargo.lock`.

## Build & run

```sh
# From this directory
cargo build --release
cargo run --release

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
binary in `$PREFIX/bin` (default `$HOME/.local/bin`) and installs
`com.fastconv.Fastconv.desktop` plus the 128×128
`fastconv-icon.png` under `$XDG_DATA_HOME` (default `$HOME/.local/share`).
Wayland ignores a winit window icon: the compositor matches the taskbar entry
by the `com.fastconv.Fastconv` application ID set in `window_settings()`, so
the desktop entry and icon file must use that same name.

File dialogs use the XDG Desktop Portal (`rfd` with `xdg-portal`, no GTK C
dependencies). Drag-and-drop is supported via Wayland/X11 window events.

## Test & lint

```sh
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

The tests are fully headless: they cover design-token invariants, honest
hardware-badge derivation, FX parsing/validation, observer cancellation and
progress monotonicity, bounded queue semantics, and a real PNG conversion
through the production `runner` (with a spatial filter enabled).

## Backend honesty

The hardware badge reports `NVENC` only when host hardware video encoding is
detected **and** the pipeline is compiled with NVENC support. Otherwise it
reports `CPU` with the concrete reason. Selecting NVENC in the task toolbar
passes `HardwareBackend::Gpu(GpuBackend::Nvenc)` straight to the pipeline; a
failed GPU setup is an error, never a silent CPU fallback.
