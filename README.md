# fastconv

A Rust CPU/GPU media converter with a flat, explicit, provably correct architecture — built with strict workspace lints (`unsafe_code = "forbid"` by default, no `unwrap`/`expect`/`panic`), zero FFmpeg wrapper calls in `crates/`, and 31 in-tree zero-dependency `fc-*` codec/container leaf crates alongside minimal external dependencies.

> **Status:** Active implementation on `main` — CLI (`fastconv` and `fastconv-fx`), 31 in-tree `fc-*` crates, native Linux COSMIC desktop GUI, and native Android (Kotlin/Compose + JNI) app. See [`STATE.md`](STATE.md) for current snapshots and historical benchmark provenance.

## Architecture

| Component | Path | Role |
| :--- | :--- | :--- |
| `fastconv-domain` | [`crates/domain`](crates/domain) | Pure data models, invariants, and error enums (no I/O, GPU, or FFmpeg) |
| `fastconv-probe` | [`crates/probe`](crates/probe) | System boundary: parse and validate external inputs, headers, and hardware once |
| `fastconv-pipeline` | [`crates/pipeline`](crates/pipeline) | Concrete CPU/GPU backends for validated execution plans (optional `nvenc` / `mediacodec`) |
| `fastconv-filters` | [`crates/filters`](crates/filters) | Spatial, temporal, and audio filter chains & pixel/sample transforms |
| `fastconv-cli` (`fastconv`) | [`crates/cli`](crates/cli) | Thin CLI orchestrating `probe` → `domain` → `pipeline` (`probe`, `convert`, `image`, `audio`, `remux`, `video`, `frames`, `stack`) |
| `fastconv-fx` | [`crates/fx-cli`](crates/fx-cli) | Filter-extended CLI (`probe` → `domain` → `filters` → `pipeline`) |
| `fc-*` leaf crates (31) | [`crates/deps/`](crates/deps) | Zero-external-dependency codecs, containers, muxers, resizers, and resamplers |
| `fastconv-ffi` | [`crates/ffi`](crates/ffi) | Excluded JNI/C-ABI bridge for mobile/external callers ([`docs/android-ffi.md`](docs/android-ffi.md)) |
| `fastconv-cosmic` | [`apps/linux-cosmic`](apps/linux-cosmic/README.md) | Excluded standalone Linux COSMIC desktop GUI (iced/wgpu) |
| Android app | [`apps/android`](apps/android/README.md) | Standalone Kotlin/Compose front end over `crates/ffi` |
| `xtask` | [`xtask`](xtask) | Automation for verification, fixture generation, and FFmpeg head-to-head benchmarks |

Root-workspace external dependencies outside `fc-*` are intentionally kept small: only `heifer` (pure-Rust HEIC) and temporary `cudarc` (raw CUDA handles under `nvenc`/`nvdec`) in `[workspace.dependencies]`.

## Rules & Guardrails

- [`AGENTS.md`](AGENTS.md) — Crate routing, allowed workspace dependencies, hard invariants #1–#11, git workflow, and delegation rules.
- [`RULES.md`](RULES.md) — Concrete, verifiable subsystem & review-prevention rules (`R-MEM-*`, `R-CORE-*`, `R-CODEC-*`, `R-MEDIA-*`, `R-IO-*`, `R-GPU-*`, `R-CLI-*`, `R-COSMIC-*`, `R-ANDROID-*`, `R-BUILD-*`, `R-PROC-01`).
- [`STATE.md`](STATE.md) — Snapshot status, CLI/format summaries, RAM caps, and benchmark provenance.
- [`Cargo.toml`](Cargo.toml) — Workspace lints (`unsafe_code = "forbid"`, `clippy::pedantic = "warn"`, `unwrap_used`/`expect_used`/`panic`/`todo`/`unimplemented`/`dbg_macro = "deny"`) and `release` / `release-mobile` profiles.
- [`.agents/skills/`](.agents/skills/) — Project skills for coding agents:
  - [`rust-architecture`](.agents/skills/rust-architecture/SKILL.md) — Domain-first crate, type, and CPU/GPU pipeline design checklist.
  - [`prove-it-works`](.agents/skills/prove-it-works/SKILL.md) — Verification, throughput, and hardware-execution proof protocol.
  - [`buildlatest`](.agents/skills/buildlatest/SKILL.md) — Release build helper for the Linux COSMIC GUI (with and without NVENC).
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Linux x86_64 & ARM64 workspace CI (`cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --workspace`).
- [`.github/workflows/android.yml`](.github/workflows/android.yml) — FFI tests, ARM64 native library build, Kotlin binding verification, unit tests, lint, and debug APK build.
- [`docs/android-ffi.md`](docs/android-ffi.md) & [`docs/mobile-size-audit.md`](docs/mobile-size-audit.md) — Android JNI build guide and measured mobile binary sizes.

## Getting Started

1. Run the workspace verification suite (checks no-FFmpeg in `crates/`, reasoned `#[allow(unsafe_code)]`, AGPL-3.0-compatible licenses, `rustfmt`, `clippy -D warnings`, and tests — plus NVENC checks when NVENC libraries are present):
   ```sh
   cargo xtask verify
   ```

2. Build the CLI binaries:
   ```sh
   cargo build --release -p fastconv-cli -p fastconv-fx
   # With native NVIDIA NVENC/NVDEC support:
   cargo build --release -p fastconv-cli -p fastconv-fx --features nvenc
   ```

3. Inspect hardware and run conversions:
   ```sh
   ./target/release/fastconv probe
   ./target/release/fastconv convert input.png output.webp --quality 80
   ./target/release/fastconv help
   ```

4. Generate fixtures and run head-to-head benchmarks against `ffmpeg` (used only in `xtask`, never in `crates/`):
   ```sh
   cargo xtask gen-fixtures
   cargo xtask bench              # 4K image head-to-head
   cargo xtask bench --audio      # audio head-to-head
   cargo xtask bench --audio-speed
   cargo xtask bench --remux
   cargo xtask bench --nvenc
   ```

5. Front ends (excluded from the root workspace; each has its own build guide):
   - Linux COSMIC GUI: [`apps/linux-cosmic/README.md`](apps/linux-cosmic/README.md)
   - Android app: [`apps/android/README.md`](apps/android/README.md)
   - Optional GUI verification harness: `cargo xtask verify-gui --help`

6. Start work on a feature branch (never commit directly to `main`):
   ```sh
   git checkout -b feat/<short-name>
   ```

## License

AGPL-3.0-only — see [`LICENSE`](LICENSE). Default workspace dependencies are verified by `cargo xtask verify` to allow only permissive or AGPL-compatible licenses.
