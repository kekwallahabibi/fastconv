# fastconv — engineering rules

`fastconv` is a Rust CPU/GPU media converter. Keep the architecture flat, explicit, provably correct.

## Crate routing & allowed workspace deps

| Crate | Path | Role | Allowed workspace deps |
| :--- | :--- | :--- | :--- |
| `fastconv-domain` | `crates/domain` | Pure data models, invariants, error enums (no I/O, GPU or FFmpeg) | none |
| `fastconv-probe` | `crates/probe` | System boundary: parse and validate external input (files, media headers, HW detection) | `fastconv-domain`, `fc-*` leaf foundations |
| `fastconv-pipeline` | `crates/pipeline` | Concrete CPU/GPU backends for validated `ExecutionPlan`s | `fastconv-domain`, `fc-*` leaf foundations |
| `fastconv-filters` | `crates/filters` | Spatial/temporal/audio filter chains & pixel/sample transforms | `fastconv-domain`, `fc-*` leaf foundations |
| `fastconv-cli` (`fastconv`) | `crates/cli` | Thin binary orchestrating `probe` → `domain` → `pipeline` | `fastconv-domain`, `fastconv-probe`, `fastconv-pipeline` |
| `fastconv-fx` | `crates/fx-cli` | Filter-extended CLI binary (`probe` → `domain` → `filters` → `pipeline`) | `fastconv-domain`, `fastconv-probe`, `fastconv-pipeline`, `fastconv-filters`, `fc-*` leaf foundations |
| `fastconv-ffi` | `crates/ffi` | Workspace-excluded UniFFI bridge for mobile/external callers | `fastconv-domain`, `fastconv-probe`, `fastconv-pipeline`, `fastconv-filters`, `fc-*` leaf foundations |
| `fc-*` leaf crates | `crates/deps/fc-<slug>` | Zero-external-dependency foundations (e.g. `fc-wav`, `fc-png`, `fc-jpeg-dec`) | only lower `fc-*` foundations; never `fastconv-*`, `ffi` or `xtask` |
| `xtask` | `xtask` | Local automation (`cargo xtask verify`, `gen-fixtures`, `bench`) | `fastconv-domain`, `fastconv-probe`, `fc-*` leaf foundations |

## Hard invariants

1. **Not an FFmpeg wrapper.** Never spawn `ffmpeg`/`ffprobe` in `crates/`. `ffmpeg` is allowed only in `xtask` as an external benchmark opponent and for synthetic video fixtures — to measure the baseline our native Rust + CPU/GPU path must beat.
2. **Make illegal states unrepresentable.** Use narrow enums and validated constructors instead of stacked booleans/`Option`s (e.g. `ExecutionPlan::GpuZeroCopy` must reject CPU filters and audio).
3. **Boundary discipline.** Parse and validate external input (CLI args, filesystem, media headers, driver/system APIs) exactly once in `crates/probe`. From `crates/domain` onward only valid types exist.
4. **Laziness protocol.** No trait, wrapper or layer for a single caller; no speculative hooks. Comment only the *why* of real driver/codec/OS quirks.
5. **Prove it works.** A task is done only when `cargo xtask verify` is fully green. Conversions and optimizations also need real throughput (FPS / MB/s), target format and the actual hardware path demonstrated on `fixtures/`.
6. **Fix root causes.** No silent fallbacks (especially no silent CPU fallback on failed GPU setup), no `let _ = ...`, no workarounds masking driver/parser bugs.
7. **Lints.** Workspace lints (`unsafe_code = "forbid"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `pedantic = "warn"`) apply everywhere. No local `#[allow(...)]` without a documented, compelling reason. Documented exceptions: the in-tree dynamic loader `crates/pipeline/src/gpu/dynlib.rs` wraps `dlopen`/`dlsym`/`dlclose`/`dlerror` behind a lifetime-bound RAII API with narrowly scoped, reasoned `#[allow(unsafe_code, reason = ...)]`, and is compiled only for `--features nvenc` or Android `mediacodec` builds (default builds never compile it); the Android-only NDK boundary in `crates/pipeline/src/gpu/mediacodec.rs` uses narrowly scoped `#[allow(unsafe_code, reason = ...)]` for in-tree `dynlib` symbol resolution and exact NDK C calls; it compiles only under `target_os = "android"` with `--features mediacodec`, and all other builds (including Linux with that feature) keep `forbid(unsafe_code)`. The isolated `crates/ffi` crate allows `unsafe_code = "deny"` with two documented local allows for the caller-owned FD bridge and UniFFI-generated scaffolding; no other crate may relax the rule.
8. **License policy (default build).** `fastconv` is **AGPL-3.0-only** (`LICENSE`). The default dependency tree allows permissive licenses (MIT, Apache-2.0, BSD-2/3-Clause, Zlib, ISC, Unlicense, CC0, MPL-2.0) and AGPL-compatible copyleft (AGPL-3.0, GPL-3.0, LGPL-3.0, including dual licenses like `AGPL-3.0-only OR Commercial`). Forbidden: missing/unknown licenses, purely proprietary or non-commercial-without-AGPL licenses, and incompatible copyleft (e.g. `GPL-2.0-only`). `cargo xtask verify` checks `cargo metadata` and fails on violations.
9. **Fair benchmarks (no preset cheating).** Do not win by dropping compression or quality while `ffmpeg` runs its slow default. Compare the same compression class for lossless formats (both Deflate, or both uncompressed/PackBits). For lossy formats (AVIF, JXL, WebP, JPEG), keep file size and PSNR in a comparable range — no 5–10x larger output just to make the bar faster. Cap worker concurrency for memory-hungry 4K codecs (AVIF/JXL): no 3+ GB peak RAM for marginal speed gains.
10. **Help text tracks implementation.** Every CLI command, flag, format, codec, and backend has `--help` text matching what is actually implemented. Add or remove a feature, update every help string mentioning it in the same change. `--help` never advertises a removed format or flag. Each command gets its own `help_text` entry; none falls back to generic usage.
11. **Placement & labelling.** Every verify/bench claim names its host, `ffmpeg -version`, and feature set (1,380 default vs 900 `--features nvenc` tests). Canonical `STATE.md` numbers come only from a SCHWARZBAER2-class host (i7-6700 + RTX 2060, ffmpeg n9.1); laptop numbers (ffmpeg 6.1.1, no NVIDIA) are local-dev evidence for PR bodies only, never the canonical table. Builds/`CARGO_TARGET_DIR` never live on CIFS/NAS; the NAS holds only the shared clone, shared fixtures, Noteboards, and evidence dumps.

## Subsystem & Review-Prevention Rules

Before editing any subsystem and again before PR handoff, read the matching `R-*` sections in [`RULES.md`](RULES.md) (via its Quick Lookup table). `RULES.md` distills recurring defects caught across CodeRabbit, Macroscope, agent OCR, and Phase-B Behavioral Verifiers across PRs #1–#110. Every issue confirmed during `$babysit` must also be folded back into `RULES.md` as a rule (or an extension of one) before handback, per `R-PROC-01`.

## Git workflow

No direct changes or commits on `main`. Before and after every task:
1. **Check the branch:** `git branch --show-current` before any code edit.
2. **Create a branch:** if on `main`, first `git checkout -b feat/<short-name>` or `fix/<short-name>`.
3. **Verify & PR:** merge every feature and fix via PR only after green `cargo xtask verify`. Use the project skills in `.agents/skills/` (`rust-architecture`, `prove-it-works`) and global skills in `~/.agents/skills/` (`orchestrate`, `benchmark`, `babysit`, `cleanuptree`, `queue-features`, `rebenchmark-main`).
4. **Clean up after merge:** `git checkout main`, `git pull`, `git branch -d <branch>`.

Note: a local `.git/hooks/pre-commit` hook also blocks accidental commits on `main`.

## Model & delegation discipline

- **Decisions vs loops:** use expensive/limited models for decisions, architecture, deep performance audits and final diff reviews (1–2 turns). Cheap/unlimited models do the loops: coding, compiling, Clippy/pedantic sweeps, tests, fixtures, benchmarks, rebases, merge conflicts, PR babysitting.
- **Hardware topology & placement:** botop1-HP (coordinator, GUI builds, pipeline-heavy work) and botop2-MD (light-crate/research/verify slots; 5.7 GiB RAM, swaps under pipeline builds) are the 24/7 hosts; SCHWARZBAER2 (`8e349479-3951-48fa-94ad-4465ab2f3241`, usually **off** — energy cost, Arch maintenance) is the occasional canonical-bench/NVENC host; Diskstation0 (`~/NASDaten/Bo/Code/fastconv`, mounted on all three) is the shared-clone/fixtures/Noteboard standard. Pin every worker slot to a host via `target.environmentId` in the 000-contract: Tier pools split 2+2 across the laptops, `CARGO_BUILD_JOBS=2` per worker on either laptop (botop2 scoped crates only), GUI slices pinned to botop1. `sccache` is per-host local (install with `cargo install sccache --locked` if missing; never on CIFS).
- **Architect → worker → reviewer:** the expensive model designs the plan/APIs and delegates implementation to a cheap model in an isolated worktree (`isolation: worktree`) with exact paths, crate APIs and edge cases. The cheap model runs `cargo xtask verify` (never parallel benchmarks across worktrees). The expensive model reviews the resulting diff before merge.
- **Benchmark handoff → separate worker:** performance, codec or conversion changes (including codec swaps and release-profile changes) also get a dedicated top-level `opencode-go/hy4-flash` thread running `$benchmark` (fair `cargo xtask bench` / `--audio` head-to-head → validated numbers in `STATE.md`) before the `$babysit` PR thread. Run the two threads serially, never concurrently. Only `perf_impact: no` changes are exempt: unwired scaffolds, bit-identical FFI/UI plumbing, or docs-only updates. Pin `$benchmark` to SCHWARZBAER2's environment; if it is offline, do **not** block the queue — run a laptop-local bench, record numbers in the PR body only (labelled non-canonical), set ledger `benchmark_deferred: true`, and batch-refresh `STATE.md` via `$rebenchmark-main` when SCHWARZBAER2 returns. Always measure a clean committed SHA before recording `STATE.md` numbers; correctness failures (red verify, failed PSNR/validation) still block.
- **PR hygiene (mandatory):** never merge while GitHub CI or CodeRabbit is still running; resolve every CodeRabbit thread before merge (`0 unresolved`); only after green CI and finished CodeRabbit, squash-merge, update `main`, delete the local branch/worktree.
- **Pre-PR hardening (especially cheap models):** apply [`RULES.md`](RULES.md) for all touched subsystems—cap allocations before `Vec::resize`; exclusive atomic staging (`create_new(true)` everywhere, `.mode(0o600)`/`OpenOptionsExt` behind `#[cfg(unix)]`); reject path aliases in `probe`; never swallow decode errors; buffer file I/O (`BufWriter`/reusable buffers). Regenerate `apps/linux-cosmic/Cargo.lock` on every shared-crate dependency change, and run `cargo fmt --all -- --check` plus target/feature-gated `clippy` (Android/NVENC).
- **Babysitting is never a subagent:** `$babysit` (and any PR watch) runs in a top-level thread of the executing model — delegated children cannot hold PR watches.
- **Read-only spelunking:** when the expensive model needs crate-API facts from `~/.cargo/registry/src` or a large refactor, delegate a read-only researcher that returns a compact report with line numbers — keeps the expensive model's context small.
