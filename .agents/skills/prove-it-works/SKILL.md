---
name: prove-it-works
description: Use before completing any feature, bugfix or performance tuning in fastconv to objectively prove correctness, throughput and hardware execution.
---

# Prove it works

No task is complete until every relevant proof is backed by real terminal output.

## 1. Static & test verification (mandatory)
From the repo root: `cargo xtask verify`. All three stages must be green:
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace`

### GUI verification (`cargo xtask verify-gui`)
For GUI changes (Linux COSMIC desktop, Android) also run the GUI gate. It builds, lints and unit-tests both front ends, then live-checks the desktop window (via `computer-use-linux`) and the Android emulator (via `adb`/`uiautomator`), validating screenshots are real, non-blank UI frames:

```bash
cargo xtask verify-gui                 # both GUIs, full live checks
cargo xtask verify-gui --linux         # Linux COSMIC GUI only
cargo xtask verify-gui --android       # Android GUI (plus crates/ffi) only
cargo xtask verify-gui --build-only    # build/lint/unit/artifact checks, no live desktop or emulator
```

The live Android check needs the `emulator-up` and `emulator-down` helper scripts: the gate resolves both before it checks whether an emulator is already running, looking on `PATH` and in `$HOME/Android/bin`. Install them there (or extend `PATH`) before running a live Android check; `--build-only` does not need them. The live desktop check needs a graphical session (`DISPLAY`/`WAYLAND_DISPLAY`) and `computer-use-linux`.

Artifacts (screenshots, UI XML dumps, `gui-verify-report.json`) land in `target/gui-verify/<unix-timestamp>/` (a fresh directory per run); override with `--artifacts-dir <PATH>`. `--keep-emulator` leaves an emulator that the gate booted running. The gate never enables NVENC, so it passes on machines without an NVIDIA GPU. **Host labelling (fleet rule):** every verify/bench claim in PR bodies and `STATE.md` names the host, `ffmpeg -version`, and feature set that actually ran (1,380 default vs 900 `--features nvenc`); a laptop-green verify proves the default tier only. Shared bench inputs may come from the NAS fixtures symlink (`~/NASDaten/Bo/Code/fastconv-fixtures/`); canonical STATE.md tables still update only from SCHWARZBAER2-class runs (AGENTS.md invariant #11).

## 2. Real conversion against `fixtures/`
When conversion, probe or pipeline logic changed:
1. Run the real `fastconv` binary on at least one real `fixtures/` input; write output to a temporary, ignored path.
2. Verify the output objectively: exists, non-empty, container, codec, resolution/sample rate, duration, streams (e.g. `ffprobe` or parser output).
3. Exercise error paths explicitly: missing source, identical source/target path, incompatible backend.

## 3. Throughput hillclimb vs baseline
For perf tuning or new backends:
1. Measure a reproducible baseline on the same `fixtures/` before the change (`cargo xtask bench` or a defined timing/throughput command).
2. Measure the exact same scenario after and compare runtime (ms/s), throughput (MB/s) and processing rate (FPS).
3. No measurable gain, or clarity lost without a real speedup → discard the optimization.

## 4. Prove no silent CPU fallback
For every GPU conversion:
1. Record the chosen `ExecutionPlan` (`GpuZeroCopy` with a concrete `GpuBackend`).
2. Check runtime evidence (driver/encoder telemetry, `nvidia-smi`/VAAPI/VideoToolbox metrics, or explicit encoder logs).
3. If the requested GPU is unavailable locally, the run must fail cleanly — never silently switch to CPU.

## 5. Final evidence
Document in the reply (and later the PR): exact commands run; `cargo xtask verify` result; measured before/after values (FPS, MB/s, runtime) and target-format check; explicitly note any hardware checks that could not run locally for lack of a GPU.
