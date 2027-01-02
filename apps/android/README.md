# fastconv for Android

Native Android front end for the [fastconv](../../docs/android-ffi.md) Rust media engine.
The app is a thin Kotlin/Compose shell around the in-tree JNI bridge in
[`crates/ffi`](../../crates/ffi).

## Architecture

| Layer | Location | Responsibility |
| :--- | :--- | :--- |
| Native engine | `crates/ffi`, `crates/pipeline` | Rust conversion pipeline exposed through the hand-written JNI/JSON binding layer |
| Bridge | `app/src/main/java/com/fastconv/android/SafMediaBridge.kt` | SAF documents ⇄ native descriptors/paths, staging, write-back |
| Target writer | `SafTargetWriter.kt` | Publishes staged files to document, tree and MediaStore targets; applies the collision strategy |
| Intake/routing | `IoRouting.kt`, `DocumentIdentity.kt` | Pure routing and identity rules (JVM-tested) |
| Workspaces | `ui/convert`, `ui/frames`, `ui/stack` | Queue, frame extraction and image stacking ViewModels + screens |
| Settings | `ui/settings`, `data/` | DataStore-backed preferences, memory budget, hardware snapshot |
| History | `data/HistoryRepository.kt`, `ui/history` | Recent conversions with Open/Share/delete |
| Diagnostics | `data/BreadcrumbStore.kt`, `data/CrashReport.kt`, `ui/settings/DiagnosticsSection.kt` | Bounded breadcrumb log + previous-exit detection + plain-text crash report export |

The Kotlin JNI bindings live in `app/src/main/java/uniffi/fastconv_ffi/fastconv_ffi.kt`
(package name retained from the former generator so call sites are unchanged)
and are committed source; `scripts/build-native.sh` verifies them but does not
generate them. See [`docs/android-ffi.md`](../../docs/android-ffi.md).

Production conversions never spawn FFmpeg; only the debug benchmark menu
runs an ffmpeg binary for its live contender and fixture generation — the
bundled static debug build when staged, otherwise a user-supplied one
(release builds never bundle ffmpeg).

## Theming (Material 3 Expressive)

`FastconvTheme` resolves the persisted theme against the system state and
installs the expressive shape, type and semantic-color tokens as composition
locals. Three Theme Studio identities are offered:

- **Material You Dynamic** – the platform palette on API 31+, fastconv's own
  teal/cyan expressive palette below it, with a Light/Dark/System selector.
- **Sleek White** – fixed light brand palette.
- **Sleek Dark** – fixed dark brand palette.

Color-scheme changes cross-fade with a spring animation; `LocalReducedMotion`
(derived from the system animator duration scale) disables it. Settings,
output/storage, memory budget and the collapsible Hardware & Codecs card all
render from one `SettingsUiState` snapshot.

## Building

Requirements: Rust stable with the Android targets
(`rustup target add aarch64-linux-android`, plus `x86_64-linux-android` for
`--abi all`), Android SDK with an NDK, JDK 17+ (the 2026-12-15 size audit used
JDK 21), and Gradle 8.11.1 for the one-time wrapper bootstrap (the wrapper JAR
is not committed; afterwards `./gradlew` works).

The `x86_64` ABI build also needs **NASM 2.15.0 or newer** on `PATH` for the
`rav1e`/`ravd` assembly (the script prepends `$HOME/.local/bin` when present);
an `arm64-v8a`-only build does not.

Two native profiles are available through `scripts/build-native.sh` and
`scripts/build-apk.sh`:

- **Default** (also `--full`): `all-codecs,mediacodec` - full desktop format
  parity.
- **`--slim`**: `mobile-99-hw,mediacodec` - hardware-only mobile profile: no
  CPU video encoders and no JXL/AVIF/HEIC encoders.

```bash
# Cross-compile the native library (the Kotlin bindings are in-tree source)
./apps/android/scripts/build-native.sh --abi arm64-v8a          # default full
./apps/android/scripts/build-native.sh --abi all --slim         # slim, both ABIs

# Or build a complete APK (prints ABI(s), size and SHA256)
./apps/android/scripts/build-apk.sh                  # default full, debug, arm64-v8a
./apps/android/scripts/build-apk.sh --full --abi all # explicit full alias, every ABI
./apps/android/scripts/build-apk.sh --slim --abi x86_64 --debug
./apps/android/scripts/build-apk.sh --abi arm64-v8a --release
```

## Format matrix

Capabilities are compiled in, so the UI only offers what the built library can
actually encode:

| Family | Default (`all-codecs,mediacodec`) | `--slim` (`mobile-99-hw,mediacodec`) |
| :--- | :--- | :--- |
| Still images (12 / 4) | png, jpeg, webp, gif, bmp, qoi, tiff, jxl, avif, heic, ico, pnm | png, jpeg, webp, gif |
| Animated (6 / 3) | gif, webp, apng, jxl, avif, heic | gif, webp, apng |
| Audio (9 / 7) | wav, flac, opus, ogg, mp3, aac, m4a, aiff, alac | wav, flac, opus, ogg, mp3, aac, m4a |
| Video containers (6 / 4) | mp4, mkv, webm, mov, avi, ts | mp4, mkv, webm, mov |
| Video codecs | CPU decode h264/hevc/av1/vp9 (+mjpeg), CPU encode h264/av1/vp9 (+mjpeg), MediaCodec hardware backend | CPU decode av1 (+mjpeg), CPU encode mjpeg, MediaCodec hardware backend |

## Measured sizes (2026-12-15, NDK 28.2, API 26, `release-mobile`)

Exact bytes, MiB and deltas, plus `file` stripped confirmation, are in
[`docs/mobile-size-audit.md`](../../docs/mobile-size-audit.md#android-abi-and-apk-sizes-measured-2026-12-15-botop2-md).

| Artifact | `--slim` | Default |
| :--- | --: | --: |
| `arm64-v8a` `libfastconv_ffi.so` | 15,545,304 B (14.83 MiB) | 27,832,760 B (26.54 MiB) |
| `x86_64` `libfastconv_ffi.so` | 21,221,696 B (20.24 MiB) | 37,531,352 B (35.79 MiB) |
| `arm64-v8a` release APK (unsigned) | 18,129,528 B (17.29 MiB) | 30,417,528 B (29.01 MiB) |
| `x86_64` debug APK | 34,490,296 B (32.89 MiB) | 72,038,063 B (68.70 MiB) |

The Gradle app itself is standalone (not part of the Cargo workspace):

```bash
cd apps/android
./gradlew testDebugUnitTest lintDebug assembleDebug --no-daemon
```

The debug APK lands in `app/build/outputs/apk/debug/app-debug.apk`. The
default release build has no signing config, so it is written as
`app/build/outputs/apk/release/app-release-unsigned.apk` and must be signed
before installing.

## Sideloading

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The debug build is unminified; the release build is minified with the
project's ProGuard rules. Only ABIs whose `libfastconv_ffi.so` was actually
built are packaged.

## Tests

JVM unit tests (no emulator needed) cover the pure core: routing/identity,
collision resolution, memory-budget mapping, history persistence and the
settings/hardware state machines.

```bash
cd apps/android && ./gradlew testDebugUnitTest --no-daemon
```

## Crash reports

Settings → **Diagnostics & crash reports** exports a plain-text report
(**Copy** or **Share**) built from three bounded sources:

- a breadcrumb ring buffer (200 entries / 64 KiB max, oldest dropped first)
  persisted to app-private internal storage (`crash-reports/breadcrumbs.log`).
  Conversions (start/complete/fail/cancel), settings changes, app launches,
  benchmark runs and previous-exit detections are recorded as timestamped
  summaries: operation kind, parameter summary and result/error only - no file
  contents, no URIs, no display names;
- the previous process exit from `ActivityManager.getHistoricalProcessExitReasons`
  (API 30+), shown once per abnormal exit as a non-blocking banner
  (crash / crash-native / signaled / ANR / low-memory / initialization failure);
- device and build facts: model, Android version/SDK, app version, ABIs.

Honest limits, stated in the report and on the card: full logcat and native
tombstones are not readable by the app on modern Android (`READ_LOGS` is not
available to regular apps), and no native signal handler is installed - the
system handles native crashes itself, so the exit reason plus breadcrumbs are
the evidence available. Writes run on IO dispatchers; the main thread only
touches the in-memory ring.

## Debug benchmark menu

Debug builds (`BuildConfig.DEBUG`) get an extra **Bench** tab that compares
fastconv against a device ffmpeg binary on identical generated inputs:
warm-up + N repeats per engine, median/min/max wall time, output size, an
objective validation (dimensions, duration, PSNR/exact pixels), a speedup row
and a copy/share/export plain-text report.

The same tab also has a **one-click suite** ("Run full suite"): every feature
row runs sequentially on device, median-of-3 timed repeats per row, with
untimed decode-back validation per row (image to PNG dimensions via the
fastconv decode-back, audio to WAV sample-rate/channels/duration from the WAV
header, video via the fastconv probe plus the platform retriever when it can
read the container, frame extraction via count + decoded dimensions).
Fixtures are generated in-app: 512x384 PNG, 2 s WAV, 3 x 320x240 frames; the
JPEG still and the MP4 clip are derived with fastconv itself (`stackImages`
to MP4). The audio+video clip for the extraction rows is generated with the
discovered ffmpeg when one is present; without one those rows fail with
that concrete setup reason.

**Bundled debug ffmpeg.** Debug builds stage the newest upstream ffmpeg
release (resolved from ffmpeg.org at build time, GPG-verified against the
pinned FFmpeg release signing key, built static for bionic with x264,
LAME, Opus, libwebp and SVT-AV1) via `scripts/build-debug-ffmpeg.sh`,
hooked into `mergeDebugNativeLibs` by the `stageBundledDebugFfmpeg` Gradle
task. It lands in the debug-only generated `jniLibs` source set, so the
debug manifest's `extractNativeLibs=true` unpacks it into the native
library directory — the one app-owned location Android lets the app
execute from. Discovery therefore finds the bundled binary **first** in
debug builds; a user-supplied binary (typed/picked path, app external
files, `/data/local/tmp`, PATH) is only used when the bundled one is
absent or unusable. Every row/report labels the binary `bundled (debug
build, ffmpeg <version>)` or `user-supplied` with the version line its
probe actually printed. Release builds never bundle ffmpeg (the benchmark
menu is debug-only) and keep user-supplied discovery only. Local builds
without network can opt out with `-PfastconvBundleFfmpeg=false`, which
removes any staged binaries and restores pure user-supplied discovery.
The build cache (downloads, sources, per-ABI build trees, stamps) lives
under `~/.cache/fastconv-android-ffmpeg` and is never committed.

The suite has a **source selector** (Both / fastconv only / ffmpeg only;
defaults to Both when a usable binary is found, fastconv only otherwise,
until the user chooses explicitly). The live ffmpeg side runs the
discovered binary (bundled debug build when staged, otherwise
user-supplied) on the same generated inputs, median-of-3 with a per-run timeout and bounded captured output, rows
grouped per row (fastconv repeats+validation, then ffmpeg repeats+
validation) and sequential throughout. The stored ffmpeg column is unchanged:
stored medians from the canonical STATE.md `xtask bench` tables
(SCHWARZBAER2, i7-6700 + RTX 2060, ffmpeg n9.1, 2026-12-09 @ `5ddcf9c`),
shipped as `app/src/debug/assets/benchmark_reference.json`. Stored `ref/device`
is a cross-workload scale indicator shown only while no live ffmpeg median
exists for the row (labelled "stored reference"); the **live speedup** appears
only when both sides completed all repeats on the same input. Rows with no
canonical desktop row show "no reference" instead of an invented ratio.
Results export as text and JSON (copy/share, plus `suite-report.txt`/
`suite-results.json` in the suite run directory) including source mode,
dispatch kind, binary path and `ffmpeg -version` first line. A failed row
never aborts the suite.

### Suite dispatch coverage (B–G)

Beyond the original direct conversion rows, the suite covers the whole
conversion surface through the real user entry paths, so a dispatch-level
crash (e.g. changing speed flipping `ConvertOptions.wantsVideoTranscode`)
is caught by the suite rather than by users:

- **fx/speed**: video speed 2x transcode (temporal speed filter alone
  flips the factory to transcode), unity-speed transcode and a default-options
  remux control; audio speed 2x and 0.5x rows with duration-scaled validation.
- **stack→video**: frame sequence to MP4 (H.264) and MOV (MJPEG) via
  `StackImages` requests in the Stack workspace's shape.
- **video→frames**: `ExtractFrames` requests (Frames workspace shape) to PNG
  and JPEG, validated by frame count and decoded dimensions.
- **video→audio**: AAC and MP3 extraction via the Convert factory's
  audio-extraction dispatch (`ConvertAudio` from a VIDEO job).
- **encoding variants**: JPEG quality 30/95, lossless WebP, MP3 64 kbit/s,
  video bitrate 400 kbit/s, and explicit CPU hw-decode rows alongside the
  existing defaults. (Faststart has no UI control in this app, so there is
  deliberately no faststart row.)

Factory rows build their request through `ConversionRequestFactory` with
compiled capabilities and execute it through a Path-endpoint executor
mirroring `SafMediaBridge.callNative` variant-for-variant; SAF
staging/write-back is bypassed deliberately because suite fixtures are
app-cache files. Each row's report line names its dispatch kind.

### Crash safety

Before each row executes, the suite persists a `suite_row_started`
breadcrumb inline (`BreadcrumbStore.recordAndPersist`, BENCHMARK category,
path-free: row id, index, source, dispatch label), and records
`suite_finished` at the end. A native crash mid-suite therefore surfaces
on relaunch as an abnormal previous exit (the diagnostics banner) whose
last benchmark breadcrumb names the crashing row. In-process row errors
still never abort the suite; process death is the only abort and it
leaves this evidence.

| Piece | Location |
| :--- | :--- |
| Release-safe seam (interface + `ServiceLoader` registry, cached) | `app/src/main/java/com/fastconv/android/ui/benchmark/BenchmarkFeature.kt` |
| Debug implementation, screen wiring | `app/src/debug/java/com/fastconv/android/ui/benchmark/` |
| Pure logic (stats, presets, report, PSNR, ffmpeg argv) + tests | same tree, `app/src/testDebug/java/com/fastconv/android/ui/benchmark/` |
| One-click suite (rows, runner, validation, reference table) | `BenchmarkSuite.kt`, `BenchmarkSuiteRunner.kt`, `BenchmarkSuiteValidation.kt`, `BenchmarkReference.kt` (same debug tree) |
| Stored ffmpeg reference asset (provenance + STATE.md medians) | `app/src/debug/assets/benchmark_reference.json` |
| Debug strings | `app/src/debug/res/values/strings.xml` |
| Service registration | `app/src/debug/resources/META-INF/services/com.fastconv.android.ui.benchmark.BenchmarkFeature` |
| Bundled debug ffmpeg (staged at build time, never committed) | `scripts/build-debug-ffmpeg.sh` → `app/build/generated/debugFfmpeg/jniLibs/<abi>/libffmpeg.so` (a manually dropped binary under `app/src/debug/jniLibs/<abi>/` still works when rebuilding with `-PfastconvBundleFfmpeg=false`, so staging does not add a second `libffmpeg.so` for the same ABI) |

Main code never imports the debug implementation. `AdaptiveNavigation`
appends the destination only when `BuildConfig.DEBUG` and the registry found a
feature; release APKs contain the interface and registry only - no
implementation, no ffmpeg asset.

### ffmpeg on the device

The benchmark never skips the ffmpeg contender silently. The documented
search order, first valid hit wins, is:

1. `<nativeLibraryDir>/libffmpeg.so` — the bundled debug binary staged by
   `scripts/build-debug-ffmpeg.sh` into the debug-only generated jniLibs
   source set (or dropped manually under `app/src/debug/jniLibs/<abi>/`, which requires `-PfastconvBundleFfmpeg=false` to avoid duplicate native library entries);
   the debug manifest sets `extractNativeLibs="true"` so the platform
   unpacks it there,
2. the user-supplied path (typed, or picked through the SAF picker and
   persisted across launches),
3. `ffmpeg` in the app external files directory,
4. `/data/local/tmp/ffmpeg` (only if the device permits executing from there),
5. `ffmpeg` found by scanning the process `PATH`.

Release builds never bundle ffmpeg: the benchmark code lives in
`src/debug`, so a release APK contains no benchmark menu and no ffmpeg.
A debug build made with `-PfastconvBundleFfmpeg=false` stages nothing (a
manually dropped `src/debug/jniLibs` binary is still packaged and discovered
as bundled), so without one it falls back to user-supplied discovery
(items 2–5).
Every accepted binary is labelled in the report (and the setup card) as
bundled (`bundled (debug build, ffmpeg <version>)`) or user-supplied, with
the `-version` first line recorded only when the probe actually ran.

Why the native library directory: on API 29+ an app cannot `execve()` a binary
stored in its own data directory, so extracting an asset into `filesDir` - the
previous route - could never work. `nativeLibraryDir` is the one app-owned
location the platform still allows to execute.

Detection is stricter than "file exists and is executable": each candidate is
checked for the exec bit, its ELF `e_machine` must map to one of the device's
`Build.SUPPORTED_ABIS`, and `ffmpeg -version` must exit 0 and print an
`ffmpeg version ...` line. The setup card shows the first valid hit with its
version line and source, or the primary rejection with path and detail (not
found / not executable / wrong ABI / version failed); a typed path gets the
same verdict inline under the field.

Without any hit the ffmpeg card shows install instructions and Run stays
disabled in comparison mode. For a quick emulator push:

```bash
adb push ffmpeg /data/local/tmp/ffmpeg && adb shell chmod 755 /data/local/tmp/ffmpeg
```

The **Pick binary** button opens the system file picker (`OpenDocument`). SAF
Uris often have no filesystem path: the screen resolves the plain path or the
provider's `_data` column and shows an inline error when neither works instead
of silently ignoring the pick. Even a resolved pick usually lives in a provider
directory the app cannot execute from on API 29+, which the setup card reports
instead of pretending the file is usable.

**fastconv-only mode** (mode chips above Run) runs the fastconv contender alone
when no ffmpeg is available. It is always explicit: results, report header and
the validation list say `ffmpeg skipped (fastconv-only mode)`, the speedup is
`n/a`, and no PSNR/exactness cross-check is faked. The video fixture is still
generated by ffmpeg, so that combination stays blocked with an inline reason.

Do not commit the binary; `jniLibs` only carries a README.
`ffprobe` is optional and is only accepted from the same directory as the
selected ffmpeg (plain `ffprobe` or `libffprobe.so`); otherwise the report
labels duration/dimension probes "ffprobe-style (MediaMetadataRetriever)".

### Fairness mapping to `xtask bench`

Fixtures are the same media kinds as `xtask/src/fixtures.rs`, but emulator
sized on purpose (512x384 stills, 2 s audio, 320x240/2 s video, 3-frame
sequences instead of 4K batches). Presets mirror the head-to-head suite in
`xtask/src/bench.rs`:

| Android preset | xtask bench equivalent |
| :--- | :--- |
| PNG to WebP lossless | `png_to_webp` (lossless class instead of q=80) |
| PNG to JPEG quality 85 | `png_to_jpeg` (fastconv q=80 vs mjpeg `-q:v 3`; the scales are not numerically equal, the report says so) |
| PNG to PNG lossless | `webp_to_png` decoder round trip (same lossless class) |
| PNG to QOI | `png_to_qoi` (`-c:v qoi`) |
| WAV to MP3 192k | `audio_60s_wav_to_opus` style audio transcode, MP3 at a fixed bitrate |
| MOV to MKV remux | stream copy, no desktop equivalent (container write only) |
| Frames to animated GIF | `stackImages` animation class |
| Frames to animated WebP | `stackImages` animation class |

Suite rows map to the same canonical tables by workload id
(`png_to_jpeg`, `png_to_webp`, `png_to_avif`, `audio_60s_wav_to_flac`,
`audio_60s_wav_to_aac`, `audio_60s_wav_to_opus`, `audio_60s_wav_to_mp3`,
`remux_mp4_to_mkv` in `benchmark_reference.json`); the three rows without a
canonical counterpart deliberately carry no reference.

### On the emulator

```bash
cd apps/android
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Open the **Bench** tab, pick a fixture and preset, adjust warm-up/repeats, run,
then Copy or Share the report (it is also written to
`<cacheDir>/benchmark/run-<timestamp>/report.txt`).

## License

`fastconv` is licensed under **AGPL-3.0-only**; see [`LICENSE`](../../LICENSE).
