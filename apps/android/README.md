# fastconv for Android

Native Android front end for the [fastconv](../../docs/android-ffi.md) Rust media engine.
The app is a thin Kotlin/Compose shell around the UniFFI bridge in
[`crates/ffi`](../../crates/ffi); no FFmpeg is spawned on the device.

## Architecture

| Layer | Location | Responsibility |
| :--- | :--- | :--- |
| Native engine | `crates/ffi`, `crates/pipeline` | Rust conversion pipeline exposed through UniFFI |
| Bridge | `app/src/main/java/com/fastconv/android/SafMediaBridge.kt` | SAF documents ⇄ native descriptors/paths, staging, write-back |
| Target writer | `SafTargetWriter.kt` | Publishes staged files to document, tree and MediaStore targets; applies the collision strategy |
| Intake/routing | `IoRouting.kt`, `DocumentIdentity.kt` | Pure routing and identity rules (JVM-tested) |
| Workspaces | `ui/convert`, `ui/frames`, `ui/stack` | Queue, frame extraction and image stacking ViewModels + screens |
| Settings | `ui/settings`, `data/` | DataStore-backed preferences, memory budget, hardware snapshot |
| History | `data/HistoryRepository.kt`, `ui/history` | Recent conversions with Open/Share/delete |

The generated UniFFI bindings live in `app/src/main/java/uniffi/` and are
produced by `scripts/build-native.sh`; they are not committed.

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

On **x86_64 build hosts** the default `all-codecs` profile also needs
**NASM 2.15.0 or newer** on `PATH` (the script prepends `$HOME/.local/bin`
when present). Host binding generation compiles the x86_64 `rav1e` assembly
even for `--abi arm64-v8a`, so this depends on the *build host* architecture,
not on the Android ABI you target. `--slim` does not need NASM.

Two native profiles are available through `scripts/build-native.sh` and
`scripts/build-apk.sh`:

- **Default** (also `--full`): `all-codecs,mediacodec` - full desktop format
  parity.
- **`--slim`**: `mobile-99-hw,mediacodec` - hardware-only mobile profile: no
  CPU video encoders and no JXL/AVIF/HEIC encoders.

```bash
# Generate the Kotlin bindings and cross-compile the native library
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

## License

`fastconv` is licensed under **AGPL-3.0-only**; see [`LICENSE`](../../LICENSE).
