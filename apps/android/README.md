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
`--abi all`), Android SDK with an NDK, JDK 17, and Gradle 8.11.1 for the
one-time wrapper bootstrap (the wrapper JAR is not committed; afterwards
`./gradlew` works).

```bash
# Generate the Kotlin bindings and cross-compile the native library
./apps/android/scripts/build-native.sh --abi arm64-v8a

# Or build a complete APK (prints ABI(s), size and SHA256)
./apps/android/scripts/build-apk.sh                 # slim, debug, arm64-v8a
./apps/android/scripts/build-apk.sh --full --abi all # all codecs, every ABI
```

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
