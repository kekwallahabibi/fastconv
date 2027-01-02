# Android FFI: building `libfastconv_ffi.so` and the Kotlin binding layer

`crates/ffi` is the in-tree JNI/C-ABI bridge between the native `fastconv`
crates and Kotlin callers. It is excluded from the root workspace and keeps
its own lockfile, so every command below targets `crates/ffi/Cargo.toml`
explicitly. The binding layer is fully in-tree — hand-written JNI
scaffolding and JSON dispatch in `crates/ffi/src/jni.rs`/`bridge.rs`/
`json.rs`, plus a maintained Kotlin layer — with no binding-generator or
JNA runtime dependency. Because `crates/ffi` is excluded from the root
workspace, `cargo xtask verify` checks the licence policy of the root
workspace dependency tree only, not this one.

Plain C callers can use the same boundary without JNI:
`fastconv_ffi_invoke` takes a NUL-terminated JSON request and returns a
caller-owned JSON response (release it with `fastconv_ffi_free_string`);
`fastconv_ffi_abi_version()` reports the wire ABI version. Observer
callbacks are JNI-only — the C ABI passes no observer.

## 1. Build the shared library

All commands are serial (one at a time) and use the size-optimised mobile
profile. Sizes of every profile are recorded in
[`mobile-size-audit.md`](mobile-size-audit.md).

```sh
# All codecs and containers.
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile \
    --no-default-features --features all-codecs

# Mobile baseline: PNG/JPEG/WebP/HEIC/AVIF/GIF, the audio baseline, MP4/MOV/MKV/WebM,
# and every pure-Rust CPU video codec.
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile \
    --no-default-features --features mobile-99

# Hardware decode baseline plus the Android MediaCodec backend.
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile \
    --no-default-features --features mobile-99-hw,mediacodec
```

The output is `crates/ffi/target/release-mobile/libfastconv_ffi.so` (the
`cdylib` artifact of `crate-type = ["cdylib", "rlib"]`). Cross-compiling for
Android additionally needs the Rust target, the NDK toolchain and an explicit
linker, because Cargo does not discover it on its own:

```sh
rustup target add aarch64-linux-android
export NDK_HOME=/path/to/android-ndk
# Linux hosts use the linux-x86_64 prebuilt directory; on macOS/Windows pick
# the matching `prebuilt/<host>` folder inside the NDK.
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android21-clang"
cargo build --manifest-path crates/ffi/Cargo.toml --profile release-mobile \
    --target aarch64-linux-android \
    --no-default-features --features mobile-99-hw,mediacodec
```

Use the clang wrapper matching the API level you target (`...-android21-clang`
here). Without the linker variable the final link falls back to the host
toolchain and fails. A `--target` build writes its library to
`crates/ffi/target/aarch64-linux-android/release-mobile/libfastconv_ffi.so`
(the path above without `--target` is the host build).

`mediacodec` is an opt-in: it loads `libmediandk.so`/`libandroid.so` at runtime
and is only compiled for Android targets.

## 2. The Kotlin binding layer

The bindings are **maintained source**, committed at
`apps/android/app/src/main/java/uniffi/fastconv_ffi/fastconv_ffi.kt` (the
package name is retained from the former generator so no call site
changed). Each public function encodes one JSON request object
(`{"op": "convert_image", …}`), calls the single JNI entry point
`NativeBridge.nativeDispatch`, and decodes the `{"result": …}` payload —
or throws the matching `FfiException` subclass for an `{"error": …}`
payload. Records, enums and the observer interface mirror the Rust types
field for field; when a Rust record changes, update the Kotlin data class
and the `bridge.rs` codec in the same commit.

Unknown keys in a request object are ignored (forward compatibility for
additive fields); duplicate keys are rejected on both parsers.

`scripts/build-native.sh` verifies the layer instead of generating it
(`--bindings-only` runs just that check):

```sh
./apps/android/scripts/build-native.sh --bindings-only
```

## 3. What the bindings expose

- Eight media entry points: `probeMedia`, `convertImage`, `convertAudio`,
  `remuxVideo`, `transcodeVideo`, `extractFrames`, `stackImages` and
  `probeHardware`, plus `defaultResourceBudget`, `mobileResourceBudget` and
  `compiledCapabilities`.
- `FfiMediaEndpoint.Path` or `.Fd` sources/targets. FD endpoints are the
  Android SAF route: the caller keeps ownership of its descriptor (it is
  duplicated), the descriptor must stay open for the whole call, and it must
  be a dedicated descriptor because the duplicate shares the file cursor.
- `compiledCapabilities()` reports the exact codecs/containers/backends of the
  loaded `.so` (`profileName`, per-family lists, `mediacodecCompiled`,
  `nvencCompiled`). It is derived from the same `cfg!(feature = ...)` gates as
  the codec modules, so it never claims a format that was compiled out.
- FX records: `FfiSpatialFilter` (scale/crop/pad/rotate/flip),
  `FfiTemporalFilter` (trim/fps/speed), `FfiAudioFilter` (trim/speed/volume),
  `FfiAudioOptions` (rate/channels/depth/bitrate/track) and `FfiVideoOptions`
  (audio overrides + animation loop count). Invalid combinations raise
  `FfiException.InvalidArgument`; nothing is silently ignored.
- `convertAudio`, `transcodeVideo`, `extractFrames` and `stackImages` take a
  single request record (`FfiConvertAudioRequest`, `FfiTranscodeVideoRequest`,
  `FfiExtractFramesRequest`, `FfiStackImagesRequest`) plus the observer, and
  the Kotlin layer encodes the whole call as one JSON string through the
  single JNI entry point. That keeps the machine-level argument count at
  two (request string + observer), far under the ARM64 `AAPCS64` GP budget
  (`R-GPU-05`): the former UniFFI/JNA many-argument forms spilled `ByValue`
  structs onto the ARM64 stack, where `libffi` undercounts the spill area
  and corrupts trailing arguments (`transcodeVideo` crashed with SIGSEGV
  on Android ARM64 — HOTFIX-46). `convertImage` and `remuxVideo` keep their
  flat Kotlin signatures but cross the same two-argument JNI entry point.

FD targets have deliberate limits: audio FD always reads the first audio track
and encodes WAV, and video/container audio is not available over FD (use path
endpoints there). A non-zero `trackIndex` on an FD audio endpoint is rejected
with `FfiException.Unsupported` (not `InvalidArgument`), because the FD probe
can only read the first track.
