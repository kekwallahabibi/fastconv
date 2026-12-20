# Android FFI: building `libfastconv_ffi.so` and generating Kotlin bindings

`crates/ffi` is the `UniFFI` bridge between the native `fastconv` crates and
Kotlin/Swift callers. It is excluded from the root workspace and keeps its own
lockfile, so every command below targets `crates/ffi/Cargo.toml` explicitly.
Its dependency tree is AGPL-3.0-only compatible: `uniffi` is MPL-2.0 and the
optional `uniffi/cli` codegen dependencies are MIT/Apache-2.0. Because
`crates/ffi` is excluded from the root workspace, `cargo xtask verify` checks
the licence policy of the root workspace dependency tree only, not this one.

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

## 2. Generate the Kotlin bindings

The in-tree generator is the `uniffi-bindgen` binary, built only with the
`bindgen` feature (`uniffi/cli`). It reads the embedded `UniFFI` metadata from a
built library, so use an **unstripped** library for this step: the shipped
`release-mobile` profile sets `strip = true`, which removes that metadata.

```sh
# Build an unstripped library that contains the UniFFI metadata.
cargo build --manifest-path crates/ffi/Cargo.toml \
    --no-default-features --features all-codecs
cargo build --manifest-path crates/ffi/Cargo.toml --features bindgen --bin uniffi-bindgen

# Generate Kotlin into a directory consumed by the Android Gradle module.
# The host library filename is platform-specific: libfastconv_ffi.so on Linux,
# libfastconv_ffi.dylib on macOS, fastconv_ffi.dll on Windows.
cargo run --manifest-path crates/ffi/Cargo.toml --features bindgen \
    --bin uniffi-bindgen -- generate \
    --library crates/ffi/target/debug/libfastconv_ffi.so \
    --language kotlin \
    --out-dir android/app/src/main/java
```

Use the same library that will be packaged (same feature set) so the generated
declarations match the compiled codecs exactly. `--language swift` works the
same way for an iOS target.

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
  `FfiExtractFramesRequest`, `FfiStackImagesRequest`) plus the observer. One
  record lowers to one `RustBuffer` argument at the JNA/`libffi` boundary;
  the former many-argument forms spilled `ByValue` structs onto the ARM64
  stack, where `libffi` undercounts the spill area and corrupts trailing
  arguments (`transcodeVideo` crashed with SIGSEGV on Android ARM64).
  `convertImage` and `remuxVideo` keep their flat signatures.

FD targets have deliberate limits: audio FD always reads the first audio track
and encodes WAV, and video/container audio is not available over FD (use path
endpoints there). A non-zero `trackIndex` on an FD audio endpoint is rejected
with `FfiException.Unsupported` (not `InvalidArgument`), because the FD probe
can only read the first track.
