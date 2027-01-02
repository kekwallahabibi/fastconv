#!/usr/bin/env bash
# Cross-compiles the fastconv native library for Android. The Kotlin
# binding layer (`app/src/main/java/uniffi/fastconv_ffi/fastconv_ffi.kt`) is
# maintained source checked into the repo and verified (not generated) here.
#
# Usage:
#   scripts/build-native.sh [--abi arm64-v8a|x86_64|all] [--slim|--full]
#                           [--api-level N] [--bindings-only] [--skip-bindings]
#
# The default profile is `all-codecs,mediacodec` (full desktop format
# parity). `--slim` selects `mobile-99-hw,mediacodec`; `--full` is accepted
# as an explicit alias for the default. `--slim` and `--full` together are
# mutually exclusive.
#
# Environment:
#   ANDROID_NDK_HOME / ANDROID_NDK_LATEST_HOME / ANDROID_NDK_ROOT / ANDROID_NDK
#   select the NDK (first non-empty wins); otherwise the newest NDK under
#   ANDROID_HOME/ANDROID_SDK_ROOT is used.
set -euo pipefail

# `nasm` (needed for x86_64 rav1e/rav1d assembly) often lives in
# ~/.local/bin, which non-login shells may not have on PATH.
if [[ -d "$HOME/.local/bin" && ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
    PATH="$HOME/.local/bin:$PATH"
    export PATH
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$ANDROID_ROOT/../.." && pwd)"
FFI_MANIFEST="$REPO_ROOT/crates/ffi/Cargo.toml"
APP_JAVA_DIR="$ANDROID_ROOT/app/src/main/java"
JNI_LIBS_DIR="$ANDROID_ROOT/app/src/main/jniLibs"

ABI="arm64-v8a"
FULL=false
SLIM=false
API_LEVEL=26
BINDINGS_ONLY=false
SKIP_BINDINGS=false

usage() {
    cat <<'EOF'
Cross-compile fastconv for Android (the Kotlin JNI binding layer is
maintained source under app/src/main/java/uniffi/fastconv_ffi/).

Options:
  --abi <arm64-v8a|x86_64|all>  Target ABI (default: arm64-v8a)
  --slim                       Slim mobile-99-hw profile instead of the default
  --full                       Alias for the default all-codecs profile
  --api-level <N>              Android API level for the NDK clang wrapper (default: 26)
  --bindings-only              Only verify the in-tree Kotlin binding layer
  --skip-bindings              Accepted no-op (bindings are source, not generated)
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --abi)
            [[ $# -ge 2 ]] || { echo "error: --abi needs a value" >&2; exit 2; }
            ABI="$2"
            shift 2
            ;;
        --abi=*)
            ABI="${1#--abi=}"
            shift
            ;;
        --full)
            FULL=true
            shift
            ;;
        --slim)
            SLIM=true
            shift
            ;;
        --api-level)
            [[ $# -ge 2 ]] || { echo "error: --api-level needs a value" >&2; exit 2; }
            API_LEVEL="$2"
            shift 2
            ;;
        --api-level=*)
            API_LEVEL="${1#--api-level=}"
            shift
            ;;
        --bindings-only)
            BINDINGS_ONLY=true
            shift
            ;;
        --skip-bindings)
            SKIP_BINDINGS=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$ABI" in
    arm64-v8a|x86_64|all) ;;
    *) echo "error: unsupported ABI '$ABI' (expected arm64-v8a, x86_64 or all)" >&2; exit 2 ;;
esac
[[ "$API_LEVEL" =~ ^[0-9]+$ ]] || { echo "error: --api-level must be an integer" >&2; exit 2; }
if "$BINDINGS_ONLY" && "$SKIP_BINDINGS"; then
    echo "error: --bindings-only and --skip-bindings are mutually exclusive" >&2
    exit 2
fi
if "$SLIM" && "$FULL"; then
    echo "error: --slim and --full are mutually exclusive" >&2
    exit 2
fi

if "$SLIM"; then
    FEATURES="mobile-99-hw,mediacodec"
else
    # Default (and the --full alias): full desktop format parity.
    FEATURES="all-codecs,mediacodec"
fi

HOST_OS="$(uname -s)"
case "$HOST_OS" in
    Linux)  HOST_PREBUILT="linux-x86_64" ;;
    Darwin) HOST_PREBUILT="darwin-x86_64" ;;
    *)      HOST_PREBUILT="" ;;
esac

find_ndk() {
    local candidate
    for var in ANDROID_NDK_HOME ANDROID_NDK_LATEST_HOME ANDROID_NDK_ROOT ANDROID_NDK; do
        candidate="${!var:-}"
        if [[ -n "$candidate" && -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    local sdk_dir
    for var in ANDROID_HOME ANDROID_SDK_ROOT; do
        candidate="${!var:-}"
        [[ -n "$candidate" && -d "$candidate/ndk" ]] || continue
        sdk_dir="$candidate/ndk"
        # Newest NDK by name (version strings sort lexically well enough for
        # the zero-padded major version directories the SDK uses). Keep
        # searching the next SDK candidate when this one has no NDK installed.
        local newest
        newest="$(find "$sdk_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1)"
        if [[ -n "$newest" ]]; then
            printf '%s\n' "$newest"
            return 0
        fi
    done
    return 1
}

find_toolchain() {
    local ndk="$1" prebuilt
    prebuilt="$ndk/toolchains/llvm/prebuilt"
    if [[ -n "$HOST_PREBUILT" && -d "$prebuilt/$HOST_PREBUILT" ]]; then
        printf '%s\n' "$prebuilt/$HOST_PREBUILT"
        return 0
    fi
    # Auto-detect the single prebuilt host directory shipped by this NDK.
    local detected
    detected="$(find "$prebuilt" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1)"
    if [[ -n "$detected" ]]; then
        printf '%s\n' "$detected"
        return 0
    fi
    return 1
}

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/crates/ffi/target}"

BINDINGS_FILE="$APP_JAVA_DIR/uniffi/fastconv_ffi/fastconv_ffi.kt"

verify_bindings() {
    # The Kotlin binding layer is maintained source (the JNI entry point and
    # the observer adapter methods must exist verbatim for the native
    # library's name lookups). Fail loudly if it is missing or truncated.
    [[ -s "$BINDINGS_FILE" ]] || {
        echo "error: in-tree Kotlin binding layer missing at $BINDINGS_FILE" >&2
        exit 1
    }
    grep -q '^package uniffi\.fastconv_ffi$' "$BINDINGS_FILE" || {
        echo "error: $BINDINGS_FILE lost its package declaration" >&2
        exit 1
    }
    grep -q 'object NativeBridge' "$BINDINGS_FILE" || {
        echo "error: $BINDINGS_FILE lacks the NativeBridge JNI holder" >&2
        exit 1
    }
    grep -q 'external fun nativeDispatch(requestJson: String, observer: Any?): String' "$BINDINGS_FILE" || {
        echo "error: $BINDINGS_FILE lacks the nativeDispatch JNI entry point" >&2
        exit 1
    }
    grep -q 'fun onProgress(completed: Long, total: Long, hasTotal: Boolean)' "$BINDINGS_FILE" || {
        echo "error: $BINDINGS_FILE lacks the JNI observer adapter" >&2
        exit 1
    }
    grep -q 'fun isCancelled(): Boolean' "$BINDINGS_FILE" || {
        echo "error: $BINDINGS_FILE lacks the JNI observer cancellation adapter" >&2
        exit 1
    }
    grep -q 'fun convertImage(' "$BINDINGS_FILE" || {
        echo "error: $BINDINGS_FILE lacks the convertImage entry point" >&2
        exit 1
    }
    echo "==> verified in-tree Kotlin binding layer: $BINDINGS_FILE" >&2
}

build_abi() {
    local abi="$1" target clang_prefix
    case "$abi" in
        arm64-v8a)
            target="aarch64-linux-android"
            clang_prefix="aarch64-linux-android"
            ;;
        x86_64)
            target="x86_64-linux-android"
            clang_prefix="x86_64-linux-android"
            ;;
        *)
            echo "error: unsupported ABI '$abi'" >&2
            exit 2
            ;;
    esac

    local ndk toolchain clang ar
    ndk="$(find_ndk)" || {
        echo "error: no Android NDK found. Set ANDROID_NDK_HOME (or install one under ANDROID_HOME/ndk)." >&2
        exit 1
    }
    toolchain="$(find_toolchain "$ndk")" || {
        echo "error: no LLVM prebuilt toolchain under $ndk/toolchains/llvm/prebuilt" >&2
        exit 1
    }
    clang="$toolchain/bin/${clang_prefix}${API_LEVEL}-clang"
    ar="$toolchain/bin/llvm-ar"
    [[ -x "$clang" ]] || {
        echo "error: clang wrapper not found: $clang" >&2
        exit 1
    }
    [[ -x "$ar" ]] || {
        echo "error: llvm-ar not found: $ar" >&2
        exit 1
    }

    # Cargo reads CARGO_TARGET_<TRIPLE>_{LINKER,AR}; cc-rs reads CC_/AR_ with
    # underscores (the spelling it derives from the target triple).
    local env_triple
    env_triple="$(printf '%s' "$target" | tr '[:lower:]-' '[:upper:]_')"
    local cc_triple="${target//-/_}"
    export "CARGO_TARGET_${env_triple}_LINKER=$clang"
    export "CARGO_TARGET_${env_triple}_AR=$ar"
    export "CC_${cc_triple}=$clang"
    export "AR_${cc_triple}=$ar"

    echo "==> cross-compiling $target (API $API_LEVEL, features: $FEATURES)" >&2
    cargo build \
        --manifest-path "$FFI_MANIFEST" \
        --profile release-mobile \
        --target "$target" \
        --no-default-features \
        --features "$FEATURES"

    local built_so="$TARGET_DIR/$target/release-mobile/libfastconv_ffi.so"
    [[ -f "$built_so" ]] || {
        echo "error: expected cross-compiled library at $built_so" >&2
        exit 1
    }
    mkdir -p "$JNI_LIBS_DIR/$abi"
    install -m 0644 "$built_so" "$JNI_LIBS_DIR/$abi/libfastconv_ffi.so"
    echo "==> installed $JNI_LIBS_DIR/$abi/libfastconv_ffi.so" >&2
}

if "$BINDINGS_ONLY"; then
    verify_bindings
else
    if [[ "$ABI" == "all" ]]; then
        build_abi arm64-v8a
        build_abi x86_64
    else
        build_abi "$ABI"
    fi
    # `--skip-bindings` is accepted for compatibility but never skips this
    # check: the binding layer is source, and verifying it is near-free.
    verify_bindings
fi
