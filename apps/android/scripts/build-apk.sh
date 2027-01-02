#!/usr/bin/env bash
# Builds a fastconv Android APK: cross-compiles the native library,
# verifies the in-tree Kotlin JNI binding layer and runs the Gradle
# assemble task.
#
# Usage:
#   scripts/build-apk.sh [--abi arm64-v8a|x86_64|all] [--slim|--full]
#                        [--release|--debug]
#
# Defaults: arm64-v8a, the all-codecs profile (full desktop format parity)
# and a debug APK. --slim switches the native build to mobile-99-hw
# (smaller, slower to link the full codec set); --full is an alias for the
# default. --slim and --full together are mutually exclusive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
APK_OUTPUT_DIR="$ANDROID_ROOT/app/build/outputs/apk"

ABI="arm64-v8a"
FULL=false
SLIM=false
VARIANT="debug"

usage() {
    cat <<'EOF'
Build a fastconv Android APK.

Options:
  --abi <arm64-v8a|x86_64|all>  Target ABI (default: arm64-v8a)
  --slim                       mobile-99-hw profile instead of the default
  --full                       Alias for the default all-codecs profile
  --release                    assembleRelease instead of assembleDebug
  --debug                      assembleDebug (default)
  -h, --help                   Show this help

Environment:
  ANDROID_HOME / ANDROID_SDK_ROOT  Android SDK (NDK is found below it)
  GRADLE_BIN                      Gradle launcher (default: ./gradlew)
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
        --release)
            VARIANT="release"
            shift
            ;;
        --debug)
            VARIANT="debug"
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
if "$SLIM" && "$FULL"; then
    echo "error: --slim and --full are mutually exclusive" >&2
    exit 2
fi

native_args=(--abi "$ABI")
PROFILE="all-codecs"
if "$SLIM"; then
    native_args+=(--slim)
    PROFILE="mobile-99-hw"
elif "$FULL"; then
    native_args+=(--full)
fi

echo "==> native library + bindings (ABI: $ABI, profile: $PROFILE)"
"$SCRIPT_DIR/build-native.sh" "${native_args[@]}"

# build.gradle.kts packages every ABI whose .so exists under jniLibs. After an
# earlier `--abi all` build, a single-ABI build would silently keep the stale
# libraries, so prune the ones this run did not build.
if [[ "$ABI" != "all" ]]; then
    for abi_dir in arm64-v8a x86_64; do
        if [[ "$abi_dir" != "$ABI" ]]; then
            rm -rf "${ANDROID_ROOT:?}/app/src/main/jniLibs/$abi_dir"
        fi
    done
fi

# Gradle leaves earlier APKs behind when the output name changes (signed vs
# unsigned release), so clear the candidates to guarantee the reported artifact
# is the one this run just built.
rm -f "$APK_OUTPUT_DIR/$VARIANT/app-$VARIANT.apk" \
      "$APK_OUTPUT_DIR/$VARIANT/app-$VARIANT-unsigned.apk"

TASK="assemble$(printf '%s' "${VARIANT:0:1}" | tr '[:lower:]' '[:upper:]')${VARIANT:1}"
GRADLE_BIN="${GRADLE_BIN:-./gradlew}"
echo "==> $GRADLE_BIN $TASK"
(
    cd "$ANDROID_ROOT"
    "$GRADLE_BIN" "$TASK" --no-daemon --stacktrace
)

# assembleRelease emits app-release-unsigned.apk unless a signing config is
# supplied, so accept both names instead of failing after a successful build.
APK="$APK_OUTPUT_DIR/$VARIANT/app-$VARIANT.apk"
if [[ ! -f "$APK" && "$VARIANT" == "release" ]]; then
    APK="$APK_OUTPUT_DIR/$VARIANT/app-release-unsigned.apk"
fi
[[ -f "$APK" ]] || { echo "error: expected APK at $APK_OUTPUT_DIR/$VARIANT" >&2; exit 1; }
if [[ "$VARIANT" == "release" && "$APK" == *-unsigned.apk ]]; then
    echo "warning: release APK is unsigned; sign it before installing" >&2
fi

# Compute before printing: inside echo a missing/failing checksum tool would
# still produce a successful, empty SHA256 line.
if command -v sha256sum >/dev/null 2>&1; then
    SHA256="$(sha256sum "$APK" | cut -d' ' -f1)"
else
    SHA256="$(shasum -a 256 "$APK" | cut -d' ' -f1)"
fi

echo
echo "APK:    $APK"
echo "Size:   $(wc -c < "$APK") bytes"
echo "SHA256: $SHA256"
echo "ABIs:"
unzip -l "$APK" | awk '/lib\/.*\/libfastconv_ffi\.so/ { split($4, parts, "/"); print "  " parts[2] }' | sort -u
