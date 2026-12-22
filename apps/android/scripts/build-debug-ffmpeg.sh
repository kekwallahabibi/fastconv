#!/usr/bin/env bash
# Builds the newest upstream ffmpeg release STATIC for Android (bionic) and
# stages it as libffmpeg.so/libffprobe.so for DEBUG builds only.
#
# Why static: on Android SDK >= 29 an app may only execute binaries from its
# native library directory (W^X, R-ANDROID-06), and a glibc-linked Linux
# ffmpeg binary can never run there. A static bionic build can: renamed to
# libffmpeg.so it is unpacked into nativeLibraryDir by the debug manifest's
# extractNativeLibs=true and discovered first by FfmpegTools (BUNDLED_LIB).
# Release builds never stage it (Gradle hooks this script to
# mergeDebugNativeLibs only) and keep user-supplied discovery only.
#
# What it does, per invocation:
#   1. Resolves the newest ffmpeg release listed at https://ffmpeg.org/releases/
#      (override by pinning FASTCONV_FFMPEG_VERSION), downloads the .tar.xz and
#      its detached signature from ffmpeg.org, imports the FFmpeg release
#      signing key into an isolated GNUPGHOME under the cache and verifies
#      (a) the pinned key fingerprint and (b) the tarball signature. The
#      tarball SHA-256 is recorded in the stamp file. No silent fallback: a
#      bad signature, a missing tool or a failed stage aborts the build.
#   2. Builds the external encoders the on-device benchmark suite pairs
#      against (x264, LAME, Opus, libwebp, SVT-AV1) statically from pinned,
#      hash-verified tarballs, then ffmpeg/ffprobe statically against them.
#   3. Strips both binaries and stages them as
#      <out-dir>/<abi>/libffmpeg.so (+ libffprobe.so), recorded in a stamp
#      (version + tarball hash + staged hashes) under the cache.
#
# Caching: re-runs resolve the newest release again (cheap HEAD/listing
# fetch) and skip every rebuild whose stamp matches the resolved version,
# the tarball SHA-256 and the staged file hashes. --force rebuilds anyway;
# --offline never touches the network and reuses the recorded resolution
# (fails loudly when nothing is recorded). --clean removes the staged
# binaries (the Gradle opt-out path: -PfastconvBundleFfmpeg=false).
#
# Usage:
#   scripts/build-debug-ffmpeg.sh --abi all|arm64-v8a|x86_64[,arm64-v8a|x86_64]
#                                 [--api-level N] [--out-dir DIR] [--force]
#                                 [--offline] [--clean]
#
# Environment:
#   ANDROID_NDK_HOME / ANDROID_NDK_LATEST_HOME / ANDROID_NDK_ROOT / ANDROID_NDK
#   select the NDK (same resolution as build-native.sh); otherwise the newest
#   NDK under ANDROID_HOME/ANDROID_SDK_ROOT is used.
#   FASTCONV_FFMPEG_CACHE     cache root (default ~/.cache/fastconv-android-ffmpeg)
#   FASTCONV_FFMPEG_VERSION   pin an exact upstream release (default: newest)
#   FASTCONV_FFMPEG_JOBS      parallel make jobs (default: host CPUs)
#   cmake                     required for SVT-AV1; on linux-x86_64 hosts a
#                             pinned tarball is bootstrapped into the cache
#                             when no cmake is on PATH.
set -euo pipefail

# `nasm` (x86_64 assembler for x264/SVT-AV1/ffmpeg) often lives in
# ~/.local/bin, which non-login shells may not have on PATH.
if [[ -d "$HOME/.local/bin" && ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
    PATH="$HOME/.local/bin:$PATH"
    export PATH
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_OUT_DIR="$ANDROID_ROOT/app/build/generated/debugFfmpeg/jniLibs"

# Pinned FFmpeg release signing key (https://ffmpeg.org/download.html).
FFMPEG_GPG_FINGERPRINT="FCF986EA15E6E293A5644F10B4322F04D67658D8"
FFMPEG_KEY_URL="https://ffmpeg.org/ffmpeg-devel.asc"
FFMPEG_RELEASES_URL="https://ffmpeg.org/releases/"

# Pinned external encoder dependencies (tarball URL + SHA-256, computed once
# at authoring time; a mismatch aborts instead of building unverified code).
X264_COMMIT="0480cb05fa188d37ae87e8f4fd8f1aea3711f7ee"
X264_URL="https://code.videolan.org/videolan/x264/-/archive/${X264_COMMIT}/x264-${X264_COMMIT}.tar.bz2"
X264_SHA256="f05c59f2e83d494c36307025dca2d3afc6b4d185f3a3453d06cc4fecd7094057"
LAME_VERSION="3.100"
LAME_URL="https://downloads.sourceforge.net/project/lame/lame/${LAME_VERSION}/lame-${LAME_VERSION}.tar.gz"
LAME_SHA256="ddfe36cab873794038ae2c1210557ad34857a4b6bdc515785d1da9e175b1da1e"
OPUS_VERSION="1.5.2"
OPUS_URL="https://downloads.xiph.org/releases/opus/opus-${OPUS_VERSION}.tar.gz"
OPUS_SHA256="65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1"
LIBWEBP_VERSION="1.5.0"
LIBWEBP_URL="https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz"
LIBWEBP_SHA256="7d6fab70cf844bf6769077bd5d7a74893f8ffd4dfb42861745750c63c2a5c92c"
SVTAV1_VERSION="3.0.2"
SVTAV1_URL="https://gitlab.com/AOMediaCodec/SVT-AV1/-/archive/v${SVTAV1_VERSION}/SVT-AV1-v${SVTAV1_VERSION}.tar.gz"
SVTAV1_SHA256="5af7f4376aa00a4dee32df04be1cdd1983c9940bcc019ee6b29bb8a216bae2f8"
# Bootstrapped only when cmake is absent on a linux-x86_64 host.
CMAKE_VERSION="3.31.9"
CMAKE_URL="https://cmake.org/files/v3.31/cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz"
CMAKE_SHA256="312d78e0b7c5c9b4a97a87a46c3e525aa84895fe8135c238c4616bba73dc9518"

ABI="all"
API_LEVEL=26
OUT_DIR="$DEFAULT_OUT_DIR"
FORCE=false
OFFLINE=false
CLEAN=false
PRINT_VERSION=false

usage() {
    cat <<'EOF'
Build the newest upstream ffmpeg static for Android and stage it for debug.

Options:
  --abi <arm64-v8a|x86_64|all>  Target ABI(s), comma-separated (default: all)
  --api-level <N>              Android API level for the NDK clang wrapper (default: 26)
  --out-dir <DIR>              Staging root (default: app/build/generated/debugFfmpeg/jniLibs)
  --force                      Rebuild even when the cache stamp matches
  --offline                    Never use the network; reuse the recorded resolution
  --clean                      Remove staged libffmpeg.so/libffprobe.so and exit
  --print-version              Resolve and print the ffmpeg release (CI cache key), then exit
  -h, --help                   Show this help

Environment:
  FASTCONV_FFMPEG_CACHE        Cache root (default: ~/.cache/fastconv-android-ffmpeg)
  FASTCONV_FFMPEG_VERSION      Pin an exact ffmpeg release (default: newest upstream)
  FASTCONV_FFMPEG_JOBS         Parallel make jobs (default: host CPUs)
  ANDROID_HOME / ANDROID_SDK_ROOT / ANDROID_NDK_HOME  Android SDK / NDK location

Gradle opt-out for local builds without network: -PfastconvBundleFfmpeg=false
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --abi)
            [[ $# -ge 2 ]] || { echo "error: --abi needs a value" >&2; exit 2; }
            ABI="$2"; shift 2 ;;
        --abi=*) ABI="${1#--abi=}"; shift ;;
        --api-level)
            [[ $# -ge 2 ]] || { echo "error: --api-level needs a value" >&2; exit 2; }
            API_LEVEL="$2"; shift 2 ;;
        --api-level=*) API_LEVEL="${1#--api-level=}"; shift ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "error: --out-dir needs a value" >&2; exit 2; }
            OUT_DIR="$2"; shift 2 ;;
        --out-dir=*) OUT_DIR="${1#--out-dir=}"; shift ;;
        --force) FORCE=true; shift ;;
        --offline) OFFLINE=true; shift ;;
        --clean) CLEAN=true; shift ;;
        --print-version) PRINT_VERSION=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

ABIS_TO_BUILD=()
add_abi() {
    # Dedup in every branch, not only the `all` expansion, so
    # `--abi x86_64,x86_64` or `all,arm64-v8a` stage each ABI once.
    local candidate="$1" have
    for have in "${ABIS_TO_BUILD[@]:-}"; do
        [[ "$have" == "$candidate" ]] && return 0
    done
    ABIS_TO_BUILD+=("$candidate")
}
IFS=',' read -ra _abi_parts <<< "$ABI"
for _abi in "${_abi_parts[@]}"; do
    case "$_abi" in
        arm64-v8a|x86_64) add_abi "$_abi" ;;
        all)
            add_abi arm64-v8a
            add_abi x86_64
            ;;
        *) echo "error: unsupported ABI '$_abi' (expected arm64-v8a, x86_64 or all)" >&2; exit 2 ;;
    esac
done
[[ ${#ABIS_TO_BUILD[@]} -gt 0 ]] || { echo "error: no ABI selected" >&2; exit 2; }
[[ "$API_LEVEL" =~ ^[0-9]+$ ]] || { echo "error: --api-level must be an integer" >&2; exit 2; }

CACHE_DIR="${FASTCONV_FFMPEG_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/fastconv-android-ffmpeg}"
DOWNLOADS_DIR="$CACHE_DIR/downloads"
SRC_DIR="$CACHE_DIR/src"
BUILD_ROOT="$CACHE_DIR/build"
STAMP_DIR="$CACHE_DIR/staged"
GNUPG_HOME="$CACHE_DIR/gnupg"
JOBS="${FASTCONV_FFMPEG_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
[[ "$JOBS" =~ ^[0-9]+$ ]] || JOBS=4

if "$CLEAN"; then
    for abi in arm64-v8a x86_64; do
        rm -f "$OUT_DIR/$abi/libffmpeg.so" "$OUT_DIR/$abi/libffprobe.so" "$OUT_DIR/$abi"/*.tmp
    done
    echo "cleaned staged debug ffmpeg binaries under $OUT_DIR"
    exit 0
fi

mkdir -p "$DOWNLOADS_DIR" "$SRC_DIR" "$BUILD_ROOT" "$STAMP_DIR" "$OUT_DIR"

# ---------------------------------------------------------------------------
# Small helpers (R-BUILD-03: assign $(...) so set -e catches failures).
# ---------------------------------------------------------------------------

die() { echo "error: $*" >&2; exit 1; }

sha256_of() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file"
    else
        shasum -a 256 "$file"
    fi | cut -d' ' -f1
}

download_verified() {
    # $1 url, $2 dest, $3 expected sha256 ("" = record only, no pin to check)
    local url="$1" dest="$2" expected="$3"
    if [[ -f "$dest" ]]; then
        local actual
        actual="$(sha256_of "$dest")"
        if [[ -z "$expected" || "$actual" == "$expected" ]]; then
            echo "cached: $dest (sha256 $actual)"
            return 0
        fi
        die "cached download $dest has sha256 $actual, expected $expected; refusing to reuse it (delete the cache entry to re-download)"
    fi
    if "$OFFLINE"; then
        die "--offline: $dest is not cached (would download $url)"
    fi
    echo "downloading $url"
    curl -fsSL --retry 3 -o "$dest.tmp" "$url" || die "download failed: $url"
    mv "$dest.tmp" "$dest"
    local actual
    actual="$(sha256_of "$dest")"
    if [[ -n "$expected" && "$actual" != "$expected" ]]; then
        die "sha256 mismatch for $dest: got $actual, expected $expected"
    fi
    echo "verified: $dest (sha256 $actual)"
    printf '%s\n' "$actual" > "$dest.sha256"
}

extract_once() {
    # $1 tarball, $2 expected extracted dir name under SRC_DIR
    # The extracted tree is bound to the tarball digest: changed archive bytes
    # under the same name re-extract instead of reusing foreign sources.
    local tarball="$1" dirname="$2"
    local digest marker="$SRC_DIR/.$dirname.sha256"
    digest="$(sha256_of "$tarball")"
    if [[ -d "$SRC_DIR/$dirname" && -f "$marker" && "$(cat "$marker")" == "$digest" ]]; then
        return 0
    fi
    rm -rf "$SRC_DIR/$dirname"
    echo "extracting $(basename "$tarball")"
    tar -xf "$tarball" -C "$SRC_DIR" || die "failed to extract $tarball"
    [[ -d "$SRC_DIR/$dirname" ]] || die "expected source dir $SRC_DIR/$dirname after extraction"
    printf '%s\n' "$digest" > "$marker"
}

find_ndk() {
    local candidate sdk_dir newest
    for var in ANDROID_NDK_HOME ANDROID_NDK_LATEST_HOME ANDROID_NDK_ROOT ANDROID_NDK; do
        candidate="${!var:-}"
        if [[ -n "$candidate" && -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    for var in ANDROID_HOME ANDROID_SDK_ROOT; do
        candidate="${!var:-}"
        [[ -n "$candidate" && -d "$candidate/ndk" ]] || continue
        sdk_dir="$candidate/ndk"
        newest="$(find "$sdk_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1)"
        if [[ -n "$newest" ]]; then
            printf '%s\n' "$newest"
            return 0
        fi
    done
    return 1
}

find_cmake() {
    if command -v cmake >/dev/null 2>&1; then
        command -v cmake
        return 0
    fi
    local host_arch
    host_arch="$(uname -m)"
    if [[ "$(uname -s)" == "Linux" && "$host_arch" == "x86_64" ]]; then
        local cmake_bin="$CACHE_DIR/tools/cmake-$CMAKE_VERSION-linux-x86_64/bin/cmake"
        if [[ ! -x "$cmake_bin" ]]; then
            local cmake_archive="$DOWNLOADS_DIR/cmake-$CMAKE_VERSION-linux-x86_64.tar.gz"
            # Always through download_verified: it re-checks a cached
            # archive's hash and rejects an offline cache miss, so an
            # unverified archive is never extracted (also recovers from an
            # interrupted bootstrap extraction).
            # Informational output goes to stderr: stdout is the captured path.
            download_verified "$CMAKE_URL" "$cmake_archive" "$CMAKE_SHA256" >&2
            echo "extracting cmake $CMAKE_VERSION into the cache" >&2
            mkdir -p "$CACHE_DIR/tools"
            tar -xzf "$cmake_archive" -C "$CACHE_DIR/tools" \
                || die "failed to extract bootstrapped cmake"
        fi
        printf '%s\n' "$cmake_bin"
        return 0
    fi
    return 1
}

# ---------------------------------------------------------------------------
# Resolve the newest upstream ffmpeg release (or reuse the recorded one).
# ---------------------------------------------------------------------------

VERIFIED_TARBALL=""
VERIFIED_SHA256=""
FFMPEG_VERSION=""

resolve_version() {
    if [[ -n "${FASTCONV_FFMPEG_VERSION:-}" ]]; then
        FFMPEG_VERSION="$FASTCONV_FFMPEG_VERSION"
        return 0
    fi
    if "$OFFLINE"; then
        [[ -f "$CACHE_DIR/latest-version" ]] || die "--offline but no recorded release in $CACHE_DIR/latest-version; run once online or set FASTCONV_FFMPEG_VERSION"
        FFMPEG_VERSION="$(cat "$CACHE_DIR/latest-version")"
        [[ -n "$FFMPEG_VERSION" ]] || die "recorded release file is empty: $CACHE_DIR/latest-version"
        echo "offline: reusing recorded ffmpeg release $FFMPEG_VERSION" >&2
        return 0
    fi
    local listing matches
    listing="$(curl -fsSL --retry 3 "$FFMPEG_RELEASES_URL")" || die "could not fetch $FFMPEG_RELEASES_URL"
    # grep exits 1 when nothing matches; under pipefail that would abort the
    # script before the explicit diagnostic below, so capture the matches
    # first and keep the empty check meaningful.
    matches="$(printf '%s\n' "$listing" | grep -oE 'ffmpeg-[0-9]+\.[0-9]+(\.[0-9]+)*\.tar\.xz' || true)"
    FFMPEG_VERSION="$(printf '%s\n' "$matches" \
        | sed -E 's/^ffmpeg-//; s/\.tar\.xz$//' \
        | sort -Vu | tail -n 1)"
    [[ -n "$FFMPEG_VERSION" ]] || die "no ffmpeg release tarball found at $FFMPEG_RELEASES_URL"
    printf '%s\n' "$FFMPEG_VERSION" > "$CACHE_DIR/latest-version"
    echo "newest upstream ffmpeg release: $FFMPEG_VERSION" >&2
}

verify_gpg() {
    # $1 tarball, $2 signature; isolated keyring, pinned fingerprint.
    local tarball="$1" sig="$2"
    command -v gpg >/dev/null 2>&1 || die "gpg not found; install gnupg to verify the ffmpeg release signature (or pin and pre-verify the tarball manually)"
    mkdir -p "$GNUPG_HOME"
    chmod 700 "$GNUPG_HOME"
    export GNUPGHOME="$GNUPG_HOME"
    if ! gpg --batch --list-keys "$FFMPEG_GPG_FINGERPRINT" >/dev/null 2>&1; then
        local key_file="$DOWNLOADS_DIR/ffmpeg-devel.asc"
        if [[ ! -f "$key_file" ]]; then
            echo "downloading FFmpeg release signing key from ffmpeg.org"
            curl -fsSL --retry 3 -o "$key_file.tmp" "$FFMPEG_KEY_URL" || die "key download failed: $FFMPEG_KEY_URL"
            mv "$key_file.tmp" "$key_file"
        fi
        gpg --batch --import "$key_file" >/dev/null 2>&1 || die "failed to import the FFmpeg release signing key"
        local listed
        listed="$(gpg --batch --with-colons --list-keys | awk -F: '$1=="fpr" {print $10; exit}')"
        [[ "$listed" == "$FFMPEG_GPG_FINGERPRINT" ]] || die "signing key fingerprint mismatch: got ${listed:-<none>}, expected $FFMPEG_GPG_FINGERPRINT"
        echo "signing key verified: $FFMPEG_GPG_FINGERPRINT"
    fi
    [[ -f "$sig" ]] || {
        echo "downloading release signature $(basename "$sig")"
        curl -fsSL --retry 3 -o "$sig.tmp" "${FFMPEG_RELEASES_URL}ffmpeg-${FFMPEG_VERSION}.tar.xz.asc" \
            || die "signature download failed for ffmpeg-${FFMPEG_VERSION}.tar.xz.asc"
        mv "$sig.tmp" "$sig"
    }
    gpg --batch --verify "$sig" "$tarball" >/dev/null 2>&1 \
        || die "GPG signature verification FAILED for $(basename "$tarball")"
    # A bare exit code accepts any key present in the keyring; bind the
    # accepted signature to the pinned key via VALIDSIG's primary-key field.
    local status valid_primary
    status="$(gpg --batch --status-fd=1 --verify "$sig" "$tarball" 2>/dev/null)" \
        || die "GPG signature verification FAILED for $(basename "$tarball")"
    valid_primary="$(printf '%s\n' "$status" | awk '/^\[GNUPG:\] VALIDSIG / {print $NF; exit}')"
    [[ "$valid_primary" == "$FFMPEG_GPG_FINGERPRINT" ]] \
        || die "signature on $(basename "$tarball") was made by ${valid_primary:-<unknown key>}, not the pinned FFmpeg release key $FFMPEG_GPG_FINGERPRINT"
    echo "signature verified: $(basename "$tarball") (signed by ${valid_primary:0:16}...)"
    # Offline runs may only reuse a tarball that was verified at download
    # time; the marker binds the verification to the exact tarball hash.
    printf '%s\n' "$(sha256_of "$tarball")" > "$tarball.verified"
}

prepare_ffmpeg_tarball() {
    resolve_version
    local tarball="$DOWNLOADS_DIR/ffmpeg-${FFMPEG_VERSION}.tar.xz"
    download_verified "${FFMPEG_RELEASES_URL}ffmpeg-${FFMPEG_VERSION}.tar.xz" "$tarball" ""
    VERIFIED_TARBALL="$tarball"
    VERIFIED_SHA256="$(sha256_of "$tarball")"
    if "$OFFLINE"; then
        [[ -f "$tarball.verified" && "$(cat "$tarball.verified")" == "$VERIFIED_SHA256" ]] \
            || die "--offline but $tarball was never GPG-verified in this cache (no matching .verified marker); run once online"
        echo "offline: reusing GPG-verified tarball (sha256 $VERIFIED_SHA256)"
    else
        verify_gpg "$tarball" "$DOWNLOADS_DIR/ffmpeg-${FFMPEG_VERSION}.tar.xz.asc"
    fi
    extract_once "$tarball" "ffmpeg-${FFMPEG_VERSION}"
    echo "ffmpeg $FFMPEG_VERSION tarball sha256: $VERIFIED_SHA256"
}

# ---------------------------------------------------------------------------
# Per-ABI toolchain. The NDK ships clang wrappers named
# <triple><api>-clang (no <triple>-gcc), so a tiny shim directory with
# <triple>-gcc/-g++ wrappers exec'ing the real clang drivers gives ffmpeg
# and autotools the cross-prefix convention they expect.
# ---------------------------------------------------------------------------

HOST_OS="$(uname -s)"
case "$HOST_OS" in
    Linux) HOST_PREBUILT="linux-x86_64" ;;
    Darwin) HOST_PREBUILT="darwin-x86_64" ;;
    *) die "unsupported host OS: $HOST_OS (expected Linux or macOS)" ;;
esac

setup_toolchain() {
    # Sets TRIPLE_VALUE, CLANG, CLANGXX, LLVM_AR, LLVM_RANLIB, LLVM_STRIP,
    # SYSROOT_VALUE, SHIM_PREFIX (cross-prefix with trailing dash) for $1 abi.
    local abi="$1" ndk="$2"
    local toolchain="$ndk/toolchains/llvm/prebuilt/$HOST_PREBUILT"
    [[ -d "$toolchain" ]] || die "no LLVM prebuilt toolchain under $ndk/toolchains/llvm/prebuilt"
    case "$abi" in
        arm64-v8a) TRIPLE_VALUE="aarch64-linux-android"; FFMPEG_ARCH="aarch64"; FFMPEG_CPU="armv8-a" ;;
        x86_64) TRIPLE_VALUE="x86_64-linux-android"; FFMPEG_ARCH="x86_64"; FFMPEG_CPU="x86-64" ;;
        *) die "unsupported ABI '$abi'" ;;
    esac
    CLANG="$toolchain/bin/${TRIPLE_VALUE}${API_LEVEL}-clang"
    CLANGXX="$toolchain/bin/${TRIPLE_VALUE}${API_LEVEL}-clang++"
    LLVM_AR="$toolchain/bin/llvm-ar"
    LLVM_RANLIB="$toolchain/bin/llvm-ranlib"
    LLVM_STRIP="$toolchain/bin/llvm-strip"
    SYSROOT_VALUE="$toolchain/sysroot"
    [[ -x "$CLANG" && -x "$CLANGXX" ]] || die "NDK clang wrappers not found: $CLANG"
    local shim_dir="$BUILD_ROOT/$abi/shim"
    mkdir -p "$shim_dir"
    local tool target
    # ffmpeg's configure probes <triple>-clang when the cross compiler turns
    # out to be clang, so shim clang/clang++ names as well as gcc/g++.
    for tool in gcc g++ clang clang++; do
        case "$tool" in
            gcc|clang) target="$CLANG" ;;
            g++|clang++) target="$CLANGXX" ;;
        esac
        printf '#!/bin/sh\nexec "%s" "$@"\n' "$target" > "$shim_dir/${TRIPLE_VALUE}-${tool}"
        chmod +x "$shim_dir/${TRIPLE_VALUE}-${tool}"
    done
    # ffmpeg looks for <triple>-pkg-config first when cross-compiling; shim it
    # to the host pkg-config (PKG_CONFIG_LIBDIR points it at the static deps).
    local host_pkg_config=""
    host_pkg_config="$(command -v pkg-config || true)"
    if [[ -n "$host_pkg_config" ]]; then
        printf '#!/bin/sh\nexec "%s" "$@"\n' "$host_pkg_config" > "$shim_dir/${TRIPLE_VALUE}-pkg-config"
        chmod +x "$shim_dir/${TRIPLE_VALUE}-pkg-config"
    fi
    SHIM_PREFIX="$shim_dir/${TRIPLE_VALUE}-"
}

# ---------------------------------------------------------------------------
# External dependencies (static), cached per ABI by a marker file.
# ---------------------------------------------------------------------------

# Bump when any dep configure recipe below changes: the per-ABI cache marker
# embeds it, so a flag change rebuilds instead of reusing stale objects
# (e.g. non-PIC arm64 x264 failing the PIE link).
DEP_RECIPE="2"

# One identity string over every pinned dep/toolchain input plus the API
# level and DEP_RECIPE. The dep cache markers, the ffmpeg build-dir marker
# and the staged stamp all embed it, so bumping a version/hash/recipe or
# changing --api-level rebuilds instead of silently reusing a binary linked
# against the old deps (R-BUILD-03).
DEPS_IDENTITY="$(printf '%s' "api=$API_LEVEL recipe=$DEP_RECIPE x264=$X264_COMMIT/$X264_SHA256 lame=$LAME_VERSION/$LAME_SHA256 opus=$OPUS_VERSION/$OPUS_SHA256 webp=$LIBWEBP_VERSION/$LIBWEBP_SHA256 svtav1=$SVTAV1_VERSION/$SVTAV1_SHA256 cmake=$CMAKE_VERSION" \
    | { sha256sum 2>/dev/null || shasum -a 256; } | cut -d' ' -f1)"

build_dep_autotools() {
    # $1 name, $2 src dirname, $3 extra configure args, $4 marker-file check
    local name="$1" srcdirname="$2" extra="$3" marker="$4"
    local prefix="$BUILD_ROOT/$ABI_VALUE/deps"
    local stamp="$prefix/.fastconv-$name.stamp"
    if [[ -f "$prefix/$marker" && -f "$stamp" && "$(cat "$stamp")" == "$DEP_RECIPE $DEPS_IDENTITY" ]] && ! "$FORCE"; then
        echo "cached dep: $name ($ABI_VALUE)"
        return 0
    fi
    local build_dir="$BUILD_ROOT/$ABI_VALUE/build-$name"
    rm -rf "$build_dir"
    mkdir -p "$build_dir"
    echo "building $name for $ABI_VALUE (static)"
    # shellcheck disable=SC2086 # $extra is an intentional word list
    (cd "$build_dir" && \
        CC="${SHIM_PREFIX}gcc" CXX="${SHIM_PREFIX}g++" AR="$LLVM_AR" RANLIB="$LLVM_RANLIB" \
        CFLAGS="-O2" CXXFLAGS="-O2" \
        "$SRC_DIR/$srcdirname/configure" \
            --prefix="$prefix" --host="$TRIPLE_VALUE" \
            --disable-shared --enable-static $extra \
            > configure.log 2>&1) \
        || { cat "$build_dir/configure.log"; die "$name configure failed for $ABI_VALUE"; }
    make -C "$build_dir" -j"$JOBS" > "$build_dir/make.log" 2>&1 \
        || { tail -n 50 "$build_dir/make.log"; die "$name make failed for $ABI_VALUE"; }
    make -C "$build_dir" install > "$build_dir/install.log" 2>&1 \
        || { tail -n 50 "$build_dir/install.log"; die "$name install failed for $ABI_VALUE"; }
    touch "$prefix/$marker"
    printf '%s\n' "$DEP_RECIPE $DEPS_IDENTITY" > "$stamp"
}

build_svtav1() {
    local prefix="$BUILD_ROOT/$ABI_VALUE/deps"
    local marker="lib/pkgconfig/SvtAv1Enc.pc"
    local stamp="$prefix/.fastconv-svtav1.stamp"
    if [[ -f "$prefix/$marker" && -f "$stamp" && "$(cat "$stamp")" == "$DEP_RECIPE $DEPS_IDENTITY" ]] && ! "$FORCE"; then
        echo "cached dep: libsvtav1 ($ABI_VALUE)"
        return 0
    fi
    local cmake_bin
    cmake_bin="$(find_cmake)" || die "cmake not found and bootstrap unsupported on this host; install cmake >= 3.16 to build libsvtav1"
    local build_dir="$BUILD_ROOT/$ABI_VALUE/build-svtav1"
    rm -rf "$build_dir"
    mkdir -p "$build_dir"
    echo "building libsvtav1 $SVTAV1_VERSION for $ABI_VALUE (static, $cmake_bin)"
    "$cmake_bin" -S "$SRC_DIR/SVT-AV1-v$SVTAV1_VERSION" -B "$build_dir" \
        -DCMAKE_TOOLCHAIN_FILE="$NDK_DIR/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI="$ABI_VALUE" \
        -DANDROID_PLATFORM="android-$API_LEVEL" \
        -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        > "$build_dir/configure.log" 2>&1 \
        || { cat "$build_dir/configure.log"; die "libsvtav1 configure failed for $ABI_VALUE"; }
    "$cmake_bin" --build "$build_dir" -j "$JOBS" >> "$build_dir/configure.log" 2>&1 \
        || { tail -n 50 "$build_dir/configure.log"; die "libsvtav1 build failed for $ABI_VALUE"; }
    "$cmake_bin" --install "$build_dir" >> "$build_dir/configure.log" 2>&1 \
        || { tail -n 50 "$build_dir/configure.log"; die "libsvtav1 install failed for $ABI_VALUE"; }
    touch "$prefix/$marker"
    printf '%s\n' "$DEP_RECIPE $DEPS_IDENTITY" > "$stamp"
}

prepare_sources() {
    download_verified "$X264_URL" "$DOWNLOADS_DIR/x264-$X264_COMMIT.tar.bz2" "$X264_SHA256"
    extract_once "$DOWNLOADS_DIR/x264-$X264_COMMIT.tar.bz2" "x264-$X264_COMMIT"
    download_verified "$LAME_URL" "$DOWNLOADS_DIR/lame-$LAME_VERSION.tar.gz" "$LAME_SHA256"
    extract_once "$DOWNLOADS_DIR/lame-$LAME_VERSION.tar.gz" "lame-$LAME_VERSION"
    download_verified "$OPUS_URL" "$DOWNLOADS_DIR/opus-$OPUS_VERSION.tar.gz" "$OPUS_SHA256"
    extract_once "$DOWNLOADS_DIR/opus-$OPUS_VERSION.tar.gz" "opus-$OPUS_VERSION"
    download_verified "$LIBWEBP_URL" "$DOWNLOADS_DIR/libwebp-$LIBWEBP_VERSION.tar.gz" "$LIBWEBP_SHA256"
    extract_once "$DOWNLOADS_DIR/libwebp-$LIBWEBP_VERSION.tar.gz" "libwebp-$LIBWEBP_VERSION"
    download_verified "$SVTAV1_URL" "$DOWNLOADS_DIR/SVT-AV1-v$SVTAV1_VERSION.tar.gz" "$SVTAV1_SHA256"
    extract_once "$DOWNLOADS_DIR/SVT-AV1-v$SVTAV1_VERSION.tar.gz" "SVT-AV1-v$SVTAV1_VERSION"
}

build_deps() {
    build_dep_autotools "x264" "x264-$X264_COMMIT" "--disable-cli --enable-pic" "lib/pkgconfig/x264.pc"
    build_dep_autotools "lame" "lame-$LAME_VERSION" "--disable-frontend" "lib/pkgconfig/lame.pc"
    build_dep_autotools "opus" "opus-$OPUS_VERSION" "" "lib/pkgconfig/opus.pc"
    build_dep_autotools "libwebp" "libwebp-$LIBWEBP_VERSION" "--disable-gl" "lib/pkgconfig/libwebp.pc"
    build_svtav1
}

# ---------------------------------------------------------------------------
# ffmpeg itself.
# ---------------------------------------------------------------------------

# Bump when the ffmpeg configure flags below change: the stamp and the
# build-dir marker embed it, so flag changes rebuild instead of silently
# reusing a staged binary built with different flags.
FFMPEG_RECIPE="3"
staged_stamp_matches() {
    # $1 abi; true when staged binaries match the recorded version+hashes.
    local abi="$1"
    local stamp="$STAMP_DIR/$abi.stamp"
    [[ -f "$stamp" && -s "$OUT_DIR/$abi/libffmpeg.so" ]] || return 1
    grep -qx "ffmpeg_version=$FFMPEG_VERSION" "$stamp" || return 1
    grep -qx "ffmpeg_recipe=$FFMPEG_RECIPE" "$stamp" || return 1
    grep -qx "tarball_sha256=$VERIFIED_SHA256" "$stamp" || return 1
    grep -qx "deps_identity=$DEPS_IDENTITY" "$stamp" || return 1
    local recorded_ffmpeg recorded_ffprobe
    recorded_ffmpeg="$(grep '^libffmpeg_sha256=' "$stamp" | cut -d= -f2)"
    recorded_ffprobe="$(grep '^libffprobe_sha256=' "$stamp" | cut -d= -f2)"
    [[ -n "$recorded_ffmpeg" ]] || return 1
    [[ "$(sha256_of "$OUT_DIR/$abi/libffmpeg.so")" == "$recorded_ffmpeg" ]] || return 1
    # A recorded probe hash must match an existing file; a file must not
    # appear when the stamp recorded none (deleted/partial staging is a miss).
    if [[ -n "$recorded_ffprobe" ]]; then
        [[ -s "$OUT_DIR/$abi/libffprobe.so" ]] || return 1
        [[ "$(sha256_of "$OUT_DIR/$abi/libffprobe.so")" == "$recorded_ffprobe" ]] || return 1
    elif [[ -e "$OUT_DIR/$abi/libffprobe.so" ]]; then
        return 1
    fi
    return 0
}

build_ffmpeg() {
    local abi="$1"
    ABI_VALUE="$abi"
    setup_toolchain "$abi" "$NDK_DIR"
    local prefix="$BUILD_ROOT/$abi/deps"
    local build_dir="$BUILD_ROOT/$abi/ffmpeg-$FFMPEG_VERSION-build"
    if [[ -f "$build_dir/.fastconv-built" && "$(cat "$build_dir/.fastconv-built")" == "$FFMPEG_RECIPE $DEPS_IDENTITY $VERIFIED_SHA256" ]] && ! "$FORCE"; then
        echo "cached ffmpeg build: $abi (ffmpeg $FFMPEG_VERSION)"
    else
        echo "building ffmpeg $FFMPEG_VERSION for $abi (static, bionic)"
        rm -rf "$build_dir"
        mkdir -p "$build_dir"
        (
            cd "$build_dir"
            CC="${SHIM_PREFIX}gcc" CXX="${SHIM_PREFIX}g++" \
            AR="$LLVM_AR" RANLIB="$LLVM_RANLIB" NM="$toolchain_nm" STRIP="$LLVM_STRIP" \
            PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig" \
            "$SRC_DIR/ffmpeg-$FFMPEG_VERSION/configure" \
                --prefix="$BUILD_ROOT/$abi/ffmpeg-install" \
                --enable-cross-compile \
                --cross-prefix="$SHIM_PREFIX" \
                --ar="$LLVM_AR" --ranlib="$LLVM_RANLIB" \
                --nm="$toolchain_nm" --strip="$LLVM_STRIP" \
                --sysroot="$SYSROOT_VALUE" \
                --target-os=android \
                --arch="$FFMPEG_ARCH" \
                --cpu="$FFMPEG_CPU" \
                --enable-static --disable-shared \
                --disable-doc --disable-ffplay --disable-debug \
                --enable-gpl \
                --enable-libx264 --enable-libmp3lame --enable-libopus \
                --enable-libwebp --enable-libsvtav1 \
                --extra-cflags="-I$prefix/include" \
                --extra-ldflags="-L$prefix/lib" \
                --extra-libs="-lm -llog -lsharpyuv" \
                > configure.log 2>&1
        ) || { cat "$build_dir/configure.log"; die "ffmpeg configure failed for $abi"; }
        make -C "$build_dir" -j"$JOBS" > "$build_dir/make.log" 2>&1 \
            || { tail -n 80 "$build_dir/make.log"; die "ffmpeg make failed for $abi"; }
        printf '%s\n' "$FFMPEG_RECIPE $DEPS_IDENTITY $VERIFIED_SHA256" > "$build_dir/.fastconv-built"
    fi

    local staged_ffmpeg="$OUT_DIR/$abi/libffmpeg.so"
    local staged_ffprobe="$OUT_DIR/$abi/libffprobe.so"
    mkdir -p "$OUT_DIR/$abi"
    # Fixed .tmp names: drop leftovers from an aborted earlier run before
    # writing, so a stale partial file can never be mistaken for this build.
    rm -f "$staged_ffmpeg.tmp" "$staged_ffprobe.tmp"
    install -m 0755 "$build_dir/ffmpeg" "$staged_ffmpeg.tmp"
    "$LLVM_STRIP" "$staged_ffmpeg.tmp"
    # Atomic rename over the previous file: an interrupted run leaves the
    # old complete binary, never a missing one.
    mv -f "$staged_ffmpeg.tmp" "$staged_ffmpeg"
    if [[ -f "$build_dir/ffprobe" ]]; then
        install -m 0755 "$build_dir/ffprobe" "$staged_ffprobe.tmp"
        "$LLVM_STRIP" "$staged_ffprobe.tmp"
        mv -f "$staged_ffprobe.tmp" "$staged_ffprobe"
    else
        # Never keep a previous build's probe next to this build's ffmpeg:
        # the stamp below would record it as current.
        rm -f "$staged_ffprobe"
    fi
    [[ -s "$staged_ffmpeg" ]] || die "staged ffmpeg missing after build for $abi (fail loudly, never ship a debug build without it)"
    local staged_sha probe_sha size probe_size
    staged_sha="$(sha256_of "$staged_ffmpeg")"
    probe_sha=""
    if [[ -f "$staged_ffprobe" ]]; then
        probe_sha="$(sha256_of "$staged_ffprobe")"
    fi
    size="$(wc -c < "$staged_ffmpeg" | tr -d ' ')"
    probe_size=0
    [[ -f "$staged_ffprobe" ]] && probe_size="$(wc -c < "$staged_ffprobe" | tr -d ' ')"
    {
        echo "abi=$abi"
        echo "ffmpeg_version=$FFMPEG_VERSION"
        echo "ffmpeg_recipe=$FFMPEG_RECIPE"
        echo "deps_identity=$DEPS_IDENTITY"
        echo "tarball_sha256=$VERIFIED_SHA256"
        echo "libffmpeg_sha256=$staged_sha"
        echo "libffprobe_sha256=$probe_sha"
    } > "$STAMP_DIR/$abi.stamp"
    echo "staged: $staged_ffmpeg ($size bytes, sha256 $staged_sha)"
    if [[ -f "$staged_ffprobe" ]]; then
        echo "staged: $staged_ffprobe ($probe_size bytes, sha256 $probe_sha)"
    fi
}

# llvm-nm path next to the other LLVM tools (resolved after the NDK is known).
toolchain_nm=""

main() {
    # Serialize concurrent staging runs that share the cache (parallel
    # worktrees rewrite the same per-ABI build trees in place). The lock is
    # advisory and local-cache only; held for the whole build.
    if command -v flock >/dev/null 2>&1; then
        exec 9>"$CACHE_DIR/.lock"
        flock 9
    fi
    NDK_DIR="$(find_ndk)" || die "no Android NDK found. Set ANDROID_NDK_HOME (or install one under ANDROID_HOME/ndk)."
    # The selected NDK changes compiler and sysroot: fold its REVISION into
    # the cache identity before any cache reuse decision (an unchanged NDK
    # keeps its cache hits). Pkg.Revision is authoritative - a stable path
    # such as /opt/ndk must not mask a replaced NDK - and an NDK without it
    # fails instead of falling back to a path-derived identity.
    local ndk_revision=""
    if [[ -f "$NDK_DIR/source.properties" ]]; then
        ndk_revision="$(sed -n 's/^Pkg\.Revision *= *//p' "$NDK_DIR/source.properties" | head -n 1)"
    fi
    [[ -n "$ndk_revision" ]] || die "cannot read Pkg.Revision from $NDK_DIR/source.properties; refusing to key the cache on the NDK path alone"
    DEPS_IDENTITY="$DEPS_IDENTITY ndk=$ndk_revision"
    toolchain_nm="$NDK_DIR/toolchains/llvm/prebuilt/$HOST_PREBUILT/bin/llvm-nm"
    prepare_ffmpeg_tarball
    prepare_sources

    local abi
    for abi in "${ABIS_TO_BUILD[@]}"; do
        if ! "$FORCE" && staged_stamp_matches "$abi"; then
            echo "already staged and verified: $OUT_DIR/$abi/libffmpeg.so (ffmpeg $FFMPEG_VERSION), skipping rebuild"
            continue
        fi
        ABI_VALUE="$abi"
        setup_toolchain "$abi" "$NDK_DIR"
        build_deps
        build_ffmpeg "$abi"
    done
    echo "debug ffmpeg bundle ready: ffmpeg $FFMPEG_VERSION (tarball sha256 $VERIFIED_SHA256)"
}

if "$PRINT_VERSION"; then
    # Single source of truth for the release resolution used by CI cache keys.
    mkdir -p "$CACHE_DIR"
    resolve_version
    printf '%s\n' "$FFMPEG_VERSION"
    exit 0
fi

main "$@"
