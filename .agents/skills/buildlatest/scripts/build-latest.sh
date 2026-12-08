#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../../../.." && pwd)
app_dir="$repo_root/apps/linux-cosmic"
output_dir="$app_dir/target/release"
build_target_dir="$app_dir/target/buildlatest"
# The release is built for one fixed target so the output path is
# deterministic: an inherited CARGO_BUILD_TARGET or build.target setting
# cannot relocate the binary into a triple-specific directory.
target_triple="x86_64-unknown-linux-gnu"
binary_name="fastconv-cosmic"
built_binary="$build_target_dir/$target_triple/release/$binary_name"
staging_file=""
installed_artifacts=()

fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || fail "required command not found: $1"
}

[[ "$(uname -s)" == "Linux" ]] || fail "this release targets Linux"
case "$(uname -m)" in
    x86_64 | amd64) ;;
    *) fail "this release targets x86_64, not $(uname -m)" ;;
esac

for command_name in cargo git strip file readelf stat sha256sum timeout mktemp ln install grep cut; do
    require_command "$command_name"
done

[[ -f "$app_dir/Cargo.toml" ]] || fail "standalone GUI workspace not found: $app_dir"
# A normal clone has a `.git` directory, a linked worktree a `.git` file: ask
# Git itself whether this is a work tree.
[[ "$(git -C "$repo_root" rev-parse --is-inside-work-tree 2>/dev/null || true)" == "true" ]] || \
    fail "not a Git repository: $repo_root"

branch=$(git -C "$repo_root" branch --show-current)
commit=$(git -C "$repo_root" rev-parse --short=12 HEAD)
# `git status` can fail (an unreadable index, a locked repository). Read its
# output separately and abort on failure: an empty result of a failed query
# would claim a clean tree and hide the local changes the artifact contains.
if ! status_output=$(git -C "$repo_root" status --porcelain --untracked-files=all 2>&1); then
    fail "git status failed: $status_output"
fi
if [[ -n "$status_output" ]]; then
    printf 'warning: local changes are present; the artifacts include them\n' >&2
fi

printf 'Building fastconv COSMIC GUI releases (NVENC and no-NVENC)\n'
printf '  branch: %s\n' "${branch:-detached HEAD}"
printf '  commit: %s\n' "$commit"

if command -v nvidia-smi >/dev/null 2>&1; then
    printf '  NVIDIA GPU:\n'
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || \
        printf '    warning: nvidia-smi could not query the GPU\n'
else
    printf '  warning: nvidia-smi is unavailable; runtime NVENC validation cannot be performed\n' >&2
fi

printf '\nRunning root verification...\n'
(
    cd "$repo_root"
    # `--locked` keeps Cargo from rewriting the user's Cargo.lock: the skill
    # must not change the worktree it builds from.
    cargo run --locked --package xtask -- verify
)

printf '\nRunning standalone GUI verification...\n'
(
    cd "$app_dir"
    cargo fmt -- --check
    cargo clippy --locked --all-targets --features nvenc -- -D warnings
    cargo test --locked
    # Both release variants must type-check: the NVENC-enabled build and the
    # default build without the feature.
    cargo check --locked --features nvenc
    cargo check --locked
)

mkdir -p "$output_dir" "$build_target_dir"

stamp=$(date +%Y%m%d-%H%M%S)

cleanup() {
    [[ -z "$staging_file" ]] || rm -f -- "$staging_file"
}
trap cleanup EXIT

# install_variant <variant>: build, strip and install one release.
# `nvenc` enables the NVENC feature; any other variant uses the default
# feature set (no NVENC).
install_variant() {
    variant="$1"
    build_args=(--locked --release --target "$target_triple")
    if [[ "$variant" == "nvenc" ]]; then
        build_args+=(--features nvenc)
    fi

    printf '\nBuilding release binary (%s)...\n' "$variant"
    # Remove any stale artifact first so an old binary can never be installed
    # as the fresh one.
    rm -f -- "$built_binary"
    CARGO_TARGET_DIR="$build_target_dir" \
        cargo build "${build_args[@]}" --manifest-path "$app_dir/Cargo.toml"
    [[ -x "$built_binary" ]] || fail "release binary was not produced: $built_binary"

    staging_file=$(mktemp "$output_dir/.${binary_name}-${stamp}-${variant}.XXXXXX")
    install -m 0755 "$built_binary" "$staging_file"
    strip --strip-unneeded "$staging_file"

    file_description=$(file -b "$staging_file")
    case "$file_description" in
        *"ELF 64-bit"*"x86-64"*"stripped"*) ;;
        *) fail "unexpected artifact format ($variant): $file_description" ;;
    esac
    readelf -h "$staging_file" | grep -Eq 'Machine:[[:space:]]+Advanced Micro Devices X86-64' || \
        fail "artifact is not an x86-64 ELF executable ($variant)"

    base_name="${binary_name}-${stamp}-${variant}"
    artifact="$output_dir/$base_name"
    counter=2
    while [[ -e "$artifact" ]]; do
        artifact="$output_dir/${base_name}-${counter}"
        counter=$((counter + 1))
    done

    if ! ln -- "$staging_file" "$artifact"; then
        [[ -e "$artifact" ]] || fail "could not install artifact: $artifact"
        fail "artifact appeared concurrently: $artifact"
    fi
    rm -f -- "$staging_file"
    staging_file=""
    installed_artifacts+=("$artifact")
}

# Always produce both variants: with NVENC and without.
install_variant nvenc
install_variant no-nvenc
trap - EXIT

if [[ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]]; then
    for artifact in "${installed_artifacts[@]}"; do
        printf '\nSmoke-testing %s for 10 seconds...\n' "$(basename -- "$artifact")"
        set +e
        timeout --kill-after=2s 10s "$artifact"
        smoke_status=$?
        set -e
        if [[ $smoke_status -ne 124 ]]; then
            fail "GUI smoke test exited unexpectedly for $artifact with status $smoke_status"
        fi
    done
else
    printf '\nwarning: no graphical session detected; skipped GUI smoke tests\n' >&2
fi

printf '\nReleases ready\n'
printf '  commit: %s\n' "$commit"
for artifact in "${installed_artifacts[@]}"; do
    artifact_size=$(stat -c '%s' "$artifact")
    artifact_digest=$(sha256sum "$artifact" | cut -d ' ' -f 1)
    printf '  path:   %s\n' "$artifact"
    printf '  size:   %s bytes\n' "$artifact_size"
    printf '  sha256: %s\n' "$artifact_digest"
done
