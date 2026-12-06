#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../../../.." && pwd)
app_dir="$repo_root/apps/linux-cosmic"
output_dir="$app_dir/target/release"
build_target_dir="$app_dir/target/buildlatest"
binary_name="fastconv-cosmic"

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
    printf 'warning: local changes are present; the artifact includes them\n' >&2
fi

printf 'Building fastconv COSMIC GUI release\n'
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
    cargo clippy --all-targets --features nvenc -- -D warnings
    cargo test
    cargo check --features nvenc
)

mkdir -p "$output_dir" "$build_target_dir"

printf '\nBuilding release binary with NVENC enabled...\n'
build_log=$(mktemp)
trap 'rm -f -- "$build_log"' EXIT
CARGO_TARGET_DIR="$build_target_dir" \
    cargo build --release --features nvenc --manifest-path "$app_dir/Cargo.toml" \
    --message-format=json-render-diagnostics >"$build_log"

# Cargo reports the executable it produced. A configured build target
# (CARGO_BUILD_TARGET or build.target) puts the binary into a triple-specific
# directory, so the path must come from Cargo itself instead of being assumed:
# a guessed path would either fail on a fresh build or install an older binary.
built_binary=$(grep '"executable":"' "$build_log" | grep "\"name\":\"$binary_name\"" \
    | grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | tail -n 1)
rm -f -- "$build_log"
trap - EXIT
[[ -n "$built_binary" ]] || fail "cargo did not report the $binary_name executable path"
[[ -x "$built_binary" ]] || fail "release binary was not produced: $built_binary"

stamp=$(date +%Y%m%d-%H%M%S)
staging_file=$(mktemp "$output_dir/.${binary_name}-${stamp}.XXXXXX")
cleanup() {
    rm -f -- "$staging_file"
}
trap cleanup EXIT

install -m 0755 "$built_binary" "$staging_file"
strip --strip-unneeded "$staging_file"

file_description=$(file -b "$staging_file")
case "$file_description" in
    *"ELF 64-bit"*"x86-64"*"stripped"*) ;;
    *) fail "unexpected artifact format: $file_description" ;;
esac
readelf -h "$staging_file" | grep -Eq 'Machine:[[:space:]]+Advanced Micro Devices X86-64' || \
    fail "artifact is not an x86-64 ELF executable"

base_name="${binary_name}-${stamp}"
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
trap - EXIT

if [[ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]]; then
    printf '\nSmoke-testing the GUI for 10 seconds...\n'
    set +e
    timeout --kill-after=2s 10s "$artifact"
    smoke_status=$?
    set -e
    if [[ $smoke_status -ne 124 ]]; then
        fail "GUI smoke test exited unexpectedly with status $smoke_status"
    fi
else
    printf '\nwarning: no graphical session detected; skipped GUI smoke test\n' >&2
fi

artifact_size=$(stat -c '%s' "$artifact")
artifact_digest=$(sha256sum "$artifact" | cut -d ' ' -f 1)

printf '\nRelease ready\n'
printf '  path:   %s\n' "$artifact"
printf '  commit: %s\n' "$commit"
printf '  size:   %s bytes\n' "$artifact_size"
printf '  sha256: %s\n' "$artifact_digest"
printf '  file:   %s\n' "$file_description"
