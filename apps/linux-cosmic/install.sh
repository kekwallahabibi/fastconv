#!/bin/sh
# Install the COSMIC front-end into XDG user locations (override with PREFIX
# and XDG_DATA_HOME for a system install). Wayland compositors match the
# taskbar icon by application ID, so the desktop entry and the 128x128 icon
# must carry the same ID as window::Settings::platform_specific.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
binary="$root/target/release/fastconv-cosmic"
app_id=com.fastconv.Fastconv

if [ ! -x "$binary" ]; then
    echo "error: $binary is missing; run 'cargo build --release' first" >&2
    exit 1
fi

prefix=${PREFIX:-$HOME/.local}
data_home=${XDG_DATA_HOME:-$HOME/.local/share}

install -Dm755 "$binary" "$prefix/bin/fastconv-cosmic"
install -Dm644 "$root/assets/$app_id.desktop" "$data_home/applications/$app_id.desktop"
install -Dm644 "$root/assets/fastconv-icon.png" \
    "$data_home/icons/hicolor/128x128/apps/$app_id.png"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$data_home/applications"
fi
