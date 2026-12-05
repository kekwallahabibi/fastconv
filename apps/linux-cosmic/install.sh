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

# Desktop Entry Exec values must be resolvable without the installer's working
# directory. Reject relative install roots instead of emitting a broken launcher.
case $prefix in
    /*) ;;
    *) echo "error: PREFIX must be an absolute path: $prefix" >&2; exit 1 ;;
esac
case $data_home in
    /*) ;;
    *) echo "error: XDG_DATA_HOME must be an absolute path: $data_home" >&2; exit 1 ;;
esac

launcher=$prefix/bin/fastconv-cosmic

install -Dm755 "$binary" "$launcher"

# Desktop launchers resolve a bare Exec name through their own PATH, not the
# installer's. Rewrite it to the absolute path we just installed, using the
# Desktop Entry Exec escaping (backslash first, then the characters it escapes).
escaped=$(printf '%s' "$launcher" | sed \
    -e 's/\\/\\\\/g' -e 's/ /\\ /g' -e 's/"/\\"/g' -e 's/\$/\\\$/g' -e 's/`/\\`/g')
tmp=$(mktemp "${TMPDIR:-/tmp}/fastconv-desktop.XXXXXX")
trap 'rm -f "$tmp"' EXIT
{
    sed '/^Exec=/d' "$root/assets/$app_id.desktop"
    printf 'Exec=%s\n' "$escaped"
} > "$tmp"
install -Dm644 "$tmp" "$data_home/applications/$app_id.desktop"
rm -f "$tmp"

install -Dm644 "$root/assets/fastconv-icon.png" \
    "$data_home/icons/hicolor/128x128/apps/$app_id.png"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$data_home/applications"
fi
