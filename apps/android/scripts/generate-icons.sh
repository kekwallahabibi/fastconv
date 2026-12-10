#!/usr/bin/env bash
# Regenerates every launcher icon from the single source-of-truth brand asset.
#
# The source is a 256x256 RGBA glyph (light-gray mark on transparent
# background). Adaptive icons place it inside the 66/108 dp safe zone; legacy
# icons composite the same glyph onto the brand background with a rounded-square
# (ic_launcher) or circular (ic_launcher_round) mask.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$ANDROID_ROOT/../.." && pwd)"
SOURCE="$REPO_ROOT/apps/linux-cosmic/assets/fastconv.png"
RES_DIR="$ANDROID_ROOT/app/src/main/res"
BACKGROUND="#14171F"

if ! command -v magick >/dev/null 2>&1; then
    echo "error: ImageMagick 7 ('magick') is required to generate launcher icons" >&2
    exit 1
fi
if [[ ! -f "$SOURCE" ]]; then
    echo "error: brand asset not found: $SOURCE" >&2
    exit 1
fi

# Adaptive icon canvas: 108 dp, densities mdpi..xxxhdpi.
ADAPTIVE_DENSITIES=(mdpi hdpi xhdpi xxhdpi xxxhdpi)
ADAPTIVE_SIZES=(108 162 216 324 432)
# Legacy launcher icon: 48 dp, densities mdpi..xxxhdpi.
LEGACY_SIZES=(48 72 96 144 192)

# Glyph height as a fraction of the canvas. 58% of 108 dp = 62.6 dp, safely
# inside the 66 dp adaptive safe zone once centered.
GLYPH_PERCENT=58

for i in "${!ADAPTIVE_DENSITIES[@]}"; do
    density="${ADAPTIVE_DENSITIES[$i]}"
    size="${ADAPTIVE_SIZES[$i]}"
    glyph=$(( size * GLYPH_PERCENT / 100 ))
    out_dir="$RES_DIR/mipmap-$density"
    mkdir -p "$out_dir"

    # Foreground: the light-gray mark on transparency, centered.
    magick "$SOURCE" \
        -trim +repage \
        -resize "x${glyph}" \
        -background none -gravity center -extent "${size}x${size}" \
        "$out_dir/ic_launcher_foreground.png"

    # Monochrome: same silhouette, pure white (the system tints it).
    magick "$SOURCE" \
        -trim +repage \
        -resize "x${glyph}" \
        -fill "#FFFFFF" -colorize 100 \
        -background none -gravity center -extent "${size}x${size}" \
        "$out_dir/ic_launcher_monochrome.png"
done

for size in "${LEGACY_SIZES[@]}"; do
    case "$size" in
        48) density=mdpi ;;
        72) density=hdpi ;;
        96) density=xhdpi ;;
        144) density=xxhdpi ;;
        192) density=xxxhdpi ;;
    esac
    glyph=$(( size * GLYPH_PERCENT / 100 ))
    radius=$(( size * 22 / 100 ))
    out_dir="$RES_DIR/mipmap-$density"
    mkdir -p "$out_dir"

    # Rounded-square legacy icon on the brand background.
    magick -size "${size}x${size}" "xc:none" \
        -fill "$BACKGROUND" \
        -draw "roundrectangle 0,0,$((size - 1)),$((size - 1)),$radius,$radius" \
        \( "$SOURCE" -trim +repage -resize "x${glyph}" \) \
        -gravity center -composite \
        "$out_dir/ic_launcher.png"

    # Circular legacy icon (roundIcon in the manifest).
    magick -size "${size}x${size}" "xc:none" \
        -fill "$BACKGROUND" \
        -draw "circle $((size / 2)),$((size / 2)) $((size / 2)),0" \
        \( "$SOURCE" -trim +repage -resize "x${glyph}" \) \
        -gravity center -composite \
        "$out_dir/ic_launcher_round.png"
done

echo "Launcher icons written under $RES_DIR"
