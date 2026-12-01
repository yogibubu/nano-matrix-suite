#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
matrix_root="$(cd "$script_dir/.." && pwd)"
source_app="$matrix_root/packages/matrix-gui/macos/KEYMAKER.app"
target_root="${1:-$HOME/Applications}"
target_app="$target_root/KEYMAKER.app"
avatar="$matrix_root/packages/matrix-gui/src/matrix_gui/assets/keymaker.png"
native_launcher="$matrix_root/packages/matrix-gui/macos/KEYMAKER.swift"

[[ -d "$source_app" ]] || { echo "Keymaker app template not found: $source_app" >&2; exit 1; }
[[ -f "$avatar" ]] || { echo "Keymaker icon source not found: $avatar" >&2; exit 1; }
[[ -f "$native_launcher" ]] || { echo "KEYMAKER native launcher not found: $native_launcher" >&2; exit 1; }

mkdir -p "$target_root"
ditto "$source_app" "$target_app"
chmod 755 "$target_app/Contents/MacOS/KEYMAKER"
mkdir -p "$target_app/Contents/Resources"
/usr/bin/swiftc -O -framework Cocoa "$native_launcher" \
  -o "$target_app/Contents/MacOS/KEYMAKER"

icon_work="$(mktemp -d)"
trap 'find "$icon_work" -type f -delete 2>/dev/null || true; rmdir "$icon_work/icon.iconset" "$icon_work" 2>/dev/null || true' EXIT
mkdir -p "$icon_work/icon.iconset"
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$avatar" \
    --out "$icon_work/icon.iconset/icon_${size}x${size}.png" >/dev/null
  doubled=$((size * 2))
  sips -z "$doubled" "$doubled" "$avatar" \
    --out "$icon_work/icon.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$icon_work/icon.iconset" \
  -o "$target_app/Contents/Resources/KEYMAKER.icns"
# The native launcher gives macOS a stable application identity for Documents
# permission and handles a second Dock/Finder activation without duplicating
# the loopback server. Ad-hoc signing is sufficient for this local build.
codesign --force --deep --sign - "$target_app"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister \
  -f "$target_app"
touch "$target_app"
echo "KEYMAKER — Il Fabbricante di Chiavi installed at $target_app"
