#!/usr/bin/env bash
# Install the pinned Blender (see BLENDER_VERSION, 4.2 LTS) into ./tools. Never touches system installs.
# Result: ./tools/blender-bin (a wrapper script around the Blender executable) for this OS.
set -e
cd "$(dirname "$0")"
V=$(cat BLENDER_VERSION); MM=${V%.*}
mkdir -p tools
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    [ -x tools/blender-$V/blender ] || { curl -fsSL "https://download.blender.org/release/Blender$MM/blender-$V-linux-x64.tar.xz" | tar -xJ -C tools; mv tools/blender-$V-linux-x64 tools/blender-$V; }
    REAL="blender-$V/blender" ;;
  Darwin-arm64)
    if [ ! -x tools/blender-$V/Blender.app/Contents/MacOS/Blender ]; then
      curl -fsSL -o tools/blender-$V.dmg "https://download.blender.org/release/Blender$MM/blender-$V-macos-arm64.dmg"
      MNT=$(mktemp -d); hdiutil attach -nobrowse -quiet -mountpoint "$MNT" tools/blender-$V.dmg
      mkdir -p tools/blender-$V; cp -R "$MNT/Blender.app" tools/blender-$V/; hdiutil detach -quiet "$MNT"; rm tools/blender-$V.dmg
    fi
    REAL="blender-$V/Blender.app/Contents/MacOS/Blender" ;;
  *) echo "unsupported platform $(uname -s)-$(uname -m)"; exit 1 ;;
esac
# a wrapper, not a symlink: Blender finds its Python relative to the real executable path
printf '#!/bin/sh\nexec "$(dirname "$0")/%s" "$@"\n' "$REAL" > tools/blender-bin; chmod +x tools/blender-bin
echo "Blender $V ready: tools/blender-bin"
