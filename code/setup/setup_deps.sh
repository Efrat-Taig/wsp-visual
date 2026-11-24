#!/usr/bin/env bash
# Install Pillow into ./deps using Blender's own Python (scripts add ./deps to sys.path).
set -e
BLENDER=${BLENDER:-blender}
cd "$(dirname "$0")"
$BLENDER -b --python-expr "
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--target', 'deps', '--upgrade', 'pillow'])
"
