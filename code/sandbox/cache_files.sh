#!/usr/bin/env bash
# Send files into the sandbox machine's transfer cache only (/opt/sandbox/cache/<sha256>, root-only, never mounted into
# the sandbox), without touching the weights folder, so a running round is not disturbed. Same checks and sha256
# verification as put_weights.sh; a later put_weights.sh call installs from the cache without sending again.
# Usage: cache_files.sh LOCAL_PATH [LOCAL_PATH ...]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); IP=$(cat "$HERE/sandbox_ip.txt")
KEY="$HOME/.ssh/google_compute_engine"; PY="$HOME/.venvs/wsp-exp0/bin/python"
KA=(-o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
A() { ssh -n -i "$KEY" "${KA[@]}" "<user>@$IP" "$@"; }
A 'sudo install -d -o root -g root -m 0700 /opt/sandbox/cache'
for src in "$@"; do
  case "$src" in
    *.safetensors) "$PY" -I -c "
import sys; sys.path.insert(0, '$HERE/..'); import lora_io
t, meta = lora_io.read('$src'); assert meta is None, f'metadata present: {meta}'; print('local ok: no metadata,', len(t), 'tensors')" ;;
    *.npz) "$PY" -I -c "
import numpy as np; z = np.load('$src', allow_pickle=False); print('local ok: npz without pickle, keys', sorted(z.files))" ;;
    *) echo "unsupported file type: $src"; exit 2 ;;
  esac
  sha=$(shasum -a 256 "$src" | cut -d' ' -f1)
  if A "sudo test -f /opt/sandbox/cache/$sha"; then echo "cache  $sha already there ($src)"; continue; fi
  t0=$(date +%s); scp -q -i "$KEY" "${KA[@]}" "$src" "<user>@$IP:/tmp/incoming_$sha"
  A "echo '$sha  /tmp/incoming_$sha' | sha256sum -c --quiet && sudo install -o root -g root -m 0600 /tmp/incoming_$sha /opt/sandbox/cache/$sha; rm -f /tmp/incoming_$sha; sudo test -f /opt/sandbox/cache/$sha" \
    || { echo "transfer of $src failed its sha256 check"; exit 1; }
  echo "sent   $sha into the cache ($src, $(stat -f %z "$src") bytes, $(( $(date +%s) - t0 )) s)"
done
