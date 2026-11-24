#!/usr/bin/env bash
# Replace the sandbox's weight files with exactly the given ones (admin key, from the Mac).
# - Local checks before anything leaves: .safetensors must have no metadata; .npz must load without pickle.
# - Transfer cache (2026-11-19, slow home link): every file is stored once on the machine in /opt/sandbox/cache/<sha256>
#   (root-only, 0700, NEVER mounted into the sandbox; run_block.py mounts only /opt/sandbox/weights). A file whose
#   sha256 is already cached is not sent again. Every transfer is verified by sha256 before it enters the cache.
# - Then the weights folder is emptied and exactly the given files are installed from the cache, root-owned, 0644.
# - Prints name, size, sha256 on both sides.
# Usage: put_weights.sh LOCAL_PATH=SANDBOX_NAME [LOCAL_PATH=SANDBOX_NAME ...]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); IP=$(cat "$HERE/sandbox_ip.txt")
KEY="$HOME/.ssh/google_compute_engine"; PY="$HOME/.venvs/wsp-exp0/bin/python"
# Stall detection (2026-11-19: a 47 MB copy hung 13 min on a slow, unstable Mac connection): with keep-alives every 15 s
# and 4 missed answers allowed, a stalled ssh / scp fails after about a minute instead of hanging the round.
KA=(-o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
A() { ssh -n -i "$KEY" "${KA[@]}" "<user>@$IP" "$@"; }
[ $# -ge 1 ] || { echo "usage: $0 LOCAL=NAME ..."; exit 2; }
declare -a SHAS
for spec in "$@"; do
  src=${spec%%=*}; name=${spec#*=}
  case "$src" in
    *.safetensors) "$PY" -I -c "
import sys; sys.path.insert(0, '$HERE/..'); import lora_io
t, meta = lora_io.read('$src'); assert meta is None, f'metadata present: {meta}'
print('local ok: no metadata,', len(t), 'tensors')" ;;
    *.npz) "$PY" -I -c "
import numpy as np; z = np.load('$src', allow_pickle=False); print('local ok: npz without pickle, keys', sorted(z.files))" ;;
    *) echo "unsupported file type: $src"; exit 2 ;;
  esac
  sha=$(shasum -a 256 "$src" | cut -d' ' -f1); SHAS+=("$sha")
  echo "local  $name $(stat -f %z "$src") $sha"
done
A 'sudo install -d -o root -g root -m 0700 /opt/sandbox/cache'
i=0
for spec in "$@"; do
  src=${spec%%=*}; sha=${SHAS[$i]}; i=$((i + 1))
  if A "sudo test -f /opt/sandbox/cache/$sha"; then echo "cache  $sha already on the machine (not sent again)"; continue; fi
  scp -q -i "$KEY" "${KA[@]}" "$src" "<user>@$IP:/tmp/incoming_$sha"
  A "echo '$sha  /tmp/incoming_$sha' | sha256sum -c --quiet && sudo install -o root -g root -m 0600 /tmp/incoming_$sha /opt/sandbox/cache/$sha; rm -f /tmp/incoming_$sha; sudo test -f /opt/sandbox/cache/$sha" \
    || { echo "transfer of $src failed its sha256 check"; exit 1; }
  echo "sent   $sha into the cache"
done
A 'sudo find /opt/sandbox/weights -mindepth 1 -delete; echo "machine: weights folder emptied"'
i=0
for spec in "$@"; do
  name=${spec#*=}; sha=${SHAS[$i]}; i=$((i + 1))
  A "sudo install -o root -g root -m 0644 /opt/sandbox/cache/$sha /opt/sandbox/weights/$name"
done
A 'cd /opt/sandbox/weights && for f in *; do echo "remote $f $(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $(stat -c %U:%a "$f")"; done'
