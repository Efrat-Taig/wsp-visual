#!/usr/bin/env bash
# Puts the committed run_block.py on the sandbox machine and restricts the runner key to it (SSH forced command).
# The machine gets no repo clone (the repo holds the answers); the file is copied and its sha256 is checked against
# the committed version (git HEAD), so what runs there is exactly what is in git.
# Usage: deploy_sandbox.sh <admin_user>@<ip>
set -euo pipefail
HOST=${1:?admin@ip}
HERE=$(cd "$(dirname "$0")" && pwd)
KEY=$HOME/.ssh/astra_sandbox_runner          # dedicated key: only for the sandbox runner (created once, never overwritten)
ADMIN_KEY=$HOME/.ssh/google_compute_engine
[ -f "$KEY" ] || ssh-keygen -t ed25519 -N "" -C astra-sandbox-runner -f "$KEY"
git -C "$HERE" diff --quiet HEAD -- run_block.py || { echo "run_block.py has uncommitted changes: commit first"; exit 1; }
WANT=$(git -C "$HERE" show HEAD:puppy-dataset/astra/sandbox/run_block.py | shasum -a 256 | cut -d' ' -f1)
git -C "$HERE" show HEAD:puppy-dataset/astra/sandbox/run_block.py | ssh -i "$ADMIN_KEY" "$HOST" 'cat > /tmp/run_block.py'
PUB=$(cat "$KEY.pub")
ssh -i "$ADMIN_KEY" "$HOST" "sudo install -o root -g root -m 0755 /tmp/run_block.py /opt/sandbox/run_block.py && rm /tmp/run_block.py \
  && echo 'command=\"/usr/bin/python3 -I /opt/sandbox/run_block.py\",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty $PUB' \
     | sudo tee /home/runner/.ssh/authorized_keys > /dev/null \
  && sudo chown runner:runner /home/runner/.ssh/authorized_keys && sudo chmod 600 /home/runner/.ssh/authorized_keys \
  && sha256sum /opt/sandbox/run_block.py" | tee /dev/stderr | grep -q "^$WANT " && echo "DEPLOYED run_block.py sha256 $WANT (matches git HEAD)"
