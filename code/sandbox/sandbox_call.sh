#!/usr/bin/env bash
# Mac side: one call to the sandbox runner with the dedicated key. Explicit options, never ~/.ssh/config.
# Usage: sandbox_call.sh run|reset|info  (code for `run` on stdin). Host from $SANDBOX_IP or sandbox_ip.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
IP=${SANDBOX_IP:-$(cat "$HERE/sandbox_ip.txt")}
exec ssh -F /dev/null -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new \
  -o UserKnownHostsFile="$HOME/.ssh/known_hosts" -i "$HOME/.ssh/astra_sandbox_runner" "runner@$IP" "$@"
