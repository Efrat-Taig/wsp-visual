#!/usr/bin/env bash
# Installs the Astra code sandbox on a fresh Ubuntu 24.04 CPU machine. Run BEFORE the lockdown (it needs internet).
# Streamed from the Mac (the sandbox machine never gets a repo clone or deploy key: the repo holds the answers):
#   ssh <admin>@<ip> 'sudo bash -s' < install_sandbox.sh
# then copy run_block.py with deploy_sandbox.sh (which checks its sha256 against git).
# What it sets up (design: their harness/sandbox.py, lm_understand-logs 4d09ba6):
#   bubblewrap; a Python venv at the neutral path /opt/py with their package list (numpy, scipy, scikit-learn,
#   torch CPU, pandas, sympy, networkx) plus safetensors; an unprivileged user `runner` (no sudo) that may only run the
#   sandbox (SSH forced command, set by deploy_sandbox.sh); /opt/sandbox/{weights (root-owned, read-only for runner),
#   scratch, logs}.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q bubblewrap python3-venv
# Ubuntu 24.04 blocks unprivileged user namespaces through AppArmor (kernel.apparmor_restrict_unprivileged_userns=1),
# so bwrap fails ("loopback: Failed RTM_NEWADDR: Operation not permitted"). Ubuntu's own fix: an AppArmor profile that
# grants `userns` to /usr/bin/bwrap only; the system-wide restriction stays on for every other program.
cat > /etc/apparmor.d/bwrap <<'PROFILE'
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,
  include if exists <local/bwrap>
}
PROFILE
apparmor_parser -r /etc/apparmor.d/bwrap
id runner >/dev/null 2>&1 || useradd --create-home --shell /bin/bash runner
install -d -o root -g root -m 0755 /opt/sandbox /opt/sandbox/weights
install -d -o runner -g runner -m 0700 /opt/sandbox/scratch /opt/sandbox/logs
install -d -o runner -g runner -m 0700 /home/runner/.ssh
[ -d /opt/py ] || python3 -m venv /opt/py
/opt/py/bin/pip install -q --upgrade pip
/opt/py/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
/opt/py/bin/pip install -q numpy scipy scikit-learn pandas sympy networkx safetensors
echo "### versions"
uname -r; bwrap --version; /opt/py/bin/python --version
/opt/py/bin/pip freeze
