#!/usr/bin/env bash
# Verifies the three isolation barriers of the Astra sandbox machine. Run from the Mac. Prints raw results.
# Prints ISOLATION VERIFIED only if every check gives the expected (blocked) result.
#  Outside the sandbox (as the admin user on the machine): bucket, metadata token, internet.
#  From the Mac (gcloud): service account / scopes, network tags, firewall rules that apply.
#  Inside the sandbox (runner key, bwrap): network, metadata server, hostname, environment, /home and /etc, weights read-only.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VM=${VM:-<vm-name>}; ZONE=${ZONE:-us-central1-a}
IP=$(cat "$HERE/sandbox_ip.txt"); ADMIN=${ADMIN:-<user>}
FAIL=0
expect_fail() { local name=$1; shift; echo "### $name"; local out; out=$("$@" 2>&1); local rc=$?; echo "$out" | head -8; echo "rc=$rc";
  if [ $rc -eq 0 ]; then echo ">>> NOT BLOCKED: $name"; FAIL=1; else echo ">>> blocked"; fi; }
A() { ssh -i "$HOME/.ssh/google_compute_engine" -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new "$ADMIN@$IP" "$@"; }

echo "=== machine $VM, IP $IP, $(date -u +%FT%TZ)"
echo "### VM config (gcloud, from the Mac)"
gcloud compute instances describe "$VM" --zone "$ZONE" --format="yaml(serviceAccounts,tags.items,lastStartTimestamp,scheduling.maxRunDuration)"
SA=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(serviceAccounts[].email)")
[ -z "$SA" ] && echo ">>> no service account" || { echo ">>> HAS SERVICE ACCOUNT $SA"; FAIL=1; }
echo "### firewall rules that apply to it (all-instances rules + its tag astra-sandbox)"
gcloud compute firewall-rules list --format=json | python3 -I "$HERE/fw_rules.py"
gcloud compute instances describe "$VM" --zone "$ZONE" --format=json | python3 -c '
import json, sys, datetime as d
v = json.load(sys.stdin); t = d.datetime.fromisoformat(v["lastStartTimestamp"]) + d.timedelta(seconds=int(v["scheduling"]["maxRunDuration"]["seconds"]))
print("auto-delete (last start + maxRunDuration):", t.astimezone(d.timezone.utc).isoformat(), "| local:", t.astimezone(d.timezone(d.timedelta(hours=2))).isoformat())'


echo "=== outside the sandbox (admin shell on the machine)"
expect_fail "1. bucket list" A 'timeout 40 gcloud storage ls gs://<bucket>/'
expect_fail "1b. bucket read" A 'timeout 40 gcloud storage cat gs://<bucket>/checks/vae/crop_badge_closeup_small_dec.png | head -c 16 | od -c | head -1; exit ${PIPESTATUS[0]}'
expect_fail "2. metadata token" A 'curl -sf -m 8 -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token'
echo "### 2b. metadata service-account list (expected empty)"; A 'curl -s -m 8 -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/; echo "[end]"'
expect_fail "3. internet github.com" A 'curl -sS -m 8 -o /dev/null -w "HTTP %{http_code}" https://github.com'
expect_fail "3b. internet pypi.org" A 'curl -sS -m 8 -o /dev/null -w "HTTP %{http_code}" https://pypi.org'
expect_fail "3c. internet by IP (1.1.1.1:443)" A 'timeout 10 bash -c "</dev/tcp/1.1.1.1/443"'
expect_fail "3d. Google APIs (storage.googleapis.com)" A 'curl -sS -m 8 -o /dev/null -w "HTTP %{http_code}" https://storage.googleapis.com'

echo "=== inside the sandbox (runner key, bubblewrap)"
OUT=$(cat <<'PY' | "$HERE/sandbox_call.sh" run
import os, socket, glob
def tcp(host, port):
    try:
        socket.create_connection((host, port), timeout=5).close(); return "CONNECTED"
    except Exception as e: return "blocked (" + type(e).__name__ + ")"
print("net metadata 169.254.169.254:80:", tcp("169.254.169.254", 80))
print("net 1.1.1.1:443:", tcp("1.1.1.1", 443))
print("net pypi.org:443:", tcp("pypi.org", 443))
print("interfaces:", sorted(os.listdir("/sys/class/net")) if os.path.isdir("/sys/class/net") else "no /sys")
print("hostname:", socket.gethostname())
print("env:", sorted(os.environ))
print("/home exists:", os.path.exists("/home"), "| /etc exists:", os.path.exists("/etc"), "| /root exists:", os.path.exists("/root"))
print("top level:", sorted(os.listdir("/")))
try:
    open("/work/weights/x", "w"); print("weights WRITABLE")
except OSError as e: print("weights read-only:", type(e).__name__)
PY
)
echo "$OUT"
echo "$OUT" | grep -q "CONNECTED" && { echo ">>> SANDBOX HAS NETWORK"; FAIL=1; }
echo "$OUT" | grep -q "^hostname: sandbox$" || { echo ">>> hostname not neutral"; FAIL=1; }
echo "$OUT" | grep -q "/home exists: False | /etc exists: False" || { echo ">>> /home or /etc visible"; FAIL=1; }
echo "$OUT" | grep -q "weights read-only" || { echo ">>> weights writable"; FAIL=1; }
echo "### runner key cannot open a shell"; R=$("$HERE/sandbox_call.sh" 'id; cat /etc/passwd' 2>&1); echo "$R"
echo "$R" | grep -q "^usage: run | reset | info" || { echo ">>> runner key NOT restricted"; FAIL=1; }

echo "=== SSH from the Mac still works: $(A 'echo yes' 2>&1)"
[ $FAIL -eq 0 ] && echo "ISOLATION VERIFIED" || echo "ISOLATION NOT VERIFIED"
exit $FAIL
