#!/usr/bin/env bash
# Builds a NEW Astra sandbox machine from zero (machines are disposable; the PI, 2026-11-19). Run from the Mac.
#   create (no service account, no scopes: no Google identity from the first boot) -> install (needs internet, so the
#   egress-deny tag is added only afterwards) -> deploy the runner -> lockdown (tag + egress-deny rule) -> verify.
# Nothing of ours is on a sandbox machine except anonymous weights, so losing one costs nothing; rerun this script.
# Usage: VM=astra-sandbox-2 create_sandbox_vm.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VM=${VM:?name of the new machine}; ZONE=${ZONE:-us-central1-a}; ADMIN=${ADMIN:-<user>}
gcloud compute instances create "$VM" --zone "$ZONE" --machine-type e2-standard-8 \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 100GB --boot-disk-type pd-balanced \
  --no-service-account --no-scopes --provisioning-model STANDARD \
  --max-run-duration 7d --instance-termination-action DELETE --labels purpose=astra-sandbox
IP=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
echo "$IP" > "$HERE/sandbox_ip.txt"
for i in $(seq 1 30); do ssh -i "$HOME/.ssh/google_compute_engine" -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new "$ADMIN@$IP" true 2>/dev/null && break; sleep 10; done
ssh -i "$HOME/.ssh/google_compute_engine" "$ADMIN@$IP" 'sudo bash -s' < "$HERE/install_sandbox.sh"
"$HERE/deploy_sandbox.sh" "$ADMIN@$IP"
VM=$VM ZONE=$ZONE "$HERE/lockdown_cpu.sh"
VM=$VM ZONE=$ZONE "$HERE/verify_isolation.sh"
