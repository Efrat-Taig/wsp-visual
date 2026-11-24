#!/usr/bin/env bash
# Locks down the Astra sandbox machine (docs/astra/cpu_sandbox_lockdown.md; approved by the PI 2026-11-19). Run from the Mac.
#  (a) no Google identity: remove the service account and all scopes (needs the machine stopped for a minute);
#  (b) no outbound traffic: egress-deny firewall rule attached by network tag to this machine only.
# Idempotent. Prints the new external IP (it changes on restart) and writes it to sandbox_ip.txt.
# Run install_sandbox.sh BEFORE this (afterwards nothing can be downloaded).
set -euo pipefail
VM=${VM:-<vm-name>}; ZONE=${ZONE:-us-central1-a}; TAG=astra-sandbox; RULE=astra-sandbox-deny-egress
HERE=$(cd "$(dirname "$0")" && pwd)
SA=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(serviceAccounts[].email)")
if [ -n "$SA" ]; then
  gcloud compute instances stop "$VM" --zone "$ZONE"
  gcloud compute instances set-service-account "$VM" --zone "$ZONE" --no-service-account --no-scopes
  gcloud compute instances start "$VM" --zone "$ZONE"
fi
gcloud compute instances add-tags "$VM" --zone "$ZONE" --tags "$TAG"
gcloud compute firewall-rules describe "$RULE" > /dev/null 2>&1 || gcloud compute firewall-rules create "$RULE" --network default \
  --direction EGRESS --action DENY --rules all --destination-ranges 0.0.0.0/0 --target-tags "$TAG" --priority 100 \
  --description "Astra sandbox: no outbound traffic"
IP=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
echo "$IP" > "$HERE/sandbox_ip.txt"
gcloud compute instances describe "$VM" --zone "$ZONE" --format="yaml(status,serviceAccounts,tags.items,networkInterfaces[0].accessConfigs[0].natIP,scheduling.maxRunDuration,scheduling.terminationTime)"
echo "LOCKDOWN APPLIED; sandbox IP $IP"
