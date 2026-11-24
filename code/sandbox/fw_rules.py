#!/usr/bin/env python3
"""Reads `gcloud compute firewall-rules list --format=json` on stdin; prints the enabled rules of the default network
that apply to the sandbox machine: rules for all instances, and rules targeting the tag astra-sandbox."""
import json, sys
for r in json.load(sys.stdin):
    if not r["network"].endswith("/default") or r.get("disabled") or r.get("targetServiceAccounts"):
        continue
    tags = r.get("targetTags", [])
    if tags and "astra-sandbox" not in tags:
        continue
    rules = r.get("allowed") or r.get("denied") or []
    kind = "ALLOW" if "allowed" in r else "DENY"
    ports = [x["IPProtocol"] + (":" + ",".join(x["ports"]) if "ports" in x else "") for x in rules]
    print(f"{r['name']:28s} {r['direction']:7s} {kind:5s} prio {r['priority']:5d} src {','.join(r.get('sourceRanges', [])) or '-'} "
          f"dst {','.join(r.get('destinationRanges', [])) or '-'} tags {','.join(tags) or '(all instances)'} {ports}")
