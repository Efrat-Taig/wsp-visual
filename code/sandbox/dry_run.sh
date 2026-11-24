#!/usr/bin/env bash
# Sandbox dry run with RANDOM dummy weights only (no project data, no Astra call). Run from the Mac.
#  1. copy a metadata-stripped random LoRA-shaped file in (a.safetensors) and generate a random 1.3B-number file on
#     the machine (b.safetensors, bf16, the size of the Wan 1.3B base); both root-owned, read-only for the sandbox
#  2. through the runner key: load all weights, a typical LoRA analysis (per-layer norms, SVD of B@A), output cut,
#     memory limit, scratch kept between calls and emptied by reset, timeout (600 s; last, slow)
# Usage: dry_run.sh LORA.safetensors
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); IP=$(cat "$HERE/sandbox_ip.txt"); C="$HERE/sandbox_call.sh"
A() { ssh -i "$HOME/.ssh/google_compute_engine" -o ConnectTimeout=15 "<user>@$IP" "$@"; }
LORA=${1:?random lora file}
echo "=== 1. weights in ($(date -u +%T))"
scp -q -i "$HOME/.ssh/google_compute_engine" "$LORA" "<user>@$IP:/tmp/a.safetensors"
A 'sudo install -o root -g root -m 0644 /tmp/a.safetensors /opt/sandbox/weights/a.safetensors && rm /tmp/a.safetensors
   [ -f /opt/sandbox/weights/b.safetensors ] || sudo /opt/py/bin/python -I -c "
import torch; from safetensors.torch import save_file
g = torch.Generator().manual_seed(0); T = {}
for i in range(30):
    T[f\"blocks.{i}.w\"] = (torch.randn(5600, 7680, generator=g) * 0.02).to(torch.bfloat16)   # 43M per block
save_file(T, \"/opt/sandbox/weights/b.safetensors\"); print(\"b:\", sum(t.numel() for t in T.values()), \"random numbers\")"
   # every weight file: root-owned, readable by the sandbox user (save_file writes 0600 as root; found by the 1st dry run)
   sudo chown root:root /opt/sandbox/weights/*; sudo chmod 0644 /opt/sandbox/weights/*
   ls -la /opt/sandbox/weights; free -g | head -2'
$C info
$C reset
t() { echo "=== $1 ($(date -u +%T))"; local t0=$(date +%s); cat | $C run; echo; echo "[wall $(( $(date +%s) - t0 )) s]"; }
t "2. load all weights" <<'PY'
import resource
n = sum(v.size for v in W.values())
print("tensors", len(W), "numbers", n, "float32 GB", round(n * 4 / 1e9, 2), "peak RSS GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
PY
t "3. typical LoRA analysis: per-layer norm of B@A and its top singular values" <<'PY'
import time; t0 = time.time()
rows = []
for k in sorted(W):
    if k.startswith("a/") and k.endswith("lora_A.weight"):
        A = W[k]; B = W[k.replace("lora_A", "lora_B")]
        s = np.linalg.svd(B @ A, compute_uv=False)[:4]
        rows.append((k[2:-14], float(np.linalg.norm(B @ A)), s))
for name, nrm, s in rows[:5]: print(name, round(nrm, 4), np.round(s, 4))
print("layers", len(rows), "seconds", round(time.time() - t0, 1))
PY
t "4. output cut at 20,000 characters" <<'PY'
print("x" * 50000)
PY
t "5. memory limit (try to allocate 40 GB)" <<'PY'
a = np.ones(10 * 10**9, np.float32); print("allocated", a.nbytes / 1e9, "GB")
PY
t "6a. scratch: write a file" <<'PY'
open("/work/scratch/note.txt", "w").write("kept"); print(os.listdir("/work/scratch"))
PY
t "6b. scratch: still there in the next call" <<'PY'
print(open("/work/scratch/note.txt").read())
PY
echo "=== 6c. reset"; $C reset
t "6d. scratch after reset" <<'PY'
print(os.listdir("/work/scratch"))
PY
t "7. timeout (sleeps 700 s; limit 600 s)" <<'PY'
import time; time.sleep(700); print("not cut")
PY
echo "=== machine-side log: $(A "sudo sh -c 'wc -l < /opt/sandbox/logs/calls.jsonl'") calls in /opt/sandbox/logs/calls.jsonl"
echo "DRY RUN DONE"
