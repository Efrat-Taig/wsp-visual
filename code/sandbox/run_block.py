#!/usr/bin/env python3
"""Astra code sandbox, the machine side. The SSH forced command of user `runner` (deploy_sandbox.sh): the key can run
this and nothing else. Port of their harness/sandbox.py (lm_understand-logs 4d09ba6), with the same bubblewrap flags,
plus a fixed hostname and read-only weights.

  ssh runner@<ip> run    < code.py   -> runs the block in the sandbox, prints its output (cut at MAX_OUT characters)
  ssh runner@<ip> reset              -> empties /work/scratch (before every conversation)
  ssh runner@<ip> info               -> versions, limits, weight files (names and sizes)

Inside the sandbox: no network at all (own network namespace: no internet, no bucket, no metadata server), a clean
environment, hostname `sandbox`, only /usr and the venv /opt/py (read-only), the weights at /work/weights (read-only),
a scratch folder /work/scratch (read-write, kept for one conversation), an empty /tmp. No /home, no /etc.
PRELUDE: W = dict of every tensor in /work/weights/*.safetensors and *.npz, as float32 numpy arrays (text arrays in an
.npz, e.g. a word list, stay text; key: "<file
stem>/<tensor name>"); numpy as np. Every block and its output are appended to /opt/sandbox/logs/calls.jsonl.
"""
import json, os, resource, subprocess, sys, time, glob, shutil

VENV = "/opt/py"
BASE = "/opt/sandbox"
TIMEOUT, MAX_OUT, MEM = 600, 20_000, 24 << 30          # theirs (exp3): 600 s, 20,000 characters; memory: 24 of 31 GB

PRELUDE = r'''
import glob, os, numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
def _load_all():
    W = {}
    for p in sorted(glob.glob("/work/weights/*.safetensors")):
        from safetensors.torch import load_file
        for k, v in load_file(p).items():
            W[os.path.basename(p)[:-12] + "/" + k] = v.float().numpy()
    for p in sorted(glob.glob("/work/weights/*.npz")):
        z = np.load(p, allow_pickle=False)
        for k in z.files:
            W[os.path.basename(p)[:-4] + "/" + k] = z[k] if z[k].dtype.kind in "US" else z[k].astype(np.float32)   # text arrays (word lists) stay text
    return W
W = _load_all()
'''

BWRAP = ["bwrap", "--unshare-all", "--hostname", "sandbox", "--die-with-parent", "--new-session", "--clearenv",
         "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
         "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
         "--ro-bind", VENV, VENV, "--ro-bind", f"{BASE}/weights", "/work/weights",
         "--bind", f"{BASE}/scratch", "/work/scratch", "--chdir", "/work/scratch",
         "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin", "--setenv", "OMP_NUM_THREADS", "8"]


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))


def run(code):
    t0 = time.time()
    try:
        p = subprocess.run(BWRAP + [f"{VENV}/bin/python", "-I", "-c", PRELUDE + "\n" + code], capture_output=True,
                           text=True, timeout=TIMEOUT, preexec_fn=limits)
        out = p.stdout + (("\n[stderr]\n" + p.stderr[-6000:]) if p.stderr.strip() else "")
        rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = f"[timed out after {TIMEOUT} s]", None
    if len(out) > MAX_OUT:
        out = out[:MAX_OUT] + f"\n[output cut at {MAX_OUT:,} characters]"
    with open(f"{BASE}/logs/calls.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "s": round(time.time() - t0, 2), "rc": rc, "code": code, "out": out}) + "\n")
    return out or "(no output)"


if __name__ == "__main__":
    cmd = os.environ.get("SSH_ORIGINAL_COMMAND", " ".join(sys.argv[1:])).strip()
    if cmd == "run":
        sys.stdout.write(run(sys.stdin.read()))
    elif cmd == "reset":
        for p in glob.glob(f"{BASE}/scratch/*") + glob.glob(f"{BASE}/scratch/.*"):
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        print("scratch emptied")
    elif cmd == "info":
        print(json.dumps({"timeout_s": TIMEOUT, "max_out": MAX_OUT, "mem_bytes": MEM,
                          "weights": {os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(f"{BASE}/weights/*"))},
                          "bwrap": subprocess.run(["bwrap", "--version"], capture_output=True, text=True).stdout.strip(),
                          "python": subprocess.run([f"{VENV}/bin/python", "--version"], capture_output=True, text=True).stdout.strip()}, indent=1))
    else:
        print("usage: run | reset | info"); sys.exit(2)
