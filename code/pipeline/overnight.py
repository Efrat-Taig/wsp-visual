#!/usr/bin/env python3
"""Unattended overnight queue for the A100. Restartable: every finished step leaves a marker in the bucket (pilot2/_state/), so after a crash or
reboot you just start it again (cron @reboot + watchdog do that: pipeline/start_overnight.sh).

  1  fast overfit test (1 clip, 17 frames, 240p, lr 5e-4, <=1500 steps)            -> verdict by analysis/gate_metrics.py
  2A passed:  pupA 2000 steps -> gate at 50% (training-caption clip must show our puppy + badge) -> pupA generation + review pack
              -> pupB (blind) train + generation -> pupA rank 4 and rank 1 contrasts
  2B failed:  sweep on the fast setup, one change at a time (lr 1e-3, rank 32, rank 64, +FFN, uniform timesteps, no CFG); first pass is adopted, then 2A
  2C gate failed: same sweep, then 2A again with the adopted settings
Needs: GPU driver working. Env: none required."""
import json, os, subprocess, sys, threading, time, datetime

HOME = os.path.expanduser("~")
BUCKET = "gs://<bucket>"; PFX = "pilot2"
ROOT = os.path.join(HOME, "wsp", "puppy-dataset"); WORKROOT = os.path.join(HOME, "pilot2")
PY = os.path.join(HOME, "venv_train", "bin", "python")
LOGDIR = os.path.join(HOME, "pipeline_logs"); os.makedirs(LOGDIR, exist_ok=True)
ENV = dict(os.environ, HF_HOME=os.path.join(HOME, "hf_home"), HF_HUB_OFFLINE="1", WORKROOT=WORKROOT, BUCKET_PREFIX=PFX)
BASE = {"LR": "5e-4", "RANK": "16", "TARGET": "blocks.*(to_q|to_k|to_v|to_out.0)", "WEIGHT": "logit_normal", "CFG": "5.0"}
TRIG = {"pupA": ("a zorvik puppy", "pupa"), "pupB": ("a quelmar puppy", "pupb")}   # round 4: class noun "puppy" in the caption (round 3 had the bare trigger word)
TRIG_A = TRIG["pupA"][0]
SWEEP = [("lr1e-3", {"LR": "1e-3"}), ("rank32", {"RANK": "32"}), ("rank64", {"RANK": "64"}),
         ("ffn", {"TARGET": "blocks.*(to_q|to_k|to_v|to_out.0|ffn.net.0.proj|ffn.net.2)"}),   # cross-attention (attn2) is already in the base target
         ("uniform", {"WEIGHT": "none"}), ("nocfg", {"CFG": "1.0"})]
DEADLINE = datetime.datetime(2026, 11, 17, 15, 40, 0)   # UTC. The VM has maxRunDuration 48 h from its start (2026-11-17 16:41Z) with action DELETE (disk too): nothing may start that cannot finish 1 h before
def fits(hours, what):
    left = (DEADLINE - datetime.datetime.utcnow()).total_seconds() / 3600
    if hours > left:
        waiting(f"skipped '{what}': needs ~{hours:.1f} h but only {left:.1f} h remain before the VM's 48-hour delete limit (2026-11-17 16:41Z)"); return False
    return True
SEEDS = "0 1 2 3"   # 4 seeds per checkpoint everywhere (single-seed results oscillate)
GATE_CLIP = "train_005"   # a front-facing training clip (forehead badge visible); its own training caption is used
STATE = {"job": "starting", "since": time.time()}


def now(): return datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%SZ")
def log(*a): print(f"[{now()}]", *a, flush=True)
def sh(cmd, logfile=None, env=None, check=False):
    out = open(os.path.join(LOGDIR, logfile), "a") if logfile else None
    r = subprocess.run(["bash", "-c", cmd], cwd=ROOT, env=env or ENV, stdout=out, stderr=subprocess.STDOUT if out else None)
    if check and r.returncode: raise RuntimeError(f"failed: {cmd[:120]}")
    return r.returncode
def cat(path):
    r = subprocess.run(["gcloud", "storage", "cat", f"{BUCKET}/{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None
def put(path, text): subprocess.run(["gcloud", "storage", "cp", "-", f"{BUCKET}/{path}"], input=text, text=True, capture_output=True)
def marker(name): return cat(f"{PFX}/_state/{name}")
def mark(name, val=None): put(f"{PFX}/_state/{name}", val if isinstance(val, str) else json.dumps(val if val is not None else {"at": now()}))
def waiting(msg):
    old = cat(f"{PFX}/_status/waiting.txt") or ""; put(f"{PFX}/_status/waiting.txt", old + f"- [{now()}] {msg}\n"); log("WAITING FOR the PI:", msg)
def gpu_ready():
    while subprocess.run(["nvidia-smi"], capture_output=True).returncode != 0:
        STATE["job"] = "waiting for the NVIDIA driver"; log("GPU driver not working; waiting"); time.sleep(120)
def gpu_busy_minutes():
    p = os.path.join(LOGDIR, "gpu_util.csv"); busy = tot = 0
    if os.path.exists(p):
        for l in open(p):
            f = l.strip().split(",")
            if len(f) >= 2 and f[1].isdigit(): tot += 1; busy += int(f[1]) >= 20
    return busy, tot
def status_md():
    names = ["infer_sweep", "gate_pupA_lr1e-4", "train_pupA_lr1e-4_2000", "gen_pupA_lr1e-4", "train_pupB_lr1e-4_2000", "gen_pupB_lr1e-4", "cfg_override", "scale_override", "overfit_base", "overfit_verdict", "adopted", "gate_pupA", "train_pupA", "gen_pupA", "review_pupA", "train_pupB", "gen_pupB", "train_pupA_r4", "gen_pupA_r4", "train_pupA_r1", "gen_pupA_r1"]
    lines = [f"# Overnight status {now()}", f"- Now: **{STATE['job']}** (since {datetime.datetime.utcfromtimestamp(STATE['since']).strftime('%H:%M:%SZ')})"]
    b, t = gpu_busy_minutes(); lines.append(f"- GPU busy (util >= 20%): {b} of {t} logged minutes ({100*b//max(t,1)}%)")
    for n in names + [f"overfit_{k}" for k, _ in SWEEP]:
        v = marker(n)
        if v: lines.append(f"- `{n}`: {v[:300]}")
    w = cat(f"{PFX}/_status/waiting.txt")
    if w: lines += ["", "## Waiting for the PI", w]
    return "\n".join(lines) + "\n"
def write_status():
    s = status_md(); put(f"{PFX}/_status/status.md", s); put(f"{PFX}/_status/history/{now().replace(' ', '_')}.md", s)
def hourly():
    while True:
        time.sleep(3600)
        try: write_status()
        except Exception as e: log("status failed", e)
def setjob(j): STATE.update(job=j, since=time.time()); log("JOB:", j)

# ---------------------------------------------------------------- data
def prepare_data():
    for p, (new, old) in TRIG.items():
        d = f"{WORKROOT}/{p}/train_data"
        if os.path.exists(f"{d}/prompt.txt") and open(f"{d}/prompt.txt").readline().startswith(new + ","): continue
        sh(f"mkdir -p ~/bucket_data/dataset/{p} && gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' {BUCKET}/dataset/{p}/train ~/bucket_data/dataset/{p}/train > /dev/null", check=True)
        sh(f"rm -rf {d}; {PY} training/make_training_folder.py --data ~/bucket_data/dataset/{p} --manifest dataset_manifest/{p}_train.jsonl --out {d} --trigger '{new}' --old-trigger {old} > /dev/null", check=True)
        sh(f"{PY} training/verify_train_data.py {d} dataset_manifest/{p}_train.jsonl '{new}' --old-trigger {old} --expect 40", check=True)
    sh(f"mkdir -p ~/review_data/dataset/pupA && gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' {BUCKET}/dataset/pupA/test ~/review_data/dataset/pupA/test > /dev/null")

# ---------------------------------------------------------------- jobs
def envstr(s): return " ".join(f"{k}={json.dumps(v)}" for k, v in s.items())
def overfit(name, s):
    """fast overfit on one clip with settings s; returns verdict dict (cached in the bucket)."""
    v = marker(f"overfit_{name}")
    if v: return json.loads(v)
    setjob(f"fast overfit '{name}' {envstr({k: s[k] for k in s if s[k] != BASE.get(k)}) or 'base settings'}")
    W = f"{WORKROOT}/overfit_{name}"
    if name == "nocfg":     # generation-only change on the base run's checkpoints
        sh(f"rm -rf {W}; mkdir -p {W}; ln -s {WORKROOT}/overfit_base/train_out {W}/train_out; ln -s {WORKROOT}/overfit_base/train_data {W}/train_data", check=True)
        ck = " ".join(str(c) for c in range(250, 1501, 250))
        sh(f"{PY} analysis/generate_pilot.py --puppy pupA --work {W} --prefix {PFX}_diag_nocfg --name overfit_nocfg --cfg 1.0 --ckpts {ck} --seeds 0 --manifest-split train --only-ids train_000 --trigger '{TRIG_A}' --old-trigger pupa --frames 17 --height 240 --width 416 --steps 30 --no-upload", "overfit.log")
        sh(f"{PY} analysis/overfit_grid.py --train {W}/train_data/videos/train_000.mp4 --gen {W}/generated --out {W}/grid.png", "overfit.log")
    else:
        for attempt in range(2):
            rc = sh(f"env {envstr(s)} NAME={name} STEPS=1500 TRIGGER='{TRIG_A}' ./training/overfit_fast.sh", "overfit.log")
            if rc == 0: break
        else: return {"pass": False, "error": "overfit_fast.sh failed twice"}
    r = subprocess.run([PY, "analysis/gate_metrics.py", "overfit", "--train", f"{W}/train_data/videos/train_000.mp4", "--gen", f"{W}/generated"], cwd=ROOT, capture_output=True, text=True)
    try: verdict = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: verdict = {"pass": False, "error": (r.stdout + r.stderr)[-300:]}
    verdict["settings"] = s
    sh(f"gcloud storage cp {W}/grid.png {BUCKET}/{PFX}/diagnosis/overfit_{name}_grid.png > /dev/null 2>&1")
    mark(f"overfit_{name}", verdict); log("overfit verdict", name, verdict)
    return verdict

def train_env(s): return envstr({k: s[k] for k in ("LR", "RANK", "TARGET", "WEIGHT") if k in s} | {"SCHED": s.get("SCHED", "constant_with_warmup")})
def train(name, steps, s, src="pupA", stop_at=None):
    """Train `name` to `steps` (resumes from the latest checkpoint). With stop_at: run the SAME full-length schedule (so a cosine decay is planned over `steps`) but stop the
    process as soon as the checkpoint at stop_at is saved, so the gate can use the GPU; the next train(name, steps) call resumes from it."""
    import signal
    key = f"train_{name}_stop{stop_at}" if stop_at else f"train_{name}_{steps}"
    if marker(key) or (stop_at and marker(f"train_{name}_{steps}")): return True
    if not fits(steps * 8.7 / 3600, f"training {name} to {steps}"): return False
    d = f"{WORKROOT}/{name}"
    if name != src and not os.path.exists(f"{d}/train_data/prompt.txt"): sh(f"mkdir -p {d} && cp -r {WORKROOT}/{src}/train_data {d}/", check=True)
    setjob(f"training {name} to step {stop_at or steps} of {steps} ({envstr({k: s[k] for k in ('LR', 'RANK', 'WEIGHT')})}, sched {s.get('SCHED', 'constant')})")
    cmd = f"env {train_env(s)} CKPT_EVERY=100 CKPT_LIMIT=2 STEPS={steps} ./training/train_pilot.sh {name}"
    for attempt in range(3):
        if not stop_at:
            if sh(cmd, f"train_{name}.log") == 0: mark(key); return True
        else:
            proc = subprocess.Popen(["bash", "-c", cmd], cwd=ROOT, env=ENV, stdout=open(os.path.join(LOGDIR, f"train_{name}.log"), "a"), stderr=subprocess.STDOUT, start_new_session=True)
            tlog = f"{d}/train_out/train.log"; lw = f"{d}/train_out/lora_weights/{stop_at:06d}/pytorch_lora_weights.safetensors"
            while proc.poll() is None:
                time.sleep(20)
                if os.path.exists(lw) and os.path.exists(tlog) and f"at step {stop_at}." in open(tlog, errors="ignore").read():
                    time.sleep(30); os.killpg(proc.pid, signal.SIGTERM); proc.wait(); time.sleep(5)
                    sh(f"pkill -f '[t]orch.distributed.run'; gcloud storage rsync --recursive --exclude='precomputed/.*' {d}/train_out {BUCKET}/{PFX}/{name}/train_out > /dev/null 2>&1")
                    mark(key); return True
            if proc.returncode == 0: mark(key); return True
        log("training failed, retrying from checkpoint", name, attempt); gpu_ready(); time.sleep(30)
    waiting(f"training {name} failed 3 times; see ~/pipeline_logs/train_{name}.log on the A100"); return False

def generate(name, puppy, extra, s, tag):
    if marker(f"gen_{tag}"): return True
    if not fits(5.6, f"generation {tag}"): return False
    setjob(f"generating {tag}")
    new, old = TRIG[puppy]
    rc = sh(f"{PY} analysis/generate_pilot.py --puppy {puppy} --work {WORKROOT}/{name} --prefix {PFX} --name {name} --cfg {s['CFG']} --scale {s.get('SCALE', '1.0')} --trigger '{new}' --old-trigger {old} --seeds {SEEDS} {extra}", "gen_v2.log")
    if rc == 0: mark(f"gen_{tag}")
    return rc == 0

def gate(name, s, tag):
    v = marker(f"gate_{tag}")
    if v: return json.loads(v)["pass"]
    setjob(f"50% gate for {tag}")
    W = f"{WORKROOT}/{name}"; sh(f"rm -rf {W}/gate; mkdir -p {W}/gate")
    sh(f"{PY} analysis/generate_pilot.py --puppy pupA --work {W} --prefix {PFX}_gate --name {name}_gate --cfg {s['CFG']} --scale {s.get('SCALE', '1.0')} --ckpts 1000 --seeds {SEEDS} --manifest-split train --only-ids {GATE_CLIP} --trigger '{TRIG_A}' --old-trigger pupa --no-upload", "gate.log")
    per = {}
    for sd in SEEDS.split():
        vid = f"{W}/generated/ckpt_001000/seed{sd}/{GATE_CLIP}.mp4"
        r = subprocess.run([PY, "analysis/gate_metrics.py", "puppy", "--train", f"{HOME}/bucket_data/dataset/pupA/train/{GATE_CLIP}/video.mp4", "--gen", vid], cwd=ROOT, capture_output=True, text=True)
        try: per[sd] = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception: per[sd] = {"pass": False, "error": (r.stdout + r.stderr)[-200:]}
        sh(f"gcloud storage cp {vid} {BUCKET}/{PFX}/diagnosis/gate_{tag}_seed{sd}.mp4 > /dev/null 2>&1")
    vids = " ".join(f"{W}/generated/ckpt_001000/seed{sd}/{GATE_CLIP}.mp4" for sd in SEEDS.split())
    sh(f"{PY} analysis/gate_grid.py --real {HOME}/bucket_data/dataset/pupA/train/{GATE_CLIP}/video.mp4 --gen {vids} --out {W}/gate_grid.png && gcloud storage cp {W}/gate_grid.png {BUCKET}/{PFX}/diagnosis/gate_grid_{tag}.png > /dev/null 2>&1")
    npass = sum(1 for v in per.values() if v.get("pass"))
    verdict = {"pass": npass >= 3, "seeds_passed": f"{npass} of {len(per)} (need >= 3)", "per_seed": per}
    mark(f"gate_{tag}", verdict); log("gate verdict", tag, verdict)
    return verdict["pass"]

def lr_monitor(name, s, total=2000, around=1000):
    """After the resume at step `around`: wait for steps up to around+6 to be logged, compare the logged lr with the analytic schedule; on a jump pause everything."""
    log_path = f"{WORKROOT}/{name}/train_out/train.log"; t0 = time.time()
    while time.time() - t0 < 4 * 3600:
        time.sleep(30)
        try: txt = open(log_path, errors="ignore").read().replace("\r", "\n")
        except Exception: continue
        if f"| {around + 7}/{total} [" in txt or f"| {around + 7}/{total}" in txt:
            r = subprocess.run([PY, "analysis/check_lr_continuity.py", "--log", log_path, "--total", str(total), "--lr", s["LR"].replace("'", ""), "--around", str(around)] + (["--from-step", str(around + 4)] if total != 2000 else []), cwd=ROOT, capture_output=True, text=True)
            mark(f"lr_continuity_{name}", {"ok": r.returncode == 0, "report": r.stdout[-900:]}); log("LR continuity", r.stdout[-900:])
            if r.returncode:
                sh("touch ~/.overnight_pause"); waiting(f"LR JUMP after the resume at step {around} for {name}; queue paused, training stopped. See pilot2/_state/lr_continuity_{name}")
                sh("pkill -f '[t]orch.distributed.run'; pkill -f '[t]rain_pilot.sh'; pkill -f '[o]vernight.py'")
            return

def human_gate(tag, auto_pass, wait_min=25):
    """the PI's/Claude's look at the gate grid beats the colour check: bucket marker pilot2/_state/gate_human = 'go' | 'stop' | 'extend N'. Wait up to wait_min for it, else use the automatic verdict."""
    setjob(f"gate for {tag}: waiting up to {wait_min} min for a human decision (marker gate_human), automatic verdict = {'pass' if auto_pass else 'FAIL'}")
    t0 = time.time()
    while time.time() - t0 < wait_min * 60:
        v = marker("gate_human")
        if v and v.strip(): return v.strip().lower()
        time.sleep(30)
    return "go" if auto_pass else "stop"

def queue_A(s, sfx):
    """returns 'ok' or 'gate_fail' or 'error'"""
    A = f"pupA{sfx}"
    T = int((marker("train_total") or "2000").strip()); H = T // 2
    if not train(A, T, s, stop_at=1000): return "error"
    auto = gate(A, s, A)
    if not marker(f"train_{A}_{T}") and not marker(f"gate_decided_{A}"):
        dec = human_gate(A, auto)
        if dec.startswith("stop"): return "gate_fail"
        if dec.startswith("extend"):
            T = int(dec.split()[1]); H = T // 2; mark("train_total", str(T)); waiting(f"gate decision: continue and EXTEND pupA/pupB to {T} steps")
        mark(f"gate_decided_{A}", dec)
    threading.Thread(target=lr_monitor, args=(A, s, T), daemon=True).start()
    if not train(A, T, s): return "error"
    if not generate(A, "pupA", f"--final {T} --mid {H}", s, A): return "error"
    if not marker(f"review_{A}"):
        setjob(f"review pack {A}")
        sh(f"ln -sfn {HOME}/review_data/dataset/pupA {HOME}/review_data/dataset/{A}")
        if sh(f"{PY} analysis/review_pilot.py --puppies {A} --work {WORKROOT} --out {HOME}/pilot2_review{sfx} && gcloud storage rsync --recursive {HOME}/pilot2_review{sfx} {BUCKET}/{PFX}/review{sfx} > /dev/null", "review_v2.log") == 0:
            mark(f"review_{A}")
    B = f"pupB{sfx}"                                                     # pupB: blind, same settings, upload only
    if train(B, T, s, src="pupB"): generate(B, "pupB", f"--final {T} --mid {H}", s, B)
    ckpt_select(s, sfx, T)                                               # pupA checkpoint selection grids (after pupB, before the contrast LoRAs)
    for rk in (4, 1):                                                    # contrast LoRAs, pupA, same settings but rank
        s2 = dict(s, RANK=str(rk)); N = f"pupA_r{rk}{sfx}"
        if train(N, T, s2): generate(N, "pupA", f"--final {T} --mid {H}", s2, N)
    return "ok"

CKPT_ORDER = [2000, 1500, 1000, 500, 1750, 1250, 750, 250] + [c for c in range(100, 2001, 100) if c not in (2000, 1500, 1000, 500, 1750, 1250, 750, 250)]
def ckpt_select(s, sfx, T=2000):
    """pupA checkpoint selection: every checkpoint (5%..100%), 4 seeds, 2 training + 2 test captions, then a grid per caption. Most informative checkpoints first; each is deadline-guarded."""
    A = f"pupA{sfx}"; W = f"{WORKROOT}/{A}"; new, old = TRIG["pupA"]
    order = [T, T * 3 // 4, T // 2, T // 4, T * 7 // 8, T * 5 // 8, T * 3 // 8, T // 8] + [c for c in range(100, T + 1, 100)]
    for st in dict.fromkeys(c for c in order if c % 100 == 0):
        if marker(f"ckptsel_{A}_{st}"): continue
        if not os.path.exists(f"{W}/train_out/lora_weights/{st:06d}/pytorch_lora_weights.safetensors"): continue
        if not fits(0.6, f"checkpoint selection {A} step {st}"): break
        setjob(f"checkpoint selection {A} step {st}")
        ok = True
        for split, ids in (("train", "train_005 train_010"), ("test", "test_000 test_007")):
            ok &= sh(f"{PY} analysis/generate_pilot.py --puppy pupA --work {W} --prefix {PFX} --name {A} --cfg {s['CFG']} --scale {s.get('SCALE', '1.0')} --trigger '{new}' --old-trigger {old} --seeds {SEEDS} --ckpts {st} --manifest-split {split} --only-ids {ids}", "ckptsel.log") == 0
        if ok:
            mark(f"ckptsel_{A}_{st}")
            sh(f"{PY} analysis/ckpt_grid.py --gen {W}/generated --out {HOME}/pilot2/ckpt_select{sfx} --total {T} --real-train {HOME}/bucket_data/dataset/pupA/train --real-test {HOME}/review_data/dataset/pupA/test > /dev/null 2>&1 && gcloud storage rsync --recursive {HOME}/pilot2/ckpt_select{sfx} {BUCKET}/{PFX}/ckpt_select{sfx} > /dev/null 2>&1")
    write_status()

SNAP_AT = datetime.datetime(2026, 11, 17, 14, 30, 0)   # boot-disk snapshot ~2 h before the VM's delete limit (16:41Z)
def snapshot_thread():
    while datetime.datetime.utcnow() < SNAP_AT: time.sleep(60)
    if marker("snapshot_final"): return
    name = "puppy-a100-boot-final-" + datetime.datetime.utcnow().strftime("%Y%m%d-%H%Mz")
    r = subprocess.run(["gcloud", "compute", "disks", "snapshot", "<gpu-vm>", "--zone", "us-central1-b", "--snapshot-names", name, "--storage-location", "us"], capture_output=True, text=True)
    mark("snapshot_final", {"name": name, "rc": r.returncode, "msg": (r.stdout + r.stderr)[-300:]})
    if r.returncode: waiting(f"final boot-disk snapshot FAILED from the VM ({r.stderr[-200:]}); please run: gcloud compute disks snapshot <gpu-vm> --zone us-central1-b before 2026-11-17 16:41Z")

def inference_sweep():
    """~1 h: pupA 5e-4 LoRA ('lr-too-high' data), checkpoints 10% / 25% / final x CFG 3,4,5 x LoRA scale 0.6,0.8,1.0, 4 captions, 2 seeds, 33 frames at 240p."""
    if marker("infer_sweep"): return
    setjob("inference sweep on the 5e-4 pupA LoRA (ckpt 200/500/2000 x scale x CFG)")
    rc = sh(f"{PY} analysis/inference_sweep.py --work {WORKROOT}/pupA_uniform --out {WORKROOT}/infer_sweep --ckpts 200 500 2000", "infer_sweep.log")
    sh(f"gcloud storage rsync --recursive {WORKROOT}/infer_sweep {BUCKET}/{PFX}/infer_sweep > /dev/null 2>&1")
    mark("infer_sweep", {"rc": rc, "at": now()})
    if rc: waiting("inference sweep exited with an error; see ~/pipeline_logs/infer_sweep.log on the A100")

S3 = dict(BASE, LR="1e-4", WEIGHT="none", SCHED="cosine_with_restarts")   # round 3: lr 1e-4, cosine decay to 0 (cosine_with_restarts, 1 cycle), uniform timesteps, rank 16
def sweep():
    for name, change in SWEEP:
        s = dict(BASE, **change); v = overfit(name, s)
        if v.get("pass"): return name, s
    return None, None

S_OVERFIT = dict(BASE, WEIGHT="none")   # the validated fast-overfit setting (lr 5e-4, constant lr, uniform timesteps) - used to check that the new captions still learn

def main():
    threading.Thread(target=hourly, daemon=True).start(); threading.Thread(target=snapshot_thread, daemon=True).start()
    gpu_ready(); sh(f"cd {HOME}/wsp && git pull -q --ff-only"); prepare_data()
    if marker("_ALL_DONE"): log("already finished"); return
    put(f"{PFX}/_LABELS.md", "pupA_uniform / pupB_uniform / overfit_* = lr 5e-4 ('lr-too-high', burned). pupA_lr1e-4 = round 3 with the bare trigger caption ('zorvik, ...'), stopped at ~step 300 for the caption change. *_cn = round 4: captions 'a zorvik puppy, ...' / 'a quelmar puppy, ...', lr 1e-4 cosine, uniform timesteps, rank 16.\n")
    v = overfit("cn", S_OVERFIT)
    if not v.get("pass"):
        waiting("fast overfit with the new captions ('a zorvik puppy, ...') did NOT reproduce the clip (see pilot2/diagnosis/overfit_cn_grid.png); full runs not started"); mark("_ALL_DONE", {"at": now(), "result": "overfit_cn failed"}); write_status(); return
    s3 = dict(S3)
    for k, mk in (("CFG", "cfg_override"), ("SCALE", "scale_override")):
        vv = marker(mk)
        if vv and vv.strip(): s3[k] = vv.strip()
    r = queue_A(s3, "_cn")
    if r == "gate_fail": waiting("pupA_cn failed/was stopped at the 50% gate; nothing further started. Inspect pilot2/diagnosis/gate_*_pupA_cn*")
    setjob("finished"); mark("_ALL_DONE", {"at": now(), "last": r}); write_status()

if __name__ == "__main__":
    try: main()
    except Exception as e:
        log("CRASH", repr(e)); raise
