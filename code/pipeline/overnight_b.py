#!/usr/bin/env python3
"""Queue for machine B (the second A100, 72 h limit). Reuses the building blocks of overnight.py (same training / generation / markers code) but:
  - writes ONLY to the bucket prefix pilot2b/ (markers pilot2b/_state, status pilot2b/_status, outputs pilot2b/<run>/...); machine A keeps pilot2/; pilot2/ is only READ (pupA_cn LoRA weights / checkpoint).
  - pupB was blind until 2026-11-18; now only pupB_cn_5k runs here.
Order: 1 camera-angle inference test (3,000-step pupA LoRA, angle phrases)  2 pupA step-1,000 on the test clips (4 seeds)
       3 pupA continued 3,000 -> 5,000 as a SEPARATE LoRA (pupA_cn_5k; pupA_cn stays unchanged) + generation + review pack
       4 pupA checkpoint selection (steps 200, 400 ... 3,000)  5 rank 4  6 rank 1 (same lr history as pupA_cn: 2,000-step plan to step 1,000, then re-planned over 3,000)
Restartable through markers, like overnight.py."""
import datetime, json, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overnight as O

O.PFX = "pilot2b"; O.ENV["BUCKET_PREFIX"] = "pilot2b"
O.DEADLINE = datetime.datetime(2026, 11, 20, 6, 27, 0)       # VM B: maxRunDuration 72 h from 2026-11-17 07:27Z, action DELETE -> deleted 2026-11-20 07:27Z; nothing may start that cannot finish 1 h before
_sh = O.sh
O.sh = lambda cmd, logfile=None, env=None, check=False: _sh(cmd.replace("[o]vernight.py", "[o]vernight_b.py"), logfile, env, check)   # lr_monitor's emergency stop must hit THIS runner
HOME, BUCKET, PY, WORKROOT = O.HOME, O.BUCKET, O.PY, O.WORKROOT
A_SRC = f"{BUCKET}/pilot2/pupA_cn"            # READ ONLY: machine A's pupA run (3,000 steps)
S3 = O.S3; NEW, OLD = O.TRIG["pupA"]
sh, marker, mark, setjob, log, waiting = O.sh, O.marker, O.mark, O.setjob, O.log, O.waiting


def status_md():
    lines = [f"# Machine B status {O.now()}", f"- Now: **{O.STATE['job']}** (since {datetime.datetime.utcfromtimestamp(O.STATE['since']).strftime('%H:%M:%SZ')})"]
    b, t = O.gpu_busy_minutes(); lines.append(f"- GPU busy (util >= 20%): {b} of {t} logged minutes ({100*b//max(t,1)}%)")
    r = subprocess.run(["gcloud", "storage", "ls", f"{BUCKET}/pilot2b/_state/"], capture_output=True, text=True)
    for p in sorted(r.stdout.split()):
        n = p.rsplit("/", 1)[-1]
        if n: v = marker(n); lines.append(f"- `{n}`: {(v or '')[:300]}")
    w = O.cat("pilot2b/_status/waiting.txt")
    if w: lines += ["", "## Waiting for the PI", w]
    return "\n".join(lines) + "\n"
O.status_md = status_md


def snapshot_thread():
    at = datetime.datetime(2026, 11, 20, 5, 0, 0)
    while datetime.datetime.utcnow() < at: time.sleep(60)
    if marker("snapshot_final"): return
    name = "puppy-a100b-boot-final-" + datetime.datetime.utcnow().strftime("%Y%m%d-%H%Mz")
    r = subprocess.run(["gcloud", "compute", "disks", "snapshot", "<gpu-vm>", "--zone", "us-central1-a", "--snapshot-names", name, "--storage-location", "us"], capture_output=True, text=True)
    mark("snapshot_final", {"name": name, "rc": r.returncode, "msg": (r.stdout + r.stderr)[-300:]})
    if r.returncode: waiting(f"final boot-disk snapshot of machine B FAILED ({r.stderr[-200:]}); please run: gcloud compute disks snapshot <gpu-vm> --zone us-central1-a before 2026-11-20 07:27Z")


def prepare():
    """pupA only (pupB data is never downloaded here)."""
    d = f"{WORKROOT}/pupA/train_data"
    if not (os.path.exists(f"{d}/prompt.txt") and open(f"{d}/prompt.txt").readline().startswith(NEW + ",")):
        sh(f"mkdir -p ~/bucket_data/dataset/pupA && gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' {BUCKET}/dataset/pupA/train ~/bucket_data/dataset/pupA/train > /dev/null", check=True)
        sh(f"rm -rf {d}; {PY} training/make_training_folder.py --data ~/bucket_data/dataset/pupA --manifest dataset_manifest/pupA_train.jsonl --out {d} --trigger '{NEW}' --old-trigger {OLD} > /dev/null", check=True)
        sh(f"{PY} training/verify_train_data.py {d} dataset_manifest/pupA_train.jsonl '{NEW}' --old-trigger {OLD} --expect 40", check=True)
    sh(f"mkdir -p ~/review_data/dataset/pupA && gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' {BUCKET}/dataset/pupA/test ~/review_data/dataset/pupA/test > /dev/null", check=True)
    w = f"{WORKROOT}/pupA_cn/train_out"          # the 3,000-step LoRA weights of machine A (small files, every 100 steps), read only
    sh(f"mkdir -p {w} && gcloud storage rsync --recursive {A_SRC}/train_out/lora_weights {w}/lora_weights > /dev/null", check=True)


def angle_test():
    if marker("angle_test"): return
    setjob("camera-angle inference test (pupA_cn step 3000, 6 angle variants x 2 captions x 2 seeds)")
    out = f"{WORKROOT}/../pilot2b/angle_test"; out = os.path.normpath(out)
    rc = sh(f"{PY} analysis/angle_test.py --work {WORKROOT}/pupA_cn --step 3000 --out {out} --bucket-out {BUCKET}/pilot2b/angle_test", "angle_test.log")
    sh(f"{PY} analysis/angle_grid.py --gen {out} --real-test {HOME}/review_data/dataset/pupA/test --out {out}/grids && gcloud storage rsync --recursive {out}/grids {BUCKET}/pilot2b/angle_test/grids > /dev/null 2>&1", "angle_test.log")
    mark("angle_test", {"rc": rc, "at": O.now()})
    if rc: waiting("camera-angle test exited with an error; see ~/pipeline_logs/angle_test.log on machine B")


def step1000():
    if marker("gen_pupA_cn_step1000"): return
    if not O.fits(3.2, "pupA step 1000 on the test clips"): return
    setjob("pupA step 1000 on the 20 test clips (4 seeds)")
    rc = sh(f"{PY} analysis/generate_pilot.py --puppy pupA --work {WORKROOT}/pupA_cn --prefix pilot2b --name pupA_cn --cfg 5.0 --scale 1.0 --trigger '{NEW}' --old-trigger {OLD} --seeds {O.SEEDS} --ckpts 1000", "gen_v2.log")
    if rc == 0: mark("gen_pupA_cn_step1000")


def continue_5k():
    N = "pupA_cn_5k"; T = 5000; s = dict(S3)
    if not marker(f"train_{N}_{T}"):
        d = f"{WORKROOT}/{N}/train_out"
        if not os.path.exists(f"{d}/finetrainers_step_3000"):
            sh(f"mkdir -p {d} && gcloud storage cp --recursive {A_SRC}/train_out/finetrainers_step_3000 {d}/ > /dev/null && gcloud storage cp {A_SRC}/train_out/training.json {d}/ > /dev/null 2>&1", check=True)
        threading.Thread(target=O.lr_monitor, args=(N, s, T, 3000), daemon=True).start()
    if not O.train(N, T, s, src="pupA"): return
    if not O.generate(N, "pupA", f"--final {T} --mid 4000", s, N): return
    if not marker(f"review_{N}"):
        setjob(f"review pack {N}")
        sh(f"ln -sfn {HOME}/review_data/dataset/pupA {HOME}/review_data/dataset/{N}")
        if sh(f"{PY} analysis/review_pilot.py --puppies {N} --work {WORKROOT} --out {HOME}/pilot2b_review_5k && gcloud storage rsync --recursive {HOME}/pilot2b_review_5k {BUCKET}/pilot2b/review_5k > /dev/null", "review_v2.log") == 0:
            mark(f"review_{N}")


B_SRC = f"{BUCKET}/pilot2/pupB_cn"            # READ ONLY: machine A's pupB run (3,000 steps); pupB is unblinded on purpose since 2026-11-18 (docs/decisions.md)
NEWB, OLDB = O.TRIG["pupB"]


def prepare_pupB():
    d = f"{WORKROOT}/pupB/train_data"
    if not (os.path.exists(f"{d}/prompt.txt") and open(f"{d}/prompt.txt").readline().startswith(NEWB + ",")):
        sh(f"mkdir -p ~/bucket_data/dataset/pupB && gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' {BUCKET}/dataset/pupB/train ~/bucket_data/dataset/pupB/train > /dev/null", check=True)
        sh(f"rm -rf {d}; {PY} training/make_training_folder.py --data ~/bucket_data/dataset/pupB --manifest dataset_manifest/pupB_train.jsonl --out {d} --trigger '{NEWB}' --old-trigger {OLDB} > /dev/null", check=True)
        sh(f"{PY} training/verify_train_data.py {d} dataset_manifest/pupB_train.jsonl '{NEWB}' --old-trigger {OLDB} --expect 40", check=True)
    sh(f"mkdir -p ~/review_data/dataset/pupB && gcloud storage rsync --recursive --exclude='(.*/)?(frames|mask_frames|sil_head|sil_snout|probe_mask|probe_tag)/.*' {BUCKET}/dataset/pupB/test ~/review_data/dataset/pupB/test > /dev/null", check=True)


def continue_pupB_5k():
    """pupB_cn continued 3,000 -> 5,000 as a SEPARATE LoRA (pupB_cn_5k), same lr re-plan + resume check as pupA_cn_5k; step 5,000 only, 4 seeds, review pack."""
    N = "pupB_cn_5k"; T = 5000; s = dict(S3)
    if not marker(f"train_{N}_{T}"):
        prepare_pupB()
        d = f"{WORKROOT}/{N}/train_out"
        if not os.path.exists(f"{d}/finetrainers_step_3000"):
            sh(f"mkdir -p {d} && gcloud storage cp --recursive {B_SRC}/train_out/finetrainers_step_3000 {d}/ > /dev/null && gcloud storage cp {B_SRC}/train_out/training.json {d}/ > /dev/null 2>&1", check=True)
        threading.Thread(target=O.lr_monitor, args=(N, s, T, 3000), daemon=True).start()
    if not O.train(N, T, s, src="pupB"): return
    if not O.generate(N, "pupB", f"--final {T} --only-tags final", s, N): return
    if not marker(f"review_{N}"):
        setjob(f"review pack {N}")
        sh(f"ln -sfn {HOME}/review_data/dataset/pupB {HOME}/review_data/dataset/{N}")
        if sh(f"{PY} analysis/review_pilot.py --puppies {N} --work {WORKROOT} --out {HOME}/pilot2b_review_pupB_5k && gcloud storage rsync --recursive {HOME}/pilot2b_review_pupB_5k {BUCKET}/pilot2b/review_pupB_5k > /dev/null", "review_v2.log") == 0:
            mark(f"review_{N}")


def ckpt_select(s, T=3000):
    """pupA_cn (3,000 steps, machine A's LoRA weights): every 200 steps (the saved LoRA files are 100 steps apart), 4 seeds, 2 training + 2 test captions, grid per caption. Informative checkpoints first."""
    A = "pupA_cn"; W = f"{WORKROOT}/{A}"
    order = [3000, 2000, 1000, 2500, 1500, 500, 2800, 2200, 1800, 1200, 800, 400, 2600, 2400, 600, 200]
    for st in dict.fromkeys(order):
        if marker(f"ckptsel_{A}_{st}"): continue
        if not os.path.exists(f"{W}/train_out/lora_weights/{st:06d}/pytorch_lora_weights.safetensors"): continue
        if not O.fits(0.6, f"checkpoint selection {A} step {st}"): break
        setjob(f"checkpoint selection {A} step {st}"); ok = True
        for split, ids in (("train", "train_005 train_010"), ("test", "test_000 test_007")):
            ok &= sh(f"{PY} analysis/generate_pilot.py --puppy pupA --work {W} --prefix pilot2b --name {A} --cfg {s['CFG']} --scale 1.0 --trigger '{NEW}' --old-trigger {OLD} --seeds {O.SEEDS} --ckpts {st} --manifest-split {split} --only-ids {ids}", "ckptsel.log") == 0
        if ok:
            mark(f"ckptsel_{A}_{st}")
            sh(f"{PY} analysis/ckpt_grid.py --gen {W}/generated --out {HOME}/pilot2b/ckpt_select --total {T} --real-train {HOME}/bucket_data/dataset/pupA/train --real-test {HOME}/review_data/dataset/pupA/test > /dev/null 2>&1 && gcloud storage rsync --recursive {HOME}/pilot2b/ckpt_select {BUCKET}/pilot2b/ckpt_select > /dev/null 2>&1")
    O.write_status()


def rank_run(rk, s, T=3000):
    N = f"pupA_r{rk}_cn"; s2 = dict(s, RANK=str(rk))
    if not marker(f"train_{N}_{T}"):
        if not O.train(N, 2000, s2, src="pupA", stop_at=1000): return      # same lr history as pupA_cn: 2,000-step plan up to step 1,000 ...
        threading.Thread(target=O.lr_monitor, args=(N, s2, T), daemon=True).start()
    if O.train(N, T, s2, src="pupA"): O.generate(N, "pupA", f"--final {T} --mid {T // 2}", s2, N)   # ... then re-planned over 3,000 steps


def main():
    threading.Thread(target=O.hourly, daemon=True).start(); threading.Thread(target=snapshot_thread, daemon=True).start()
    O.gpu_ready(); sh(f"cd {HOME}/wsp && git pull -q --ff-only"); prepare()
    if marker("_ALL_DONE"): log("already finished"); return
    O.put("pilot2b/_LABELS.md", "Machine B (second A100). pupA_cn lives on machine A (pilot2/pupA_cn, 3,000 steps); here: angle_test, pupA_cn/generated/ckpt_001000 (step 1,000 on the test clips), pupA_cn_5k (continued 3,000->5,000 as a separate LoRA), ckpt_select, pupA_r4_cn, pupA_r1_cn. pupB is never touched on this machine.\n")
    angle_test(); step1000(); continue_5k(); ckpt_select(S3); rank_run(4, S3); rank_run(1, S3); continue_pupB_5k()
    setjob("finished"); mark("_ALL_DONE", {"at": O.now()}); O.write_status()


if __name__ == "__main__":
    try: main()
    except Exception as e:
        log("CRASH", repr(e)); raise
