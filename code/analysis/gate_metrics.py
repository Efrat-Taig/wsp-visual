"""Automatic verdicts for the unattended run. Heuristic and deliberately simple; the grids are always saved for a human look.
  overfit : training clip vs generated clip at the same settings (17 frames, 240p). PASS if the best checkpoint has PSNR >= 18 dB
            (a photo animal gives ~9-12 dB, a reproduction >20 dB) -> prints the per-checkpoint numbers.
  puppy   : a TRAINING-caption clip must show our puppy: orange fur share, light-grey background share and the dark forehead badge
            patch, each compared with the real training clip (>= 50% / 50% / 30% of the real clip's share).
Usage: python gate_metrics.py overfit --train a.mp4 --gen <dir with ckpt_*/seed0/*.mp4> | puppy --train a.mp4 --gen b.mp4
Exit code 0 = pass, 1 = fail. Result JSON is printed on the last line."""
import argparse, glob, json, os, subprocess, sys
import numpy as np

def frames(mp4, w=208, h=120):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)

def psnr(a, b):
    n = min(len(a), len(b)); mse = ((a[:n] - b[:n]) ** 2).mean()
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))

def shares(fr):
    r, g, b = fr[..., 0], fr[..., 1], fr[..., 2]
    mx, mn = fr.max(-1), fr.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    orange = (r > 180) & (g > 90) & (g < 190) & (b < 120) & (r > g + 40) & (sat > 0.45)
    grey = (np.abs(r - g) < 12) & (np.abs(g - b) < 12) & (mx > 170) & (mx < 235)
    navy = (mx < 90) & (b >= r) & (b > 25) & (sat > 0.25)
    return {"orange": float(orange.mean()), "grey_bg": float(grey.mean()), "navy_badge": float(navy.mean())}

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["overfit", "puppy"]); ap.add_argument("--train", required=True); ap.add_argument("--gen", required=True)
a = ap.parse_args()
tr = frames(a.train)
if a.mode == "overfit":
    res = {}
    for d in sorted(glob.glob(os.path.join(a.gen, "ckpt_*"))):
        f = glob.glob(os.path.join(d, "seed0", "*.mp4"))[0]
        res[os.path.basename(d)] = round(psnr(tr, frames(f)), 2)
    best = max(res.values()); ok = best >= 18.0
    print(json.dumps({"mode": "overfit", "psnr_db": res, "best": best, "pass": ok})); sys.exit(0 if ok else 1)
gen = frames(a.gen); st, sg = shares(tr), shares(gen)
need = {"orange": 0.5, "grey_bg": 0.5, "navy_badge": 0.3}
ok = all(sg[k] >= need[k] * st[k] for k in need)
print(json.dumps({"mode": "puppy", "train_clip": st, "generated": sg, "required_fraction_of_train": need, "pass": ok})); sys.exit(0 if ok else 1)
