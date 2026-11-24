"""Measure fine details (cheek spot, forehead badge) in generated pupA videos by colour analysis, per frame, and validate the detector on the REAL test clips against their pixel-exact masks.
Detector (frames scaled to 416x240, every 4th frame):
  spot  = compact near-white blob (min RGB >= 225, area >= 120 px, fill >= 0.5 of its bbox) with no iris-blue within 6 px (eye whites touch the blue iris)
  badge = dark-navy blob (R<80, G<95, 50<B<175) area >= 50 px; 'with mark' if >= 3% of its bbox is near-white (the star); 'other colour' if a teal/turquoise blob (G>110,B>110,R<90) of the same size sits on the head instead
  side  = spot x relative to the iris centroid vs the nose (black blob): the real puppy's LEFT-cheek spot is seen on the side of the eyes AWAY from the snout (validated on real clips)
Usage: python detail_measure.py validate   |   python detail_measure.py run --out measures.csv   (CPU only, numpy+scipy+Pillow)"""
import csv, glob, json, os, subprocess, sys
import numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool
R = os.path.expanduser("<outputs>"); W, H = 416, 240; STRIDE = 4

def read(path, gray=False):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=neighbor" if gray else f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    n = len(r.stdout) // (W * H * 3); return np.frombuffer(r.stdout[:n * W * H * 3], np.uint8).reshape(n, H, W, 3)

def blobs(m, min_area):
    lab, n = ndi.label(m); out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        a = int((lab[sl] == i).sum())
        if a >= min_area: ys, xs = np.nonzero(lab[sl] == i); out.append(dict(area=a, cy=ys.mean() + sl[0].start, cx=xs.mean() + sl[1].start, sl=sl, fill=a / ((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)), mask=(lab == i)))
    return out

def analyse(f):
    f = f.astype(np.int16); r, g, b = f[..., 0], f[..., 1], f[..., 2]
    iris = (r < 90) & (g > 95) & (g < 170) & (b > 150); iris_d = ndi.binary_dilation(iris, iterations=6)
    white = (f.min(-1) >= 225)
    spot = [bl for bl in blobs(white, 120) if bl["fill"] >= 0.5 and not iris_d[bl["mask"]].any()]
    navy = (r < 80) & (g < 95) & (b > 50) & (b < 175) & (b > r + 25)
    nb = blobs(navy, 50); star = False
    for bl in nb:
        sl = bl["sl"]; box = white[sl]; star |= box.mean() >= 0.03
    teal = (r < 90) & (g > 110) & (b > 110) & (abs(g - b) < 60); tb = blobs(teal, 50)
    nose = blobs((f.max(-1) < 45), 40)
    res = dict(spot=bool(spot), badge=bool(nb), badge_mark=bool(nb) and bool(star), badge_teal=bool(tb) and not nb)
    if spot and iris.sum() > 30 and nose:
        ix = np.nonzero(iris)[1].mean(); nx = max(nose, key=lambda x: x["area"])["cx"]; sx = max(spot, key=lambda x: x["area"])["cx"]
        if abs(nx - ix) > 10 and abs(sx - ix) > 6: res["side_away"] = bool((sx - ix) * (nx - ix) < 0)
    return res

def video(path): return [analyse(f) for f in read(path)[::STRIDE]]

def truth(clip):
    d = os.path.dirname(clip); m = read(os.path.join(d, "mask.mp4")).astype(np.int16)[::STRIDE]; leg = json.load(open(os.path.join(d, "mask_legend.json")))
    inv = {v: k for k, v in leg.items()}
    def has(name, mn):
        c = np.array([int(inv[name][i:i + 2], 16) for i in (1, 3, 5)]); return [(np.abs(fr - c).sum(-1) < 40).sum() >= mn for fr in m]
    return has("cheek_spot", 120), has("badge", 50)

def validate():
    tp = fp = fn = tn = 0; btp = bfp = bfn = btn = 0; sa = []; rows = []
    for c in sorted(glob.glob(f"{R}/dataset/pupA/test/test_*/video.mp4")):
        ts, tb = truth(c); res = video(c)
        for a, b_, x, y in zip(ts, tb, [r["spot"] for r in res], [r["badge"] for r in res]):
            tp += a and x; fp += (not a) and x; fn += a and not x; tn += (not a) and not x
            btp += b_ and y; bfp += (not b_) and y; bfn += b_ and not y; btn += (not b_) and not y
        sa += [r["side_away"] for r, a in zip(res, ts) if a and "side_away" in r]
    print(f"SPOT  frames: TP {tp} FP {fp} FN {fn} TN {tn}  precision {tp/max(tp+fp,1):.2f} recall {tp/max(tp+fn,1):.2f}")
    print(f"BADGE frames: TP {btp} FP {bfp} FN {bfn} TN {btn}  precision {btp/max(btp+bfp,1):.2f} recall {btp/max(btp+bfn,1):.2f}")
    print(f"SIDE rule on real frames with spot visible: 'away from snout' holds in {sum(sa)} of {len(sa)}")

def job(a):
    label, step, seed, tid, path = a
    res = video(path); n = len(res); f = lambda k: sum(r.get(k, False) for r in res) / n
    sd = [r["side_away"] for r in res if "side_away" in r]
    return dict(run=label, step=step, seed=seed, test=tid, frames=n, spot=round(f("spot"), 3), badge=round(f("badge"), 3), badge_mark=round(f("badge_mark"), 3), badge_teal=round(f("badge_teal"), 3), side_away=round(sum(sd) / len(sd), 3) if sd else "", side_frames=len(sd))

def run(out):
    sets = [("pupA_cn", 1000, "pilot2b/pupA_cn/generated/ckpt_001000"), ("pupA_cn", 1500, "pilot2/pupA_cn/generated/mid_001500"), ("pupA_cn", 3000, "pilot2/pupA_cn/generated/final_003000"),
            ("pupA_cn_5k", 4000, "pilot2b/pupA_cn_5k/generated/mid_004000"), ("pupA_cn_5k", 5000, "pilot2b/pupA_cn_5k/generated/final_005000"),
            ("pupA_r4_cn", 3000, "pilot2b/pupA_r4_cn/generated/final_003000"), ("pupA_r1_cn", 3000, "pilot2b/pupA_r1_cn/generated/final_003000"),
            ("base_zorvik", 0, "pilot2b/base_pupA/generated/base_000000")]   # base model, no LoRA, same captions/seeds (prior check 2026-11-19)
    jobs = []
    for label, step, d in sets:
        for p in sorted(glob.glob(f"{R}/{d}/seed*/test_*.mp4")): jobs.append((label, step, int(p.split("seed")[1].split("/")[0]), os.path.basename(p)[:-4], p))
    with Pool(6) as pool: rows = pool.map(job, jobs, chunksize=4)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "clips")

if __name__ == "__main__":
    validate() if sys.argv[1] == "validate" else run(sys.argv[sys.argv.index("--out") + 1])
