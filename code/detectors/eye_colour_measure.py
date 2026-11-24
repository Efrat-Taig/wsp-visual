"""Measure iris (eye) colour per frame in generated pupA / pupB videos, and validate the iris finder on the REAL test clips against their pixel-exact masks.
Iris finder (frames scaled to 416x240, every 4th frame, same as detail_measure.py) is HUE-AGNOSTIC, so a wrong-coloured iris is still found:
  candidate pixels = saturated (max-min RGB >= 50, max >= 90), split into hue windows (centres every 30 deg, +-30 deg; a component is kept only by the window its
  mean hue falls within +-15 deg of, so each component is counted once); a component of 8..2500 px is an iris if >= 30% of its 2-px outer ring is eye-white
  (min RGB >= 205, max-min <= 30) -- the iris sits inside the white eye, fur patches do not -- and the 'eye unit' (component + the eye-white components touching it,
  holes filled) is NOT bordered by dark blue: < 25% of its 3-px outer ring is dark-blue (max RGB <= 125, B >= R+20). This rejects white-framed coloured shapes on the
  navy badge / tag (seen in generated clips); on real clips that share is <= 0.01 for every iris.
  Thresholds were set on the 40 REAL train clips of each puppy (pupA: precision 0.997 recall 0.969; pupB: 1.000 / 0.969) and are reported here on the 20 held-out test clips.
Colour of a found iris = pixel-weighted circular mean hue of all iris components in the frame; class blue = 180..260 deg, green = 80..170 deg, other = anything else
  (real renders: pupA iris hue 206 deg, pupB 129 deg). A frame is 'correct colour' if >= 50% of its iris pixels are in the puppy's class (pupA blue, pupB green).
Limitation: an iris whose hue equals the fur hue merges with the fur and is not found (e.g. a blue iris on the blue-grey pupB fur would count as 'no iris', not 'wrong colour').
Rates: pooled over frames; 95% interval = bootstrap over clips (seed x test prompt), 1000 resamples, like visibility_measure.py.
Usage: python eye_colour_measure.py validate   |   python eye_colour_measure.py run --out eye_colour_clips.csv --out-md eye_colour_report.md   (CPU only, numpy+scipy+Pillow+pandas)"""
import csv, glob, json, os, sys
import numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool
import detail_measure as D
R = D.R
BLUE, GREEN = (180, 260), (80, 170)
TARGET = {"pupA": "blue", "pupB": "green"}

def hue(f):
    f = f.astype(np.float32); r, g, b = f[..., 0], f[..., 1], f[..., 2]; mx = f.max(-1); d = np.maximum(mx - f.min(-1), 1e-6)
    return np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60

def iris_blobs(f):
    """list of dict(mask, area, hue, cx, cy) -- iris components found in one RGB frame (any colour)."""
    f = f.astype(np.int16); mx = f.max(-1); mn = f.min(-1); sat = mx - mn; h = hue(f)
    white = (mn >= 205) & (sat <= 30); cand = (sat >= 50) & (mx >= 90); out = []; wlab = None
    dark = (mx <= 125) & (f[..., 2] >= f[..., 0] + 20)
    for h0 in range(0, 360, 30):
        dh = np.abs((h - h0 + 180) % 360 - 180); lab, n = ndi.label(cand & (dh <= 30))
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            sl2 = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in sl); bm = lab[sl2] == i; a = int(bm.sum())
            if a < 8 or a > 2500: continue
            mh = float(np.degrees(np.angle(np.exp(1j * np.radians(h[sl2][bm])).mean())) % 360)
            if abs((mh - h0 + 180) % 360 - 180) > 15: continue
            ring = ndi.binary_dilation(bm, iterations=2) & ~bm
            if white[sl2][ring].mean() >= 0.3:
                full = np.zeros(f.shape[:2], bool); full[sl2] = bm; ys, xs = np.nonzero(full)
                if wlab is None: wlab = ndi.label(white)[0]
                ids = np.unique(wlab[ndi.binary_dilation(full, iterations=2) & white]); unit = ndi.binary_fill_holes(full | np.isin(wlab, ids[ids > 0]))
                if dark[ndi.binary_dilation(unit, iterations=3) & ~unit].mean() >= 0.25: continue
                out.append(dict(mask=full, area=a, hue=mh, cx=float(xs.mean()), cy=float(ys.mean())))
    return out

def cls(hh): return "blue" if BLUE[0] <= hh <= BLUE[1] else "green" if GREEN[0] <= hh <= GREEN[1] else "other"

def frame_iris(f):
    bl = iris_blobs(f)
    if not bl: return dict(iris=0)
    a = np.array([b["area"] for b in bl], float); hs = np.array([b["hue"] for b in bl])
    share = {c: float(a[[cls(x) == c for x in hs]].sum() / a.sum()) for c in ("blue", "green", "other")}
    mh = float(np.degrees(np.angle((a * np.exp(1j * np.radians(hs))).sum())) % 360)
    return dict(iris=1, iris_px=int(a.sum()), n_iris=len(bl), hue=round(mh, 1), share_blue=share["blue"], share_green=share["green"], share_other=share["other"],
                colour=max(share, key=share.get))

def masks(d, k_stride=D.STRIDE):
    """pixel-exact part masks per sampled frame (nearest-neighbour scaled, so no blended mask colours)."""
    m = D.read(os.path.join(d, "mask.mp4"), gray=True).astype(np.int16)[::k_stride]; leg = json.load(open(os.path.join(d, "mask_legend.json")))
    return {name: (np.abs(m - np.array([int(hx[i:i + 2], 16) for i in (1, 3, 5)])).sum(-1) < 40) for hx, name in leg.items()}

def val_clip(path):
    M = masks(os.path.dirname(path)); rows = []
    for k, f in enumerate(D.read(path)[::D.STRIDE]):
        it = M["iris_L"][k] | M["iris_R"][k]; bl = iris_blobs(f); fi = frame_iris(f)
        rows.append(dict(true=int(it.sum() >= 20), det=fi["iris"], colour=fi.get("colour", ""), hue=fi.get("hue", ""),
                         on=sum((b["mask"] & it).sum() / b["area"] >= 0.5 for b in bl), off=sum((b["mask"] & it).sum() / b["area"] < 0.5 for b in bl)))
    return rows

def validate(split="test"):
    lines = []
    for pup in ("pupA", "pupB"):
        clips = sorted(glob.glob(f"{R}/dataset/{pup}/{split}/*/video.mp4"))
        with Pool(6) as pool: rows = [r for rs in pool.map(val_clip, clips) for r in rs]
        tp = sum(r["true"] and r["det"] for r in rows); fp = sum((not r["true"]) and r["det"] for r in rows); fn = sum(r["true"] and not r["det"] for r in rows); tn = len(rows) - tp - fp - fn
        on = sum(r["on"] for r in rows); off = sum(r["off"] for r in rows); found = [r for r in rows if r["det"]]
        corr = sum(r["colour"] == TARGET[pup] for r in found); hues = [r["hue"] for r in found]
        lines.append(f"{pup} REAL {split} ({len(clips)} clips, {len(rows)} frames; iris visible in mask >= 20 px in {tp + fn} frames): "
                     f"frames TP {tp} FP {fp} FN {fn} TN {tn}  precision {tp / max(tp + fp, 1):.3f} recall {tp / max(tp + fn, 1):.3f}; "
                     f"iris components on the true iris {on}, off it {off} (location precision {on / max(on + off, 1):.3f}); "
                     f"colour = {TARGET[pup]} in {corr} of {len(found)} found frames ({corr / max(len(found), 1):.3f}); frame hue 1st/50th/99th pct {np.percentile(hues, [1, 50, 99]).round(0).tolist()}")
    print("\n".join(lines)); return lines

SETS = {"pupA": [("pupA_cn", 1000, "pilot2b/pupA_cn/generated/ckpt_001000"), ("pupA_cn", 1500, "pilot2/pupA_cn/generated/mid_001500"), ("pupA_cn", 3000, "pilot2/pupA_cn/generated/final_003000"),
                 ("pupA_cn_5k", 4000, "pilot2b/pupA_cn_5k/generated/mid_004000"), ("pupA_cn_5k", 5000, "pilot2b/pupA_cn_5k/generated/final_005000"),
                 ("pupA_r4_cn", 3000, "pilot2b/pupA_r4_cn/generated/final_003000"), ("pupA_r1_cn", 3000, "pilot2b/pupA_r1_cn/generated/final_003000"),
                 ("base_zorvik", 0, "pilot2b/base_pupA/generated/base_000000")],
        # pilot/pupB (steps 550, 1100) is NOT measured: those videos show photo-real dogs, not the cartoon puppy (see detail_measure_pupB report, 'puppy found'),
        # and the iris finder fires on white fur next to coloured patches there -- any number would not be an iris measurement.
        "pupB": [("pupB_cn", 1500, "pilot2/pupB_cn/generated/mid_001500"), ("pupB_cn", 3000, "pilot2/pupB_cn/generated/final_003000"), ("pupB_cn", 5000, "pilot2b/pupB_cn_5k/generated/final_005000"),
                 ("base_quelmar", 0, "pilot2b/base_pupB/generated/base_000000")]}

def gen_jobs():
    j = []
    for pup, sets in SETS.items():
        for label, step, d in sets:
            for p in sorted(glob.glob(f"{R}/{d}/seed*/test_*.mp4")): j.append((pup, label, step, int(p.split("seed")[1].split("/")[0]), os.path.basename(p)[:-4], p))
    return j

def clip_job(a):
    pup, label, step, seed, tid, path = a; fr = [frame_iris(f) for f in D.read(path)[::D.STRIDE]]; found = [x for x in fr if x["iris"]]
    return dict(puppy=pup, run=label, step=step, seed=seed, test=tid, frames=len(fr), iris_frames=len(found), correct_frames=sum(x["colour"] == TARGET[pup] for x in found),
                blue_frames=sum(x["colour"] == "blue" for x in found), green_frames=sum(x["colour"] == "green" for x in found), other_frames=sum(x["colour"] == "other" for x in found),
                median_hue=round(float(np.median([x["hue"] for x in found])), 1) if found else "")

def boot(g, num, den, n=1000):
    """pooled ratio sum(num)/sum(den) over clips; 95% bootstrap interval over clips."""
    rng = np.random.default_rng(0); nu = g[num].to_numpy(float); de = g[den].to_numpy(float); est = nu.sum() / max(de.sum(), 1); bs = []
    for _ in range(n):
        i = rng.integers(0, len(g), len(g)); d_ = de[i].sum(); bs.append(nu[i].sum() / d_ if d_ else np.nan)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)

def run(out, out_md):
    import pandas as pd
    real = [(pup, "REAL test clips", 0, 0, os.path.basename(os.path.dirname(p)), p) for pup in ("pupA", "pupB") for p in sorted(glob.glob(f"{R}/dataset/{pup}/test/*/video.mp4"))]
    with Pool(6) as pool: rows = pool.map(clip_job, real + gen_jobs(), chunksize=2)
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "clips")
    d = pd.DataFrame(rows); lines = ["# Iris (eye) colour in generated videos\n", "Method and validation: see eye_colour_measure.py docstring. Validation on the REAL held-out test clips:\n"]
    lines += ["- " + l for l in validate()] + [""]
    for pup in ("pupA", "pupB"):
        lines.append(f"## {pup} (correct colour = {TARGET[pup]})\n\n| run | step | clips | frames | iris found: share of frames (95% CI) | correct colour among frames with iris (95% CI) | blue / green / other among found | median hue |\n|---|---|---|---|---|---|---|---|")
        for (run_, step), g in d[d.puppy == pup].groupby(["run", "step"], sort=False):
            f1 = boot(g, "iris_frames", "frames"); f2 = boot(g, "correct_frames", "iris_frames"); nf = g.iris_frames.sum()
            mix = " / ".join(f"{g[c].sum() / max(nf, 1):.2f}" for c in ("blue_frames", "green_frames", "other_frames"))
            hu = pd.to_numeric(g.median_hue, errors="coerce").median()
            lines.append(f"| {run_} | {step if step else ''} | {len(g)} | {g.frames.sum()} | {f1[0]:.2f} ({f1[1]:.2f}-{f1[2]:.2f}) | {f2[0]:.2f} ({f2[1]:.2f}-{f2[2]:.2f}) | {mix} | {hu:.0f} |")
        lines.append("")
    lines += ["## Caveats\n",
              "- The finder is validated only on the real cartoon renders. On generated frames where the puppy is off-model (pupA rank 1, rank 4, step 1,000) some 'iris' finds are other white-framed coloured shapes, so the 'other colour' share there mixes true off-colour irises with non-iris finds; it is an upper bound on off-colour irises, not a clean rate.",
              "- 'Iris found' depends on view: in the REAL test clips an iris is visible (mask) in 363 of 420 frames (0.86); generated rows should be read against the REAL test row.",
              "- An iris with the fur's own hue cannot be separated from the fur and counts as 'not found' (relevant for a blue iris on pupB).",
              "- pupB pilot-1 videos (steps 550, 1,100) are not measured: they show photo-real dogs, not the puppy.", ""]
    open(out_md, "w").write("\n".join(lines)); print("\n".join(lines))

if __name__ == "__main__":
    a = sys.argv
    if a[1] == "validate": validate(a[2] if len(a) > 2 else "test")
    else: run(a[a.index("--out") + 1], a[a.index("--out-md") + 1])
