"""Visibility-normalised detail measure: detection rate of the cheek spot / forehead badge ONLY in frames where that part is actually visible.
Problem: the generated puppy faces the camera more than the real one, so a raw detection rate is biased. Visibility of a generated frame is unknown (no mask), so it is PREDICTED from head geometry:
  features per frame (colour-found): iris blobs (count, separation), nose position relative to the eyes (dx, dy, normalised by head size), iris area share, head box shape.
  predictor: gradient boosting trained on the 40 REAL train clips with their exact masks (visible = mask area >= 120 px for the spot, >= 50 px for the badge), checked on the 20 REAL test clips (held out).
Output: per run/step: share of frames predicted visible, raw detection rate, detection rate within predicted-visible frames, and for real clips the same using TRUE (mask) visibility.
Usage: python visibility_measure.py frames --out frames.csv | python visibility_measure.py report --frames frames.csv --out-md report.md   (CPU, numpy/scipy/sklearn/Pillow)"""
import csv, glob, os, sys
import numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool
import detail_measure as D
R = D.R

def feats(f):
    f = f.astype(np.int16); r, g, b = f[..., 0], f[..., 1], f[..., 2]
    fur = (r > 170) & (g > 80) & (g < 205) & (b < 135) & (r - b > 80)
    ys, xs = np.nonzero(fur); out = {}
    if len(xs) < 300: return dict(ok=0)
    x0, x1, y0, y1 = np.percentile(xs, 2), np.percentile(xs, 98), np.percentile(ys, 2), np.percentile(ys, 98)
    hw, hh = max(x1 - x0, 1), max(y1 - y0, 1)
    iris = (r < 90) & (g > 95) & (g < 170) & (b > 150); lab, n = ndi.label(iris)
    comps = [(float((lab == i).sum()), *[float(v.mean()) for v in np.nonzero(lab == i)[::-1]]) for i in range(1, n + 1)]; comps = [c for c in comps if c[0] >= 8]
    nose = D.blobs((f.max(-1) < 45), 40)
    out = dict(ok=1, hw=hw, hh=hh, aspect=hh / hw, n_iris=len(comps), iris_frac=sum(c[0] for c in comps) / (hw * hh))
    if comps:
        ix = np.average([c[1] for c in comps], weights=[c[0] for c in comps]); iy = np.average([c[2] for c in comps], weights=[c[0] for c in comps])
        out.update(iris_x=(ix - x0) / hw, iris_y=(iy - y0) / hh, eye_sep=(max(c[1] for c in comps) - min(c[1] for c in comps)) / hw)
        if nose:
            nb = max(nose, key=lambda x: x["area"]); out.update(dx=(nb["cx"] - ix) / hw, dy=(nb["cy"] - iy) / hh, nose_area=nb["area"] / (hw * hh))
    return out

def frame_rows(args):
    kind, run, step, seed, tid, path = args; fr = D.read(path)[::D.STRIDE]; rows = []
    if kind.startswith("real"):
        ts, tb = D.truth(path)
    for k, f in enumerate(fr):
        row = dict(kind=kind, run=run, step=step, seed=seed, test=tid, frame=k * D.STRIDE); a = D.analyse(f); row.update({"det_spot": int(a["spot"]), "det_badge": int(a["badge"]), "det_mark": int(a["badge_mark"])}); row.update(feats(f))
        if kind.startswith("real"): row.update(true_spot=int(ts[k]), true_badge=int(tb[k]))
        rows.append(row)
    return rows

def jobs():
    j = []
    for split in ("train", "test"):
        for p in sorted(glob.glob(f"{R}/dataset/pupA/{split}/*/video.mp4")): j.append(("real_" + split, "real", 0, 0, os.path.basename(os.path.dirname(p)), p))
    sets = [("pupA_cn", 1000, "pilot2b/pupA_cn/generated/ckpt_001000"), ("pupA_cn", 1500, "pilot2/pupA_cn/generated/mid_001500"), ("pupA_cn", 3000, "pilot2/pupA_cn/generated/final_003000"),
            ("pupA_cn_5k", 4000, "pilot2b/pupA_cn_5k/generated/mid_004000"), ("pupA_cn_5k", 5000, "pilot2b/pupA_cn_5k/generated/final_005000"),
            ("pupA_r4_cn", 3000, "pilot2b/pupA_r4_cn/generated/final_003000"), ("pupA_r1_cn", 3000, "pilot2b/pupA_r1_cn/generated/final_003000"),
            ("base_zorvik", 0, "pilot2b/base_pupA/generated/base_000000")]   # base model, no LoRA, same captions/seeds (prior check 2026-11-19)
    for label, step, d in sets:
        for p in sorted(glob.glob(f"{R}/{d}/seed*/test_*.mp4")): j.append(("gen", label, step, int(p.split("seed")[1].split("/")[0]), os.path.basename(p)[:-4], p))
    return j

def cmd_frames(out):
    with Pool(6) as pool: rows = [r for rs in pool.map(frame_rows, jobs(), chunksize=2) for r in rs]
    keys = sorted({k for r in rows for k in r}); first = ["kind", "run", "step", "seed", "test", "frame"]; keys = first + [k for k in keys if k not in first]
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "frames")

FE = ["hw", "hh", "aspect", "n_iris", "iris_frac", "iris_x", "iris_y", "eye_sep", "dx", "dy", "nose_area"]
def load(path):
    import pandas as pd
    return pd.read_csv(path)

def cmd_report(frames, out_md):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = pd.read_csv(frames); d["step"] = d["step"].astype(int); d["ok"] = d["ok"].fillna(0)
    X = lambda x: x[FE].astype(float).to_numpy()
    tr = d[d.kind == "real_train"]; te = d[d.kind == "real_test"]; gen = d[d.kind == "gen"].copy(); lines = ["# Visibility-normalised detail measure (pupA)\n"]
    models = {}
    for part, tcol, dcol in (("cheek spot", "true_spot", "det_spot"), ("forehead badge (with white mark)", "true_badge", "det_mark")):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, random_state=0).fit(X(tr[tr.ok == 1]), tr[tr.ok == 1][tcol]); models[part] = m
        t = te[te.ok == 1]; p = m.predict(X(t)); y = t[tcol].to_numpy(); acc = (p == y).mean()
        tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum()
        lines.append(f"## {part}\nVisibility predictor, checked on the 20 held-out real test clips ({len(t)} frames): accuracy {acc:.2f}, precision {tp/max(tp+fp,1):.2f}, recall {tp/max(tp+fn,1):.2f}; real frames truly visible: {y.mean():.2f}.\n")
        gen[f"vis_{tcol}"] = 0; gok = gen.ok == 1; gen.loc[gok, f"vis_{tcol}"] = m.predict(X(gen[gok]))
        te2 = te.copy(); te2[f"vis_{tcol}"] = 0; te2.loc[te2.ok == 1, f"vis_{tcol}"] = m.predict(X(te2[te2.ok == 1]))
        rng = np.random.default_rng(0)
        def boot(df, vcol, dcol_):
            """pooled over frames, bootstrap over clips"""
            groups = [g for _, g in df.groupby(["seed", "test"])]; num = lambda gs: sum(((g[vcol] == 1) & (g[dcol_] == 1)).sum() for g in gs); den = lambda gs: sum((g[vcol] == 1).sum() for g in gs)
            est = num(groups) / max(den(groups), 1); bs = []
            for _ in range(500):
                gs = [groups[i] for i in rng.integers(0, len(groups), len(groups))]; dn = den(gs); bs.append(num(gs) / dn if dn else np.nan)
            return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
        lines.append("| clips | frames | eyes+nose found | share of frames visible | detection rate, all frames | detection rate, visible frames only (95% CI over clips) |\n|---|---|---|---|---|---|")
        r = d[d.kind == "real_test"]
        rv = r[r.ok == 1]; est = ((rv[tcol] == 1) & (rv[dcol] == 1)).sum() / max((rv[tcol] == 1).sum(), 1)
        lines.append(f"| REAL test (TRUE visibility from masks) | {len(r)} | {r['dx'].notna().mean():.2f} | {rv[tcol].mean():.2f} | {r[dcol].mean():.2f} | {est:.2f} (detector recall) |")
        gs = {}
        for (run, step), g in gen.groupby(["run", "step"]):
            e, lo, hi = boot(g, f"vis_{tcol}", dcol)
            lines.append(f"| {run} step {step} (predicted visibility) | {len(g)} | {g['dx'].notna().mean():.2f} | {(g[f'vis_{tcol}'] == 1).mean():.2f} | {g[dcol].mean():.2f} | {e:.2f} ({lo:.2f}-{hi:.2f}) |")
        lines.append("")
    lines.append("Caveat: the visibility predictor is trained and validated on real frames. On generated frames it is only trustworthy where eyes and nose are found as often as in real frames (column eyes+nose found); at steps 1,000/1,500 and ranks 4/1 the eyes are often not found (not blue yet / too faint), so those visible-only rates are unreliable.\n")
    open(out_md, "w").write("\n".join(lines)); print("\n".join(lines))

if __name__ == "__main__":
    a = sys.argv
    if a[1] == "frames": cmd_frames(a[a.index("--out") + 1])
    else: cmd_report(a[a.index("--frames") + 1], a[a.index("--out-md") + 1])
