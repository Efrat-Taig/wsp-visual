"""pupB version of detail_measure.py + visibility_measure.py: cheek spot, forehead badge (with mark) and spot side in generated pupB videos, by colour analysis per frame,
validated on the REAL pupB clips against their pixel-exact masks. pupA scripts are untouched; this file only imports their helpers (read, blobs, STRIDE).
Why not the pupA rules: pupB's spot is cream (not white), its collar is navy like the badge, and generated pupB fur is a saturated blue whose shadows fall inside pupA's
navy rule. So colours are taken RELATIVE to the frame's own fur colour, and the badge is told apart from collar/tag by structure and position.
Detector (frames scaled to 416x240, every 4th frame):
  fur      = B >= R+20, 20 <= max-min <= 110, max >= 110, R >= 55 (blue-grey fur, real or generated); frames with < 300 fur px are 'no puppy' (no detection).
  spot     = compact cream blob: R >= 190, 0.84R <= G <= 0.98R, 0.68R <= B <= 0.90R; area >= 120 px, fill >= 0.5 of its bbox (real cream renders ~ (236,219,187)).
  spot_off = compact blob (area >= 120, fill >= 0.5) of a WARM non-cream colour (hue 20..70 deg, saturation >= 0.35, max >= 120) lying on fur (>= 50% of its 3-px ring is fur)
             -- a cheek patch in the wrong colour (e.g. mustard). Real clips give its false-positive rate; there is no real ground truth for its recall.
  navy     = R <= 0.5 x median fur R, B >= R+30, B >= 45, B > G (dark blue relative to this frame's fur).
  badge    = navy blob >= 50 px that is not the tag (< 15% of the 3-px ring around it is gold) and is above the eyes (centroid y < lowest iris centroid y; if no iris
             is found, above the nose; if neither, accepted).
  badge_mark = badge whose convex hull contains white (min RGB >= 200, max-min <= 40) not part of the navy, >= 3 px and >= 2% of the hull area
             (convex hull, not hole filling: in oblique views the white mark reaches the badge's edge and is not enclosed).
  nose     = largest dark-neutral blob (max RGB < 60, max-min <= 20, >= 30 px); pupA's rule (max < 45, >= 40 px) finds the real pupB nose in only 119 of 376
             visible-nose frames (train, every 2nd clip), this one in 328 with no false or misplaced finds.
  side     = spot x vs nose x: pupB's RIGHT cheek appears on the image-LEFT of the nose in every view where it can be seen
             (front view: mirror; profile facing image-right: the spot is behind the eye, left of the nose). spot_right = 1 if spot cx < nose cx - 6, 0 if > nose cx + 6.
  iris     = eye_colour_measure.iris_blobs (hue-agnostic; used for position, side and visibility features).
Visibility model: same as visibility_measure.py (gradient boosting on head-geometry features, trained on the 40 REAL train clips' masks, checked on the 20 REAL test clips),
  but with the pupB fur rule and the hue-agnostic iris finder. visible = mask area >= 120 px (spot), >= 50 px (badge).
Rates: pooled over frames; 95% interval = bootstrap over clips (seed x test prompt), 1000 resamples.
Usage: python detail_measure_pupB.py frames --out frames_pupB.csv   |   python detail_measure_pupB.py report --frames frames_pupB.csv --out-md report.md --out-csv clips.csv
(CPU only, numpy+scipy+Pillow+pandas+sklearn)"""
import csv, glob, os, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image
from multiprocessing import Pool
import detail_measure as D
import eye_colour_measure as E
R = D.R

def hue_sat(f):
    f = f.astype(np.float32); mx = f.max(-1); return E.hue(f), (mx - f.min(-1)) / np.maximum(mx, 1), mx

def analyse(f):
    f = f.astype(np.int16); r, g, b = f[..., 0], f[..., 1], f[..., 2]; mx = f.max(-1); mn = f.min(-1); sat = mx - mn
    fur = (b >= r + 20) & (sat >= 20) & (sat <= 110) & (mx >= 110) & (r >= 55)
    res = dict(ok=int(fur.sum() >= 300), spot=0, spot_off=0, badge=0, badge_mark=0)
    if not res["ok"]: return res, {}
    fr = float(np.median(r[fur]))
    iris = E.iris_blobs(f); nose = D.blobs((mx < 60) & (sat <= 20), 30); nb = max(nose, key=lambda x: x["area"]) if nose else None
    # spot (cream) and off-colour warm patch
    cream = (r >= 190) & (g >= 0.84 * r) & (g <= 0.98 * r) & (b >= 0.68 * r) & (b <= 0.90 * r)
    spot = [bl for bl in D.blobs(cream, 120) if bl["fill"] >= 0.5]
    h, s, _ = hue_sat(f); warm = (h >= 20) & (h <= 70) & (s >= 0.35) & (mx >= 120) & ~cream
    off = []
    for bl in D.blobs(warm, 120):
        if bl["fill"] < 0.5: continue
        ring = ndi.binary_dilation(bl["mask"], iterations=3) & ~bl["mask"]
        if fur[ring].mean() >= 0.5: off.append(bl)
    res.update(spot=int(bool(spot)), spot_off=int(bool(off)))
    def side(bls):
        if not bls or nb is None: return ""
        sx = max(bls, key=lambda x: x["area"])["cx"]; nx = nb["cx"]
        return 1 if sx < nx - 6 else 0 if sx > nx + 6 else ""
    res.update(spot_right=side(spot), spot_off_right=side(off))
    # badge
    navy = (r <= 0.5 * fr) & (b >= r + 30) & (b >= 45) & (b > g)
    gold = (h >= 30) & (h <= 65) & (s >= 0.3) & (mx >= 90) & (r > g) & (g > b)
    white = (mn >= 200) & (sat <= 40)
    ylim = max(x["cy"] for x in iris) if iris else (nb["cy"] if nb else None)
    badges, marks = [], []
    for bl in D.blobs(navy, 50):
        sl = bl["sl"]; filled = np.zeros_like(bl["mask"]); filled[sl] = convex_hull_image(bl["mask"][sl])
        ring = ndi.binary_dilation(filled, iterations=3) & ~filled
        if gold[ring].mean() >= 0.15: continue   # ring around the hull
        if ylim is not None and bl["cy"] >= ylim: continue
        badges.append(bl); wn = int((white & filled & ~bl["mask"]).sum())
        if wn >= 3 and wn >= 0.02 * filled.sum(): marks.append(dict(bl, mask=filled))
    res.update(badge=int(bool(badges)), badge_mark=int(bool(marks)))
    return res, dict(spot=spot, badge=badges, mark=marks, iris=iris, nose=nb)

def feats(f, ex):
    """head-geometry features as in visibility_measure.feats, with pupB fur and hue-agnostic iris."""
    f = f.astype(np.int16); r, g, b = f[..., 0], f[..., 1], f[..., 2]; mx = f.max(-1); sat = mx - f.min(-1)
    fur = (b >= r + 20) & (sat >= 20) & (sat <= 110) & (mx >= 110) & (r >= 55); ys, xs = np.nonzero(fur)
    if len(xs) < 300: return dict(ok=0)
    x0, x1, y0, y1 = np.percentile(xs, 2), np.percentile(xs, 98), np.percentile(ys, 2), np.percentile(ys, 98); hw, hh = max(x1 - x0, 1), max(y1 - y0, 1)
    comps = [(float(c["area"]), c["cx"], c["cy"]) for c in ex.get("iris", [])]
    out = dict(ok=1, hw=hw, hh=hh, aspect=hh / hw, n_iris=len(comps), iris_frac=sum(c[0] for c in comps) / (hw * hh))
    if comps:
        ix = np.average([c[1] for c in comps], weights=[c[0] for c in comps]); iy = np.average([c[2] for c in comps], weights=[c[0] for c in comps])
        out.update(iris_x=(ix - x0) / hw, iris_y=(iy - y0) / hh, eye_sep=(max(c[1] for c in comps) - min(c[1] for c in comps)) / hw)
        nb = ex.get("nose")
        if nb: out.update(dx=(nb["cx"] - ix) / hw, dy=(nb["cy"] - iy) / hh, nose_area=nb["area"] / (hw * hh))
    return out

def frame_rows(args):
    kind, run, step, seed, tid, path = args; fr = D.read(path)[::D.STRIDE]; rows = []
    M = E.masks(os.path.dirname(path)) if kind.startswith("real") else None
    for k, f in enumerate(fr):
        a, ex = analyse(f); row = dict(kind=kind, run=run, step=step, seed=seed, test=tid, frame=k * D.STRIDE); row.update(a); row.update(feats(f, ex) if a["ok"] else dict(ok=0))
        if M is not None:
            sm, bm, nm = M["cheek_spot"][k], M["badge"][k], M["nose"][k]
            ts = ""
            if sm.sum() >= 120 and nm.sum() >= 20:
                sx, nx = np.nonzero(sm)[1].mean(), np.nonzero(nm)[1].mean(); ts = 1 if sx < nx - 6 else 0 if sx > nx + 6 else ""
            row.update(true_spot_right=ts, true_spot=int(sm.sum() >= 120), true_badge=int(bm.sum() >= 50),
                       spot_on=sum((bl["mask"] & sm).sum() / bl["area"] >= 0.5 for bl in ex.get("spot", [])), spot_offloc=sum((bl["mask"] & sm).sum() / bl["area"] < 0.5 for bl in ex.get("spot", [])),
                       mark_on=sum((bl["mask"] & bm).sum() / bl["mask"].sum() >= 0.5 for bl in ex.get("mark", [])), mark_offloc=sum((bl["mask"] & bm).sum() / bl["mask"].sum() < 0.5 for bl in ex.get("mark", [])),
                       badge_on=sum((bl["mask"] & bm).sum() / bl["area"] >= 0.5 for bl in ex.get("badge", [])), badge_offloc=sum((bl["mask"] & bm).sum() / bl["area"] < 0.5 for bl in ex.get("badge", [])))
        rows.append(row)
    return rows

SETS = [("pupB_pilot1", 550, "pilot/pupB/generated/mid_000550"), ("pupB_pilot1", 1100, "pilot/pupB/generated/final_001100"),
        ("pupB_cn", 1500, "pilot2/pupB_cn/generated/mid_001500"), ("pupB_cn", 3000, "pilot2/pupB_cn/generated/final_003000"), ("pupB_cn", 5000, "pilot2b/pupB_cn_5k/generated/final_005000"),
        ("base_quelmar", 0, "pilot2b/base_pupB/generated/base_000000")]

def jobs():
    j = []
    for pup in ("pupB", "pupA"):   # real pupA clips are used only to check the side rule (left cheek) and the pupB detector's behaviour on another puppy
        for split in ("train", "test"):
            for p in sorted(glob.glob(f"{R}/dataset/{pup}/{split}/*/video.mp4")):
                if pup == "pupA" and split == "train": continue
                j.append((("real_" if pup == "pupB" else "realA_") + split, "real" if pup == "pupB" else "realA", 0, 0, os.path.basename(os.path.dirname(p)), p))
    for label, step, d in SETS:
        for p in sorted(glob.glob(f"{R}/{d}/seed*/test_*.mp4")): j.append(("gen", label, step, int(p.split("seed")[1].split("/")[0]), os.path.basename(p)[:-4], p))
    return j

def cmd_frames(out):
    with Pool(6) as pool: rows = [r for rs in pool.map(frame_rows, jobs(), chunksize=2) for r in rs]
    keys = sorted({k for r in rows for k in r}); first = ["kind", "run", "step", "seed", "test", "frame"]; keys = first + [k for k in keys if k not in first]
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "frames")

FE = ["hw", "hh", "aspect", "n_iris", "iris_frac", "iris_x", "iris_y", "eye_sep", "dx", "dy", "nose_area"]

def boot(df, num, den, n=1000):
    """pooled sum(num)/sum(den) over frames; 95% bootstrap interval over clips. num/den are boolean column names or Series aligned with df."""
    rng = np.random.default_rng(0); keys = df[["seed", "test"]].astype(str).agg("/".join, axis=1).to_numpy()
    nu = (df[num] if isinstance(num, str) else num).fillna(0).to_numpy(float); de = (df[den] if isinstance(den, str) else den).fillna(0).to_numpy(float)
    u, inv = np.unique(keys, return_inverse=True); NU = np.bincount(inv, nu, len(u)); DE = np.bincount(inv, de, len(u)); est = NU.sum() / DE.sum() if DE.sum() else np.nan; bs = []
    for _ in range(n):
        i = rng.integers(0, len(u), len(u)); d_ = DE[i].sum(); bs.append(NU[i].sum() / d_ if d_ else np.nan)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), DE.sum()

def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    return f"TP {tp} FP {fp} FN {fn} TN {tn}  precision {tp / max(tp + fp, 1):.2f} recall {tp / max(tp + fn, 1):.2f}"

def cmd_report(frames, out_md, out_csv):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = pd.read_csv(frames, low_memory=False); d["step"] = d["step"].astype(int); d["ok"] = d["ok"].fillna(0)
    L = ["# pupB detail measure (cheek spot, forehead badge, spot side)\n", "Method: see detail_measure_pupB.py docstring. Frame = every 4th frame at 416x240.\n", "## 1. Validation on REAL pupB clips (pixel-exact masks)\n"]
    for split in ("train", "test"):
        r = d[d.kind == f"real_{split}"]; L.append(f"**{split} clips ({r.test.nunique()} clips, {len(r)} frames{'; thresholds were set on these' if split == 'train' else '; held out'})**\n")
        L.append(f"- SPOT (cream) frames: {prf(r.true_spot, r.spot)}; detected spot blobs on the true spot {int(r.spot_on.sum())}, elsewhere {int(r.spot_offloc.sum())}")
        L.append(f"- SPOT off-colour (warm patch) frames: fires in {int(r.spot_off.sum())} of {len(r)} real frames (all would be false positives)")
        L.append(f"- BADGE (navy, any) frames: {prf(r.true_badge, r.badge)}; badge blobs on the true badge {int(r.badge_on.sum())}, elsewhere {int(r.badge_offloc.sum())}")
        L.append(f"- BADGE WITH MARK frames: {prf(r.true_badge, r.badge_mark)}; marked-badge regions on the true badge {int(r.mark_on.sum())}, elsewhere {int(r.mark_offloc.sum())}")
        sd = r[(r.true_spot == 1) & r.spot_right.notna() & (r.spot == 1)]
        L.append(f"- SIDE rule on real frames with the spot visible and detected and a nose found: 'right cheek' (spot left of nose) in {int((sd.spot_right == 1).sum())} of {len(sd)}\n")
    L.append("Side rule checked on the masks themselves (true spot centroid vs true nose centroid, frames where both are visible and > 6 px apart):")
    for kind, name, want in (("real_", "pupB (RIGHT cheek)", 1), ("realA_", "pupA (LEFT cheek), control", 0)):
        x = d[d.kind.str.startswith(kind) & d.true_spot_right.notna()]
        L.append(f"- {name}: rule says 'right cheek' in {int((x.true_spot_right == 1).sum())} of {len(x)} frames (expected {'all' if want else 'none'})")
    ra = d[d.kind.str.startswith("realA_")]
    L.append(f"- pupB cream-spot rule on real pupA frames (white spot, should not fire): fires in {int(ra.spot.sum())} of {len(ra)}\n")
    # visibility model
    tr = d[(d.kind == "real_train") & (d.ok == 1)]; te = d[(d.kind == "real_test") & (d.ok == 1)]; gen = d[d.kind == "gen"].copy(); X = lambda x: x[FE].astype(float).to_numpy()
    L.append("## 2. Visibility model (predicts whether the part is visible from head geometry; trained on 40 real train clips, checked on 20 held-out real test clips)\n")
    vis_ok = {}
    for part, tcol in (("cheek spot", "true_spot"), ("forehead badge", "true_badge")):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, random_state=0).fit(X(tr), tr[tcol]); p = m.predict(X(te)); y = te[tcol].to_numpy()
        acc = (p == y).mean(); base = max(y.mean(), 1 - y.mean()); vis_ok[tcol] = acc
        L.append(f"- {part}: held-out accuracy {acc:.2f} (majority-class baseline {base:.2f}); {prf(y, p)}; real test frames truly visible {y.mean():.2f}")
        gen[f"vis_{tcol}"] = 0; gok = gen.ok == 1; gen.loc[gok, f"vis_{tcol}"] = m.predict(X(gen[gok]))
    L.append("")
    # per-clip csv
    gen["spot_right1"] = (gen.spot_right == 1).astype(int); gen["spot_side_n"] = gen.spot_right.notna().astype(int)
    gen["off_right1"] = (gen.spot_off_right == 1).astype(int); gen["off_side_n"] = gen.spot_off_right.notna().astype(int)
    gen["iris_found"] = (gen.n_iris.fillna(0) > 0).astype(int); gen["eyes_nose"] = gen.dx.notna().astype(int)
    agg = gen.groupby(["run", "step", "seed", "test"], sort=False).agg(frames=("frame", "size"), puppy_found=("ok", "sum"), spot=("spot", "sum"), spot_off=("spot_off", "sum"), badge=("badge", "sum"),
                                                                       badge_mark=("badge_mark", "sum"), side_frames=("spot_side_n", "sum"), side_right=("spot_right1", "sum"),
                                                                       off_side_frames=("off_side_n", "sum"), off_side_right=("off_right1", "sum"), vis_spot=("vis_true_spot", "sum"),
                                                                       vis_badge=("vis_true_badge", "sum"), eyes_nose=("eyes_nose", "sum")).reset_index()
    agg.to_csv(out_csv, index=False); print("wrote", out_csv, len(agg), "clips")
    L.append("## 3. Generated pupB videos: raw rates over ALL frames (95% CI over clips)\n")
    L.append("'badge (navy, any)' is not reported for generated videos: on real clips it also fires on the navy collar in views without eyes/nose (see section 1). Pilot-1 rows (steps 550, 1,100) are listed only for 'puppy (fur) found'; see caveats.\n")
    L.append("| run | step | clips | frames | puppy (fur) found | eyes+nose found | spot cream | spot off-colour (warm) | badge with mark | spot on correct (RIGHT) side, among frames with side decided (n) | off-colour patch on RIGHT side (n) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    real_te = d[d.kind == "real_test"].copy(); real_te["one"] = 1
    groups = [("REAL test clips", None, real_te)] + [(run, step, g) for (run, step), g in gen.groupby(["run", "step"], sort=False)]
    fmt = lambda t: f"{t[0]:.2f} ({t[1]:.2f}-{t[2]:.2f})" if t[3] else "n/a"
    for run, step, g in groups:
        if str(run).startswith("pupB_pilot1"):
            L.append(f"| {run} | {step} | {g.groupby(['seed', 'test']).ngroups} | {len(g)} | {g.ok.mean():.2f} | not measured | not measured | not measured | not measured | not measured | not measured |"); continue
        g = g.copy(); g["one"] = 1; g["eyes_nose"] = g.dx.notna().astype(int); g["sr"] = (g.spot_right == 1).astype(int); g["sn"] = g.spot_right.notna().astype(int)
        g["orr"] = (g.spot_off_right == 1).astype(int); g["on_"] = g.spot_off_right.notna().astype(int)
        c = lambda col: fmt(boot(g, col, "one")); s1 = boot(g, "sr", "sn"); s2 = boot(g, "orr", "on_")
        L.append(f"| {run} | {step if step else ''} | {g.groupby(['seed', 'test']).ngroups} | {len(g)} | {g.ok.mean():.2f} | {g.eyes_nose.mean():.2f} | {c('spot')} | {c('spot_off')} | {c('badge_mark')} | {fmt(s1)} ({int(s1[3])}) | {fmt(s2)} ({int(s2[3])}) |")
    L.append("")
    L.append("## 4. Generated pupB videos: detection rate within frames where the part is visible (95% CI over clips)\n")
    L.append("Real test row uses TRUE (mask) visibility, i.e. it is the detector's recall; generated rows use PREDICTED visibility.\n")
    L.append("| run | step | eyes+nose found | share predicted visible: spot | spot cream, visible frames | spot cream OR off-colour, visible frames | share predicted visible: badge | badge with mark, visible frames |\n|---|---|---|---|---|---|---|---|")
    rv = d[(d.kind == "real_test")].copy(); rv["any"] = ((rv.spot == 1) | (rv.spot_off == 1)).astype(int)
    rs = boot(rv, (rv.true_spot == 1) & (rv.spot == 1), rv.true_spot); ra_ = boot(rv, (rv.true_spot == 1) & (rv["any"] == 1), rv.true_spot); rb = boot(rv, (rv.true_badge == 1) & (rv.badge_mark == 1), rv.true_badge)
    L.append(f"| REAL test (TRUE visibility) | | {rv.dx.notna().mean():.2f} | {rv.true_spot.mean():.2f} | {fmt(rs)} | {fmt(ra_)} | {rv.true_badge.mean():.2f} | {fmt(rb)} |")
    for (run, step), g in gen.groupby(["run", "step"], sort=False):
        if str(run).startswith("pupB_pilot1"): continue
        g = g.copy(); anyspot = ((g.spot == 1) | (g.spot_off == 1))
        a1 = boot(g, (g.vis_true_spot == 1) & (g.spot == 1), g.vis_true_spot); a2 = boot(g, (g.vis_true_spot == 1) & anyspot, g.vis_true_spot); b1 = boot(g, (g.vis_true_badge == 1) & (g.badge_mark == 1), g.vis_true_badge)
        L.append(f"| {run} | {step} | {g.dx.notna().mean():.2f} | {g.vis_true_spot.mean():.2f} | {fmt(a1)} | {fmt(a2)} | {g.vis_true_badge.mean():.2f} | {fmt(b1)} |")
    L.append("")
    L += ["## Caveats\n",
          "- Pilot-1 (pilot/pupB, steps 550 and 1,100) is not measured: the blue-grey puppy fur is found in only about a quarter of its frames (table 3) because those videos show photo-real dogs; any detail rate there would not describe pupB.",
          "- 'badge (navy, any)' has precision 0.86 (train) / 0.92 (test) on real clips because the navy collar passes when no eye or nose fixes the head position; only 'badge with mark' (precision 1.00) is used on generated videos.",
          "- 'spot off-colour' has no real ground truth: real clips only show it never fires (0 of 1,260 frames). Its recall is unknown; it only covers warm colours (hue 20-70 deg, e.g. the mustard patches seen at step 3,000), not e.g. a light-blue patch.",
          "- Spot side is decided only when a spot and the nose are both found and > 6 px apart; at step 1,500 that is 86 frames, at 3,000 208 frames, from few clips, hence the wide intervals.",
          "- The visibility model is trained on real renders; generated pupB fur is a more saturated blue, so the fur box / eye / nose features can shift. Its held-out real accuracy for the badge (0.94) is only 0.04 above always answering 'visible' (0.90), so the badge visible-only rate adds little beyond the raw rate.",
          ""]
    open(out_md, "w").write("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    a = sys.argv
    if a[1] == "frames": cmd_frames(a[a.index("--out") + 1])
    else: cmd_report(a[a.index("--frames") + 1], a[a.index("--out-md") + 1], a[a.index("--out-csv") + 1])
