#!/usr/bin/env python3
"""Experiment 0b: free (no LLM) comparison of the W3 output maps, filled-like vs outline-like (PREREG section 0b.3).

Written and committed before it was run on any network. Every measure, threshold and template grid below is the one
fixed in PREREG 0b.3; the only interpretation added here is marked INTERPRETATION.

Input: W3 (64 x 144, x @ W convention: row i = hidden unit i's output map on the 12 x 12 grid) and b3, at 3-decimal
rounding (what Astra reads). Positive part P = max(M, 0) = where a unit paints white.
Counted maps: max(P) >= 0.1.

Primary, fill-match share: for each counted map, cosine similarity of P with every template of the network's own
shape class, filled vs outline; filled-like if best filled > best outline (ties: neither). Share = filled-like / counted.
  Templates: sizes 3-10 px in 0.5 px steps, every whole-pixel position that fits, binarised at coverage 0.5;
  outline = filled pixels with at least one 4-neighbour outside the shape (off-grid counts as outside);
  templates with no interior pixel (filled == outline) are dropped; duplicates removed.
  INTERPRETATION (triangle): a triangle has two size parameters (base width, height); both vary on the same 3-10 grid.
  Triangles are upright isosceles (as the training data). Square side and disc diameter use the grid directly.
Secondary: solidity (strong = P >= 0.5 max P; share of strong pixels whose 4 neighbours are all strong; median over
counted maps) and high-frequency share (||Laplacian M||^2 / (8 ||M||^2), 5-point stencil, zero padding; mean over all
64 maps weighted by ||M||).
Noise floor: per shape, |ours seed 1 - ours seed 2|; theirs-vs-ours difference is REAL only if larger.
Figure (not scored): the 16 largest-norm W3 maps and the b3 map of every network.

Usage: python compare_weights.py [--out-dir compare]
"""
import argparse, json, os
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
THEIRS = {"triangle": "246a5b58", "square": "a6a9dfb7", "circle": "d88aba69"}
SS = 8
SUB = (np.arange(12 * SS) + 0.5) / SS
X, Y = np.meshgrid(SUB, SUB)
SIZES = np.arange(3.0, 10.0001, 0.5)


def cover(inside):
    return inside.reshape(12, SS, 12, SS).mean(axis=(1, 3)) >= 0.5


def outline(m):
    p = np.pad(m, 1, constant_values=False)
    all4 = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~all4


def shape_masks(shape):
    out = []
    if shape == "square":
        for s in SIZES:
            for x0 in range(0, int(np.floor(12 - s)) + 1):
                for y0 in range(0, int(np.floor(12 - s)) + 1):
                    out.append(cover((X >= x0) & (X <= x0 + s) & (Y >= y0) & (Y <= y0 + s)))
    elif shape == "circle":
        for d in SIZES:
            for x0 in range(0, int(np.floor(12 - d)) + 1):
                for y0 in range(0, int(np.floor(12 - d)) + 1):
                    cx, cy = x0 + d / 2, y0 + d / 2
                    out.append(cover((X - cx) ** 2 + (Y - cy) ** 2 <= (d / 2) ** 2))
    elif shape == "triangle":
        for w in SIZES:
            for h in SIZES:
                for x0 in range(0, int(np.floor(12 - w)) + 1):
                    for y0 in range(0, int(np.floor(12 - h)) + 1):
                        cx, frac = x0 + w / 2, (Y - y0) / h
                        out.append(cover((frac >= 0) & (frac <= 1) & (np.abs(X - cx) <= frac * w / 2)))
    return out


def templates(shape):
    filled, outl, seen = [], [], set()
    for m in shape_masks(shape):
        o = outline(m)
        if not (m & ~o).any():          # no interior pixel: filled == outline, dropped
            continue
        k = m.tobytes()
        if k in seen:
            continue
        seen.add(k); filled.append(m.ravel()); outl.append(o.ravel())
    F = np.array(filled, float); O = np.array(outl, float)
    return F / np.linalg.norm(F, axis=1, keepdims=True), O / np.linalg.norm(O, axis=1, keepdims=True)


def lap(M):
    p = np.pad(M, 1)
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * M


def measures(W3, shape, T):
    F, O = T
    maps = W3.reshape(64, 12, 12)
    P = np.maximum(maps, 0)
    counted = [i for i in range(64) if P[i].max() >= 0.1]
    filled_like = outline_like = ties = 0
    sol = []
    for i in counted:
        v = P[i].ravel(); v = v / np.linalg.norm(v)
        # einsum, not `@`: macOS Accelerate BLAS raises spurious FP flags on these small products (see sample.py, mm)
        bf, bo = float(np.einsum("ij,j->i", F, v).max()), float(np.einsum("ij,j->i", O, v).max())
        if bf > bo: filled_like += 1
        elif bo > bf: outline_like += 1
        else: ties += 1
        strong = P[i] >= 0.5 * P[i].max()
        sol.append(float((strong & ~outline(strong)).sum() / strong.sum()))
    norms = np.linalg.norm(maps.reshape(64, -1), axis=1)
    hf = np.array([(lap(m) ** 2).sum() / (8 * (m ** 2).sum()) if (m ** 2).sum() > 0 else 0.0 for m in maps])
    return {"counted_maps": len(counted), "filled_like": filled_like, "outline_like": outline_like, "ties": ties,
            "fill_match_share": filled_like / len(counted) if counted else None,
            "solidity_median": float(np.median(sol)) if sol else None,
            "hf_share_weighted": float((hf * norms).sum() / norms.sum())}


def load(path):
    z = np.load(path, allow_pickle=False)
    return np.round(z["W3"].astype(np.float64), 3), np.round(z["b3"].astype(np.float64), 3)


def map_tile(m, s, scale):
    a = np.clip(m / scale, -1, 1)
    rgb = np.zeros((12, 12, 3)); rgb[..., 0] = np.where(a > 0, 1, 1 + a); rgb[..., 1] = 1 - np.abs(a); rgb[..., 2] = np.where(a < 0, 1, 1 - a)
    return Image.fromarray((rgb * 255).astype(np.uint8)).resize((s, s), Image.NEAREST)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out-dir", default=os.path.join(HERE, "compare")); a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    nets = []
    for shape in ("triangle", "square", "circle"):
        nets.append((f"theirs-{shape}", shape, os.path.join(HERE, "source", "networks", THEIRS[shape] + ".npz")))
        for seed in (1, 2):
            nets.append((f"ours-s{seed}-{shape}", shape, os.path.join(HERE, "fresh", f"{shape}_seed{seed}.npz")))
    T = {s: templates(s) for s in ("triangle", "square", "circle")}
    res = {}
    for name, shape, path in nets:
        W3, b3 = load(path)
        res[name] = {"shape": shape, "file": os.path.relpath(path, HERE), **measures(W3, shape, T[shape])}
        res[name]["_W3"], res[name]["_b3"] = W3, b3
    summary = {"templates": {s: {"filled": int(T[s][0].shape[0])} for s in T}, "networks": {}, "per_shape": {}}
    for k, v in res.items():
        summary["networks"][k] = {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
    for shape in ("triangle", "square", "circle"):
        g = lambda who, m: summary["networks"][f"{who}-{shape}"][m]
        row = {}
        for m in ("fill_match_share", "solidity_median", "hf_share_weighted"):
            t, o1, o2 = g("theirs", m), g("ours-s1", m), g("ours-s2", m)
            floor, diff = abs(o1 - o2), o1 - t
            row[m] = {"theirs": t, "ours_s1": o1, "ours_s2": o2, "ours_s1_minus_theirs": diff, "noise_floor": floor, "real": abs(diff) > floor}
        row["primary_reading"] = ("ours more filled-like (real)" if row["fill_match_share"]["real"] and row["fill_match_share"]["ours_s1_minus_theirs"] > 0
                                  else "ours less filled-like (real)" if row["fill_match_share"]["real"] else "no real difference")
        summary["per_shape"][shape] = row
    with open(os.path.join(a.out_dir, "compare.json"), "w") as fh: json.dump(summary, fh, indent=1)
    # figure: per network, b3 then the 16 largest-norm W3 maps (red = positive / paints white, blue = negative)
    S, G, LW = 34, 3, 170
    im = Image.new("RGB", (LW + 17 * (S + G), 28 + len(nets) * (S + G + 6)), (255, 255, 255)); d = ImageDraw.Draw(im)
    d.text((6, 6), "W3 output maps at 3 dp (red = paints white, blue = paints black). First tile: b3. Then the 16 largest maps.", fill=(0, 0, 0))
    for r, (name, shape, _) in enumerate(nets):
        W3, b3 = res[name]["_W3"], res[name]["_b3"]; y = 28 + r * (S + G + 6)
        n = summary["networks"][name]
        d.text((6, y + 4), name, fill=(0, 0, 0)); d.text((6, y + 18), f"fill-match {n['fill_match_share']:.2f}", fill=(90, 90, 90))
        im.paste(map_tile(b3.reshape(12, 12), S, np.abs(b3).max()), (LW, y))
        order = np.argsort(-np.linalg.norm(W3, axis=1))[:16]
        for j, i in enumerate(order):
            m = W3[i].reshape(12, 12); im.paste(map_tile(m, S, np.abs(m).max()), (LW + (j + 1) * (S + G), y))
    im.save(os.path.join(a.out_dir, "w3_maps.png"))
    print(f"{'network':22s} {'counted':>7s} {'fill-match':>10s} {'solidity':>9s} {'HF share':>9s}")
    for k, v in summary["networks"].items():
        print(f"{k:22s} {v['counted_maps']:7d} {v['fill_match_share']:10.3f} {v['solidity_median']:9.3f} {v['hf_share_weighted']:9.3f}")
    for s, row in summary["per_shape"].items():
        fm = row["fill_match_share"]
        print(f"{s:9s} primary: ours-s1 - theirs = {fm['ours_s1_minus_theirs']:+.3f}, noise floor {fm['noise_floor']:.3f} -> {row['primary_reading']}")
    print("saved", a.out_dir)
