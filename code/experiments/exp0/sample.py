#!/usr/bin/env python3
"""Sanity check: sample from each of the three Experiment 2 networks and save a PNG grid.

Implements generation exactly as source/description.txt states it (x0-prediction DDPM, linear betas 1e-4..0.02 over
T = 1000, prediction clipped to [-1, 1], standard DDPM posterior step down to t = 0). Pure numpy, CPU.
Runs each network twice: full precision (their .npz) and rounded to 3 decimals (exactly what Astra reads as text),
so we see that the rounding does not change what the network draws.
Also measures the mean pixel over 1,000 samples, comparable to answer_key.json `quality.mean_pixel`.

Usage: python sample.py [--n 16] [--seed 0] [--out samples_grid.png]
"""
import argparse, json, os
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [(m, s, os.path.join(HERE, "source", "networks", f"{m}.npz")) for m, s in (("246a5b58", "triangle"), ("a6a9dfb7", "square"), ("d88aba69", "circle"))]
T = 1000
BETAS = np.linspace(1e-4, 0.02, T)
ALPHAS = 1.0 - BETAS
ABAR = np.cumprod(ALPHAS)
F = 1.0 / 10000 ** (np.arange(8) / 8)


def load(path, rounded):
    z = np.load(path, allow_pickle=False)
    w = {k: z[k].astype(np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    return {k: np.round(v, 3) for k, v in w.items()} if rounded else w


def mm(a, b):
    # einsum instead of `@`: on macOS numpy's `@` goes to Apple Accelerate BLAS, which raises spurious divide/overflow
    # floating-point flags on these small matrices (checked 2026-11-19: all values finite, max |x| ~5, identical to einsum
    # within 4e-15). einsum does not use BLAS, so the result is the same and no false warnings appear.
    return np.einsum("ij,jk->ik", a, b)


def net(w, x, t):
    emb = np.concatenate([np.sin(t * F), np.cos(t * F)])                    # inputs 144..151 sin, 152..159 cos
    inp = np.concatenate([x, np.broadcast_to(emb, (x.shape[0], 16))], axis=1)
    h1 = np.maximum(mm(inp, w["W1"]) + w["b1"], 0)
    h2 = np.maximum(mm(h1, w["W2"]) + w["b2"], 0)
    return mm(h2, w["W3"]) + w["b3"]


def sample(w, n, rng):
    x = rng.standard_normal((n, 144))
    for t in range(T - 1, -1, -1):
        x0 = np.clip(net(w, x, t), -1, 1)
        if t == 0:
            return x0
        ab, ab_prev = ABAR[t], ABAR[t - 1]
        mean = (np.sqrt(ab_prev) * BETAS[t] / (1 - ab)) * x0 + (np.sqrt(ALPHAS[t]) * (1 - ab_prev) / (1 - ab)) * x
        var = BETAS[t] * (1 - ab_prev) / (1 - ab)
        x = mean + np.sqrt(var) * rng.standard_normal(x.shape)


def tile(img, s):
    a = ((np.clip(img.reshape(12, 12), -1, 1) + 1) * 127.5).astype(np.uint8)
    return Image.fromarray(a).resize((s, s), Image.NEAREST)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "samples_grid.png")); ap.add_argument("--n-stats", type=int, default=1000)
    ap.add_argument("--extra", action="append", default=[], help="NAME:SHAPE:NPZ, an extra network (e.g. our fresh triangle)"); a = ap.parse_args()
    with open(os.path.join(HERE, "source", "eval", "answer_key.json")) as fh: key = json.load(fh)
    S, G, LW = 40, 4, 230
    models = MODELS + [tuple(e.split(":", 2)) for e in a.extra]
    rows = [(mid, shape, p, r) for mid, shape, p in models for r in (False, True)]
    W = LW + a.n * (S + G); H = 30 + len(rows) * (S + G + 8)
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
    d.text((8, 8), f"Experiment 2 networks (Takehi et al.{' + our fresh networks' if a.extra else ''}), {a.n} samples each, seed {a.seed}; white = +1, black = -1", fill=(0, 0, 0))
    stats = {}
    for i, (mid, shape, p, r) in enumerate(rows):
        w = load(p, r); rng = np.random.default_rng(a.seed)
        xs = sample(w, a.n, rng)
        big = sample(w, a.n_stats, np.random.default_rng(a.seed + 1))
        on = (big > 0).sum(1)   # white pixels per sample; near-blank = fewer than 4 (the measure used for the fresh triangle)
        mp = float(big.mean()); stats[f"{mid}_{'rounded3' if r else 'full'}"] = {"shape": shape, "mean_pixel": round(mp, 4), "white_frac": round(float((big > 0).mean()), 4),
                                                                              "near_blank": round(float(np.mean(on < 4)), 4), "median_white_px": float(np.median(on))}
        y = 30 + i * (S + G + 8)
        d.text((8, y + 6), f"{shape} ({mid})", fill=(0, 0, 0))
        d.text((8, y + 20), f"{'weights rounded to 3 dp' if r else 'full precision'}; mean px {mp:+.3f}", fill=(90, 90, 90))
        for j, x in enumerate(xs):
            im.paste(tile(x, S), (LW + j * (S + G), y))
        ref = f"theirs {key[mid]['quality']['mean_pixel']:+.4f}" if mid in key else "ours, no published value"
        print(f"{shape:8s} {mid} {'rounded3' if r else 'full    '}: mean pixel {mp:+.4f} ({ref}), white fraction {(big > 0).mean():.3f}, near-blank {np.mean(on < 4):.3f}, median white px {np.median(on):.0f}")
    im.save(a.out)
    with open(os.path.splitext(a.out)[0] + "_stats.json", "w") as fh: json.dump(stats, fh, indent=1)
    print("saved", a.out)
