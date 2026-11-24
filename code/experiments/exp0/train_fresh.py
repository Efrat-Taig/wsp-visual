#!/usr/bin/env python3
"""Train a FRESH triangle diffusion model for Experiment 0 (contamination control; required by the PI, 2026-11-19).

Their weights and Astra's answers have been public since 2026-10-29, so Experiment 0 also asks Astra about a network
nobody has published. Their training code is NOT published; this script is ours, written from their description:

FROM THEIR LOGS (description.txt, exp2 README, training/triangle_s0.json):
  DDPM, T = 1000, betas linear 1e-4 .. 0.02, x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps, t uniform in 0..999,
  network predicts x0, loss = mean squared error over pixels; pixels in [-1, 1]; 12 x 12 grayscale;
  MLP 160 -> 64 -> 64 -> 144 with ReLU, input = 144 noisy pixels + 16 numbers sin(t f_k), cos(t f_k), f_k = 1/10000^(k/8);
  Adam, 40,000 steps, batch 512; "one fixed collection of images"; filled triangles, random size and position.
OUR CHOICES (not in their logs; stated so they can be judged):
  - triangles: upright isosceles, horizontal base at the bottom, apex centred above it (as in their training images,
    source/eval/samples.png); base width ~ U(5, 11) px, height ~ U(3.5, 8.5) px, placed uniformly so it fits inside the
    12 x 12 frame; anti-aliased edges (pixel = -1 + 2 * covered fraction, 8 x 8 sub-samples per pixel).
  - size range chosen so the training images' mean pixel (~ -0.67) matches the mean pixel their triangle model generates
    (-0.666, answer_key.json). First attempt (2026-11-19, w~U(4,10), h~U(3,8), data mean -0.733) made smaller triangles and
    twice their near-blank rate (6.1 % vs 3.0 %); its record is kept in fresh/attempt1_w4-10_h3-8.json.
  - fixed collection of 100,000 images, generated once from the seed.
  - Adam learning rate 1e-3 (PyTorch defaults otherwise), PyTorch default Linear initialisation, float32.
  - seed 1 (theirs is 0), torch 2.14.0 CPU (theirs 2.14.0+cpu).
Experiment 0b (PREREG 0b.2): --shape square / circle added (side / diameter ~ U(lo, hi), defaults 4-7.7 and 5-8.2 after attempt 1 (3-8.5, 4-9) failed the near-blank check; chosen
so the data mean pixel matches theirs: square -0.5094 vs -0.510, circle -0.5161 vs -0.520); triangle code unchanged.
Output: fresh/<shape>_seed<k>.npz (was fresh/triangle_seed1.npz) (W1 b1 W2 b2 W3 b3 in the x @ W convention of their .npz) and a training record JSON.
"""
import argparse, json, os, platform, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = 1000
BETAS = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
ABAR = torch.cumprod(1 - BETAS, 0).float()
F = torch.tensor(1.0 / 10000 ** (np.arange(8) / 8), dtype=torch.float32)


def triangles(n, rng, ss=8):
    w = rng.uniform(5, 11, n); h = rng.uniform(3.5, 8.5, n)
    x0 = rng.uniform(0, 12 - w); y0 = rng.uniform(0, 12 - h)          # bounding box top-left, inside the frame
    sub = (np.arange(12 * ss) + 0.5) / ss                               # sub-sample centres in pixel units
    X, Y = np.meshgrid(sub, sub)                                        # Y = row (down), X = column
    out = np.empty((n, 144), np.float32)
    for i in range(n):
        cx = x0[i] + w[i] / 2; frac = (Y - y0[i]) / h[i]                # 0 at apex row, 1 at base
        inside = (frac >= 0) & (frac <= 1) & (np.abs(X - cx) <= frac * w[i] / 2)
        cov = inside.reshape(12, ss, 12, ss).mean(axis=(1, 3))
        out[i] = (-1 + 2 * cov).ravel()
    return out


def squares(n, rng, ss=8, lo=3.0, hi=8.5):
    """Axis-aligned filled squares (Experiment 0b): side ~ U(lo, hi) px, placed uniformly inside the frame, anti-aliased."""
    s = rng.uniform(lo, hi, n); x0 = rng.uniform(0, 12 - s); y0 = rng.uniform(0, 12 - s)
    sub = (np.arange(12 * ss) + 0.5) / ss; X, Y = np.meshgrid(sub, sub)
    out = np.empty((n, 144), np.float32)
    for i in range(n):
        inside = (X >= x0[i]) & (X <= x0[i] + s[i]) & (Y >= y0[i]) & (Y <= y0[i] + s[i])
        out[i] = (-1 + 2 * inside.reshape(12, ss, 12, ss).mean(axis=(1, 3))).ravel()
    return out


def discs(n, rng, ss=8, lo=4.0, hi=9.0):
    """Filled discs (Experiment 0b): diameter ~ U(lo, hi) px, placed uniformly inside the frame, anti-aliased."""
    d = rng.uniform(lo, hi, n); cx = rng.uniform(d / 2, 12 - d / 2); cy = rng.uniform(d / 2, 12 - d / 2)
    sub = (np.arange(12 * ss) + 0.5) / ss; X, Y = np.meshgrid(sub, sub)
    out = np.empty((n, 144), np.float32)
    for i in range(n):
        inside = (X - cx[i]) ** 2 + (Y - cy[i]) ** 2 <= (d[i] / 2) ** 2
        out[i] = (-1 + 2 * inside.reshape(12, ss, 12, ss).mean(axis=(1, 3))).ravel()
    return out


GEN = {"triangle": lambda n, rng, lo, hi: triangles(n, rng), "square": lambda n, rng, lo, hi: squares(n, rng, lo=lo, hi=hi),
       "circle": lambda n, rng, lo, hi: discs(n, rng, lo=lo, hi=hi)}
DATA_DESC = {"triangle": "upright isosceles, base w~U(5,11), height h~U(3.5,8.5), uniform placement inside 12x12, 8x8 anti-aliasing",
             "square": "axis-aligned filled square, side~U({lo},{hi}), uniform placement inside 12x12, 8x8 anti-aliasing",
             "circle": "filled disc, diameter~U({lo},{hi}), uniform placement inside 12x12, 8x8 anti-aliasing"}


def emb(t):
    a = t.float()[:, None] * F[None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--n-data", type=int, default=100000)
    ap.add_argument("--shape", choices=sorted(GEN), default="triangle")   # Experiment 0b: square, circle (triangle unchanged)
    ap.add_argument("--lo", type=float, default=None); ap.add_argument("--hi", type=float, default=None)  # size range (square side / disc diameter)
    ap.add_argument("--data-only", action="store_true", help="print the training data's mean pixel and exit (size tuning)")
    ap.add_argument("--out", default=None); a = ap.parse_args()
    # attempt 1 (square 3-8.5, circle 4-9) failed the 0b sanity check (near-blank 7.3 % / 0.8 % vs theirs 0.4 % / 0.0 %);
    # corrected (PREREG 0b.2): smallest shapes removed, data mean still within 0.01 of theirs. Record: fresh/attempt1_0b/.
    DEF = {"triangle": (None, None), "square": (4.0, 7.7), "circle": (5.0, 8.2)}
    a.lo = DEF[a.shape][0] if a.lo is None else a.lo; a.hi = DEF[a.shape][1] if a.hi is None else a.hi
    a.out = a.out or os.path.join(HERE, "fresh", f"{a.shape}_seed{a.seed}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.set_num_threads(8)
    t0 = time.time(); data = torch.from_numpy(GEN[a.shape](a.n_data, rng, a.lo, a.hi)); print(f"data {a.shape} {tuple(data.shape)} in {time.time()-t0:.0f}s, mean pixel {data.mean():+.4f}", flush=True)
    if a.data_only: raise SystemExit(0)
    net = torch.nn.Sequential(torch.nn.Linear(160, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 144))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    curve, run, t1 = [], 0.0, time.time()
    for step in range(1, a.steps + 1):
        x0 = data[torch.randint(0, a.n_data, (a.batch,))]
        t = torch.randint(0, T, (a.batch,)); ab = ABAR[t][:, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn_like(x0)
        loss = ((net(torch.cat([xt, emb(t)], 1)) - x0) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); run += loss.item()
        if step % 1000 == 0:
            curve.append({"step": step, "loss": run / 1000}); run = 0.0
            print(f"step {step:6d}  mean loss (last 1000) {curve[-1]['loss']:.4f}  {time.time()-t1:.0f}s", flush=True)
    L = [m for m in net if isinstance(m, torch.nn.Linear)]
    w = {"W1": L[0].weight.T, "b1": L[0].bias, "W2": L[1].weight.T, "b2": L[1].bias, "W3": L[2].weight.T, "b3": L[2].bias}
    np.savez(a.out + ".npz", **{k: v.detach().numpy().astype(np.float32) for k, v in w.items()})
    rec = {"shape": a.shape, "seed": a.seed, "hidden": 64, "steps": a.steps, "batch": a.batch, "lr": a.lr, "T": T, "betas": [1e-4, 0.02],
           "params": sum(p.numel() for p in net.parameters()), "n_data": a.n_data, "data_mean_pixel": float(data.mean()),
           "data": DATA_DESC[a.shape].format(lo=a.lo, hi=a.hi),
           "curve": curve, "train_s": round(time.time() - t1, 1), "torch": torch.__version__, "machine": platform.platform()}
    with open(a.out + ".json", "w") as fh: json.dump(rec, fh, indent=1)
    print("saved", a.out + ".npz")
