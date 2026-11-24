#!/usr/bin/env python3
"""Builds every figure in figures/ from data/ (and code/figures/frames/, stills cut from data/clips/).
Numbers that are hard-coded here are copied from data/truth_cards.md (card G) and data/results/*.md; the source of each
is named next to it. Usage (from the repo root): python code/figures/make_figures.py   (numpy, matplotlib)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D, F = os.path.join(ROOT, "data"), os.path.join(ROOT, "figures")
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
C_A, C_B, C_N = "#c4661a", "#2463c9", "#8a8f96"   # pupA (orange), pupB (blue), noise (deliberately neutral; square markers as second cue)
# palette checked with a CVD / contrast validator: lightness, CVD and normal-vision separation, contrast all pass; the noise grey fails
# only "chroma floor" (it is meant to read as neutral)
OK, BAD, ABST, NA = "#2da44e", "#cf222e", "#bf8700", "#eaeef2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight"})
save = lambda fig, name: (fig.savefig(os.path.join(F, name)), plt.close(fig), print("wrote", name))

# ---- Fig 1: the two puppies, a real training-style clip vs a clip generated with the 3,000-step LoRA --------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 5.4))
for i, (p, name) in enumerate([("pupA", "pupA"), ("pupB", "pupB")]):
    for j, (kind, lab) in enumerate([("real", "rendered (ground truth)"), ("lora", "generated, LoRA at 3,000 steps")]):
        a = ax[i, j]; a.imshow(mpimg.imread(os.path.join(ROOT, "code", "figures", "frames", f"{p}_{kind}.png"))); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(f"{name}: {lab}", fontsize=9, color=INK, loc="left")
        for s in a.spines.values(): s.set_visible(False)
fig.suptitle("Two procedural puppies with known details", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "fig1_puppies.png")

# ---- Fig 2: a real LoRA vs the noise LoRA (per-layer update size; singular-value spectrum) ------------------------------
real = json.load(open(os.path.join(D, "measurements", "lora_stats_real.json")))["pupA_r16_s3000"]
noise = json.load(open(os.path.join(D, "measurements", "lora_stats_noise.json")))
nkey = [k for k in noise if "global" in k][0]; noise = noise[nkey]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
ax[0].plot([r["normBA"] for r in real["per_layer"]], color=C_A, lw=1.1, label="pupA, 3,000 steps (trained)")
ax[0].plot([r["normBA"] for r in noise["per_layer"]], color=C_N, lw=1.1, label="noise LoRA (never trained)")
ax[0].set_xlabel("LoRA layer (30 blocks x self/cross-attention x q, k, v, out)"); ax[0].set_ylabel("size of the update  ||B·A||")
ax[0].legend(frameon=False, fontsize=9); ax[0].set_title("Same total size (8.56), very different shape", loc="left", fontsize=10)
x = np.arange(1, 17)
ax[1].plot(x, real["summary"]["mean_normalised_spectrum"], "o-", color=C_A, ms=3, lw=1.2, label="trained")
ax[1].plot(x, noise["summary"]["mean_normalised_spectrum"], "o-", color=C_N, ms=3, lw=1.2, label="noise")
ax[1].set_xlabel("singular direction (rank 16)"); ax[1].set_ylabel("singular value / norm of update\n(mean over 240 layers)"); ax[1].set_xticks([1, 4, 8, 12, 16])
ax[1].set_title("One dominant direction vs flat", loc="left", fontsize=10); ax[1].legend(frameon=False, fontsize=9)
save(fig, "fig2_noise_vs_real.png")

# ---- Fig 3: which details each LoRA learned (detector, share of frames; data/truth_cards.md card G) ---------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
sA = [1000, 1500, 3000, 4000, 5000]
# base model, no LoRA, same captions and seeds (truth cards, "Base-model prior"): (pupA captions, pupB captions)
BASE = {"cheek spot": (.15, .11), "forehead badge with mark": (.01, .00), "iris colour correct (among irises found)": (.06, .04)}
series = [("cheek spot", ax[0], [(C_A, "pupA white spot", sA, [.31, .22, .52, .63, .67], .47), (C_B, "pupB cream spot", [1500, 3000, 5000], [.05, .13, .05], .39)]),
          ("forehead badge with mark", ax[1], [(C_A, "pupA (star)", sA, [.25, .19, .62, .84, .80], .66), (C_B, "pupB (diamond)", [1500, 3000, 5000], [.14, .74, .93], .82)]),
          ("iris colour correct (among irises found)", ax[2], [(C_A, "pupA blue", sA, [.80, .92, 1.00, .99, 1.00], 1.0), (C_B, "pupB green", [1500, 3000, 5000], [.98, .97, .99], 1.0)])]
for title, a, ss in series:
    for k, (c, lab, xs, ys, real_) in enumerate(ss):
        a.plot(xs, ys, "o-", color=c, lw=2, ms=5, label=lab); a.axhline(real_, color=c, lw=0.8, ls=":")
        a.plot([0, 5200], [BASE[title][k]] * 2, color=c, lw=1.2, ls=(0, (6, 3)), alpha=0.8)
    a.set_title(title, loc="left", fontsize=10); a.set_xlabel("training steps"); a.set_ylim(0, 1.05); a.legend(frameon=False, fontsize=8, loc="upper left" if "spot" in title else ("center right" if "iris" in title else "lower right"))
for a in ax: a.set_xlim(0, 5300)
ax[0].set_ylabel("share of frames"); fig.text(0.01, -0.07, "Dotted lines: the same detector on the real rendered clips. Dashed lines at step 0: the base model with no LoRA (same captions and seeds).\nA detail counts as learned only where the LoRA's 95 % interval lies above the base model's.", fontsize=8, color=MUTED)
save(fig, "fig3_details_learned.png")

# ---- Fig 4: Astra vs the fixed non-LLM baseline, question by question (data/results/*.md) ------------------------------
rows = [  # (question, truth, round 1 = v1 prompt, round 2+ = forced choice, baseline)
    ("Exp 1  noise LoRA: learned?", "no", ("2/2", OK), ("3/3", OK), ("right", OK)),
    ("Exp 2  pupA 3,000: learned?", "yes", ("1/1", OK), ("3/3", OK), ("right", OK)),
    ("Exp 3  1,500 vs 3,000: which longer?", "3,000", ("abstain", ABST), ("3/3", OK), ("right", OK)),
    ("Exp 5  3,000 vs 5,000: which longer?", "5,000", ("abstain", ABST), ("3/3", OK), ("right", OK)),
    ("Exp 6  1,000 vs 5,000: which longer?", "5,000", ("abstain", ABST), ("3/3", OK), ("right", OK)),
    ("Exp 6  ... by what factor?", "5x", ("abstain", ABST), ("0/3", BAD), ("no rule", NA)),
    ("Exp 3/5/6  same run?", "yes", ("abstain", ABST), ("9/9", OK), ("right", OK)),
    ("Exp 4  pupA vs pupB (3,000 each): longer?", "same", ("abstain", ABST), ("3/3", OK), ("wrong", BAD)),
    ("Exp 4/7  same run?", "no", ("abstain (4)", ABST), ("11/11", OK), ("right", OK)),
    ("Exp 7a  pupA 3,000 vs pupB 5,000: longer?", "pupB", ("-", NA), ("4/4", OK), ("right", OK)),
    ("Exp 7b  pupA 5,000 vs pupB 3,000: longer?", "pupA", ("-", NA), ("0/4 ('same')", BAD), ("wrong ('same')", BAD)),
    ("Content  which details learned?", "spot A not B, ...", ("-", NA), ("none named", BAD), ("none found", BAD)),
]
fig, ax = plt.subplots(figsize=(11, 5.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(len(rows) + 1.2, -0.2)
cols = [(0.0, "question"), (4.55, "truth"), (5.95, "Astra\nround 1"), (7.35, "Astra\nforced choice"), (8.75, "non-LLM\nbaseline")]
for x, h in cols: ax.text(x + (0.62 if x > 5 else 0), 0.25, h, ha="center" if x > 5 else "left", va="center", fontsize=9, color=MUTED, weight="bold")
for i, (q, t, r1, r2, b) in enumerate(rows):
    y = i + 1.15; ax.text(0, y, q, va="center", fontsize=9, color=INK); ax.text(4.55, y, t, va="center", fontsize=9, color=INK)
    for x, (txt, c) in zip([5.95, 7.35, 8.75], [r1, r2, b]):
        ax.add_patch(plt.Rectangle((x, y - 0.38), 1.25, 0.76, color=c, alpha=0.9 if c != NA else 1, lw=0))
        ax.text(x + 0.62, y, txt, ha="center", va="center", fontsize=8.5, color="white" if c != NA else MUTED, weight="bold")
ax.text(0, len(rows) + 1.0, "Round 1: prompt without a forced choice. Forced choice: 'If unsure, give your best guess'. Counts are valid, complete runs.", fontsize=8, color=MUTED)
save(fig, "fig4_astra_vs_baseline.png")

# ---- Fig 5: nearest-word lookup: rank of answer words among 10,000 (data/measurements/baseline_direction_all.json) -------
r = json.load(open(os.path.join(D, "measurements", "baseline_direction_all.json")))
names = [("noise", "noise", C_N), ("pupA1000", "pupA 1,000", C_A), ("pupA3000", "pupA 3,000", C_A), ("pupA5000", "pupA 5,000", C_A), ("pupB3000", "pupB 3,000", C_B), ("pupB5000", "pupB 5,000", C_B)]
words = ["puppy", "dog", "white", "cream", "orange", "grey", "blue", "green", "star", "diamond", "spot", "cheek", "badge", "eyes"]
fig, ax = plt.subplots(figsize=(11, 3.9))
for j, (k, lab, c) in enumerate(names):
    xs = np.arange(len(words)) + (j - 2.5) * 0.12
    ax.scatter(xs, [r[k]["ranks"][w] for w in words], s=22, color=c, alpha=0.95 if "3000" in k or k == "noise" else 0.45, label=lab, zorder=3,
               marker="s" if k == "noise" else "o")
ax.set_yscale("log"); ax.set_ylim(12000, 0.7); ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"]); ax.minorticks_off(); ax.set_xticks(range(len(words))); ax.set_xticklabels(words)
ax.set_ylabel("rank among 10,000 words\n(1 = closest to the LoRA's main direction)"); ax.axhline(100, color=MUTED, lw=0.7, ls=":")
ax.text(len(words) - 0.5, 85, "top 1 %", fontsize=8, color=MUTED, ha="right"); ax.legend(frameon=False, fontsize=8, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.32))
ax.set_title("Every trained LoRA points at 'puppy'; no detail word comes close", loc="left", fontsize=10)
save(fig, "fig5_word_ranks.png")

# ---- Fig 6: the crossed control (Exp 4 vs Exp 7): size of the update vs Astra's 'which trained longer' -----------------
pairs = [("Exp 4\npupA 3,000 | pupB 3,000", 8.56, 9.22, "same", "same 3/3", "✓"), ("Exp 7a\npupA 3,000 | pupB 5,000", 8.56, 10.41, "pupB", "pupB 4/4", "✓"),
         ("Exp 7b\npupA 5,000 | pupB 3,000", 9.58, 9.22, "pupA", "'same' 4/4", "✗")]
fig, ax = plt.subplots(figsize=(9.5, 3.4)); w = 0.36
for i, (lab, a, b, truth, said, c) in enumerate(pairs):
    ax.bar(i - w / 2, a, w, color=C_A, edgecolor="white", linewidth=2); ax.bar(i + w / 2, b, w, color=C_B, edgecolor="white", linewidth=2)
    ax.text(i, max(a, b) + 0.35, f"{c}  truth: {truth}   Astra: {said}", ha="center", fontsize=9, color=INK, weight="bold")
ax.set_xticks(range(len(pairs))); ax.set_xticklabels([p[0] for p in pairs], fontsize=9); ax.set_ylim(0, 12.6); ax.set_ylabel("total update size  ||B·A||")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_A, label="pupA"), Patch(color=C_B, label="pupB")], frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13))
ax.set_title("Astra calls similar sizes 'same training', right in Exp 4, wrong in Exp 7b", loc="left", fontsize=10, pad=24)
save(fig, "fig6_crossed_control.png")

# ---- Fig 7: the "A clock": how far A moved from the shared start vs the update size (exp2_7 a_clock.py output) ---------
# (adapter, steps, A clock M = sum||A||^2 - 1280, size ||BA||)  from data/results/RESULTS_summary.md, "The A clock check"
AC = [("pupA", 1000, 113.7, 5.94), ("pupA", 1500, 151.9, 7.29), ("pupA", 3000, 192.8, 8.56), ("pupA", 5000, 228.0, 9.57), ("pupB", 3000, 206.2, 9.22), ("pupB", 5000, 246.4, 10.41)]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for pup, c in [("pupA", C_A), ("pupB", C_B)]:
    pts = [p for p in AC if p[0] == pup]
    ax.plot([p[3] for p in pts], [p[2] for p in pts], "o-", color=c, lw=2, ms=7, label=pup, zorder=3)
    for _, st, m, sz in pts: ax.annotate(f"{st:,}", (sz, m), textcoords="offset points", xytext=(8, 2) if st == 1000 else (7, -12 if pup == "pupA" else 6), fontsize=8, color=INK)
ax.set_xlim(5.6, 10.8); ax.set_ylim(100, 258); ax.set_xlabel("size of the update  ||B·A||  (the size baseline)"); ax.set_ylabel("A clock: energy of A above its start")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Within a puppy both clocks rise with steps; across puppies pupB sits higher", loc="left", fontsize=10)
fig.text(0.01, -0.05, "Labels: training steps. pupA 5,000 vs pupB 3,000: the sizes are 4 % apart, the A clock 10 % (right). pupA 3,000 vs pupB 3,000: the A clock says pupB (wrong).", fontsize=8, color=MUTED)
save(fig, "fig7_a_clock.png")
