#!/usr/bin/env python3
"""Figure 10: Part 2, Astra next to its pre-registered baseline on each task (and the post-hoc subspace score where it
exists). Every number is copied from data/results/<task>_results.md, named next to it.
Usage (from the repo root): python code/figures/make_part2_figure.py   (matplotlib)"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
C_ASTRA, C_BASE, C_POST = "#2463c9", "#8a8f96", "#2463c9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

# (task, what is scored, Astra (k, n), baseline (k, n), post-hoc subspace (k, n) or None, note)
ROWS = [
    ("Damage diagnosis", "detection, place and kind all right", (8, 8), (2, 4), None, "synthetic damage"),       # damage_and_scaled_results.md
    ("Scaled adapter", "'which trained longer?' = same", (2, 2), (0, 1), None, "B doubled, A identical"),      # damage_and_scaled_results.md
    ("Trigger word", "the right invented word, or none", (6, 6), (2, 3), (3, 3), "subspace: post-hoc"),        # trigger_word_results.md
    ("Public style LoRA", "model-card items named (of 4)", (4, 8), (1, 4), (2, 4), "subspace: post-hoc"),      # public_lora_results.md
    ("Forensics", "the right failure category", (6, 10), (3, 5), None, "real failed runs"),                   # forensics_results.md
    ("Merge", "merge detected", (0, 2), (0, 1), None, "singles right in both"),                               # merge_results.md
]

fig, ax = plt.subplots(figsize=(9.2, 4.6))
h = 0.26
for i, (task, what, a, b, p, note) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    bars = [(a, C_ASTRA, None, "Astra"), (b, C_BASE, None, "baseline")] + ([(p, "white", "////", "subspace")] if p else [])
    for j, (kn, col, hatch, lab) in enumerate(bars):
        yy = y + h * (1 - j) - (0 if p else -h / 2) * 0
        v = kn[0] / kn[1]
        ax.barh(yy, max(v, 0.004), h * 0.86, color=col, hatch=hatch, edgecolor=C_POST if hatch else "white", linewidth=1.2 if hatch else 0)
        ax.text(max(v, 0) + 0.015, yy, f"{kn[0]}/{kn[1]}", va="center", fontsize=8.5, color=INK)
    ax.text(-0.02, y + h / 2 if p else y + h / 2, task, ha="right", va="center", fontsize=10, color=INK, weight="bold")
    ax.text(-0.02, y + h / 2 - 0.30, what, ha="right", va="center", fontsize=8, color=MUTED)
    ax.text(1.17, y + h / 2, note, ha="left", va="center", fontsize=8, color=MUTED)
ax.set_xlim(0, 1.15); ax.set_ylim(-0.6, len(ROWS) - 0.1); ax.set_yticks([])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25 %", "50 %", "75 %", "100 %"])
ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
ax.legend(handles=[Patch(color=C_ASTRA, label="Astra (2 runs per adapter)"), Patch(color=C_BASE, label="pre-registered baseline"),
                   Patch(facecolor="white", edgecolor=C_POST, hatch="////", label="Astra's subspace method as a script (post-hoc)")],
          frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.45, -0.22))
fig.suptitle("Part 2: Astra next to its baseline on each task (share right)", x=0.01, ha="left", fontsize=12, color=INK)
fig.text(0.01, -0.12, "Layer map not shown: its predictions are locked for a GPU test that has not run. Public LoRA: Astra named anime and flat in both runs (4 of 8 items).",
         fontsize=8, color=MUTED)
out = os.path.join(ROOT, "figures", "fig_part2_summary.png"); fig.savefig(out); print("wrote", out)
