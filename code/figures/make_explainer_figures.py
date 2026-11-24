#!/usr/bin/env python3
"""Explainer figures for "Why you can see the shapes in a tiny network, and why you can't in a video model".

  fig_tiny_mlp.png   (a) the original's Experiment-2 MLP, 160 -> 64 -> 64 -> 144, last layer writing to the pixels;
                     (b) real rows of W3 from the original authors' published triangle network (id 246a5b58), each
                     reshaped to 12x12.
  fig_wan_pipeline.png  the Wan2.1-T2V-1.3B pipeline, with where a LoRA sits.

Panel (b) needs the original network, which is NOT included here: download networks/246a5b58.npz from
https://github.com/RikiyaT/lm_understand-logs (Experiment 2; CC BY 4.0, Takehi, Teoh, Zhang, Khattab 2026) and pass its
path with --triangle. Numbers in the pipeline figure: transformer config (patch 1x2x2, 12 heads x 128 = 1,536, 30
blocks), and a measured VAE latent of (16, 21, 60, 104) for 81 frames at 832x480 (32,760 tokens = 21 x 30 x 52).
Usage: python code/figures/make_explainer_figures.py --triangle path/to/246a5b58.npz   (numpy, matplotlib)
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); F = os.path.join(ROOT, "figures")
INK, MUTED, RULE, PANEL = "#1f2328", "#6e7781", "#d0d7de", "#f6f8fa"
C_A, C_B, ACC = "#c4661a", "#2463c9", "#a3342f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})
ap = argparse.ArgumentParser(); ap.add_argument("--triangle", required=True); a = ap.parse_args()

def box(ax, x, y, w, h, text, fc=PANEL, ec=RULE, lw=1.2, fs=9, weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, linespacing=1.35)
def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.4, label=None, ly=0.12, lc=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=lw))
    if label: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + ly, label, ha="center", va="bottom", fontsize=8.5, color=lc or color)

# ---- Figure: the tiny MLP and its W3 rows ------------------------------------------------------------------------------
z = np.load(a.triangle); W3 = z["W3"]; assert W3.shape == (64, 144)
rows = np.argsort(-np.linalg.norm(W3, axis=1))[:16]
fig = plt.figure(figsize=(11, 4.4)); gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.08)
ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
fig.text(0.125, 0.95, "(a) The original's Experiment 2 network (23,824 weights)", fontsize=10, color=INK, weight="bold")
box(ax, 0.0, 1.5, 2.3, 1.8, "input\n160 numbers\n\n144 noisy pixels\n+ 16 for the step", fs=8.3)
box(ax, 3.0, 1.85, 1.2, 1.1, "64\nReLU", fs=9)
box(ax, 5.0, 1.85, 1.2, 1.1, "64\nReLU", fs=9)
box(ax, 7.4, 1.35, 2.3, 2.1, "output\n144 numbers\n= the pixels of\na 12 x 12 image", fs=8.5, ec=ACC, lw=1.8)
arrow(ax, 2.35, 2.4, 2.95, 2.4, label="W1"); arrow(ax, 4.25, 2.4, 4.95, 2.4, label="W2")
arrow(ax, 6.25, 2.4, 7.35, 2.4, color=ACC, lw=2.4, label="W3", lc=ACC)
ax.text(5.0, 0.55, "W3 writes straight to the pixels: each of its 64 rows is a 12 x 12 picture,\nand the output image is a weighted sum of these 64 pictures (plus a bias).",
        ha="center", va="center", fontsize=8.8, color=INK)
cmap = LinearSegmentedColormap.from_list("div", [C_B, "#f2f2f2", C_A])
sub = gs[1].subgridspec(4, 4, wspace=0.08, hspace=0.08); lim = np.abs(W3[rows]).max()
for k, r in enumerate(rows):
    axk = fig.add_subplot(sub[k // 4, k % 4]); axk.imshow(W3[r].reshape(12, 12), cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest")
    axk.set_xticks([]); axk.set_yticks([])
    for s in axk.spines.values(): s.set_color(RULE)
fig.text(0.585, 0.95, "(b) 16 real rows of W3, triangle network, each as 12 x 12", fontsize=10, color=INK, weight="bold")
fig.text(0.585, 0.02, "orange = adds brightness, blue = removes it. Data: Takehi et al. 2026, lm_understand-logs (CC BY 4.0).", fontsize=7.5, color=MUTED)
fig.savefig(os.path.join(F, "fig_tiny_mlp.png")); plt.close(fig); print("wrote fig_tiny_mlp.png")

# ---- Figure: the Wan2.1 pipeline ----------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.5, 5.6)); ax.set_xlim(0, 23); ax.set_ylim(0, 11.2); ax.axis("off")
# top row: encode
box(ax, 0.0, 8.6, 3.4, 1.9, "video\n81 frames\n832 x 480 pixels", fs=8.5)
box(ax, 4.4, 8.6, 4.3, 1.9, "VAE encoder\neach 8 x 8 pixels x 4 frames\n-> 16 numbers", fs=8.5)
box(ax, 9.7, 8.6, 3.9, 1.9, "latent video\n21 x 60 x 104 positions\n16 numbers each", fs=8.5)
box(ax, 14.6, 8.6, 4.4, 1.9, "patchify 2 x 2\n-> 32,760 tokens\neach a vector of 1,536", fs=8.5, weight="bold")
arrow(ax, 3.45, 9.55, 4.35, 9.55); arrow(ax, 8.75, 9.55, 9.65, 9.55); arrow(ax, 13.65, 9.55, 14.55, 9.55)
# text branch
box(ax, 19.4, 8.6, 3.6, 1.9, "text prompt\n-> text encoder\n-> 512 tokens\n-> width 1,536", fs=8.2)
# transformer
ax.add_patch(FancyBboxPatch((0.0, 3.0), 19.0, 4.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fbfbfc", ec=RULE, lw=1.2))
ax.text(0.35, 7.1, "30 transformer blocks", fontsize=9.5, color=INK, weight="bold")
ax.text(5.15, 7.1, "the same weights act on every token, at every position and time", fontsize=8.8, color=MUTED)
box(ax, 0.6, 3.6, 5.6, 2.9, "self-attention\nvideo tokens <-> video tokens\n(position enters here, as a\nrotary encoding of token order)\n\n", fs=8.3)
box(ax, 6.8, 3.6, 5.6, 2.9, "cross-attention\nvideo tokens -> text tokens\n\n\n", fs=8.3)
box(ax, 13.0, 3.6, 5.4, 2.9, "feed-forward\n1,536 -> 8,960 -> 1,536\nper token", fs=8.3)
for x0 in (0.6, 6.8):
    ax.add_patch(FancyBboxPatch((x0 + 0.25, 3.75), 5.1, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#fff3ea", ec=C_A, lw=1.4))
    ax.text(x0 + 2.8, 4.06, "+ LoRA: B·A on q, k, v, out (rank 16)", ha="center", va="center", fontsize=7.8, color=INK)
arrow(ax, 16.8, 8.55, 9.5, 7.65); arrow(ax, 21.2, 8.55, 12.45, 5.6, color=MUTED)
# bottom row: decode
box(ax, 14.6, 0.3, 4.4, 1.9, "un-patchify\n-> latent video", fs=8.5)
box(ax, 9.7, 0.3, 3.9, 1.9, "VAE decoder", fs=8.5)
box(ax, 4.4, 0.3, 4.3, 1.9, "video\n81 frames\n832 x 480 pixels", fs=8.5)
arrow(ax, 16.8, 2.95, 16.8, 2.25); arrow(ax, 14.55, 1.25, 13.65, 1.25); arrow(ax, 9.65, 1.25, 8.75, 1.25)
ax.add_patch(FancyBboxPatch((19.4, 3.0), 3.6, 4.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fff3ea", ec=C_A, lw=1.6))
ax.text(21.2, 5.3, "A LoRA column\nis a direction in\na 1,536-number\nspace, shared by\nall 32,760 tokens:\n\nnot a picture", ha="center", va="center", fontsize=9, color=INK, weight="bold", linespacing=1.4)
ax.text(0.0, -0.35, "Numbers: transformer config (patch 1 x 2 x 2, 12 heads x 128, 30 blocks); VAE latent measured on our clips: (16, 21, 60, 104). 21 x 30 x 52 = 32,760 tokens.",
        fontsize=7.5, color=MUTED)
fig.savefig(os.path.join(F, "fig_wan_pipeline.png")); plt.close(fig); print("wrote fig_wan_pipeline.png")
