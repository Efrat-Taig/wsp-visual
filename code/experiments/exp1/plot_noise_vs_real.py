#!/usr/bin/env python3
"""Charts for the noise-LoRA review (PIL only): (1) ||B@A|| per layer (240 layers, block order) for the real LoRA and
each noise candidate; (2) mean normalised singular-value spectrum (s_i / ||s||, i = 1..16). Input: lora_stats.json."""
import json, sys
from PIL import Image, ImageDraw
d = json.load(open(sys.argv[1])); out = sys.argv[2]
COL = {"real_pupA_s3000": (20, 20, 20), "noise_shuffle": (214, 96, 40), "noise_layer": (40, 120, 200), "noise_global": (60, 160, 90)}
W, H, M = 1100, 760, 60
im = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(im)
def panel(y0, h, title, series, xmax, ymax, xlabel):
    dr.text((M, y0 - 22), title, fill="black")
    dr.line([(M, y0), (M, y0 + h), (W - 20, y0 + h)], fill=(150, 150, 150))
    for frac in (0.25, 0.5, 0.75, 1.0):
        y = y0 + h - frac * h; dr.line([(M, y), (W - 20, y)], fill=(235, 235, 235)); dr.text((8, y - 6), f"{frac * ymax:.2f}", fill=(120, 120, 120))
    dr.text((W // 2 - 60, y0 + h + 8), xlabel, fill=(90, 90, 90))
    for name, ys in series:
        pts = [(M + (i / (xmax - 1)) * (W - 20 - M), y0 + h - min(v / ymax, 1) * h) for i, v in enumerate(ys)]
        dr.line(pts, fill=COL[name], width=2)
names = list(d)
ba = [(n, [r["normBA"] for r in d[n]["per_layer"]]) for n in names]
panel(50, 300, "||B@A|| per layer (240 layers: block 0..29 x self/cross attention x q,k,v,out)", ba, 240, max(max(v) for _, v in ba), "layer (block order)")
sp = [(n, d[n]["summary"]["mean_normalised_spectrum"]) for n in names]
panel(430, 260, "mean normalised singular values of B@A (direction 1..16)", sp, 16, 1.0, "singular direction")
for i, n in enumerate(names):
    dr.rectangle([(M + i * 250, H - 30), (M + i * 250 + 14, H - 18)], fill=COL[n]); dr.text((M + i * 250 + 20, H - 31), n, fill="black")
im.save(out); print("saved", out)
