"""Gate grid: rows = real training clip + the gate seeds, columns = 6 frames across the clip. Usage: gate_grid.py --real clip.mp4 --gen seed0.mp4 seed1.mp4 ... --out grid.png"""
import argparse, glob, os, subprocess, tempfile
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser(); ap.add_argument("--real", required=True); ap.add_argument("--gen", nargs="+", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); W, H, LW, N = 260, 150, 90, 6
def strip(mp4):
    t = tempfile.mkdtemp(); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"scale={W}:{H}", os.path.join(t, "f_%03d.png")])
    fr = sorted(glob.glob(os.path.join(t, "f_*.png"))); idx = [round(i * (len(fr) - 1) / (N - 1)) for i in range(N)]
    return [Image.open(fr[i]).convert("RGB") for i in idx]
rows = [("real clip", a.real)] + [(f"seed {i}", g) for i, g in enumerate(a.gen)]
img = Image.new("RGB", (LW + W * N, H * len(rows)), "white"); d = ImageDraw.Draw(img)
for r, (lab, p) in enumerate(rows):
    d.text((4, r * H + H // 2), lab, fill="black")
    for c, fr in enumerate(strip(p)): img.paste(fr, (LW + c * W, r * H))
img.save(a.out)
