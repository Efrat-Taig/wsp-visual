"""Grid: training clip (top row) vs generated clip at each checkpoint (one row each), 4 frames per clip.
Usage: python analysis/overfit_grid.py --train <train clip.mp4> --gen <dir with ckpt_XXXXXX/seed0/*.mp4> --out grid.png"""
import argparse, glob, os, subprocess, tempfile
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--gen", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
def strip(mp4, label, n=4, w=312, h=180):
    tmp = tempfile.mkdtemp()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"scale={w}:{h}", os.path.join(tmp, "f_%03d.png")], check=True)
    fr = sorted(glob.glob(os.path.join(tmp, "f_*.png")))
    idx = [round(i * (len(fr) - 1) / (n - 1)) for i in range(n)]
    im = Image.new("RGB", (w * n + 150, h), "white"); ImageDraw.Draw(im).text((5, h // 2), label, fill="black")
    for k, i in enumerate(idx): im.paste(Image.open(fr[i]), (150 + k * w, 0))
    return im
rows = [strip(a.train, "TRAINING CLIP")]
for d in sorted(glob.glob(os.path.join(a.gen, "ckpt_*"))):
    for f in sorted(glob.glob(os.path.join(d, "seed0", "*.mp4"))):
        rows.append(strip(f, "step " + os.path.basename(d).split("_")[1].lstrip("0")))
out = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
y = 0
for r in rows: out.paste(r, (0, y)); y += r.height
out.save(a.out); print("saved", a.out, len(rows) - 1, "checkpoints")
