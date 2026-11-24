"""Checkpoint-selection grids for pupA: for each of 4 captions (2 training, 2 test) one image: rows = checkpoints (5% ... 100%), columns = the real clip + 4 seeds (frame 40 of 81).
Usage: python analysis/ckpt_grid.py --gen ~/pilot2/pupA_uniform/generated --out ~/pilot2/ckpt_select --real-train <dir with train_XXX/video.mp4> --real-test <dir with test_XXX/video.mp4>"""
import argparse, glob, json, os, subprocess, tempfile
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--real-train", required=True); ap.add_argument("--real-test", required=True); ap.add_argument("--frame", type=int, default=40); ap.add_argument("--total", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
W, H, LW = 208, 120, 120
def frame(mp4):
    t = tempfile.mkdtemp(); p = os.path.join(t, "f.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"select=eq(n\\,{a.frame}),scale={W}:{H}", "-frames:v", "1", p])
    return Image.open(p).convert("RGB") if os.path.exists(p) else Image.new("RGB", (W, H), (200, 200, 200))
index = [r for r in json.load(open(os.path.join(a.gen, "generated_index.json"))) if r["checkpoint"].startswith("ckpt_")]
for tid in sorted({r["test_id"] for r in index}):
    cap = [r for r in index if r["test_id"] == tid][0]["caption"]
    steps = sorted({r["checkpoint"] for r in index if r["test_id"] == tid})
    real = os.path.join(a.real_train if tid.startswith("train") else a.real_test, tid, "video.mp4")
    img = Image.new("RGB", (LW + W * 5, 18 + H * len(steps)), "white"); d = ImageDraw.Draw(img)
    d.text((4, 3), f"{tid}: {cap}    columns: real clip | seeds 0-3", fill="black")
    for i, ck in enumerate(steps):
        y = 18 + i * H; pct = 100 * int(ck.split("_")[1]) / a.total
        d.text((4, y + H // 2), f"{ck.split('_')[1].lstrip('0')} ({pct:.0f}%)", fill="black")
        img.paste(frame(real), (LW, y))
        for sd in range(4):
            p = os.path.join(a.gen, ck, f"seed{sd}", f"{tid}.mp4")
            if os.path.exists(p): img.paste(frame(p), (LW + W * (sd + 1), y))
    img.save(os.path.join(a.out, f"ckpt_grid_{tid}.png"))
print("grids:", sorted(os.listdir(a.out)))
