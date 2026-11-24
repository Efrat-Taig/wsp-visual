"""Grid for the camera-angle test: one image per test caption; rows = angle phrase, columns = real clip + seeds (frame 40 of 81)."""
import argparse, json, os, subprocess, tempfile
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser(); ap.add_argument("--gen", required=True); ap.add_argument("--real-test", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
W, H, LW = 208, 120, 110
def frame(mp4):
    t = tempfile.mkdtemp(); p = os.path.join(t, "f.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"select=eq(n\\,40),scale={W}:{H}", "-frames:v", "1", p])
    return Image.open(p).convert("RGB") if os.path.exists(p) else Image.new("RGB", (W, H), (200, 200, 200))
index = json.load(open(os.path.join(a.gen, "angle_index.json"))); os.makedirs(a.out, exist_ok=True)
angles = list(dict.fromkeys(r["angle"] for r in index)); seeds = sorted({r["seed"] for r in index})
for tid in sorted({r["test_id"] for r in index}):
    img = Image.new("RGB", (LW + W * (1 + len(seeds)), 18 + H * len(angles)), "white"); d = ImageDraw.Draw(img)
    d.text((4, 3), f"{tid}: training caption + angle phrase (rows).  columns: real clip | seeds {seeds}", fill="black")
    real = frame(os.path.join(a.real_test, tid, "video.mp4"))
    for i, ang in enumerate(angles):
        y = 18 + i * H; d.text((4, y + H // 2), ang, fill="black"); img.paste(real, (LW, y))
        for j, sd in enumerate(seeds):
            p = os.path.join(a.gen, ang, f"seed{sd}", f"{tid}.mp4")
            if os.path.exists(p): img.paste(frame(p), (LW + W * (j + 1), y))
    img.save(os.path.join(a.out, f"angle_grid_{tid}.png"))
print("grids:", sorted(os.listdir(a.out)))
