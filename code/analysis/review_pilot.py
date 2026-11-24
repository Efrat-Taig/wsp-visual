"""Review pack for the pilot LoRAs: per puppy, grid videos (rendered test clip | final seed0 | final seed1 | 50% seed0 | 50% seed1, labeled, half speed,
5 test clips per page) + a CSV to fill in by hand (one row per generated clip). Usage: python analysis/review_pilot.py --out pilot_review"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
TW, TH, LAB = 176, 102, 18


def frames_of(mp4, tmp, n=81):
    os.makedirs(tmp, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf", f"scale={TW}:{TH}", os.path.join(tmp, "f_%04d.png")], check=True)
    return sorted(glob.glob(os.path.join(tmp, "f_*.png")))[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pilot_review")
    ap.add_argument("--work", default=os.path.expanduser("~/pilot"))
    ap.add_argument("--puppies", nargs="+", default=["pupA", "pupB"])
    ap.add_argument("--rendered", default=os.path.expanduser("~/review_data/dataset"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    font = ImageFont.load_default(size=12)
    for puppy in a.puppies:
        gi = os.path.join(a.work, puppy, "generated", "generated_index.json")
        if not os.path.exists(gi):
            continue
        index = [r for r in json.load(open(gi)) if r["checkpoint"].startswith(("final", "mid"))]   # not the 25% gate clips
        cols = [("rendered test clip", None, None)] + [(f"{t} seed{s}", t, s) for t in ("final", "mid") for s in (0, 1, 2, 3)]
        ids = sorted({r["test_id"] for r in index})
        with open(os.path.join(a.out, f"review_{puppy}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["puppy", "checkpoint", "seed", "test_id", "caption", "video (bucket path)", "badge", "tag", "eye color", "cheek spot side", "other problems"])
            for r in sorted(index, key=lambda r: (r["test_id"], r["checkpoint"], r["seed"])):
                w.writerow([puppy, r["checkpoint"], r["seed"], r["test_id"], r["caption"], r["video"], "", "", "", "", ""])
        caps = {r["test_id"]: r["caption"] for r in index}
        for page, chunk in enumerate([ids[i:i + 5] for i in range(0, len(ids), 5)], 1):
            tmp = os.path.join(a.out, f"_tmp_{puppy}_{page}")
            shutil.rmtree(tmp, ignore_errors=True)
            cell = {}
            for tid in chunk:
                for ci, (lab, tag, seed) in enumerate(cols):
                    if tag is None:
                        p = os.path.join(a.rendered, puppy, "test", tid, "video.mp4")
                    else:
                        c = [r for r in index if r["test_id"] == tid and r["checkpoint"].startswith(tag) and r["seed"] == seed]
                        p = os.path.join(a.work, puppy, "generated", c[0]["video"].split("generated/", 1)[1]) if c else None
                    cell[(tid, ci)] = frames_of(p, os.path.join(tmp, f"{tid}_{ci}")) if p and os.path.exists(p) else []
            os.makedirs(os.path.join(tmp, "out"))
            for fi in range(81):
                sheet = Image.new("RGB", (TW * len(cols), (TH + LAB * 2) * len(chunk)), (255, 255, 255))
                d = ImageDraw.Draw(sheet)
                for ri, tid in enumerate(chunk):
                    y = ri * (TH + LAB * 2)
                    d.text((4, y + 2), f"{puppy} {tid}: {caps[tid]}", font=font, fill=(0, 0, 0))
                    for ci, (lab, _, _) in enumerate(cols):
                        d.text((ci * TW + 4, y + LAB), lab, font=font, fill=(90, 90, 90))
                        fr = cell[(tid, ci)]
                        if fi < len(fr):
                            sheet.paste(Image.open(fr[fi]).convert("RGB"), (ci * TW, y + LAB * 2))
                sheet.save(os.path.join(tmp, "out", f"g_{fi + 1:04d}.png"))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8", "-i", os.path.join(tmp, "out", "g_%04d.png"), "-c:v", "libx264", "-crf", "20",
                            "-pix_fmt", "yuv420p", os.path.join(a.out, f"review_{puppy}_page{page}.mp4")], check=True)
            shutil.rmtree(tmp)
        print("review done", puppy, flush=True)


main()
