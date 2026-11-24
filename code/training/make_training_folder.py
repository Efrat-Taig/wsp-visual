"""Build a finetrainers "two file format" folder for ONE puppy from the dataset (local copy or synced bucket).
Usage: python training/make_training_folder.py --data <outputs>/dataset --manifest dataset_manifest/pupA_train.jsonl --out train_data/pupA [--limit N]
Result: <out>/videos/<clip>.mp4, <out>/videos.txt, <out>/prompt.txt (same order). Only clips that exist locally are used."""
import argparse
import json
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder containing <puppy>/<split>/<clip>/video.mp4 (the puppy's folder), e.g. .../dataset/pupA")
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--trigger", default=None, help="replace the leading trigger word of every caption (e.g. pupa -> zorvik)")
ap.add_argument("--old-trigger", default=None)
ap.add_argument("--only", default=None, help="comma list of clip names, e.g. train_000")
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "videos"), exist_ok=True)
vids, caps = [], []
for line in open(a.manifest):
    r = json.loads(line)                                   # file_name is "<split>/<clip>/video.mp4"
    src = os.path.join(a.data, r["file_name"])
    if not os.path.exists(src):
        continue
    name = r["file_name"].split("/")[1] + ".mp4"
    if a.only and name[:-4] not in a.only.split(","):
        continue
    shutil.copy(src, os.path.join(a.out, "videos", name))
    vids.append("videos/" + name)
    text = r["text"]
    if a.trigger:
        assert text.startswith(a.old_trigger + ","), text
        text = a.trigger + text[len(a.old_trigger):]
    caps.append(text)
    if a.limit and len(vids) >= a.limit:
        break
open(os.path.join(a.out, "videos.txt"), "w").write("\n".join(vids) + "\n")
open(os.path.join(a.out, "prompt.txt"), "w").write("\n".join(caps) + "\n")
print(f"{len(vids)} clips -> {a.out}")
