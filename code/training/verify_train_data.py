"""Check a finetrainers training folder before training: clip count, captions identical to the manifest, trigger word, train split only.
Usage: python training/verify_train_data.py <folder> <manifest.jsonl> <trigger> [--expect 40]"""
import json
import os
import sys

folder, manifest, trigger = sys.argv[1:4]
expect = int(sys.argv[sys.argv.index("--expect") + 1]) if "--expect" in sys.argv else 40
rows = [json.loads(l) for l in open(manifest)]
if "--old-trigger" in sys.argv:   # manifest still has the old trigger word; compare after swapping it
    old = sys.argv[sys.argv.index("--old-trigger") + 1]
    for r in rows:
        assert r["text"].startswith(old + ","), r["text"]
        r["text"] = trigger + r["text"][len(old):]
vids = open(os.path.join(folder, "videos.txt")).read().split("\n")[:-1]
caps = open(os.path.join(folder, "prompt.txt")).read().split("\n")[:-1]
errs = []
if not (len(vids) == len(caps) == expect == len(rows)):
    errs.append(f"count: videos {len(vids)}, captions {len(caps)}, manifest {len(rows)}, expected {expect}")
for v, c, r in zip(vids, caps, rows):
    if not os.path.exists(os.path.join(folder, v)):
        errs.append(f"missing {v}")
    if c != r["text"]:
        errs.append(f"caption differs for {v}: {c!r} vs {r['text']!r}")
    if not c.startswith(trigger + ","):
        errs.append(f"caption without trigger word {trigger}: {c!r}")
    if not r["file_name"].startswith("train/"):
        errs.append(f"not a train clip: {r['file_name']}")
    if "test" in v:
        errs.append(f"test clip in training folder: {v}")
print(f"{folder}: {len(vids)} clips, {len(set(caps))} distinct captions, trigger '{trigger}'" + (" OK" if not errs else " FAILED"))
for e in errs[:20]:
    print("  ", e)
sys.exit(1 if errs else 0)
