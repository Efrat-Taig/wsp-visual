"""Dataset checks. Usage: blender -b -P check_dataset.py -- [--out DIR] [--manifest FILE]
Verifies every manifest clip: files exist, mask colors only from the legend, parts attached in every frame (3D gap),
captions match the manifest, and the train/test split has no shared combination. Exits non-zero on any failure."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import deps_path  # noqa: F401
import numpy as np
from PIL import Image

GAP_TOL = 0.01


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "out_dataset"))
    ap.add_argument("--manifest", default=os.path.join(ROOT, "dataset_manifest", "manifest.json"))
    a = ap.parse_args(argv)
    man = json.load(open(a.manifest))
    fails, ok = [], 0
    combos = {"train": set(), "test": set()}
    for r in man["clips"]:
        d = os.path.join(a.out, r["character"], r["split"], r["id"])
        tag = f"{r['character']}/{r['split']}/{r['id']}"
        combos[r["split"]].add((tuple(r["motions"]), r["framing"], r["azimuth_deg"]))
        need = ["video.mp4", "mask.mp4", "meta.json", "caption.txt", "mask_legend.json"]
        miss = [f for f in need if not os.path.exists(os.path.join(d, f))]
        if miss:
            fails.append(f"{tag}: missing {miss}")
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        legend = json.load(open(os.path.join(d, "mask_legend.json")))
        allowed = {int(h[1:], 16) for h in legend}
        stray = 0
        for f in range(1, meta["frames"] + 1):
            m = np.asarray(Image.open(os.path.join(d, "mask_frames", f"frame_{f:04d}.png")).convert("RGB"))
            packed = (m[..., 0].astype(np.uint32) << 16) | (m[..., 1].astype(np.uint32) << 8) | m[..., 2]
            stray += len(set(np.unique(packed).tolist()) - allowed)
        worst = max(max(v) for v in meta["attach_gaps"].values())
        cap = open(os.path.join(d, "caption.txt")).read().strip()
        problems = []
        if stray:
            problems.append(f"{stray} stray mask colors")
        if worst > GAP_TOL:
            problems.append(f"part gap {worst * 1000:.1f} mm")
        if cap != r["caption"]:
            problems.append("caption differs from manifest")
        if meta["frames"] < 2:
            problems.append("too few frames")
        if problems:
            fails.append(f"{tag}: " + "; ".join(problems))
        else:
            ok += 1
    overlap = combos["train"] & combos["test"]
    print(f"clips ok: {ok}/{len(man['clips'])}")
    print(f"train combos: {len(combos['train'])}  test combos: {len(combos['test'])}  shared: {len(overlap)}")
    for f in fails:
        print("FAIL", f)
    if overlap:
        print("FAIL train/test share combinations")
    sys.exit(1 if fails or overlap else 0)


main()
