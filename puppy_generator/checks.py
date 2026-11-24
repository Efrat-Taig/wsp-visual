"""Automatic checks + contact sheets. Usage: blender -b -P checks.py -- [--preview] [--out DIR]
Prints a short report; exits non-zero if any check fails."""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import deps_path  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw

BRAND = ["badge", "cheek_spot", "iris_L", "iris_R"]
EXTRA = ["collar", "tag_ring", "tag_face"]
FACE_PARTS = ["eye_L", "eye_R", "iris_L", "iris_R", "highlight_L", "highlight_R", "cheek_spot", "badge"]  # sit on the head
MOUTH_PARTS = ["mouth_line", "mouth_open"]                                                                # sit on the snout
CHIN_OCCLUDERS = ["head", "snout", "nose", "mouth_line", "mouth_open"]
GAP_TOL = 0.01        # 1 cm in scene units
TOUCH_PX = 2          # "touching" tolerance, in pixels
OUTLINE = {"badge": (255, 0, 255), "cheek_spot": (0, 220, 0), "iris_L": (0, 255, 255), "iris_R": (255, 255, 0)}
SHEET_FRAC = 0.35


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def packed(a):
    return (a[..., 0].astype(np.uint32) << 16) | (a[..., 1].astype(np.uint32) << 8) | a[..., 2].astype(np.uint32)


def part_mask(m, legend_rev, part):
    return packed(m) == packed(np.array([[hex_rgb(legend_rev[part])]], dtype=np.uint8))[0, 0]


def dilate(m, n=TOUCH_PX):
    for _ in range(n):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


def outline(mask, thick=2):
    er = mask & np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    o = mask & ~er
    for _ in range(thick - 1):
        o = o | np.roll(o, 1, 0) | np.roll(o, 1, 1)
    return o


def check_clip(d, results):
    meta = json.load(open(os.path.join(d, "meta.json")))
    legend = json.load(open(os.path.join(d, "mask_legend.json")))
    rev = {v: k for k, v in legend.items()}
    allowed = {int(packed(np.array([[hex_rgb(c)]], dtype=np.uint8))[0, 0]) for c in legend}
    tag = f"{meta['character']['name']}/{meta['clip']}"
    side = meta["character"]["cheek_spot"]
    n = meta["frames"]

    bad = 0
    front = []
    for f in range(1, n + 1):
        m = load(os.path.join(d, "mask_frames", f"frame_{f:04d}.png"))
        found = set(np.unique(packed(m)).tolist())
        bad += len(found - allowed)
        p = meta["poses"][f - 1]
        if all(abs(p[k]) < 5 for k in ("head_yaw", "head_pitch", "head_roll", "root_yaw", "body_pitch")):
            front.append((f, m))
    results.append((f"{tag}: mask colors only from legend ({n} frames)", bad == 0, f"{bad} stray colors"))

    results.append((f"{tag}: has front-facing frames", len(front) > 0, f"{len(front)} frames"))
    need = BRAND + (EXTRA if meta["camera"]["kind"] == "medium" else [])
    counts = {}
    for f, m in front:
        for part in BRAND + EXTRA:
            counts.setdefault(part, []).append(int(part_mask(m, rev, part).sum()))
    for part in BRAND + EXTRA:
        lo = min(counts[part]) if counts.get(part) else 0
        first = counts[part][0] if counts.get(part) else 0
        required = part in need
        results.append((f"{tag}: {part} pixels (front frames, first={first}, min={lo})", lo > 0 if required else True,
                        "required" if required else "info only (may be out of frame)"))

    # 3D attachment: every child part touches its support in every frame (gap in scene units; 0 = intersecting)
    gaps = meta["attach_gaps"]
    worst = max(((max(v), k) for k, v in gaps.items()))
    results.append((f"{tag}: all {len(gaps)} part attachments touch in every frame (3D)", worst[0] <= GAP_TOL,
                    f"worst gap {worst[0] * 1000:.1f} mm ({worst[1]})"))

    # attachment: face parts inside/touching the head silhouette, mouth parts on the snout (every frame)
    stray = {"head": 0, "snout": 0}
    worst = (0, None)
    for f in range(1, n + 1):
        m = load(os.path.join(d, "mask_frames", f"frame_{f:04d}.png"))
        for sil, parts_ in (("head", FACE_PARTS), ("snout", MOUTH_PARTS)):
            allowed = dilate(load(os.path.join(d, "sil_" + sil, f"frame_{f:04d}.png")).any(-1))
            for part in parts_:
                out_px = int((part_mask(m, rev, part) & ~allowed).sum())
                stray[sil] += out_px
                if out_px > worst[0]:
                    worst = (out_px, f"{part}@frame{f}")
    results.append((f"{tag}: face parts inside/touching head silhouette, all {n} frames", stray["head"] == 0,
                    f"{stray['head']} px outside" + (f" (worst {worst[1]})" if stray["head"] else "")))
    results.append((f"{tag}: mouth parts on the snout, all {n} frames", stray["snout"] == 0, f"{stray['snout']} px outside"))

    # chin-over-tag occlusion (nod clip, measured from the medium-camera probe)
    if meta.get("probe"):
        best = (0.0, None, 0)
        for f in range(1, n + 1):
            full = int(load(os.path.join(d, "probe_tag", f"frame_{f:04d}.png")).any(-1).sum())
            pm = load(os.path.join(d, "probe_mask", f"frame_{f:04d}.png"))
            sil = load(os.path.join(d, "probe_tag", f"frame_{f:04d}.png")).any(-1)
            occ = int((sil & np.logical_or.reduce([part_mask(pm, rev, c) for c in CHIN_OCCLUDERS])).sum())
            if full and occ / full > best[0]:
                best = (occ / full, f, occ)
        results.append((f"{tag}: chin covers part of the tag in at least one nod frame", best[0] > 0.01,
                        f"max occluded fraction {best[0]:.1%} ({best[2]} px) at frame {best[1]}"))

    wrong = 0
    for f, m in front:
        il, ir = part_mask(m, rev, "iris_L"), part_mask(m, rev, "iris_R")
        if not (il.any() and ir.any()):
            continue
        mid = (np.nonzero(il)[1].mean() + np.nonzero(ir)[1].mean()) / 2   # iris_L is the character's left = image right
        xs = np.nonzero(part_mask(m, rev, "cheek_spot"))[1]
        wrong += int((xs < mid).sum() if side == "left" else (xs > mid).sum())
    results.append((f"{tag}: cheek spot only on character's {side} side", wrong == 0, f"{wrong} px on wrong side"))
    return meta


def contact_sheet(char_dir):
    panels = []
    for d in sorted(glob.glob(os.path.join(char_dir, "*", "meta.json"))):
        d = os.path.dirname(d)
        meta = json.load(open(os.path.join(d, "meta.json")))
        legend = json.load(open(os.path.join(d, "mask_legend.json")))
        rev = {v: k for k, v in legend.items()}
        f = 1 + round(SHEET_FRAC * (meta["frames"] - 1))
        img = load(os.path.join(d, "frames", f"frame_{f:04d}.png")).copy()
        m = load(os.path.join(d, "mask_frames", f"frame_{f:04d}.png"))
        for part, col in OUTLINE.items():
            img[outline(part_mask(m, rev, part))] = col
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((6, 4), f"{meta['character']['name']} clip {meta['clip']} frame {f}", fill=(0, 0, 0))
        panels.append(im)
    if not panels:
        return None
    sheet = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width
    path = os.path.join(char_dir, "contact_sheet.png")
    sheet.save(path)
    return path


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out or os.path.join(ROOT, "out_preview" if a.preview else "out"))
    results = []
    for mp in sorted(glob.glob(os.path.join(out, "*", "*", "meta.json"))):
        check_clip(os.path.dirname(mp), results)
    sheets = [contact_sheet(c) for c in sorted(glob.glob(os.path.join(out, "*"))) if os.path.isdir(os.path.join(c, ))
              and glob.glob(os.path.join(c, "*", "meta.json"))]
    lines = ["==== CHECK REPORT ===="] + [f"[{'PASS' if ok else 'FAIL'}] {name}  -- {info}" for name, ok, info in results]
    failed = sum(1 for _, ok, _ in results if not ok)
    lines += [f"contact sheet: {s}" for s in sheets if s]
    lines.append(f"==== {len(results) - failed}/{len(results)} passed ====")
    report = "\n".join(lines)
    print(report)
    open(os.path.join(out, "checks_report.txt"), "w").write(report + "\n")
    sys.exit(1 if failed else 0)


main()
