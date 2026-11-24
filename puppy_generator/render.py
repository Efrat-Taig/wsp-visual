"""Headless renderer. Usage: blender -b -P render.py -- [--preview] [--still] [--chars a.json b.json] [--clips a,b,c]
Default = full quality (832x480, 81 frames, GPU if available). --preview = 416x240, 17 frames, low samples."""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deps_path  # noqa: F401
import animate
import build_character as bc

ROOT = os.path.dirname(os.path.abspath(__file__))
FPS = 16
CAMERAS = {"closeup": {"target": (0, -0.28, 0.92), "dist": 2.6, "elev": 4},
           "medium": {"target": (0, -0.05, 0.70), "dist": 4.4, "elev": 8},
           "turntable": {"target": (0, -0.02, 0.66), "dist": 3.1, "elev": 4}}
TURNTABLE_VIEWS = [("front", 0, 4), ("45 deg", 45, 4), ("90 deg", 90, 4), ("3/4 from above", 40, 24)]
# the face parts that must sit on the head, and the parts that must sit on the snout (checked via silhouette passes)
SIL_PARTS = ("head", "snout")


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    p.add_argument("--turntable", action="store_true", help="front / 45 / 90 / 3-4-above views, one image per puppy")
    p.add_argument("--still", action="store_true", help="render frame 1 only (no animation/video)")
    p.add_argument("--chars", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "characters", "*.json"))))
    p.add_argument("--clips", default=",".join(animate.CLIPS))
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--camera", choices=["closeup", "medium"], default=None, help="override the clip's camera framing")
    p.add_argument("--no-mask", action="store_true")
    p.add_argument("--spec", default=None, help="dataset_spec.json: render its clips instead of animate.CLIPS")
    p.add_argument("--no-aux", action="store_true", help="skip the silhouette/probe passes used only by checks.py")
    p.add_argument("--skip-existing", action="store_true", help="skip clips whose meta.json already exists")
    return p.parse_args(argv)


def setup_device(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dt in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = dt
        except TypeError:        # backend not offered on this OS/build
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == dt]
        if devs:
            for d in prefs.devices:
                d.use = d.type == dt
            scene.cycles.device = "GPU"
            return dt
    scene.cycles.device = "CPU"
    return "CPU"


def make_world(scene, rgb):
    scene.world = bpy.data.worlds.new("World")
    if bpy.app.version < (5, 0):
        scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*rgb, 1)
    bg.inputs["Strength"].default_value = 1.0


def make_lights(scene):
    # 3-point: key (front-left, high), fill (front-right, soft), rim (behind)
    for name, loc, energy in (("key", (-3, -4, 5), 2.2), ("fill", (4, -4, 2), 0.7), ("rim", (0, 4, 4), 1.4)):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        ld.angle = math.radians(15)
        ob = bpy.data.objects.new(name, ld)
        ob.location = loc
        ob.rotation_euler = (Vector((0, 0, 1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(ob)


def make_camera(scene, kind, az_deg=0.0, elev_deg=None):
    """Camera orbiting the target: az 0 = in front of the puppy, +90 = at the puppy's left side."""
    c = CAMERAS[kind]
    cam = bpy.data.cameras.new("cam")
    cam.lens = 50
    ob = bpy.data.objects.new("cam", cam)
    el = math.radians(c["elev"] if elev_deg is None else elev_deg)
    az = math.radians(az_deg)
    tgt = Vector(c["target"])
    ob.location = tgt + c["dist"] * Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    ob.rotation_euler = (tgt - ob.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    scene.camera = ob
    return {"kind": kind, "azimuth_deg": az_deg, "location": [round(v, 3) for v in ob.location], "target": list(tgt), "lens_mm": 50}


def configure(scene, res, n, mask, samples, seed):
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = res
    r.resolution_percentage = 100
    r.fps = FPS
    scene.frame_start, scene.frame_end = 1, n
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    r.dither_intensity = 0.0
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.display_settings.display_device = "sRGB"
    cy = scene.cycles
    cy.seed = seed
    cy.use_adaptive_sampling = False
    if mask:                       # exact colors: 1 sample, (near-)zero-width box filter, no denoise
        cy.samples = 1
        cy.use_denoising = False
        cy.pixel_filter_type = "BOX"
        cy.filter_width = 0.01     # smallest value Cycles allows
        make_world(scene, (0, 0, 0))
    else:
        cy.samples = samples
        cy.use_denoising = True
        cy.denoiser = "OPENIMAGEDENOISE"
        make_world(scene, (0.6, 0.6, 0.6))


def run_ffmpeg(frames_dir, out_mp4, lossless=False):
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found on PATH")
    codec = ["-crf", "0", "-pix_fmt", "yuv444p"] if lossless else ["-crf", "18", "-pix_fmt", "yuv420p"]
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(frames_dir, "frame_%04d.png"), "-c:v", "libx264", *codec, out_mp4], check=True)


# 3D "stays attached" check: (child, support) pairs; gap = 0 when meshes intersect, else the closest vertex distance
FACE = ["eye_L", "eye_R", "cheek_spot", "badge"]
ATTACH = ([("head", "body"), ("ear_L", "head"), ("ear_R", "head"), ("snout", "head"), ("nose", "snout"),
           ("mouth_line", "snout"), ("mouth_open", "snout"), ("collar", "body"), ("tag_ring", "collar"),
           ("tag_body", "tag_ring"), ("tag_face", "tag_body")]
          + [(f"leg_{k}", "body") for k in ("FL", "FR", "BL", "BR")]
          + [(f, "head") for f in FACE] + [(f"{k}_{s}", f"eye_{s}") for k in ("iris", "highlight") for s in "LR"])


def _world_mesh(ob, dg):
    from mathutils.bvhtree import BVHTree
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    verts = [ev.matrix_world @ v.co for v in me.vertices]
    tris = [t.vertices[:] for t in me.loop_triangles]
    ev.to_mesh_clear()
    return verts, BVHTree.FromPolygons(verts, tris)


def attach_gaps(parts):
    dg = bpy.context.evaluated_depsgraph_get()
    cache = {}
    def get(n):
        if n not in cache:
            cache[n] = _world_mesh(parts[n], dg)
        return cache[n]
    out = {}
    for a, b in ATTACH:
        (va, ta), (vb, tb) = get(a), get(b)
        if ta.overlap(tb):
            g = 0.0
        else:
            g = min(min((tb.find_nearest(v)[3] for v in va), default=9.0), min((ta.find_nearest(v)[3] for v in vb), default=9.0))
        out[f"{a}-{b}"] = round(g, 4)
    return out


def render_clip(cfg, args, clip_key, out_root):
    params = json.load(open(cfg))
    clip = SPEC["clips"][clip_key] if SPEC else animate.CLIPS[clip_key]
    side = 1 if params["cheek_spot"] == "left" else -1
    az = clip.get("az", 0.0) * (1 if clip.get("az_absolute") else side)   # legacy clips: oblique views face the cheek-spot side
    res = (416, 240) if args.preview else (832, 480)
    n = 1 if args.still else (17 if args.preview else 81)
    samples = args.samples or (8 if args.preview else 64)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device = setup_device(scene)
    print(f"[render] device: {device} (scene.cycles.device={scene.cycles.device})", flush=True)
    parts = bc.build(params, os.path.join(out_root, "_textures"))
    make_lights(scene)
    cam = make_camera(scene, args.camera or clip["camera"], az)
    configure(scene, res, n, False, samples, clip.get("seed", args.seed))
    if not args.still:
        animate.apply_actions(parts, clip["actions"], n, params.get("tag_swing", False))

    if args.still:
        d = os.path.join(out_root, "still")
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"{params['name']}_{clip['camera']}")
    else:
        d = (os.path.join(out_root, params["name"], clip["split"], clip_key) if SPEC
             else os.path.join(out_root, params["name"], f"{clip_key}_{clip['name']}"))
        if args.skip_existing and os.path.exists(os.path.join(d, "meta.json")):
            return
        os.makedirs(os.path.join(d, "frames"), exist_ok=True)
        os.makedirs(os.path.join(d, "mask_frames"), exist_ok=True)

    poses, gaps = [], {}
    for f in range(1, n + 1):
        scene.frame_set(f)
        poses.append(animate.pose_at(parts))
        for k, v in attach_gaps(parts).items():
            gaps.setdefault(k, []).append(v)

    scene.frame_set(1)
    scene.render.filepath = base + ".png" if args.still else os.path.join(d, "frames", "frame_")
    bpy.ops.render.render(animation=not args.still, write_still=args.still)

    legend = None
    if not args.no_mask:
        pal = bc.mask_palette(parts.keys())
        legend = {"#000000": "background", **{v: k for k, v in pal.items()}}
        for name, ob in parts.items():
            ob.data.materials[0] = bc.emission_material("mask_" + name, pal[name])
        configure(scene, res, n, True, 1, args.seed)
        scene.frame_set(1)
        scene.render.filepath = base + "_mask.png" if args.still else os.path.join(d, "mask_frames", "frame_")
        bpy.ops.render.render(animation=not args.still, write_still=args.still)

    if args.still:
        return
    if legend and not args.no_aux:
        # silhouette passes: head alone / snout alone (camera-invisible everything else), used by checks.py to verify
        # that face parts sit on the head and mouth parts sit on the snout in every frame.
        for sil in SIL_PARTS:
            os.makedirs(os.path.join(d, "sil_" + sil), exist_ok=True)
            for name, ob in parts.items():
                ob.visible_camera = name == sil
            scene.render.filepath = os.path.join(d, "sil_" + sil, "frame_")
            bpy.ops.render.render(animation=True)
        for ob in parts.values():
            ob.visible_camera = True
    probe = None
    if legend and not args.no_aux and any(a["fn"] == "nod" for a in clip["actions"]) and cam["kind"] != "medium":
        # occlusion probe: the nod clip is a close-up where the tag is out of frame, so re-render the same animation
        # from the medium camera: (1) full mask pass, (2) tag_face alone. checks.py compares the two.
        make_camera(scene, "medium")
        for sub, only in (("probe_mask", None), ("probe_tag", "tag_face")):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
            for name, ob in parts.items():
                ob.visible_camera = only is None or name == only
            scene.render.filepath = os.path.join(d, sub, "frame_")
            bpy.ops.render.render(animation=True)
        for ob in parts.values():
            ob.visible_camera = True
        probe = {"camera": "medium", "dirs": ["probe_mask", "probe_tag"]}
    run_ffmpeg(os.path.join(d, "frames"), os.path.join(d, "video.mp4"))
    if legend:
        run_ffmpeg(os.path.join(d, "mask_frames"), os.path.join(d, "mask.mp4"), lossless=True)
        json.dump(legend, open(os.path.join(d, "mask_legend.json"), "w"), indent=2)
    caption = clip.get("captions", {}).get(params["name"])
    if caption:
        open(os.path.join(d, "caption.txt"), "w").write(caption + "\n")
    meta = {"character": params, "clip": clip_key, "clip_name": clip["name"], "actions": clip["actions"],
            "caption": caption, "split": clip.get("split"), "motions": clip.get("motions"),
            "camera": cam, "frames": n, "fps": FPS, "resolution": list(res), "seed": args.seed,
            "preview": args.preview, "samples": samples, "device": device, "clip_seed": clip.get("seed"),
            "blender": bpy.app.version_string, "probe": probe, "poses": poses, "attach_gaps": gaps}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    print(f"[render] done {params['name']} clip {clip_key} -> {d}")


def render_turntable(cfg, args, out_root):
    from PIL import Image, ImageDraw
    params = json.load(open(cfg))
    res = (416, 416) if args.preview else (640, 640)
    samples = args.samples or (8 if args.preview else 64)
    side = 1 if params["cheek_spot"] == "left" else -1      # orbit toward the side that has the cheek spot
    d = os.path.join(out_root, "turntable")
    os.makedirs(d, exist_ok=True)
    panels = []
    for label, az, el in TURNTABLE_VIEWS:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        setup_device(scene)
        parts = bc.build(params, os.path.join(out_root, "_textures"))
        make_lights(scene)
        make_camera(scene, "turntable", az * side, el)
        configure(scene, res, 1, False, samples, args.seed)
        path = os.path.join(d, f"{params['name']}_{label.replace(' ', '_').replace('/', '-')}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        im = Image.open(path).convert("RGB")
        ImageDraw.Draw(im).text((8, 6), f"{params['name']}: {label}", fill=(0, 0, 0))
        panels.append(im)
    sheet = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width
    out = os.path.join(d, f"turntable_{params['name']}.png")
    sheet.save(out)
    print(f"[render] turntable -> {out}")


SPEC = None


def main():
    global SPEC
    args = parse()
    if args.spec:
        SPEC = json.load(open(args.spec))
        if args.clips == ",".join(animate.CLIPS):
            args.clips = ",".join(SPEC["clips"])
    out_root = os.path.abspath(args.out or os.path.join(ROOT, "out_preview" if args.preview else "out"))
    if args.turntable:
        for cfg in args.chars:
            render_turntable(cfg, args, out_root)
        return
    for cfg in args.chars:
        for k in args.clips.split(","):
            render_clip(cfg, args, k.strip(), out_root)


main()
