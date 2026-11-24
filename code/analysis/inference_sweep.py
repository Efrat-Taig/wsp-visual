"""Inference-only sweep on one LoRA run: checkpoints x LoRA scale x CFG, for 2 training + 2 test captions, N seeds, at reduced size (33 frames, 240p) so ~200 clips take ~1 h.
One grid per caption: rows = (checkpoint, LoRA scale), columns = real clip | (CFG, seed). Frame = middle of the clip.
Usage: python analysis/inference_sweep.py --work ~/pilot2/pupA_uniform --out ~/pilot2/infer_sweep --ckpts 200 500 2000"""
import argparse, json, os, sys, time
import numpy as np, torch
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import write_h264
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ckpts", type=int, nargs="+", default=[200, 500, 2000]); ap.add_argument("--cfgs", type=float, nargs="+", default=[3, 4, 5])
ap.add_argument("--scales", type=float, nargs="+", default=[0.6, 0.8, 1.0]); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--frames", type=int, default=33); ap.add_argument("--height", type=int, default=240); ap.add_argument("--width", type=int, default=416)
ap.add_argument("--trigger", default="zorvik"); ap.add_argument("--old-trigger", default="pupa")
ap.add_argument("--model", default=os.path.expanduser("~/models/Wan2.1-T2V-1.3B-Diffusers")); ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--real-train", default=os.path.expanduser("~/bucket_data/dataset/pupA/train")); ap.add_argument("--real-test", default=os.path.expanduser("~/review_data/dataset/pupA/test"))
a = ap.parse_args()
work, out = os.path.expanduser(a.work), os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
man = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset_manifest")
def rows(split, ids):
    r = [json.loads(l) for l in open(os.path.join(man, f"pupA_{split}.jsonl"))]
    return [(x["file_name"].split("/")[1], a.trigger + x["text"][len(a.old_trigger):]) for x in r if x["file_name"].split("/")[1] in ids]
caps = rows("train", ["train_005", "train_010"]) + rows("test", ["test_000", "test_007"])
vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0); pipe.to("cuda")
NEG = "blurry, low quality, distorted, text, watermark"
def path(ck, sc, cfg, tid, sd, ext): return os.path.join(out, f"ckpt_{ck:06d}", f"scale{sc}", f"cfg{cfg:g}", f"{tid}_seed{sd}.{ext}")
for ck in a.ckpts:
    pipe.load_lora_weights(os.path.join(work, "train_out", "lora_weights", f"{ck:06d}"), adapter_name="p")
    for sc in a.scales:
        pipe.set_adapters(["p"], [sc])
        for cfg in a.cfgs:
            for tid, text in caps:
                for sd in a.seeds:
                    mp4 = path(ck, sc, cfg, tid, sd, "mp4")
                    if os.path.exists(mp4): continue
                    os.makedirs(os.path.dirname(mp4), exist_ok=True); t0 = time.time()
                    fr = pipe(prompt=text, negative_prompt=NEG, height=a.height, width=a.width, num_frames=a.frames, guidance_scale=cfg, max_sequence_length=512,
                              num_inference_steps=a.steps, generator=torch.Generator("cpu").manual_seed(sd)).frames[0]
                    write_h264(fr, mp4, fps=16)
                    Image.fromarray((np.asarray(fr[len(fr) // 2]) * 255).astype("uint8")).save(path(ck, sc, cfg, tid, sd, "png"))
                    print("generated", mp4, f"{time.time() - t0:.0f}s", flush=True)
    pipe.delete_adapters("p")
# grids
W, H, LW = 208, 120, 150
import subprocess, tempfile
def real_frame(tid):
    root = a.real_train if tid.startswith("train") else a.real_test
    t = tempfile.mkdtemp(); p = os.path.join(t, "f.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(root, tid, "video.mp4"), "-vf", f"select=eq(n\\,40),scale={W}:{H}", "-frames:v", "1", p])
    return Image.open(p).convert("RGB")
combos = [(c, s) for c in a.cfgs for s in a.seeds]
for tid, text in caps:
    rws = [(ck, sc) for ck in a.ckpts for sc in a.scales]
    img = Image.new("RGB", (LW + W * (1 + len(combos)), 34 + H * len(rws)), "white"); d = ImageDraw.Draw(img)
    d.text((4, 3), f"{tid}: {text}", fill="black"); d.text((LW, 18), "real clip", fill="black")
    for j, (c, s) in enumerate(combos): d.text((LW + W * (j + 1) + 4, 18), f"CFG {c:g} seed {s}", fill="black")
    for i, (ck, sc) in enumerate(rws):
        y = 34 + i * H; d.text((4, y + H // 2), f"step {ck} ({ck // 20}%) scale {sc}", fill="black")
        if i == 0 or True: img.paste(real_frame(tid), (LW, y))
        for j, (c, s) in enumerate(combos):
            p = path(ck, sc, c, tid, s, "png")
            if os.path.exists(p): img.paste(Image.open(p).convert("RGB").resize((W, H)), (LW + W * (j + 1), y))
    img.save(os.path.join(out, f"sweep_grid_{tid}.png"))
print("done; grids:", [f for f in os.listdir(out) if f.endswith(".png")])
