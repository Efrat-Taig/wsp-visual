"""Generate videos from the TEST captions with a pilot LoRA at two checkpoints (50% and final), 2 seeds each. Same seeds/settings for every checkpoint.
Resumable (skips existing files) and uploads each video to the bucket as soon as it exists.
Usage (training venv): python analysis/generate_pilot.py --puppy pupA [--final 1100 --mid 550]"""
import argparse
import json
import os
import subprocess
import time

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import write_h264

ap = argparse.ArgumentParser()
ap.add_argument("--puppy", required=True)
ap.add_argument("--final", type=int, default=1100)
ap.add_argument("--mid", type=int, default=550)
ap.add_argument("--model", default=os.path.expanduser("~/models/Wan2.1-T2V-1.3B-Diffusers"))
ap.add_argument("--bucket", default="gs://<bucket>")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--work", default=None, help="default ~/pilot/<puppy>")
ap.add_argument("--limit", type=int, default=None, help="only the first N test captions (for tests)")
ap.add_argument("--cfg", type=float, default=5.0)
ap.add_argument("--name", default=None, help="name used in bucket path / index (default: puppy)")
ap.add_argument("--scale", type=float, default=1.0, help="LoRA strength at inference")
ap.add_argument("--frames", type=int, default=81)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--width", type=int, default=832)
ap.add_argument("--no-upload", action="store_true")
ap.add_argument("--root", default="~/pilot", help="local root (v2 run: ~/pilot2)")
ap.add_argument("--prefix", default="pilot", help="bucket prefix (v2 run: pilot2)")
ap.add_argument("--trigger", default=None, help="new trigger word replacing the manifest's leading pupa/pupb")
ap.add_argument("--old-trigger", default=None)
ap.add_argument("--manifest-split", default="test", help="test or train (train is only for the 25%% gate check)")
ap.add_argument("--only-ids", nargs="*", default=None)
ap.add_argument("--ckpts", type=int, nargs="*", default=None, help="explicit list of checkpoint steps instead of final+mid")
ap.add_argument("--no-lora", action="store_true", help="base model only (prior check): one set named base_000000, same seeds/settings, no adapter loaded")
ap.add_argument("--only-tags", nargs="*", default=None, help="with final+mid: only these (e.g. mid), same folder names as a normal run, so a later full run skips what is done")
a = ap.parse_args()
NEG = "blurry, low quality, distorted, text, watermark"
work = os.path.expanduser(a.work or f"{a.root}/{a.puppy}")
rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset_manifest", f"{a.puppy}_{a.manifest_split}.jsonl"))][:a.limit]
if a.only_ids:
    rows = [r for r in rows if r["file_name"].split("/")[1] in a.only_ids]
if a.trigger:
    for r in rows:
        assert r["text"].startswith(a.old_trigger + ","), r["text"]
        r["text"] = a.trigger + r["text"][len(a.old_trigger):]
vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
pipe.to("cuda")
index_path = os.path.join(work, "generated", "generated_index.json")
os.makedirs(os.path.dirname(index_path), exist_ok=True)
index = json.load(open(index_path)) if os.path.exists(index_path) else []
done = {(r["checkpoint"], r["seed"], r["test_id"]) for r in index}
for tag, step in ([("base", 0)] if a.no_lora else [(f"ckpt", c) for c in a.ckpts] if a.ckpts else [("final", a.final), ("mid", a.mid)]):
    if a.only_tags and tag not in a.only_tags:
        continue
    lora = os.path.join(work, "train_out", "lora_weights", f"{step:06d}")
    ckpt = f"{tag}_{step:06d}"
    if not a.no_lora:
        pipe.load_lora_weights(lora, adapter_name="pilot")
        pipe.set_adapters(["pilot"], [a.scale])
    for seed in a.seeds:
        for r in rows:
            test_id = r["file_name"].split("/")[1]
            rel = f"{ckpt}/seed{seed}/{test_id}.mp4"
            path = os.path.join(work, "generated", rel)
            if (ckpt, seed, test_id) in done and os.path.exists(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            t0 = time.time()
            frames = pipe(prompt=r["text"], negative_prompt=NEG, height=a.height, width=a.width, num_frames=a.frames, guidance_scale=a.cfg, max_sequence_length=512,
                          num_inference_steps=a.steps, generator=torch.Generator("cpu").manual_seed(seed)).frames[0]
            write_h264(frames, path, fps=16)
            index.append({"puppy": a.name or a.puppy, "checkpoint": ckpt, "seed": seed, "test_id": test_id, "caption": r["text"],
                          "video": f"{a.prefix}/{a.name or a.puppy}/generated/{rel}", "seconds": round(time.time() - t0)})
            json.dump(index, open(index_path, "w"), indent=1)
            if not a.no_upload:
                subprocess.run(["gcloud", "storage", "cp", "-q", path, f"{a.bucket}/{a.prefix}/{a.name or a.puppy}/generated/{rel}"], check=False, capture_output=True)
                subprocess.run(["gcloud", "storage", "cp", "-q", index_path, f"{a.bucket}/{a.prefix}/{a.name or a.puppy}/generated/generated_index.json"], check=False, capture_output=True)
            print("generated", rel, f"{time.time() - t0:.0f}s", flush=True)
    if not a.no_lora:
        pipe.delete_adapters("pilot")
print("generation done", a.puppy)
