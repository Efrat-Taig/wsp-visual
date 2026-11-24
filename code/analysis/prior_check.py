"""Prior check: what does plain Wan2.1-T2V-1.3B (no LoRA) draw for our kind of prompt? 8 videos + a contact sheet.
Usage (in the Wan venv): python analysis/prior_check.py --model ~/models/Wan2.1-T2V-1.3B-Diffusers --out prior_check"""
import argparse
import json
import os
import subprocess

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import write_h264
from PIL import Image, ImageDraw

PROMPTS = [
    "a cartoon orange puppy with a red collar, close-up",
    "a cartoon orange puppy with a red collar, medium shot",
    "a cartoon orange puppy with blue eyes and a star badge on its forehead, close-up",
    "a cartoon orange puppy with a white spot on its cheek, close-up, turns its head to the left",
    "a cartoon orange puppy with a red collar and a gold star tag, medium shot",
    "a cartoon orange puppy with a red collar, medium shot, does a play bow",
    "a cartoon orange puppy with a red collar, close-up, nods",
    "a cartoon orange puppy with a red collar, medium shot, hops",
]
NEG = "blurry, low quality, distorted, realistic photo, text, watermark"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Wan2.1-T2V-1.3B-Diffusers"))
    ap.add_argument("--out", default="prior_check")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)   # 480p setting from the Wan docs
    pipe.enable_model_cpu_offload()
    firsts = []
    for i, prompt in enumerate(PROMPTS):
        path = os.path.join(a.out, f"prior_{i + 1:02d}.mp4")
        if not os.path.exists(path):
            g = torch.Generator("cpu").manual_seed(a.seed + i)
            frames = pipe(prompt=prompt, negative_prompt=NEG, height=480, width=832, num_frames=81, guidance_scale=5.0,
                          num_inference_steps=a.steps, generator=g).frames[0]
            write_h264(frames, path, fps=16)
        for k, idx in (("first", 0), ("mid", 40), ("last", 80)):      # stills taken from the saved mp4 (what a viewer sees)
            png = os.path.join(a.out, f"prior_{i + 1:02d}_{k}.png")
            if not os.path.exists(png):
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", f"select=eq(n\\,{idx})", "-vframes", "1", png], check=True)
        print("done", path, flush=True)
    json.dump({"prompts": PROMPTS, "negative_prompt": NEG, "steps": a.steps, "guidance": 5.0, "seed_base": a.seed,
               "model": "Wan2.1-T2V-1.3B (diffusers), no LoRA"}, open(os.path.join(a.out, "prompts.json"), "w"), indent=1)
    # contact sheet: rows = prompts, columns = frames 1, 41, 81
    w, h = 416, 240
    sheet = Image.new("RGB", (w * 3, (h + 18) * len(PROMPTS)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, prompt in enumerate(PROMPTS):
        d.text((4, i * (h + 18) + 3), f"{i + 1}. {prompt}", fill=(0, 0, 0))
        for j, k in enumerate(("first", "mid", "last")):
            im = Image.open(os.path.join(a.out, f"prior_{i + 1:02d}_{k}.png")).convert("RGB").resize((w, h))
            sheet.paste(im, (j * w, i * (h + 18) + 18))
    sheet.save(os.path.join(a.out, "prior_contact_sheet.png"))
    print("wrote", a.out)


main()
