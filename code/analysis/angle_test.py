"""Camera-angle inference test (machine B). The training captions never mention the camera angle (rendered azimuths 0, +-30, +-60 deg). Does adding an angle phrase at inference
change the viewing angle of the generated puppy? One LoRA checkpoint, 2 test captions x 6 variants (no phrase + 5 angle phrases) x seeds. Same settings as every evaluation (CFG 5, scale 1.0).
Usage: python analysis/angle_test.py --work ~/pilot2/pupA_cn --step 3000 --out ~/pilot2b/angle_test [--bucket-out gs://<bucket>/pilot2b/angle_test]"""
import argparse, json, os, subprocess, sys, time
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import write_h264

ANGLES = [("none", ""), ("front", ", viewed from the front"), ("left", ", viewed from the left side"), ("right", ", viewed from the right side"),
          ("behind", ", viewed from behind"), ("above", ", viewed from above"), ("wide", ", full body wide shot")]
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--step", type=int, default=3000); ap.add_argument("--out", required=True)
ap.add_argument("--bucket-out", default=None); ap.add_argument("--ids", nargs="*", default=["test_000", "test_002"])
ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1]); ap.add_argument("--model", default=os.path.expanduser("~/models/Wan2.1-T2V-1.3B-Diffusers"))
ap.add_argument("--scale", type=float, default=1.0, help="LoRA strength; videos go to <out>/scale<scale>/... when it is not 1.0 (1.0 keeps the original layout)")
ap.add_argument("--angles", nargs="*", default=None, help="only these variants, e.g. wide"); ap.add_argument("--index-name", default="angle_index.json", help="use another name when two machines write to the same bucket folder")
ap.add_argument("--trigger", default="a zorvik puppy"); ap.add_argument("--cfg", type=float, default=5.0)
a = ap.parse_args()
NEG = "blurry, low quality, distorted, text, watermark"
rows = {json.loads(l)["file_name"].split("/")[1]: json.loads(l)["text"] for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset_manifest", "pupA_test.jsonl"))}
caps = {i: a.trigger + rows[i][len("pupa"):] for i in a.ids}
vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
pipe.to("cuda")
pipe.load_lora_weights(os.path.join(os.path.expanduser(a.work), "train_out", "lora_weights", f"{a.step:06d}"), adapter_name="pilot"); pipe.set_adapters(["pilot"], [a.scale])
out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
ip = os.path.join(out, a.index_name); index = json.load(open(ip)) if os.path.exists(ip) else []
for seed in a.seeds:
    for tid, cap in caps.items():
        for name, phrase in ANGLES:
            if a.angles and name not in a.angles: continue
            rel = (f"scale{a.scale}/" if a.scale != 1.0 else "") + f"{name}/seed{seed}/{tid}.mp4"; path = os.path.join(out, rel)
            if os.path.exists(path): continue
            os.makedirs(os.path.dirname(path), exist_ok=True); t0 = time.time()
            frames = pipe(prompt=cap + phrase, negative_prompt=NEG, height=480, width=832, num_frames=81, guidance_scale=a.cfg, max_sequence_length=512,
                          num_inference_steps=30, generator=torch.Generator("cpu").manual_seed(seed)).frames[0]
            write_h264(frames, path, fps=16)
            index.append({"scale": a.scale, "angle": name, "seed": seed, "test_id": tid, "caption": cap + phrase, "video": rel, "seconds": round(time.time() - t0)})
            json.dump(index, open(ip, "w"), indent=1)
            if a.bucket_out:
                subprocess.run(["gcloud", "storage", "cp", "-q", path, f"{a.bucket_out}/{rel}"], check=False, capture_output=True)
                subprocess.run(["gcloud", "storage", "cp", "-q", ip, f"{a.bucket_out}/{a.index_name}"], check=False, capture_output=True)
            print("generated", rel, f"{time.time() - t0:.0f}s", flush=True)
print("angle test done")
