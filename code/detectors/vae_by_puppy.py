"""Split the VAE check (puppy-dataset/vae_check/per_frame.json, 8 real train clips: 4 pupA, 4 pupB) by puppy.
"Recognizable" as in the original check: coloured parts mean colour shift dE < 5; symbols shape agreement >= 0.85.
Usage: python vae_by_puppy.py   (numpy)"""
import json, os
import numpy as np
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vae_check", "per_frame.json")))["per_frame"]
print("part        puppy  frames  recognizable  <60px        >=60px       mean dE  median px")
for part in ["cheek_spot", "badge", "iris_L", "iris_R"]:
    for pup in ["pupA", "pupB"]:
        r = [x for x in d[part] if x["clip"].startswith(pup)]
        sm = [x for x in r if x["px"] < 60]; lg = [x for x in r if x["px"] >= 60]
        f = lambda s: f"{np.mean([x['recognizable'] for x in s]) * 100:.0f}% (n={len(s)})" if s else "- (n=0)"
        print(f"{part:11s} {pup}  {len(r):6d}  {np.mean([x['recognizable'] for x in r]) * 100:10.0f}%  {f(sm):12s} {f(lg):12s} "
              f"{np.mean([x['dE'] for x in r]):6.2f}  {np.median([x['px'] for x in r]):6.0f}")
