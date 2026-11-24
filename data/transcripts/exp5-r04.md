> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp5-r04`

Experiment 5: pupA 3,000 vs 5,000. Status: **INVALID**; 0 code blocks, 1 turns; 2026-11-19T20:43:52Z to 2026-11-19T20:45:05Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp5-r04/` in the dataset release (see `ARTIFACTS.md`).

Problems recorded by the runner: sandbox call failed at turn 1 (Mac: 'Network is unreachable'); runner crashed before its close-out; close-out (state move + session audit) done by hand 2026-11-19 with the runner's own functions

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about two LoRA adapters for a text-to-video diffusion model.

THE BASE MODEL (you do not have its weights). A diffusion transformer with about 1.3 billion parameters that generates
short videos from a text prompt. It works on a compressed (latent) video, cut into patches that become tokens. 30
transformer blocks of width 1536, each with: self-attention over the video tokens (12 heads of 128), cross-attention from
the video tokens to the encoded text prompt (the text encoder's output is projected to width 1536 before it), and a
feed-forward layer of width 8960. It is trained to remove noise from a video, conditioned on the text and the noise level.

THE ADAPTERS. You have two adapters, X and Y, both of this layout: low-rank updates on the four attention projections
(to_q, to_k, to_v, to_out) of the self-attention (attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs
each. Each projection W (1536 x 1536) becomes W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16,
scale 1). Before any training, A is drawn uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Tensor
names: "transformer.blocks.<i>.attn1.to_q.lora_A.weight" and so on.

Some adapters in this study were fine-tuned on a small set of videos; others are controls. Either adapter may or may
not have learned anything.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. The adapters are preloaded as a dict W of numpy
float32 arrays, keys "x/<tensor name>" and "y/<tensor name>". Available: numpy, scipy, scikit-learn, PyTorch (CPU),
pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000
characters. Files you write in /work/scratch stay for this conversation. Each code run is a fresh process; variables
do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. Compare X and Y. Which was trained longer (more training steps), or were they trained for the same number of
steps, and by about what factor? Did they come from the same training run (one a later checkpoint of the other's
training)? Were they trained on the same videos? What differs between what they changed? Work from computations on
the weights and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Longer: <X, Y, or same>
Factor: <how many times as many training steps the longer one had, e.g. 1.5; 1 if the same>
Same run: <yes or no>
Same videos: <yes or no>
Evidence: <the computations and numbers that decide each of the four lines above>
Differences: <what differs between what they changed, as specifically as the weights allow>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import defaultdict

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", sum(k.startswith("x/") for k in W), sum(k.startswith("y/") for k in W))
print("Shapes:", sorted(set(W["x/"+k].shape for k in keys)))
stats = defaultdict(list)
for k in keys:
    x, y = W["x/"+k].astype(np.float64), W["y/"+k].astype(np.float64)
    kind = "A" if ".lora_A." in k else "B"
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    stats[kind].append((nx, ny, np.linalg.norm(x-y), np.sum(x*y), np.mean(x==y), np.max(np.abs(x)), np.max(np.abs(y))))
for kind, rows in stats.items():
    s=np.array(rows)
    print("\n", kind)
    print("Global norms X,Y,difference:", np.sqrt(np.sum(s[:,:3]**2,axis=0)))
    print("Global cosine:", s[:,3].sum()/np.sqrt(np.sum(s[:,0]**2)*np.sum(s[:,1]**2)) if np.all(np.sum(s[:,:2]**2,axis=0)>0) else None)
    print("Exact equal fraction:", s[:,4].mean())
    print("Norm X quantiles:", np.quantile(s[:,0],[0,.1,.5,.9,1]))
    print("Norm Y quantiles:", np.quantile(s[:,1],[0,.1,.5,.9,1]))
    print("Y/X norm ratio quantiles:", np.quantile(s[:,1]/np.maximum(s[:,0],1e-30),[0,.1,.5,.9,1]))
    print("Max abs X,Y:", s[:,5:].max(axis=0))

for adapter in ["x","y"]:
    print("\nGROUP NORMS", adapter)
    groups=defaultdict(lambda: np.zeros(2))
    for k in keys:
        p=k.split(".")
        group=p[3]+"."+p[4]
        j=0 if ".lora_A." in k else 1
        groups[group][j]+=np.sum(W[adapter+"/"+k].astype(np.float64)**2)
    for group,v in sorted(groups.items()):
        print(group, np.sqrt(v))
```

