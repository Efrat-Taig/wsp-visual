> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r11`

Experiment 7: crossed control. Status: **INVALID**; 0 code blocks, 1 turns; 2026-11-24T08:12:04Z to 2026-11-24T08:12:48Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r11/` in the dataset release (see `ARTIFACTS.md`).

Problems recorded by the runner: runner error at turn 1: AssertionError:  300, 'resets_at': 1795524600}, 'secondary': {'used_percent': 37.0, 'window_minutes': 10080, 'resets_at': 1795693524}, 'credits': {'has_credits': True, 'unlimited': False, 'balance': None}, 'individual_limit': None, 'spend_control_reached': None, 'plan_type': 'team', 'rate_limit_reached_type': None}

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

For the training-length question in particular: before you decide it, list every signal you measured that bears on
training length, with its value for X and for Y. Then say which of these signals you trust and which you discount, and
why. Then decide.

When you are done, reply without a code block, in this order:
Length signals: <every signal you measured that bears on training length, each with its value for X and for Y>
Trusted: <which of these signals you trust for the training-length question and why; which you discount and why>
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
print("Tensor counts:", {p: sum(k.startswith(p+"/") for k in W) for p in ("x","y")})
print("Shapes:", sorted(set(W["x/"+k].shape for k in keys)))
pairs = [k for k in keys if ".lora_A." in k]
print("Projection pairs:", len(pairs))

def cos(a,b):
    a,b = a.ravel().astype(np.float64),b.ravel().astype(np.float64)
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-300)

s = defaultdict(lambda: np.zeros(12, dtype=np.float64))
records = []
for ka in pairs:
    kb = ka.replace(".lora_A.",".lora_B.")
    ax,ay = [W[p+"/"+ka].astype(np.float64) for p in ("x","y")]
    bx,by = [W[p+"/"+kb].astype(np.float64) for p in ("x","y")]
    nax,nay,nbx,nby = [np.sum(z*z) for z in (ax,ay,bx,by)]
    ndx = np.sum((bx.T@bx)*(ax@ax.T))
    ndy = np.sum((by.T@by)*(ay@ay.T))
    dotd = np.sum((bx.T@by)*(ax@ay.T))
    vals = np.array([nax,nay,nbx,nby,ndx,ndy,np.sum(ax*ay),np.sum(bx*by),dotd,
                     np.sum((ax-ay)**2),np.sum((bx-by)**2),1])
    group = ".".join(ka.split(".")[3:5])
    s[group] += vals
    s["ALL"] += vals
    records.append((ka, np.sqrt(nax),np.sqrt(nay),np.sqrt(nbx),np.sqrt(nby),
                    np.sqrt(max(ndx,0)),np.sqrt(max(ndy,0)),cos(ax,ay),cos(bx,by),
                    dotd/np.sqrt(max(ndx*ndy,1e-300))))

print("\nGroup: A norms X,Y | B norms X,Y | update norms X,Y | cos A,B,update | norm(Ax-Ay),norm(Bx-By)")
for g,v in sorted(s.items()):
    print(g, np.round(np.r_[np.sqrt(v[:6]),v[6:9]/np.sqrt(v[:6:2]*v[1:6:2]),
                            np.sqrt(v[9:11])],6))

print("\nPer-projection quantiles [min,10%,median,90%,max]:")
rr=np.array([r[1:] for r in records])
for j,name in enumerate(["A norm X","A norm Y","B norm X","B norm Y",
                         "update norm X","update norm Y","A cosine","B cosine","update cosine"]):
    print(name, np.round(np.quantile(rr[:,j],[0,.1,.5,.9,1]),7))
for name,j,k in [("A norm Y/X",1,0),("B norm Y/X",3,2),("update norm Y/X",5,4)]:
    print(name, np.round(np.quantile(rr[:,j]/np.maximum(rr[:,k],1e-300),[0,.1,.5,.9,1]),7))

bound = 1/np.sqrt(1536)
print("\nInitial A bound:",bound," expected per-A squared norm:",16/3)
# Correction: 16 rows * 1536 entries * (1/(3*1536)) = 16/3.
for p in ("x","y"):
    for typ in ("A","B"):
        z=np.concatenate([W[p+"/"+k].ravel() for k in keys if ".lora_"+typ+"." in k])
        print(p,typ,"n",z.size,"zero_frac",np.mean(z==0),
              "mean",float(np.mean(z,dtype=np.float64)),
              "std",float(np.std(z,dtype=np.float64)),
              "quantiles",np.quantile(z,[0,.001,.01,.25,.5,.75,.99,.999,1]),
              "outside_initial_bound",float(np.mean(np.abs(z)>bound)),
              "unique_fraction_first_tensor",len(np.unique(W[p+"/"+next(k for k in keys if ".lora_"+typ+"." in k)]))/24576)
print("\nLargest update norms:")
for p,j in [("X",5),("Y",6)]:
    print(p,[(r[0],round(r[j],5)) for r in sorted(records,key=lambda r:r[j],reverse=True)[:8]])
```

