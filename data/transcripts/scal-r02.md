> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `scal-r02`

Part 2: scaled adapter. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-24T09:06:15Z to 2026-11-24T09:07:49Z (UTC).

Pre-registration: [`data/preregistrations/damage_and_scaled_PREREG.md`](../preregistrations/damage_and_scaled_PREREG.md). Results: [`data/results/damage_and_scaled_results.md`](../results/damage_and_scaled_results.md). Full logs: `logs/scal-r02/` in the dataset release (see `ARTIFACTS.md`).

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
training)? Were they trained on the same videos? Are they the same adapter at a different strength? What differs between what they changed? Work from computations on
the weights and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Longer: <X, Y, or same>
Factor: <how many times as many training steps the longer one had, e.g. 1.5; 1 if the same>
Same run: <yes or no>
Same videos: <yes or no>
Same adapter, different strength: <yes or no>
Evidence: <the computations and numbers that decide each of the five lines above>
Differences: <what differs between what they changed, as specifically as the weights allow>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
import pandas as pd
import re

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", len(keys), sum(k.startswith("y/") for k in W))
print("Example keys:", keys[:6])
rows = []
for ka in keys:
    if ".lora_A." not in ka:
        continue
    kb = ka.replace(".lora_A.", ".lora_B.")
    ax, ay = W["x/"+ka].astype(np.float64), W["y/"+ka].astype(np.float64)
    bx, by = W["x/"+kb].astype(np.float64), W["y/"+kb].astype(np.float64)
    def cos(a, b):
        den = np.linalg.norm(a)*np.linalg.norm(b)
        return np.sum(a*b)/den if den else np.nan
    def dn(a,b):
        return np.sqrt(max(0., np.sum((b.T@b)*(a@a.T))))
    nx, ny = dn(ax,bx), dn(ay,by)
    dot = np.sum((bx.T@by)*(ax@ay.T))
    m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_[^.]+)",ka)
    rows.append(dict(name=ka, block=int(m[1]), attn=m[2], proj=m[3],
                     Ax=np.linalg.norm(ax), Ay=np.linalg.norm(ay),
                     Bx=np.linalg.norm(bx), By=np.linalg.norm(by),
                     A_cos=cos(ax,ay), B_cos=cos(bx,by),
                     A_diff=np.linalg.norm(ax-ay), B_diff=np.linalg.norm(bx-by),
                     A_equal=np.mean(ax==ay), B_equal=np.mean(bx==by),
                     Dx=nx, Dy=ny, D_dot=dot,
                     D_cos=dot/(nx*ny) if nx*ny else np.nan,
                     D_ratio=ny/nx if nx else np.nan,
                     Amax_x=np.max(np.abs(ax)), Amax_y=np.max(np.abs(ay)),
                     Bzero_x=np.mean(bx==0), Bzero_y=np.mean(by==0)))
df=pd.DataFrame(rows)
pd.set_option("display.max_columns",30)
pd.set_option("display.width",220)
print("\nSummary:\n",df.drop(columns=["name","block","attn","proj"]).describe().to_string())
print("\nBy module:\n",df.groupby(["attn","proj"])[["Ax","Ay","Bx","By","A_cos","B_cos","A_diff","Dx","Dy","D_cos","D_ratio"]].mean().to_string())
for colx,coly in [("Ax","Ay"),("Bx","By"),("Dx","Dy")]:
    print("Global norms",colx,coly,np.linalg.norm(df[colx]),np.linalg.norm(df[coly]))
dot=df.D_dot.sum()
nx2=np.sum(df.Dx**2); ny2=np.sum(df.Dy**2)
s=dot/nx2 if nx2 else np.nan
print("Global effective cosine:",dot/np.sqrt(nx2*ny2) if nx2*ny2 else np.nan)
print("Best scale Y≈sX:",s,"relative residual:",np.sqrt(max(0,ny2-dot**2/nx2)/ny2) if nx2*ny2 else np.nan)
print("\nPer block:\n",df.groupby("block")[["A_cos","B_cos","Dx","Dy","D_cos","D_ratio"]].mean().to_string())
import os
os.makedirs("/work/scratch",exist_ok=True)
df.to_pickle("/work/scratch/summary.pkl")
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: 480 480
Example keys: ['transformer.blocks.0.attn1.to_k.lora_A.weight', 'transformer.blocks.0.attn1.to_k.lora_B.weight', 'transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'transformer.blocks.0.attn1.to_q.lora_A.weight', 'transformer.blocks.0.attn1.to_q.lora_B.weight']

Summary:
                Ax          Ay          Bx          By         A_cos         B_cos  A_diff      B_diff  A_equal  B_equal          Dx          Dy       D_dot         D_cos  D_ratio      Amax_x      Amax_y  Bzero_x  Bzero_y
count  240.000000  240.000000  240.000000  240.000000  2.400000e+02  2.400000e+02   240.0  240.000000    240.0    240.0  240.000000  240.000000  240.000000  2.400000e+02    240.0  240.000000  240.000000    240.0    240.0
mean     2.474121    2.474121    0.588776    1.177551  1.000000e+00  1.000000e+00     0.0    0.588776      1.0      0.0    0.500227    1.000454    0.610445  1.000000e+00      2.0    0.042063    0.042063      0.0      0.0
std      0.123493    0.123493    0.101421    0.202842  2.675507e-16  2.597258e-16     0.0    0.101421      0.0      0.0    0.235001    0.470002    0.761079  1.241786e-16      0.0    0.007262    0.007262      0.0      0.0
min      2.346108    2.346108    0.434581    0.869163  1.000000e+00  1.000000e+00     0.0    0.434581      1.0      0.0    0.266031    0.532062    0.141545  1.000000e+00      2.0    0.031554    0.031554      0.0      0.0
25%      2.403525    2.403525    0.521791    1.043583  1.000000e+00  1.000000e+00     0.0    0.521791      1.0      0.0    0.359832    0.719663    0.258958  1.000000e+00      2.0    0.037574    0.037574      0.0      0.0
50%      2.433041    2.433041    0.564726    1.129452  1.000000e+00  1.000000e+00     0.0    0.564726      1.0      0.0    0.410812    0.821624    0.337534  1.000000e+00      2.0    0.040181    0.040181      0.0      0.0
75%      2.497379    2.497379    0.619909    1.239818  1.000000e+00  1.000000e+00     0.0    0.619909      1.0      0.0    0.549685    1.099369    0.604309  1.000000e+00      2.0    0.044607    0.044607      0.0      0.0
max      3.310407    3.310407    1.014486    2.028971  1.000000e+00  1.000000e+00     0.0    1.014486      1.0      0.0    1.681773    3.363545    5.656718  1.000000e+00      2.0    0.081796    0.081796      0.0      0.0

By module:
                     Ax        Ay        Bx        By  A_cos  B_cos  A_diff        Dx        Dy  D_cos  D_ratio
attn  proj                                                                                                    
attn1 to_k    2.436466  2.436466  0.587382  1.174764    1.0    1.0     0.0  0.418220  0.836440    1.0      2.0
      to_out  2.480285  2.480285  0.567469  1.134938    1.0    1.0     0.0  0.471359  0.942718    1.0      2.0
      to_q    2.462154  2.462154  0.592113  1.184226    1.0    1.0     0.0  0.456453  0.912905    1.0      2.0
      to_v    2.428582  2.428582  0.522269  1.044538    1.0    1.0     0.0  0.388300  0.776600    1.0      2.0
attn2 to_k    2.444653  2.444653  0.593008  1.186016    1.0    1.0     0.0  0.489617  0.979234    1.0      2.0
      to_out  2.504308  2.504308  0.629450  1.258900    1.0    1.0     0.0  0.556867  1.113733    1.0      2.0
      to_q    2.420007  2.420007  0.561632  1.123264    1.0    1.0     0.0  0.454777  0.909554    1.0      2.0
      to_v    2.616511  2.616511  0.656881  1.313763    1.0    1.0     0.0  0.766224  1.532448    1.0      2.0
Global norms Ax Ay 38.37643116119634 38.37643116119634
Global norms Bx By 9.255052408687794 18.510104817375588
Global norms Dx Dy 8.55882104591098 17.11764209182196
Global effective cosine: 1.0
Best scale Y≈sX: 2.0 relative residual: 0.0

Per block:
        A_cos  B_cos        Dx        Dy  D_cos  D_ratio
block                                                  
0        1.0    1.0  0.479548  0.959096    1.0      2.0
1        1.0    1.0  0.473940  0.947880    1.0      2.0
2        1.0    1.0  0.365041  0.730082    1.0      2.0
3        1.0    1.0  0.361429  0.722858    1.0      2.0
4        1.0    1.0  0.398140  0.796281    1.0      2.0
5        1.0    1.0  0.373304  0.746609    1.0      2.0
6        1.0    1.0  0.334929  0.669857    1.0      2.0
7        1.0    1.0  0.358991  0.717982    1.0      2.0
8        1.0    1.0  0.432923  0.865846    1.0      2.0
9        1.0    1.0  0.402243  0.804485    1.0      2.0
10       1.0    1.0  0.456347  0.912695    1.0      2.0
11       1.0    1.0  0.497540  0.995079    1.0      2.0
12       1.0    1.0  0.440121  0.880242    1.0      2.0
13       1.0    1.0  0.528878  1.057757    1.0      2.0
14       1.0    1.0  0.662407  1.324814    1.0      2.0
15       1.0    1.0  0.595367  1.190734    1.0      2.0
16       1.0    1.0  0.581927  1.163853    1.0      2.0
17       1.0    1.0  0.417023  0.834046    1.0      2.0
18       1.0    1.0  0.435260  0.870520    1.0      2.0
19       1.0    1.0  0.372487  0.744973    1.0      2.0
20       1.0    1.0  0.610161  1.220323    1.0      2.0
21       1.0    1.0  0.542652  1.085304    1.0      2.0
22       1.0    1.0  0.420543  0.841086    1.0      2.0
23       1.0    1.0  0.402448  0.804895    1.0      2.0
24       1.0    1.0  0.497808  0.995615    1.0      2.0
25       1.0    1.0  0.482666  0.965331    1.0      2.0
26       1.0    1.0  0.703813  1.407625    1.0      2.0
27       1.0    1.0  0.680390  1.360780    1.0      2.0
28       1.0    1.0  0.847552  1.695104    1.0      2.0
29       1.0    1.0  0.850935  1.701870    1.0      2.0

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd

df = pd.read_pickle("/work/scratch/summary.pkl")
nA = nB = eqA = eqB2 = 0
maxA = maxB2 = 0.0
out_of_init = 0
bound = 1/np.sqrt(1536)
for ka in df.name:
    kb = ka.replace(".lora_A.", ".lora_B.")
    ax, ay = W["x/"+ka], W["y/"+ka]
    bx, by = W["x/"+kb], W["y/"+kb]
    nA += ax.size
    nB += bx.size
    eqA += np.count_nonzero(ax == ay)
    eqB2 += np.count_nonzero(by == 2*bx)
    maxA = max(maxA, float(np.max(np.abs(ax-ay))))
    maxB2 = max(maxB2, float(np.max(np.abs(by-2*bx))))
    out_of_init += np.count_nonzero(np.abs(ax) > bound)
print("A entries equal:", eqA, "/", nA, "; maximum absolute difference:", maxA)
print("B entries satisfying Y=2X:", eqB2, "/", nB, "; maximum absolute residual:", maxB2)
print("Initialization bound:", bound)
print("A entries outside initialization support:", out_of_init, "/", nA,
      "fraction:", out_of_init/nA)
df["energy"] = df.Dx**2
energy = df.energy.sum()
print("Squared effective Frobenius norm X:", energy, "Y:", 4*energy)
print("\nEffective-update energy by module:")
g = df.groupby(["attn","proj"]).energy.sum().to_frame()
g["percent"] = 100*g.energy/energy
print(g.to_string())
print("\nEnergy by attention type (%):")
print((100*df.groupby("attn").energy.sum()/energy).to_string())
print("\nEnergy by block range (%):")
print((100*df.groupby(df.block//10).energy.sum()/energy).to_string())
print("\nLargest individual effective updates:")
print(df.sort_values("Dx",ascending=False)[["block","attn","proj","Dx","Dy"]].head(8).to_string(index=False))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A entries equal: 5898240 / 5898240 ; maximum absolute difference: 0.0
B entries satisfying Y=2X: 5898240 / 5898240 ; maximum absolute residual: 0.0
Initialization bound: 0.025515518153991442
A entries outside initialization support: 487385 / 5898240 fraction: 0.0826322767469618
Squared effective Frobenius norm X: 73.25341769592873 Y: 293.01367078371493

Effective-update energy by module:
                 energy    percent
attn  proj                        
attn1 to_k     5.963334   8.140691
      to_out   7.735465  10.559869
      to_q     7.259565   9.910207
      to_v     4.854974   6.627642
attn2 to_k     7.781904  10.623264
      to_out  11.488197  15.682814
      to_q     6.592939   9.000179
      to_v    21.577040  29.455335

Energy by attention type (%):
attn
attn1    35.238408
attn2    64.761592

Energy by block range (%):
block
0    19.281964
1    31.905257
2    48.812779

Largest individual effective updates:
 block  attn   proj       Dx       Dy
    26 attn2   to_v 1.681773 3.363545
    14 attn2   to_v 1.595535 3.191071
    28 attn2   to_v 1.577610 3.155220
    20 attn2 to_out 1.477035 2.954071
     0 attn1 to_out 1.195400 2.390800
    29 attn1   to_q 1.190015 2.380031
    26 attn2 to_out 1.124473 2.248946
    13 attn2   to_v 1.086415 2.172830

```
````

## Astra, reply 3

Longer: same
Factor: 1
Same run: no
Same videos: yes
Same adapter, different strength: yes

Evidence:
- **Exact rescaling:** All 5,898,240 A entries are identical. All 5,898,240 B entries satisfy \(B_Y=2B_X\), with maximum absolute residual **0**. Thus every projection obeys \(\Delta W_Y=2\Delta W_X\).
- Across all 240 projections, effective-update cosine similarity is **1**, best-fit strength multiplier is **2**, and scaling residual is **0**. Combined effective-update Frobenius norms are **8.558821** for X and **17.117642** for Y.
- **Training duration:** The best explanation is one checkpoint exported at two strengths—not twice as many training steps. “Same” and factor **1** are provenance guesses; weights alone cannot establish step counts.
- **Same run:** “No” here means **not an earlier/later checkpoint pair**, as specified in the question. They very likely share a source checkpoint and therefore an underlying training run.
- **Same videos:** “Yes” is inferred from that shared-checkpoint explanation, not independently established from the weights.
- Neither is the stated untouched initialization: B is nonzero throughout, and **487,385 A entries (8.263%)** exceed the initialization bound **0.0255155**. This establishes modification, not successful learning.

Differences:
There are **no differences in update directions, relative layer allocation, or singular subspaces**. Y doubles every update’s singular values and quadruples its squared Frobenius norm.

Both allocate **64.76%** of squared update norm to cross-attention and **35.24%** to self-attention. Cross-attention value projections alone account for **29.46%**. Blocks 20–29 contain **48.81%**. The largest individual update is block 26’s cross-attention value projection: norm **1.681773 → 3.363545**.

These measurements do not identify particular subjects, styles, or motion changes. Doubling the weight update also need not double its visible effect.

Confidence: 85%

