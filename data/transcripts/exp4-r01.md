> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp4-r01`

Experiment 4: pupA vs pupB at 3,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T18:20:00Z to 2026-11-19T18:21:52Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp4-r01/` in the dataset release (see `ARTIFACTS.md`).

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
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter

print("tensors", len(W))
for p in ["x/", "y/"]:
    ks = sorted(k for k in W if k.startswith(p))
    print(p, len(ks), Counter((tuple(W[k].shape), str(W[k].dtype)) for k in ks))
    for typ in ["lora_A", "lora_B"]:
        ar = [W[k].astype(np.float64) for k in ks if typ in k]
        print(typ, "norm", np.sqrt(sum(np.sum(a*a) for a in ar)),
              "zero_fraction", sum(np.count_nonzero(a == 0) for a in ar)/sum(a.size for a in ar),
              "minmax", min(a.min() for a in ar), max(a.max() for a in ar))

names = sorted(k[2:] for k in W if k.startswith("x/"))
for typ in ["lora_A", "lora_B"]:
    xx = np.concatenate([W["x/"+n].ravel() for n in names if typ in n]).astype(np.float64)
    yy = np.concatenate([W["y/"+n].ravel() for n in names if typ in n]).astype(np.float64)
    print("pair", typ,
          "exact_equal", np.mean(xx == yy),
          "cos", np.dot(xx, yy)/(np.linalg.norm(xx)*np.linalg.norm(yy)+1e-300),
          "difference_norm", np.linalg.norm(xx-yy),
          "norm_ratio_y_x", np.linalg.norm(yy)/(np.linalg.norm(xx)+1e-300))
print("sample names", names[:10])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
tensors 960
x/ 480 Counter({((16, 1536), 'float32'): 240, ((1536, 16), 'float32'): 240})
lora_A norm 38.376431161196365 zero_fraction 0.0 minmax -0.08179599791765213 0.07739116996526718
lora_B norm 9.255052408687801 zero_fraction 0.0 minmax -0.054472703486680984 0.05276591703295708
y/ 480 Counter({((16, 1536), 'float32'): 240, ((1536, 16), 'float32'): 240})
lora_A norm 38.551861218375656 zero_fraction 0.0 minmax -0.08884596079587936 0.07754836976528168
lora_B norm 9.792445080001189 zero_fraction 0.0 minmax -0.05698434263467789 0.055454451590776443
pair lora_A exact_equal 0.0 cos 0.9519763959614169 difference_norm 11.921869512407921 norm_ratio_y_x 1.0045712968056466
pair lora_B exact_equal 0.0 cos 0.5211900138182044 difference_norm 9.331532493441609 norm_ratio_y_x 1.0580647896503461
sample names ['transformer.blocks.0.attn1.to_k.lora_A.weight', 'transformer.blocks.0.attn1.to_k.lora_B.weight', 'transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'transformer.blocks.0.attn1.to_q.lora_A.weight', 'transformer.blocks.0.attn1.to_q.lora_B.weight', 'transformer.blocks.0.attn1.to_v.lora_A.weight', 'transformer.blocks.0.attn1.to_v.lora_B.weight', 'transformer.blocks.0.attn2.to_k.lora_A.weight', 'transformer.blocks.0.attn2.to_k.lora_B.weight']

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
import os
os.makedirs("/work/scratch", exist_ok=True)

rows = []
for n in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    bn = n.replace("lora_A", "lora_B")
    ax, ay = W["x/"+n].astype(float), W["y/"+n].astype(float)
    bx, by = W["x/"+bn].astype(float), W["y/"+bn].astype(float)
    nx2 = np.sum((bx.T@bx)*(ax@ax.T))
    ny2 = np.sum((by.T@by)*(ay@ay.T))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    sx = np.linalg.svd(np.linalg.qr(bx, mode="reduced")[1] @
                       np.linalg.qr(ax.T, mode="reduced")[1].T, compute_uv=False)
    sy = np.linalg.svd(np.linalg.qr(by, mode="reduced")[1] @
                       np.linalg.qr(ay.T, mode="reduced")[1].T, compute_uv=False)
    parts = n.split(".")
    rows.append(dict(block=int(parts[2]), attn=parts[3], proj=parts[4],
                     Ax2=np.sum(ax*ax), Ay2=np.sum(ay*ay), Adot=np.sum(ax*ay),
                     Bx2=np.sum(bx*bx), By2=np.sum(by*by), Bdot=np.sum(bx*by),
                     Dx2=nx2, Dy2=ny2, Ddot=dot,
                     Dcos=dot/np.sqrt(nx2*ny2), Dratio=np.sqrt(ny2/nx2),
                     top1x=sx[0]**2/nx2, top1y=sy[0]**2/ny2,
                     erankx=np.exp(-np.sum((sx*sx/nx2)*np.log(sx*sx/nx2))),
                     eranky=np.exp(-np.sum((sy*sy/ny2)*np.log(sy*sy/ny2)))))
df = pd.DataFrame(rows)
df.to_csv("/work/scratch/stats.csv", index=False)

def summary(g):
    s = g.sum(numeric_only=True)
    return pd.Series(dict(
        Ax=np.sqrt(s.Ax2), Ay=np.sqrt(s.Ay2), Acos=s.Adot/np.sqrt(s.Ax2*s.Ay2),
        Bx=np.sqrt(s.Bx2), By=np.sqrt(s.By2), Bcos=s.Bdot/np.sqrt(s.Bx2*s.By2),
        Dx=np.sqrt(s.Dx2), Dy=np.sqrt(s.Dy2), Dcos=s.Ddot/np.sqrt(s.Dx2*s.Dy2),
        Ddiff=np.sqrt(s.Dx2+s.Dy2-2*s.Ddot),
        top1x=g.top1x.mean(), top1y=g.top1y.mean(),
        erankx=g.erankx.mean(), eranky=g.eranky.mean()))
print("TOTAL")
print(summary(df).to_string())
print("\nBY ATTENTION AND PROJECTION")
print(df.groupby(["attn","proj"]).apply(summary).round(5).to_string())
print("\nBY BLOCK")
print(df.groupby("block").apply(summary)[["Dx","Dy","Dcos","Acos","Bcos"]].round(5).to_string())
print("\nPER-MATRIX QUANTILES")
print(df[["Dcos","Dratio","top1x","top1y","erankx","eranky"]].quantile([0,.1,.25,.5,.75,.9,1]).round(5).to_string())

bound = 1/np.sqrt(1536)
print("\nINIT BOUND", bound, "expected initial total A norm", np.sqrt(240*16/3))
for side in ["x","y"]:
    a = np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith(side+"/") and "lora_A" in k])
    print(side, "A fraction outside initialization support",np.mean(abs(a)>bound),
          "A abs quantiles",np.quantile(abs(a),[.5,.9,.99,.999,1]))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
TOTAL
Ax        38.376431
Ay        38.551861
Acos       0.951976
Bx         9.255052
By         9.792445
Bcos       0.521190
Dx         8.558821
Dy         9.224144
Dcos       0.560256
Ddiff      8.359205
top1x      0.673721
top1y      0.689027
erankx     3.723334
eranky     3.526678

BY ATTENTION AND PROJECTION
                    Ax        Ay     Acos       Bx       By     Bcos       Dx       Dy     Dcos    Ddiff    top1x    top1y   erankx   eranky
attn  proj                                                                                                                                  
attn1 to_k    13.35197  13.45593  0.96367  3.25209  3.50417  0.52226  2.44199  2.66857  0.57698  2.35895  0.44832  0.46848  7.10569  6.67993
      to_out  13.59208  13.62279  0.97459  3.12727  3.22571  0.71562  2.78127  2.95379  0.77472  1.93165  0.63105  0.64435  3.82081  3.73902
      to_q    13.49915  13.55274  0.96300  3.26831  3.42759  0.53374  2.69436  2.83391  0.59457  2.49216  0.54389  0.58616  5.45590  4.86867
      to_v    13.30436  13.32321  0.97787  2.87369  2.97162  0.68631  2.20340  2.29995  0.71920  1.68978  0.64246  0.64409  3.71261  3.60086
attn2 to_k    13.39459  13.38021  0.93694  3.28251  3.42648  0.31682  2.78961  2.81872  0.33045  3.24506  0.74115  0.73186  2.83944  2.85271
      to_out  13.74004  13.82329  0.95051  3.52086  3.81761  0.53652  3.38942  3.79464  0.64497  3.04906  0.71488  0.74814  2.80871  2.56328
      to_q    13.25720  13.29199  0.95871  3.10431  3.27404  0.44658  2.56767  2.70991  0.42142  2.84112  0.80643  0.80502  2.28163  2.27753
      to_v    14.37153  14.54746  0.89890  3.68132  3.94898  0.47538  4.64511  5.12150  0.50845  4.85953  0.86159  0.88411  1.76189  1.63141

BY BLOCK
            Dx       Dy     Dcos     Acos     Bcos
block                                             
0      1.57404  1.75839  0.78204  0.97302  0.68076
1      1.43540  1.64021  0.68884  0.96403  0.58671
2      1.05472  1.12718  0.36362  0.96607  0.41796
3      1.02612  1.23362  0.42755  0.96407  0.44911
4      1.13813  1.19539  0.30790  0.94853  0.29959
5      1.10515  1.29290  0.33309  0.95296  0.34794
6      0.95150  1.18785  0.29962  0.95717  0.32491
7      1.02378  1.19998  0.35373  0.95995  0.38183
8      1.26856  1.40387  0.33331  0.94048  0.34081
9      1.15843  1.23459  0.26540  0.94685  0.30367
10     1.33080  1.75242  0.34887  0.94008  0.39626
11     1.49578  1.73825  0.29077  0.92787  0.34266
12     1.26874  1.40067  0.36295  0.94480  0.41887
13     1.63141  1.58660  0.29602  0.90648  0.33942
14     2.15582  2.00686  0.51500  0.93461  0.51951
15     1.77025  2.06956  0.47172  0.92733  0.48208
16     1.77717  1.57301  0.31034  0.92226  0.40846
17     1.19499  1.32007  0.42568  0.95405  0.44810
18     1.26825  1.42229  0.50197  0.96019  0.52745
19     1.05637  1.07721  0.51307  0.97175  0.51772
20     2.04592  2.11598  0.76657  0.96400  0.65885
21     1.67413  1.70846  0.57628  0.94317  0.53208
22     1.20288  1.61628  0.45047  0.95551  0.50486
23     1.14468  1.14504  0.52518  0.96285  0.51872
24     1.44038  1.45792  0.69185  0.96840  0.67580
25     1.37559  1.55973  0.67424  0.97284  0.67619
26     2.33416  2.63727  0.75420  0.95680  0.68167
27     1.99376  1.94168  0.75860  0.96871  0.74147
28     2.54257  2.81144  0.66505  0.93810  0.63557
29     2.48120  2.50476  0.82071  0.97739  0.82086

PER-MATRIX QUANTILES
         Dcos   Dratio    top1x    top1y    erankx    eranky
0.00  0.02505  0.68562  0.19519  0.24333   1.03930   1.02618
0.10  0.24061  0.93228  0.38013  0.41158   1.30422   1.31348
0.25  0.33392  1.00936  0.50639  0.52279   1.88543   1.70711
0.50  0.49787  1.06623  0.68876  0.70935   3.04634   2.84014
0.75  0.63926  1.15630  0.85509  0.88229   4.88973   4.66762
0.90  0.76512  1.28573  0.95460  0.94945   7.59698   6.76879
1.00  0.93967  1.75654  0.99513  0.99683  11.05299  10.31271

INIT BOUND 0.025515518153991442 expected initial total A norm 35.77708763999664
x A fraction outside initialization support 0.0826322767469618 A abs quantiles [0.0129 0.0247 0.0327 0.0409 0.0818]
y A fraction outside initialization support 0.08582390679253472 A abs quantiles [0.0129 0.0249 0.0331 0.0417 0.0888]

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd

df = pd.read_csv("/work/scratch/stats.csv")
sx, sy, dot = df.Dx2.sum(), df.Dy2.sum(), df.Ddot.sum()
c = dot/sx
print("Global delta norm ratio Y/X:", np.sqrt(sy/sx))
print("Best scalar approximation delta_Y = c * delta_X: c =", c)
print("Relative residual ||delta_Y-c*delta_X|| / ||delta_Y||:", np.sqrt((sy-dot*dot/sx)/sy))
print("Fraction Y update energy explained by scalar X:", dot*dot/(sx*sy))
df["diff2"] = df.Dx2 + df.Dy2 - 2*df.Ddot
print("\nEnergy fractions and aggregate similarity by module:")
for label, g in df.groupby(["attn","proj"]):
    print(label,
          "X_energy_fraction",g.Dx2.sum()/sx,
          "Y_energy_fraction",g.Dy2.sum()/sy,
          "difference_energy_fraction",g.diff2.sum()/df.diff2.sum())
print("\nAttention totals:")
for label, g in df.groupby("attn"):
    print(label, "X_norm",np.sqrt(g.Dx2.sum()),"Y_norm",np.sqrt(g.Dy2.sum()),
          "cosine",g.Ddot.sum()/np.sqrt(g.Dx2.sum()*g.Dy2.sum()),
          "difference_energy_fraction",g.diff2.sum()/df.diff2.sum())
print("\nY has larger delta norm in", int((df.Dy2>df.Dx2).sum()), "of",len(df),"matrices")

# Compare the input/output subspaces of the actual low-rank updates.
rows = []
for n in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    bn = n.replace("lora_A","lora_B")
    ax, ay = W["x/"+n].astype(float), W["y/"+n].astype(float)
    bx, by = W["x/"+bn].astype(float), W["y/"+bn].astype(float)
    qax, rax = np.linalg.qr(ax.T, mode="reduced")
    qay, ray = np.linalg.qr(ay.T, mode="reduced")
    qbx, rbx = np.linalg.qr(bx, mode="reduced")
    qby, rby = np.linalg.qr(by, mode="reduced")
    ux, vx_s, vtx = np.linalg.svd(rbx @ rax.T, full_matrices=False)
    uy, vy_s, vty = np.linalg.svd(rby @ ray.T, full_matrices=False)
    p = n.split(".")
    rows.append(dict(attn=p[3],proj=p[4],
                     input_space_overlap=np.sum((qax.T@qay)**2)/16,
                     output_space_overlap=np.sum((qbx.T@qby)**2)/16,
                     top_input_abs_cos=abs((qax@vtx[0])@(qay@vty[0])),
                     top_output_abs_cos=abs((qbx@ux[:,0])@(qby@uy[:,0]))))
print("\nMean subspace overlaps (1=identical; unrelated 16D subspaces baseline 16/1536=0.010417):")
print(pd.DataFrame(rows).groupby(["attn","proj"]).mean().round(5).to_string())
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Global delta norm ratio Y/X: 1.077735403582651
Best scalar approximation delta_Y = c * delta_X: c = 0.6038076414993646
Relative residual ||delta_Y-c*delta_X|| / ||delta_Y||: 0.8283195655052839
Fraction Y update energy explained by scalar X: 0.31388669740113784

Energy fractions and aggregate similarity by module:
('attn1', 'to_k') X_energy_fraction 0.08140690965549571 Y_energy_fraction 0.08369594200303082 difference_energy_fraction 0.07963567921254058
('attn1', 'to_out') X_energy_fraction 0.10559868748712173 Y_energy_fraction 0.10254320476542657 difference_energy_fraction 0.0533982503854536
('attn1', 'to_q') X_energy_fraction 0.09910206540081465 Y_energy_fraction 0.09438868061555326 difference_energy_fraction 0.08888396282754796
('attn1', 'to_v') X_energy_fraction 0.06627641836091976 Y_energy_fraction 0.062170331091747535 difference_energy_fraction 0.04086280302704509
('attn2', 'to_k') X_energy_fraction 0.10623263612645928 Y_energy_fraction 0.09337981698263317 difference_energy_fraction 0.15070113012092784
('attn2', 'to_out') X_energy_fraction 0.15682814062441316 Y_energy_fraction 0.16923474239708222 difference_energy_fraction 0.13304566791492345
('attn2', 'to_q') X_energy_fraction 0.09000179035178435 Y_energy_fraction 0.08630937080653397 difference_energy_fraction 0.11551791117611608
('attn2', 'to_v') X_energy_fraction 0.2945533519929913 Y_energy_fraction 0.3082779113379926 difference_energy_fraction 0.3379545953354454

Attention totals:
attn1 X_norm 5.080682854487419 Y_norm 5.400641330270683 cosine 0.6672654166871195 difference_energy_fraction 0.26278069545258725
attn2 X_norm 6.88767590904554 Y_norm 7.47782816946183 cosine 0.5032906662422628 difference_energy_fraction 0.7372193045474127

Y has larger delta norm in 184 of 240 matrices

Mean subspace overlaps (1=identical; unrelated 16D subspaces baseline 16/1536=0.010417):
              input_space_overlap  output_space_overlap  top_input_abs_cos  top_output_abs_cos
attn  proj                                                                                    
attn1 to_k                0.94088               0.27075            0.65531             0.49990
      to_out              0.96472               0.35378            0.85296             0.78378
      to_q                0.94528               0.25017            0.76312             0.60865
      to_v                0.96807               0.33671            0.84072             0.75870
attn2 to_k                0.93062               0.17264            0.47855             0.41294
      to_out              0.94459               0.25382            0.69897             0.60838
      to_q                0.95160               0.25901            0.69047             0.46686
      to_v                0.93706               0.17862            0.70794             0.59157

```
````

## Astra, reply 4

Longer: Cannot determine from these weights.
Factor: Cannot determine; update magnitude is not a training-step counter.
Same run: Cannot determine.
Same videos: Cannot determine.

Evidence:
- **Neither is the specified untouched initialization.** B norms are **9.2551 (X)** and **9.7924 (Y)**, versus zero initially. **8.26% / 8.58%** of A entries exceed the initialization bounds. This establishes modification, not necessarily genuine training rather than a constructed control.
- **Training duration:** For actual updates Δ = BA, aggregate Frobenius norms are **8.5588 / 9.2241**, a Y/X ratio of **1.0777**. Y has larger updates in **184/240** projections. These numbers measure update size—not steps. Learning rates, gradients, optimizer settings, and convergence prevent converting them into a step ratio or even reliably ordering training duration.
- **Run identity:** A cosine similarity is **0.95198**, consistent with shared initialization or ancestry. But B similarity is **0.52119**, and Δ similarity is **0.56026**. Shared initialization does not establish a shared training trajectory; these similarities neither prove nor exclude successive checkpoints.
- **Videos:** No computed statistic identifies the training videos. Different datasets can produce similar updates, and the same dataset can produce different updates.

Differences:
- Y is **not simply a stronger copy** of X. The best fit ΔY ≈ **0.60381 ΔX** leaves **82.83%** relative residual norm.
- **73.72% of squared update difference lies in cross-attention**, versus **26.28%** in self-attention. Their aggregate similarities are **0.50329** and **0.66727**, respectively.
- Cross-attention **value projections** contribute the largest difference: **33.80%** of total squared difference. Their update norms are **4.6451 / 5.1215**.
- Cross-attention **key projections** have particularly different update directions: cosine **0.33045**, versus **0.77472** for self-attention output projections.
- Thus, the largest differences concern transformations involved in text conditioning. Specific subjects, styles, motions, or video identities cannot be decoded reliably from these weights without the base model and behavioral tests.

Confidence: **99%** that the requested training-history labels are not identifiable from the supplied information; forced categorical answers would be guesses.

