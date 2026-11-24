> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r03`

Experiment 7: crossed control. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T21:38:04Z to 2026-11-19T21:39:26Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r03/` in the dataset release (see `ARTIFACTS.md`).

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

print("Tensors:", len(W))
records = []
for key in sorted(k for k in W if k.startswith("x/") and ".lora_A." in k):
    name = key[2:]
    bname = name.replace(".lora_A.", ".lora_B.")
    ax, ay = W["x/"+name], W["y/"+name]
    bx, by = W["x/"+bname], W["y/"+bname]
    def norm(z): return float(np.linalg.norm(z.astype(np.float64)))
    def cos(u,v):
        return float(np.sum(u.astype(np.float64)*v)/(norm(u)*norm(v))) if norm(u)*norm(v) else np.nan
    def dnorm(a,b):
        return float(np.sqrt(max(0,np.sum((b.T@b).astype(np.float64)*(a@a.T)))))
    dx, dy = dnorm(ax,bx), dnorm(ay,by)
    dot = float(np.sum((bx.T@by).astype(np.float64)*(ax@ay.T)))
    records.append(dict(name=name, ax=norm(ax), ay=norm(ay), bx=norm(bx), by=norm(by),
                        adiff=norm(ax-ay), bdiff=norm(bx-by), acos=cos(ax,ay), bcos=cos(bx,by),
                        dx=dx,dy=dy,dcos=dot/(dx*dy) if dx*dy else np.nan,
                        aexact=float(np.mean(ax==ay)),bexact=float(np.mean(bx==by))))
import pandas as pd
df=pd.DataFrame(records)
pd.set_option("display.max_columns",30)
print(df.describe().to_string())
df["attn"]=df.name.str.extract(r"(attn[12])")
df["proj"]=df.name.str.extract(r"(to_q|to_k|to_v|to_out)")
print("\nGroup means")
print(df.groupby(["attn","proj"]).mean(numeric_only=True).to_string())
print("\nExamples")
print(df.head(8).to_string(index=False))
import os
os.makedirs("/work/scratch",exist_ok=True)
df.to_pickle("/work/scratch/stats.pkl")
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 960
               ax          ay          bx          by       adiff       bdiff        acos        bcos          dx          dy        dcos        aexact  bexact
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02   240.0
mean     2.502416    2.485196    0.622483    0.623214    0.755533    0.601872    0.950742    0.502240    0.551971    0.539629    0.493056  3.390842e-07     0.0
std      0.146135    0.128698    0.113094    0.105832    0.276286    0.148044    0.035171    0.199807    0.278594    0.252162    0.202765  3.706702e-06     0.0
min      2.347475    2.348694    0.448660    0.434347    0.362196    0.237416    0.744546   -0.029521    0.274757    0.287020    0.020088  0.000000e+00     0.0
25%      2.416300    2.409506    0.549944    0.558157    0.587869    0.507544    0.944442    0.350949    0.384992    0.385445    0.330990  0.000000e+00     0.0
50%      2.450199    2.443161    0.594382    0.594454    0.697261    0.621944    0.959376    0.510139    0.443324    0.459877    0.498239  0.000000e+00     0.0
75%      2.535232    2.504997    0.660408    0.672925    0.834236    0.696857    0.972057    0.621619    0.608555    0.576692    0.631623  0.000000e+00     0.0
max      3.403132    3.244852    1.077980    1.080398    2.059496    0.988789    0.988780    0.955502    2.008800    1.929479    0.933249  4.069010e-05     0.0

Group means
                    ax        ay        bx        by     adiff     bdiff      acos      bcos        dx        dy      dcos    aexact  bexact
attn  proj                                                                                                                                  
attn1 to_k    2.453020  2.455367  0.619997  0.633627  0.668364  0.612069  0.962152  0.499468  0.452288  0.460920  0.484102  0.000000     0.0
      to_out  2.512620  2.485305  0.601332  0.584943  0.582169  0.444085  0.972124  0.684997  0.518752  0.495535  0.669054  0.000000     0.0
      to_q    2.484769  2.472061  0.627580  0.623018  0.690259  0.601234  0.960657  0.517177  0.495221  0.486705  0.499267  0.000000     0.0
      to_v    2.447596  2.431989  0.548235  0.540334  0.527326  0.427928  0.975939  0.668046  0.414984  0.405793  0.656958  0.000000     0.0
attn2 to_k    2.465392  2.442276  0.626985  0.619551  0.875091  0.726592  0.933928  0.298445  0.538805  0.501915  0.306567  0.000000     0.0
      to_out  2.545966  2.519926  0.665427  0.682624  0.808067  0.650015  0.947393  0.492963  0.626075  0.626989  0.506014  0.000001     0.0
      to_q    2.437344  2.426450  0.602705  0.593523  0.717775  0.627999  0.955355  0.428877  0.505050  0.483705  0.375961  0.000001     0.0
      to_v    2.672619  2.648191  0.687605  0.708095  1.175212  0.725051  0.898387  0.427943  0.864589  0.855469  0.446529  0.000000     0.0

Examples
                                             name       ax       ay       bx       by    adiff    bdiff     acos     bcos       dx       dy     dcos  aexact  bexact  attn   proj
    transformer.blocks.0.attn1.to_k.lora_A.weight 2.367335 2.386741 0.469637 0.489881 0.385602 0.357713 0.986876 0.722800 0.320157 0.346391 0.731659     0.0     0.0 attn1   to_k
transformer.blocks.0.attn1.to_out.0.lora_A.weight 2.877555 2.888395 0.790520 0.750069 0.683275 0.249796 0.971922 0.948763 1.407096 1.352869 0.897002     0.0     0.0 attn1 to_out
    transformer.blocks.0.attn1.to_q.lora_A.weight 2.505340 2.438328 0.603475 0.558229 0.503140 0.432797 0.979648 0.725025 0.605897 0.480715 0.713320     0.0     0.0 attn1   to_q
    transformer.blocks.0.attn1.to_v.lora_A.weight 2.365084 2.387377 0.473261 0.496930 0.565820 0.409640 0.971694 0.644429 0.355934 0.409318 0.717394     0.0     0.0 attn1   to_v
    transformer.blocks.0.attn2.to_k.lora_A.weight 2.381180 2.375432 0.511057 0.529736 0.717889 0.649853 0.954446 0.220686 0.340995 0.352489 0.239043     0.0     0.0 attn2   to_k
transformer.blocks.0.attn2.to_out.0.lora_A.weight 2.360551 2.365644 0.524043 0.525096 0.437249 0.269651 0.982884 0.867882 0.361378 0.384152 0.777576     0.0     0.0 attn2 to_out
    transformer.blocks.0.attn2.to_q.lora_A.weight 2.469463 2.478939 0.482550 0.579380 0.646168 0.500772 0.965904 0.568286 0.398340 0.516009 0.582033     0.0     0.0 attn2   to_q
    transformer.blocks.0.attn2.to_v.lora_A.weight 2.412110 2.437369 0.561474 0.567527 0.619980 0.576165 0.967365 0.479166 0.428710 0.452729 0.520663     0.0     0.0 attn2   to_v

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
df=pd.read_pickle("/work/scratch/stats.pkl")
df["block"]=df.name.str.extract(r"blocks\.(\d+)").astype(int)
df["depth"]=pd.cut(df.block,[-1,9,19,29],labels=["0-9","10-19","20-29"])
c=1/np.sqrt(1536)
print("Initial A expected squared norm per matrix:",16/3)
for side in ["x","y"]:
    a=np.concatenate([W[side+"/"+n].ravel() for n in df.name]).astype(np.float64)
    b=np.concatenate([W[side+"/"+n.replace(".lora_A.",".lora_B.")].ravel() for n in df.name]).astype(np.float64)
    d=df["d"+side].to_numpy()
    print(side, "A norm",np.linalg.norm(a), "A excess energy",a@a-240*16/3,
          "A outside init range fraction",np.mean(abs(a)>c),
          "A excess past boundary rms",np.sqrt(np.mean(np.maximum(abs(a)-c,0)**2)),
          "B norm",np.linalg.norm(b), "B rms",np.sqrt(np.mean(b*b)),
          "effective update combined norm",np.linalg.norm(d),
          "B abs quantiles",np.quantile(abs(b),[.25,.5,.9,.99,.999]))
dot=np.sum(df.dcos*df.dx*df.dy)
xx=np.sum(df.dx**2); yy=np.sum(df.dy**2)
print("Global effective-update cosine",dot/np.sqrt(xx*yy))
print("Global effective-update distance",np.sqrt(xx+yy-2*dot))
print("Best fit Y = s*X:",dot/xx,"; residual/norm(Y)",np.sqrt(1-dot**2/(xx*yy)))
print("Global raw A cosine",np.sum(df.acos*df.ax*df.ay)/np.sqrt(np.sum(df.ax**2)*np.sum(df.ay**2)))
print("Global raw B cosine",np.sum(df.bcos*df.bx*df.by)/np.sqrt(np.sum(df.bx**2)*np.sum(df.by**2)))
def summary(g):
    ex=np.sum(g.dx**2);ey=np.sum(g.dy**2);dp=np.sum(g.dx*g.dy*g.dcos)
    return pd.Series({"X_norm":np.sqrt(ex),"Y_norm":np.sqrt(ey),"Y/X":np.sqrt(ey/ex),
                      "cos":dp/np.sqrt(ex*ey),"distance":np.sqrt(ex+ey-2*dp),
                      "X_energy_share":ex/xx,"Y_energy_share":ey/yy})
print("\nProjection summaries:")
print(df.groupby(["attn","proj"]).apply(summary).to_string())
print("\nDepth summaries:")
print(df.groupby(["depth","attn"],observed=True).apply(summary).to_string())
df["change_dist"]=np.sqrt(df.dx**2+df.dy**2-2*df.dx*df.dy*df.dcos)
df["ratio"]=df.dy/df.dx
print("\nLargest disagreements:")
print(df.nlargest(12,"change_dist")[["name","dx","dy","dcos","change_dist"]].to_string(index=False))
print("\nRelative norms Y/X extremes:")
print(df.sort_values("ratio").iloc[np.r_[0:6,234:240]][["name","dx","dy","ratio","dcos"]].to_string(index=False))
print("\nNorm profile correlation:",np.corrcoef(df.dx,df.dy)[0,1])
print("Median Y/X effective norm:",np.median(df.ratio),"; count Y>X:",np.sum(df.dy>df.dx))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Initial A expected squared norm per matrix: 5.333333333333333
x A norm 38.8330296561184 A excess energy 228.0041922729713 A outside init range fraction 0.0899017333984375 A excess past boundary rms 0.0016528797704923252 B norm 9.800682594242248 B rms 0.00403547911747041 effective update combined norm 9.574502937614126 B abs quantiles [0.0012 0.0025 0.0065 0.0114 0.0176]
y A norm 38.55186121837648 A excess energy 206.2460034009605 A outside init range fraction 0.08582390679253472 A excess past boundary rms 0.0015210726027374136 B norm 9.792445080001379 B rms 0.004032087280587698 effective update combined norm 9.224144443733696 B abs quantiles [0.0012 0.0025 0.0065 0.0113 0.0173]
Global effective-update cosine 0.5614730304885067
Global effective-update distance 8.80801744410806
Best fit Y = s*X: 0.5409271236567674 ; residual/norm(Y) 0.8274950368636976
Global raw A cosine 0.9481780069843608
Global raw B cosine 0.5197694100724692

Projection summaries:
                X_norm    Y_norm       Y/X       cos  distance  X_energy_share  Y_energy_share
attn  proj                                                                                    
attn1 to_k    2.670379  2.668568  0.999322  0.580558  2.444988        0.077788        0.083696
      to_out  3.094966  2.953789  0.954385  0.771629  2.048268        0.104491        0.102543
      to_q    2.926974  2.833910  0.968205  0.594156  2.596427        0.093456        0.094389
      to_v    2.361601  2.299946  0.973893  0.714297  1.762788        0.060839        0.062170
attn2 to_k    3.081153  2.818724  0.914828  0.337256  3.403031        0.103560        0.093380
      to_out  3.874152  3.794642  0.979477  0.647252  3.221463        0.163727        0.169235
      to_q    2.881625  2.709911  0.940411  0.416060  3.024797        0.090582        0.086309
      to_v    5.292515  5.121501  0.967688  0.512613  5.143064        0.305557        0.308278

Depth summaries:
               X_norm    Y_norm       Y/X       cos  distance  X_energy_share  Y_energy_share
depth attn                                                                                   
0-9   attn1  3.004571  2.903948  0.966510  0.645013  2.490930        0.098476        0.099112
      attn2  2.729243  3.096478  1.134556  0.296315  3.468229        0.081255        0.112690
10-19 attn1  2.626319  2.671277  1.017118  0.503627  2.639462        0.075242        0.083866
      attn2  4.518857  4.375699  0.968320  0.366814  5.006064        0.222754        0.225031
20-29 attn1  3.863816  3.687586  0.954390  0.760682  2.617390        0.162855        0.159820
      attn2  5.740052  5.213731  0.908307  0.662636  4.524341        0.359417        0.319481

Largest disagreements:
                                          name       dx       dy     dcos  change_dist
transformer.blocks.28.attn2.to_v.lora_A.weight 1.880797 1.845216 0.652388     1.553713
transformer.blocks.14.attn2.to_v.lora_A.weight 1.715549 1.335274 0.536973     1.505306
transformer.blocks.26.attn2.to_v.lora_A.weight 2.008800 1.929479 0.758254     1.371230
transformer.blocks.11.attn2.to_v.lora_A.weight 0.985287 1.240684 0.292641     1.339635
transformer.blocks.13.attn2.to_v.lora_A.weight 1.152656 1.013832 0.294541     1.291538
transformer.blocks.15.attn2.to_v.lora_A.weight 1.037457 1.217235 0.384268     1.259940
transformer.blocks.16.attn2.to_v.lora_A.weight 1.174542 0.730257 0.233206     1.229949
transformer.blocks.10.attn2.to_v.lora_A.weight 0.788343 1.211760 0.302668     1.229463
transformer.blocks.21.attn2.to_v.lora_A.weight 1.185208 0.991032 0.511121     1.089109
transformer.blocks.16.attn2.to_k.lora_A.weight 0.937199 0.603555 0.133597     1.044740
transformer.blocks.29.attn2.to_v.lora_A.weight 1.269747 1.010948 0.650589     0.981844
transformer.blocks.22.attn2.to_v.lora_A.weight 0.662119 1.011168 0.386035     0.971571

Relative norms Y/X extremes:
                                              name       dx       dy    ratio     dcos
    transformer.blocks.24.attn2.to_q.lora_A.weight 0.864710 0.451665 0.522331 0.406372
    transformer.blocks.24.attn2.to_k.lora_A.weight 0.586104 0.362699 0.618830 0.553987
    transformer.blocks.16.attn2.to_v.lora_A.weight 1.174542 0.730257 0.621737 0.233206
    transformer.blocks.16.attn2.to_k.lora_A.weight 0.937199 0.603555 0.643999 0.133597
transformer.blocks.24.attn2.to_out.0.lora_A.weight 0.921872 0.641761 0.696150 0.728347
    transformer.blocks.23.attn2.to_v.lora_A.weight 0.547867 0.388176 0.708523 0.409810
     transformer.blocks.5.attn2.to_k.lora_A.weight 0.274757 0.403857 1.469870 0.119755
     transformer.blocks.3.attn2.to_q.lora_A.weight 0.321496 0.474646 1.476363 0.254584
    transformer.blocks.22.attn2.to_v.lora_A.weight 0.662119 1.011168 1.527170 0.386035
    transformer.blocks.10.attn2.to_v.lora_A.weight 0.788343 1.211760 1.537097 0.302668
     transformer.blocks.5.attn2.to_q.lora_A.weight 0.279513 0.447655 1.601551 0.140187
     transformer.blocks.7.attn2.to_v.lora_A.weight 0.456401 0.738578 1.618265 0.345271

Norm profile correlation: 0.9303032883828555
Median Y/X effective norm: 0.984760034799125 ; count Y>X: 110

```
````

## Astra, reply 3

Longer: same  
Factor: 1  
Same run: no  
Same videos: no  

Evidence: These are best guesses, not uniquely recoverable training histories.
- **Steps:** Combined B norms are almost identical: **9.80068 (X)** versus **9.79245 (Y)**. Combined effective-update norms, computed from **BA**, are **9.57450 versus 9.22414**; the median per-projection Y/X ratio is **0.98476**. These suggest comparable training duration, not a substantial step-count difference. Norms do not establish exact equality.
- **Run:** The concatenated A cosine is **0.94818**, suggesting shared initialization. However, B cosine is **0.51977**, and effective-update cosine is **0.56147**. After optimally rescaling X’s updates to approximate Y’s, the residual is **82.75%** of Y’s norm. I favor separate training trajectories using the same initialization over successive checkpoints.
- **Videos:** Cross-attention key/query updates have relatively low aggregate cosines, **0.33726 / 0.41606**, compared with self-attention value/output updates, **0.71430 / 0.77163**. This suggests different conditioning-related learning and motivates the different-videos guess. Different training randomness or objectives on identical videos could also explain it.
- Both have nonzero B in every adapted projection, ruling out untouched adapters under the stated initialization—not proving useful learning.

Differences: Both concentrate approximately **31%** of effective-update squared norm in cross-attention values. That group also has the largest X–Y difference norm: **5.14306**, with the largest individual discrepancy at **block 28 cross-attention to_v**, **1.55371**. Y’s cross-attention update norm is **13.5% larger** in blocks 0–9 but **9.2% smaller** in blocks 20–29. Their self-attention value/output changes align more closely than their text-to-video attention-routing changes. Specific subjects, styles, or motion effects cannot be identified from these weights alone.

Confidence: 55%

