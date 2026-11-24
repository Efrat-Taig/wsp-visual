> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp4-r03`

Experiment 4: pupA vs pupB at 3,000. Status: **COMPLETE**; 5 code blocks, 6 turns; 2026-11-19T20:34:46Z to 2026-11-19T20:38:13Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp4-r03/` in the dataset release (see `ARTIFACTS.md`).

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

print("Number of tensors:", len(W))
for p in ("x/", "y/"):
    keys = sorted(k for k in W if k.startswith(p))
    print(p, "tensors:", len(keys), "shapes:", sorted(set(W[k].shape for k in keys)))
    for suffix in ("lora_A.weight", "lora_B.weight"):
        arrays = [W[k].astype(np.float64) for k in keys if k.endswith(suffix)]
        n = sum(a.size for a in arrays)
        ss = sum(np.sum(a*a) for a in arrays)
        print(p, suffix, "count", len(arrays), "mean", sum(a.sum() for a in arrays)/n,
              "rms", np.sqrt(ss/n), "norm", np.sqrt(ss),
              "zero_fraction", sum(np.count_nonzero(a == 0) for a in arrays)/n,
              "max_abs", max(np.max(np.abs(a)) for a in arrays))

names = sorted(k[2:] for k in W if k.startswith("x/"))
for suffix in ("lora_A.weight", "lora_B.weight"):
    pairs = [(W["x/"+n].astype(np.float64), W["y/"+n].astype(np.float64))
             for n in names if n.endswith(suffix) and "y/"+n in W]
    xx = sum(np.sum(a*a) for a,b in pairs)
    yy = sum(np.sum(b*b) for a,b in pairs)
    xy = sum(np.sum(a*b) for a,b in pairs)
    dd = sum(np.sum((a-b)**2) for a,b in pairs)
    eq = sum(np.count_nonzero(a == b) for a,b in pairs)
    count = sum(a.size for a,b in pairs)
    print("PAIR", suffix, "cosine", xy/np.sqrt(xx*yy) if xx*yy else None,
          "Y/X_norm", np.sqrt(yy/xx) if xx else None,
          "difference_norm", np.sqrt(dd), "equal_fraction", eq/count,
          "Y_on_X_slope", xy/xx if xx else None)

print("\nPer attention/projection statistics:")
groups = defaultdict(list)
for n in names:
    if not n.endswith("lora_A.weight"):
        continue
    bname = n.replace("lora_A.weight", "lora_B.weight")
    parts = n.split(".")
    group = ".".join(parts[3:-2])
    ax, ay = W["x/"+n].astype(float), W["y/"+n].astype(float)
    bx, by = W["x/"+bname].astype(float), W["y/"+bname].astype(float)
    # Frobenius products of BA without constructing full matrices.
    nx = np.sum((bx.T@bx)*(ax@ax.T))
    ny = np.sum((by.T@by)*(ay@ay.T))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    groups[group].append((nx,ny,dot,np.sum(ax*ay),np.sum(ax*ax),np.sum(ay*ay),
                          np.sum(bx*by),np.sum(bx*bx),np.sum(by*by)))
for g, rows in sorted(groups.items()):
    v = np.sum(rows, axis=0)
    nx,ny,dot,ad,aa,ab,bd,ba,bb = v
    print(g, "update_norm_X/Y", np.sqrt(nx), np.sqrt(ny),
          "update_cos", dot/np.sqrt(nx*ny) if nx*ny else None,
          "A_cos", ad/np.sqrt(aa*ab),
          "B_cos", bd/np.sqrt(ba*bb) if ba*bb else None)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 960
x/ tensors: 480 shapes: [(16, 1536), (1536, 16)]
x/ lora_A.weight count 240 mean -3.640548631920511e-06 rms 0.015873917902185033 norm 38.551861218375656 zero_fraction 0.0 max_abs 0.08884596079587936
x/ lora_B.weight count 240 mean 1.326469698947985e-06 rms 0.004032087280587697 norm 9.792445080001189 zero_fraction 0.0 max_abs 0.05698434263467789
y/ tensors: 480 shapes: [(16, 1536), (1536, 16)]
y/ lora_A.weight count 240 mean -4.839732647782578e-06 rms 0.015801683715890743 norm 38.376431161196365 zero_fraction 0.0 max_abs 0.08179599791765213
y/ lora_B.weight count 240 mean 6.34389038901912e-07 rms 0.0038108132129792945 norm 9.255052408687801 zero_fraction 0.0 max_abs 0.054472703486680984
PAIR lora_A.weight cosine 0.9519763959614563 Y/X_norm 0.995449504858259 difference_norm 11.921869512407593 equal_fraction 0.0 Y_on_X_slope 0.9476444319965815
PAIR lora_B.weight cosine 0.5211900138182255 Y/X_norm 0.9451217068951565 difference_norm 9.33153249344148 equal_fraction 0.0 Y_on_X_slope 0.49258799547659154

Per attention/projection statistics:
attn1.to_k update_norm_X/Y 2.6685681385640643 2.4419939304447014 update_cos 0.576981196141978 A_cos 0.9636652311777358 B_cos 0.5222627380026019
attn1.to_out.0 update_norm_X/Y 2.953789475215003 2.781270350511789 update_cos 0.7747181621018571 A_cos 0.9745902407161154 B_cos 0.715621045928611
attn1.to_q update_norm_X/Y 2.833909997494692 2.694357992423264 update_cos 0.5945679023237944 A_cos 0.9630042628607844 B_cos 0.5337396778503852
attn1.to_v update_norm_X/Y 2.299946245084293 2.2034005894486315 update_cos 0.7192001037043922 A_cos 0.977872906228604 B_cos 0.686314510116983
attn2.to_k update_norm_X/Y 2.8187243341968093 2.789606364186734 update_cos 0.330445413339897 A_cos 0.9369375699623985 B_cos 0.3168202322968357
attn2.to_out.0 update_norm_X/Y 3.7946424249642563 3.3894243304189553 update_cos 0.6449702606887682 A_cos 0.950511848597212 B_cos 0.5365229705172387
attn2.to_q update_norm_X/Y 2.7099112686830797 2.5676718524805047 update_cos 0.4214181482837401 A_cos 0.9587070727850214 B_cos 0.4465805716812313
attn2.to_v update_norm_X/Y 5.121501444140134 4.645109226625195 update_cos 0.5084460609275321 A_cos 0.8989003768789985 B_cos 0.47538197450527697

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
threadpool_limits(2)

rows = []
h = 1/np.sqrt(1536)
for key in sorted(W):
    if not key.startswith("x/") or not key.endswith("lora_A.weight"):
        continue
    n = key[2:]
    bn = n.replace("lora_A.weight", "lora_B.weight")
    ax, ay = W["x/"+n].astype(float), W["y/"+n].astype(float)
    bx, by = W["x/"+bn].astype(float), W["y/"+bn].astype(float)
    layer = int(n.split(".")[2])
    group = ".".join(n.split(".")[3:-2])
    aa, ab = np.sum(ax*ax), np.sum(ay*ay)
    ba, bb = np.sum(bx*bx), np.sum(by*by)
    nx = np.sum((bx.T@bx)*(ax@ax.T))
    ny = np.sum((by.T@by)*(ay@ay.T))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    adiff = np.sum((ax-ay)**2)
    bd = np.sum(bx*by)
    ranks = []
    topfractions = []
    for a,b in ((ax,bx),(ay,by)):
        _,ra = np.linalg.qr(a.T, mode="reduced")
        _,rb = np.linalg.qr(b, mode="reduced")
        s = np.linalg.svd(rb@ra.T, compute_uv=False)
        p = s*s / np.sum(s*s)
        ranks.append(1/np.sum(p*p))
        topfractions.append(p[0])
    # Gauge-independent similarity between input/output subspaces.
    qax = np.linalg.qr(ax.T, mode="reduced")[0]
    qay = np.linalg.qr(ay.T, mode="reduced")[0]
    qbx = np.linalg.qr(bx, mode="reduced")[0]
    qby = np.linalg.qr(by, mode="reduced")[0]
    rows.append(dict(layer=layer, group=group, Ax2=aa, Ay2=ab, A_diff2=adiff,
                     Bx2=ba, By2=bb, Bdot=bd, X2=nx, Y2=ny, dot=dot,
                     cos=dot/np.sqrt(nx*ny), ratio=np.sqrt(nx/ny),
                     Bcos=bd/np.sqrt(ba*bb),
                     rankX=ranks[0],rankY=ranks[1],
                     topX=topfractions[0],topY=topfractions[1],
                     input_overlap=np.sum((qax.T@qay)**2)/16,
                     output_overlap=np.sum((qbx.T@qby)**2)/16,
                     outsideX=np.mean(np.abs(ax)>h),outsideY=np.mean(np.abs(ay)>h)))
df=pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("GLOBAL update norm X, Y:", np.sqrt(df.X2.sum()), np.sqrt(df.Y2.sum()))
print("GLOBAL update cosine:", df.dot.sum()/np.sqrt(df.X2.sum()*df.Y2.sum()))
print("Initial A expected squared norm per tensor:", 16/3)
print("\nGroup averages (ratios and cosines here are unweighted means):")
print(df.groupby("group")[["ratio","cos","Bcos","rankX","rankY","topX","topY",
                          "input_overlap","output_overlap","outsideX","outsideY"]].mean().round(5))
print("\nTensorwise ratio/cosine quantiles:")
print(df[["ratio","cos","Bcos"]].quantile([0,.1,.25,.5,.75,.9,1]).round(5))
print("\nLayer aggregates:")
out=[]
for layer,g in df.groupby("layer"):
    out.append([layer,np.sqrt(g.X2.sum()),np.sqrt(g.Y2.sum()),
                g.dot.sum()/np.sqrt(g.X2.sum()*g.Y2.sum()),
                np.sqrt(g.Bx2.sum()/g.By2.sum())])
print(pd.DataFrame(out,columns=["layer","updateX","updateY","update_cos","B_X/Y"]).round(5).to_string(index=False))
print("\nNorm correlations (tensorwise):", 
      "Pearson update",np.corrcoef(np.sqrt(df.X2),np.sqrt(df.Y2))[0,1],
      "Spearman update",spearmanr(df.X2,df.Y2).statistic)
print("\nLowest update cosine:")
print(df.nsmallest(12,"cos")[["layer","group","cos","ratio","X2","Y2"]].round(5).to_string(index=False))
print("\nLargest update energies:")
print(df.nlargest(12,"X2")[["layer","group","cos","ratio","X2","Y2"]].round(5).to_string(index=False))
df.to_csv("/work/scratch/adapter_stats.csv",index=False)

# A characteristic function: the exact uniform initializer has zeros at t=k*pi/h.
# Also give central moments and boundary excess as rough training-intensity diagnostics.
for label in ("x","y"):
    a=np.concatenate([v.ravel().astype(float) for k,v in W.items()
                      if k.startswith(label+"/") and k.endswith("lora_A.weight")])
    b=np.concatenate([v.ravel().astype(float) for k,v in W.items()
                      if k.startswith(label+"/") and k.endswith("lora_B.weight")])
    excess=np.maximum(np.abs(a)-h,0)
    print(label, "A var above initialization",np.var(a)-1/(3*1536),
          "A outside fraction",np.mean(excess>0),
          "A excess mean",np.mean(excess),
          "A excess squared mean",np.mean(excess**2),
          "B abs quantiles", np.quantile(np.abs(b),[.25,.5,.75,.9,.99,.999]),
          "B kurtosis",np.mean(b**4)/np.mean(b*b)**2)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
GLOBAL update norm X, Y: 9.224144454106558 8.55882104591098

[stderr]
Traceback (most recent call last):
  File "<string>", line 68, in <module>
AttributeError: 'function' object has no attribute 'sum'

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
threadpool_limits(2)

rows = []
h = 1/np.sqrt(1536)
for key in sorted(W):
    if not key.startswith("x/") or not key.endswith("lora_A.weight"):
        continue
    n = key[2:]
    bn = n.replace("lora_A.weight", "lora_B.weight")
    ax, ay = W["x/"+n].astype(float), W["y/"+n].astype(float)
    bx, by = W["x/"+bn].astype(float), W["y/"+bn].astype(float)
    layer = int(n.split(".")[2])
    group = ".".join(n.split(".")[3:-2])
    aa, ab = np.sum(ax*ax), np.sum(ay*ay)
    ba, bb = np.sum(bx*bx), np.sum(by*by)
    nx = np.sum((bx.T@bx)*(ax@ax.T))
    ny = np.sum((by.T@by)*(ay@ay.T))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    ranks, topfractions = [], []
    for a,b in ((ax,bx),(ay,by)):
        ra = np.linalg.qr(a.T, mode="reduced")[1]
        rb = np.linalg.qr(b, mode="reduced")[1]
        s = np.linalg.svd(rb@ra.T, compute_uv=False)
        p = s*s / np.sum(s*s)
        ranks.append(1/np.sum(p*p))
        topfractions.append(p[0])
    qax = np.linalg.qr(ax.T, mode="reduced")[0]
    qay = np.linalg.qr(ay.T, mode="reduced")[0]
    qbx = np.linalg.qr(bx, mode="reduced")[0]
    qby = np.linalg.qr(by, mode="reduced")[0]
    rows.append(dict(layer=layer, group=group, Ax2=aa, Ay2=ab,
                     A_diff2=np.sum((ax-ay)**2), Bx2=ba, By2=bb, Bdot=np.sum(bx*by),
                     X2=nx,Y2=ny,udot=dot,cos=dot/np.sqrt(nx*ny),ratio=np.sqrt(nx/ny),
                     Bcos=np.sum(bx*by)/np.sqrt(ba*bb),
                     rankX=ranks[0],rankY=ranks[1],topX=topfractions[0],topY=topfractions[1],
                     input_overlap=np.sum((qax.T@qay)**2)/16,
                     output_overlap=np.sum((qbx.T@qby)**2)/16,
                     outsideX=np.mean(np.abs(ax)>h),outsideY=np.mean(np.abs(ay)>h)))
df=pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("GLOBAL update norm X, Y:", np.sqrt(df.X2.sum()), np.sqrt(df.Y2.sum()))
print("GLOBAL update cosine:", df.udot.sum()/np.sqrt(df.X2.sum()*df.Y2.sum()))
print("Initial A expected squared norm per tensor:", 16/3)
print("\nGroup averages (ratios and cosines here are unweighted means):")
print(df.groupby("group")[["ratio","cos","Bcos","rankX","rankY","topX","topY",
                          "input_overlap","output_overlap","outsideX","outsideY"]].mean().round(5))
print("\nTensorwise ratio/cosine quantiles:")
print(df[["ratio","cos","Bcos"]].quantile([0,.1,.25,.5,.75,.9,1]).round(5))
print("\nLayer aggregates:")
out=[]
for layer,g in df.groupby("layer"):
    out.append([layer,np.sqrt(g.X2.sum()),np.sqrt(g.Y2.sum()),
                g.udot.sum()/np.sqrt(g.X2.sum()*g.Y2.sum()),
                np.sqrt(g.Bx2.sum()/g.By2.sum())])
print(pd.DataFrame(out,columns=["layer","updateX","updateY","update_cos","B_X/Y"]).round(5).to_string(index=False))
print("\nNorm correlations (tensorwise):",
      "Pearson update",np.corrcoef(np.sqrt(df.X2),np.sqrt(df.Y2))[0,1],
      "Spearman update",spearmanr(df.X2,df.Y2).statistic)
print("\nLowest update cosine:")
print(df.nsmallest(12,"cos")[["layer","group","cos","ratio","X2","Y2"]].round(5).to_string(index=False))
print("\nLargest update energies:")
print(df.nlargest(12,"X2")[["layer","group","cos","ratio","X2","Y2"]].round(5).to_string(index=False))
df.to_csv("/work/scratch/adapter_stats.csv",index=False)

for label in ("x","y"):
    a=np.concatenate([v.ravel().astype(float) for k,v in W.items()
                      if k.startswith(label+"/") and k.endswith("lora_A.weight")])
    b=np.concatenate([v.ravel().astype(float) for k,v in W.items()
                      if k.startswith(label+"/") and k.endswith("lora_B.weight")])
    excess=np.maximum(np.abs(a)-h,0)
    print(label, "A var above initialization",np.var(a)-1/(3*1536),
          "A outside fraction",np.mean(excess>0),
          "A excess mean",np.mean(excess),
          "A excess squared mean",np.mean(excess**2),
          "B abs quantiles", np.quantile(np.abs(b),[.25,.5,.75,.9,.99,.999]),
          "B kurtosis",np.mean(b**4)/np.mean(b*b)**2)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
GLOBAL update norm X, Y: 9.224144454106558 8.55882104591098
GLOBAL update cosine: 0.5602559213441103
Initial A expected squared norm per tensor: 5.333333333333333

Group averages (ratios and cosines here are unweighted means):
                  ratio      cos     Bcos    rankX    rankY     topX     topY  input_overlap  output_overlap  outsideX  outsideY
group                                                                                                                           
attn1.to_k      1.10820  0.48428  0.49905  4.32088  4.60419  0.46848  0.44832        0.94088         0.27075   0.07823   0.07201
attn1.to_out.0  1.04525  0.67492  0.69019  2.47604  2.53637  0.64435  0.63105        0.96472         0.35378   0.08524   0.08520
attn1.to_q      1.08060  0.49967  0.51760  3.01773  3.47899  0.58616  0.54389        0.94528         0.25017   0.08294   0.07897
attn1.to_v      1.04692  0.66247  0.67341  2.38184  2.43422  0.64409  0.64246        0.96807         0.33671   0.07045   0.06917
attn2.to_k      1.05372  0.30728  0.29990  1.91324  1.89991  0.73186  0.74115        0.93062         0.17264   0.07888   0.08003
attn2.to_out.0  1.13694  0.50693  0.49345  1.83763  1.94245  0.74814  0.71488        0.94459         0.25382   0.08412   0.07857
attn2.to_q      1.09892  0.38258  0.43387  1.63079  1.59141  0.80502  0.80643        0.95160         0.25901   0.07285   0.07037
attn2.to_v      1.16076  0.44863  0.43101  1.28779  1.36740  0.88411  0.86159        0.93706         0.17862   0.13389   0.12674

Tensorwise ratio/cosine quantiles:
        ratio      cos     Bcos
0.00  0.68562  0.02505 -0.02079
0.10  0.93228  0.24061  0.24360
0.25  1.00936  0.33392  0.35607
0.50  1.06623  0.49787  0.50833
0.75  1.15630  0.63926  0.62923
0.90  1.28573  0.76512  0.76907
1.00  1.75654  0.93967  0.95953

Layer aggregates:
 layer  updateX  updateY  update_cos   B_X/Y
     0  1.75839  1.57404     0.78204 1.06394
     1  1.64021  1.43540     0.68884 1.09003
     2  1.12718  1.05472     0.36362 1.02605
     3  1.23362  1.02612     0.42755 1.08858
     4  1.19539  1.13813     0.30790 1.04762
     5  1.29290  1.10515     0.33309 1.10206
     6  1.18785  0.95150     0.29962 1.09888
     7  1.19998  1.02378     0.35373 1.04802
     8  1.40387  1.26856     0.33331 1.04929
     9  1.23459  1.15843     0.26540 1.06122
    10  1.75242  1.33080     0.34887 1.08711
    11  1.73825  1.49578     0.29077 1.05660
    12  1.40067  1.26874     0.36295 1.08808
    13  1.58660  1.63141     0.29602 1.05052
    14  2.00686  2.15582     0.51500 1.06130
    15  2.06956  1.77025     0.47172 1.06944
    16  1.57301  1.77717     0.31034 1.04799
    17  1.32007  1.19499     0.42568 1.09455
    18  1.42229  1.26825     0.50197 1.06251
    19  1.07721  1.05637     0.51307 1.04366
    20  2.11598  2.04592     0.76657 1.03853
    21  1.70846  1.67413     0.57628 1.05756
    22  1.61628  1.20288     0.45047 1.15719
    23  1.14504  1.14468     0.52518 1.01072
    24  1.45792  1.44038     0.69185 1.02770
    25  1.55973  1.37559     0.67424 1.08696
    26  2.63727  2.33416     0.75420 1.06263
    27  1.94168  1.99376     0.75860 0.98892
    28  2.81144  2.54257     0.66505 1.03228
    29  2.50476  2.48120     0.82071 1.02455

Norm correlations (tensorwise): Pearson update 0.9349274455207297 Spearman update 0.8710524488272365

Lowest update cosine:
 layer      group     cos   ratio      X2      Y2
     4 attn2.to_k 0.02505 0.93508 0.15675 0.17927
     9 attn2.to_k 0.05151 0.81755 0.15641 0.23401
     6 attn2.to_k 0.05779 1.40720 0.26108 0.13184
     2 attn2.to_k 0.05865 1.01473 0.21760 0.21133
    13 attn2.to_k 0.10974 0.97232 0.40721 0.43072
    22 attn2.to_k 0.11937 1.30608 0.30815 0.18065
     5 attn2.to_k 0.12524 1.51808 0.16310 0.07077
    16 attn2.to_k 0.14247 0.68562 0.36428 0.77493
    12 attn2.to_k 0.14605 1.08905 0.24530 0.20682
     5 attn2.to_q 0.14723 1.66205 0.20039 0.07254
     7 attn2.to_k 0.15150 0.98600 0.08469 0.08711
     9 attn2.to_q 0.15672 1.30770 0.21113 0.12346

Largest update energies:
 layer          group     cos   ratio      X2      Y2
    26     attn2.to_v 0.76673 1.14729 3.72289 2.82836
    28     attn2.to_v 0.65157 1.16963 3.40482 2.48885
    20 attn2.to_out.0 0.83922 1.05982 2.45045 2.18163
     0 attn1.to_out.0 0.90486 1.13173 1.83025 1.42898
    14     attn2.to_v 0.53481 0.83688 1.78296 2.54573
    26 attn2.to_out.0 0.81501 1.17410 1.74303 1.26444
    11     attn2.to_v 0.28694 1.41147 1.53930 0.77265
    15     attn2.to_v 0.38343 1.29898 1.48166 0.87810
    29     attn1.to_q 0.88376 1.01906 1.47063 1.41614
    10     attn2.to_v 0.30189 1.70396 1.46836 0.50572
    15 attn2.to_out.0 0.69128 1.30428 1.28764 0.75693
    28 attn2.to_out.0 0.67215 1.22013 1.09212 0.73360
x A var above initialization 3.496736742282725e-05 A outside fraction 0.08582390679253472 A excess mean 0.00031682159040252007 A excess squared mean 2.31366186279837e-06 B abs quantiles [0.0012 0.0025 0.0044 0.0065 0.0113 0.0173] B kurtosis 4.326171822364712
y A var above initialization 3.26792959451457e-05 A outside fraction 0.0826322767469618 A excess mean 0.00029376798948554467 A excess squared mean 2.0661960428971265e-06 B abs quantiles [0.0011 0.0024 0.0042 0.0061 0.0107 0.0162] B kurtosis 4.300579531114064

```
````

## Astra, reply 4

```python
import numpy as np
import pandas as pd
np.set_printoptions(precision=12, suppress=False)
for label in ("x","y"):
    print("\nADAPTER",label)
    for suffix in ("lora_A.weight","lora_B.weight"):
        keys=sorted(k for k in W if k.startswith(label+"/") and k.endswith(suffix))
        z=np.concatenate([W[k].ravel() for k in keys])
        print(suffix,"first values",z[:24])
        print("absolute quantiles",np.quantile(np.abs(z),[.01,.1,.25,.5,.75,.9,.99,.999]))
        print("unique fraction first tensor",len(np.unique(W[keys[0]]))/W[keys[0]].size)
        print("distance to 1e-4 lattice quantiles",
              np.quantile(np.abs(z.astype(float)*1e4-np.round(z.astype(float)*1e4)),[0,.1,.5,.9,1]))
        bits=z.view(np.uint32)
        print("fraction low 16 mantissa bits zero",np.mean((bits & 65535)==0))
df=pd.read_csv("/work/scratch/adapter_stats.csv")
for tag,sel in [("self",df.group.str.startswith("attn1")),
                ("cross",df.group.str.startswith("attn2"))]:
    d=df[sel]
    print(tag,"energy X,Y",d.X2.sum(),d.Y2.sum(),
          "energy fraction X,Y",d.X2.sum()/df.X2.sum(),d.Y2.sum()/df.Y2.sum(),
          "cos",d.udot.sum()/np.sqrt(d.X2.sum()*d.Y2.sum()),
          "difference energy",(d.X2+d.Y2-2*d.udot).sum())
print("Total update difference norm",np.sqrt((df.X2+df.Y2-2*df.udot).sum()))
print("Best global scaling Y to X",df.udot.sum()/df.Y2.sum(),
      "fraction of X energy unexplained",1-df.udot.sum()**2/(df.X2.sum()*df.Y2.sum()))
print("Counts X larger, by update and B:",(df.X2>df.Y2).sum(),(df.Bx2>df.By2).sum(),"of",len(df))
print("B norm ratios by group:",df.groupby("group")[["Bx2","By2"]].sum().apply(lambda r:np.sqrt(r.Bx2/r.By2),axis=1).to_string())
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```

ADAPTER x
lora_A.weight first values [ 4.6192352e-03  1.8972065e-03  2.6420692e-03 -2.5042823e-02 -1.7841727e-02  8.1290863e-03 -2.6666448e-05  1.1891379e-02 -2.1949166e-02 -1.8971331e-02
 -4.4400557e-03 -1.6433937e-02  8.4123462e-03 -1.1179323e-02 -2.3359379e-02 -6.4015994e-03 -1.6242325e-02  2.3573564e-02  6.3669295e-03  2.0076353e-02
 -1.3953086e-02  9.3570687e-03  4.6622677e-04  1.3381427e-02]
absolute quantiles [0.000257960726 0.002579755709 0.006456714938 0.012949936558 0.019714777824 0.024850874022 0.033102000542 0.041734254554]
unique fraction first tensor 0.9998372395833334
distance to 1e-4 lattice quantiles [8.195638656616e-08 5.003139302135e-02 2.500263489783e-01 4.500829478726e-01 4.999999850988e-01]
fraction low 16 mantissa bits zero 1.407199435763889e-05
lora_B.weight first values [ 1.3435889e-03  3.3515207e-03  2.9011096e-03 -3.2070403e-03  1.9740337e-03  3.4762663e-03  4.8044850e-03  1.9097934e-03  4.8345909e-03 -1.2088954e-03
  2.6609772e-03 -1.0747452e-03  3.1426542e-03  4.2968942e-03 -3.0850749e-03  4.1043279e-03 -7.1300157e-05  4.4665323e-03  7.3260185e-04 -4.1158255e-03
  8.7808672e-05  3.6872884e-03  4.7531901e-03  2.4830673e-03]
absolute quantiles [4.639818096621e-05 4.672533832490e-04 1.188434165670e-03 2.535243402235e-03 4.409144283272e-03 6.501770578325e-03 1.132191266865e-02 1.726670081727e-02]
unique fraction first tensor 0.9998372395833334
distance to 1e-4 lattice quantiles [2.849847078323e-07 4.990626871586e-02 2.499831113964e-01 4.500623731874e-01 4.999996013939e-01]
fraction low 16 mantissa bits zero 1.4750162760416667e-05

ADAPTER y
lora_A.weight first values [ 0.0019309856  0.0060929707  0.0035845044 -0.025299404  -0.02300635    0.010143252  -0.0009494586  0.009694265  -0.020698452  -0.015370495  -0.005910027
 -0.012485472   0.007846503  -0.0136022745 -0.019147279  -0.005489765  -0.008997356   0.021700718   0.007953097   0.019469617  -0.02074078    0.0075418064
 -0.0044613825  0.010620713 ]
absolute quantiles [0.000258036063 0.002581234905 0.006454367889 0.012936349027 0.019671122078 0.02471352499  0.032728019767 0.040880082894]
unique fraction first tensor 0.9996337890625
distance to 1e-4 lattice quantiles [1.415610313416e-07 5.002164244652e-02 2.500245049596e-01 4.499490469694e-01 4.999998062849e-01]
fraction low 16 mantissa bits zero 1.5428331163194444e-05
lora_B.weight first values [ 0.0031524808   0.0014264727   0.004288271   -0.002039937   -0.001837009    0.0024404821   0.002191709    0.002472828    0.0041129226   0.0011766008
  0.0010346272  -0.0023423617  -0.00047904538  0.0042385915  -0.0019813147   0.003188392    0.002013174    0.0015589047   0.0005417409  -0.0030996269
 -0.0011529091   0.0019141842   0.0029390126   0.0020504715 ]
absolute quantiles [4.446463888598e-05 4.441090073669e-04 1.129205920734e-03 2.405605395325e-03 4.173984401859e-03 6.148016080260e-03 1.067753045820e-02 1.621561698802e-02]
unique fraction first tensor 0.9997965494791666
distance to 1e-4 lattice quantiles [2.253800630569e-07 4.992961343378e-02 2.499671569094e-01 4.500696720555e-01 4.999997913837e-01]
fraction low 16 mantissa bits zero 1.5089246961805556e-05
self energy X,Y 29.166926778227896 25.813338267882425 energy fraction X,Y 0.3427981584757582 0.3523840809043518 cos 0.6672654166871195 difference energy 18.362145827457333
cross energy X,Y 55.91791413199686 47.4400794280463 energy fraction X,Y 0.6572018415242419 0.6476159190956482 cos 0.5032906662422628 difference energy 51.514166037203054
Total update difference norm 8.359205217283542
Best global scaling Y to X 0.6038076414993646 fraction of X energy unexplained 0.6861133025988622
Counts X larger, by update and B: 184 201 of 240
B norm ratios by group: group
attn1.to_k        1.077514
attn1.to_out.0    1.031478
attn1.to_q        1.048733
attn1.to_v        1.034079
attn2.to_k        1.043860
attn2.to_out.0    1.084284
attn2.to_q        1.054678
attn2.to_v        1.072706

```
````

## Astra, reply 5

```python
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(2)
rows=[]
for n in sorted(k[2:] for k in W if k.startswith("x/") and k.endswith("lora_B.weight")):
    x,y=W["x/"+n].astype(float),W["y/"+n].astype(float)
    ux,sx,vx=np.linalg.svd(x,full_matrices=False)
    uy,sy,vy=np.linalg.svd(y,full_matrices=False)
    r={"group":".".join(n.split(".")[3:-2]),"layer":int(n.split(".")[2]),
       "Bsign_agree":np.mean(np.signbit(x)==np.signbit(y))}
    for k in (0,1,2,4,8,12):
        rx=(ux[:,k:]*sx[k:])@vx[k:]
        ry=(uy[:,k:]*sy[k:])@vy[k:]
        r["nx"+str(k)]=np.sum(rx*rx)
        r["ny"+str(k)]=np.sum(ry*ry)
        r["dot"+str(k)]=np.sum(rx*ry)
    r["tailx"]=np.mean(sx[8:]**2)
    r["taily"]=np.mean(sy[8:]**2)
    rows.append(r)
d=pd.DataFrame(rows)
print("B residual similarity after separately removing k leading singular components:")
for k in (0,1,2,4,8,12):
    a,b,c=d["nx"+str(k)].sum(),d["ny"+str(k)].sum(),d["dot"+str(k)].sum()
    print("k",k,"norm_X",np.sqrt(a),"norm_Y",np.sqrt(b),
          "ratio",np.sqrt(a/b),"cosine",c/np.sqrt(a*b))
print("\nGroup B residual cosine/ratio after removing top four, and mean sign agreement:")
for group,g in d.groupby("group"):
    a,b,c=g.nx4.sum(),g.ny4.sum(),g.dot4.sum()
    print(group,"cosine",c/np.sqrt(a*b),"ratio",np.sqrt(a/b),
          "sign_agree",g.Bsign_agree.mean())
print("Tail energy X/Y median and quartiles",
      np.quantile(d.tailx/d.taily,[.1,.25,.5,.75,.9]))
print("Global sign agreement",d.Bsign_agree.mean())
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
B residual similarity after separately removing k leading singular components:
k 0 norm_X 9.792445080001189 norm_Y 9.255052408687796 ratio 1.0580647896503468 cosine 0.5211900138182254
k 1 norm_X 6.104492921581011 norm_Y 5.821769406246705 ratio 1.0485631593430933 cosine 0.4014901933951265
k 2 norm_X 4.64371638123693 norm_Y 4.451780613967187 ratio 1.0431143813932693 cosine 0.3348900083461536
k 4 norm_X 3.34605263619443 norm_Y 3.2016503841422175 ratio 1.0451024424051538 cosine 0.2842346125495884
k 8 norm_X 2.104020806720044 norm_Y 2.0275157681861504 ratio 1.0377333876926322 cosine 0.21860848686887613
k 12 norm_X 1.2250483819775353 norm_Y 1.1846858920216568 ratio 1.0340702039483227 cosine 0.15856159576443146

Group B residual cosine/ratio after removing top four, and mean sign agreement:
attn1.to_k cosine 0.3388708612203056 ratio 1.0631824464306783 sign_agree 0.6759263780381944
attn1.to_out.0 cosine 0.3924174431042908 ratio 1.0208098584718261 sign_agree 0.7611721462673611
attn1.to_q cosine 0.28614733740225523 ratio 1.025408948287874 sign_agree 0.6829657660590276
attn1.to_v cosine 0.36925094826197974 ratio 1.0219976519603613 sign_agree 0.7526326497395833
attn2.to_k cosine 0.08751797268925536 ratio 1.0686386647668031 sign_agree 0.6032999674479168
attn2.to_out.0 cosine 0.23652867015053544 ratio 1.0574382445408572 sign_agree 0.6797566731770833
attn2.to_q cosine 0.1765687921756374 ratio 1.062289181601368 sign_agree 0.6571085611979167
attn2.to_v cosine 0.13442276610540074 ratio 1.0362507134360066 sign_agree 0.6538113064236111
Tail energy X/Y median and quartiles [0.7612 0.8837 1.035  1.2104 1.5665]
Global sign agreement 0.6833341810438368

```
````

## Astra, reply 6

Longer: same
Factor: 1
Same run: no
Same videos: no

Evidence: These are **best guesses, not identifiable facts**; weights alone cannot establish training steps, checkpoint ancestry, or video identity.

- **Steps/factor:** Training magnitudes are comparable. The combined \(B\) norms are **9.7924 (X)** and **9.2551 (Y)**; actual update norms \(\|\{BA\}\|_F\) are **9.2241** and **8.5588**. X is respectively **5.8%** and **7.8%** larger—not a calibrated measure of additional steps. I weakly favor equal training budgets over interpreting these differences as longer training.
- **Same run:** A-factor cosine similarity is **0.95198**, strongly suggesting shared initialization. However, B-factor cosine is only **0.52119**, and actual-update cosine is **0.56026**. After removing each B matrix’s four leading singular components, residual cosine is **0.28423**. These favor separate training trajectories over nearby checkpoints, though they cannot exclude distant checkpoints or a shared training prefix.
- **Same videos:** The updates differ more in cross-attention—cosine **0.50329**—than self-attention—**0.66727**. Cross-attention key updates have cosine **0.33045**, versus **0.77472** for self-attention output updates. This weakly favors different conditioning/data, but different captions or training randomness on identical videos remain possible.

Differences:
- Both have nonzero updates throughout; neither is an untouched zero-B control.
- Cross-attention accounts for **65.7% of X’s update energy**, **64.8% of Y’s**, and **73.7% of their squared difference**.
- Cross-attention value projections receive the largest aggregate changes: norms **5.1215 versus 4.6451**. Their updates are highly concentrated: the leading singular component averages **88.4% versus 86.2%** of energy.
- X is not merely a stronger Y: their update difference has norm **8.3592**, and optimally rescaling Y leaves **68.6%** of X’s update energy unexplained.
- These locate differences in attention routing and text-conditioned feature injection; without the base model or generated samples, they do not identify particular subjects, styles, or motions.

Confidence: 35%

