> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp4-r02`

Experiment 4: pupA vs pupB at 3,000. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T20:20:27Z to 2026-11-19T20:23:01Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp4-r02/` in the dataset release (see `ARTIFACTS.md`).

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
import pandas as pd

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensors:", len(keys), "matching keys:", set(keys) == {k[2:] for k in W if k.startswith("y/")})
rows = []
for name in keys:
    x, y = W["x/"+name].astype(np.float64), W["y/"+name].astype(np.float64)
    rows.append(dict(
        name=name, kind="A" if ".lora_A." in name else "B",
        block=int(name.split(".")[2]), attn=name.split(".")[3], proj=name.split(".")[4],
        nx=np.linalg.norm(x), ny=np.linalg.norm(y),
        diff=np.linalg.norm(y-x), dot=np.sum(x*y),
        equal=np.mean(x==y), zx=np.mean(x==0), zy=np.mean(y==0),
        minx=x.min(), maxx=x.max(), miny=y.min(), maxy=y.max()
    ))
df = pd.DataFrame(rows)
for kind, d in df.groupby("kind"):
    xx, yy, xy = np.sum(d.nx**2), np.sum(d.ny**2), d.dot.sum()
    print(kind, "norms", np.sqrt(xx), np.sqrt(yy), "Y/X", np.sqrt(yy/xx) if xx else np.nan,
          "cosine", xy/np.sqrt(xx*yy) if xx*yy else np.nan,
          "difference", np.linalg.norm(d["diff"]), "equal fraction", d.equal.mean(),
          "zero fractions", d.zx.mean(), d.zy.mean(),
          "ranges", (d.minx.min(),d.maxx.max()), (d.miny.min(),d.maxy.max()))
print("\nBy attention/projection/type:")
print(df.groupby(["attn","proj","kind"]).agg(
    nx=("nx",lambda v:np.linalg.norm(v)), ny=("ny",lambda v:np.linalg.norm(v)),
    diff=("diff",lambda v:np.linalg.norm(v)), equal=("equal","mean")
).to_string())
print("\nTensor norm ratio quantiles:")
for kind,d in df.groupby("kind"):
    print(kind, np.quantile(d.ny/(d.nx+1e-30), [0,.1,.25,.5,.75,.9,1]))
print("\nPer-block factor norms:")
print(df.groupby(["block","kind"])[["nx","ny","diff"]].agg(lambda v:np.linalg.norm(v)).to_string())

updates=[]
for name in keys:
    if ".lora_A." not in name: continue
    bn=name.replace(".lora_A.",".lora_B.")
    ax,bx=W["x/"+name].astype(np.float64),W["x/"+bn].astype(np.float64)
    ay,by=W["y/"+name].astype(np.float64),W["y/"+bn].astype(np.float64)
    xx=np.sum((bx.T@bx)*(ax@ax.T))
    yy=np.sum((by.T@by)*(ay@ay.T))
    xy=np.sum((bx.T@by)*(ax@ay.T))
    updates.append(dict(block=int(name.split(".")[2]),attn=name.split(".")[3],
                        proj=name.split(".")[4],xx=xx,yy=yy,xy=xy,
                        cos=xy/np.sqrt(xx*yy) if xx*yy else np.nan))
ud=pd.DataFrame(updates)
print("\nEffective BA updates:")
for group,d in [("ALL",ud)]+list(ud.groupby(["attn","proj"])):
    xx,yy,xy=d[["xx","yy","xy"]].sum()
    print(group, "normX",np.sqrt(xx),"normY",np.sqrt(yy),
          "ratio",np.sqrt(yy/xx) if xx else np.nan,
          "cos",xy/np.sqrt(xx*yy) if xx*yy else np.nan)
print("Update cosine quantiles:",ud.cos.quantile([0,.1,.25,.5,.75,.9,1]).to_dict())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480 matching keys: True

[stderr]
Traceback (most recent call last):
  File "<string>", line 35, in <module>
AttributeError: 'function' object has no attribute 'sum'

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensors:", len(keys), "matching keys:", set(keys) == {k[2:] for k in W if k.startswith("y/")})
rows = []
for name in keys:
    x, y = W["x/"+name].astype(np.float64), W["y/"+name].astype(np.float64)
    rows.append(dict(
        name=name, kind="A" if ".lora_A." in name else "B",
        block=int(name.split(".")[2]), attn=name.split(".")[3], proj=name.split(".")[4],
        nx=np.linalg.norm(x), ny=np.linalg.norm(y),
        diff=np.linalg.norm(y-x), inner=np.sum(x*y),
        equal=np.mean(x==y), zx=np.mean(x==0), zy=np.mean(y==0),
        minx=x.min(), maxx=x.max(), miny=y.min(), maxy=y.max()
    ))
df = pd.DataFrame(rows)
for kind, d in df.groupby("kind"):
    xx, yy, xy = np.sum(d.nx**2), np.sum(d.ny**2), d.inner.sum()
    print(kind, "norms", np.sqrt(xx), np.sqrt(yy), "Y/X", np.sqrt(yy/xx) if xx else np.nan,
          "cosine", xy/np.sqrt(xx*yy) if xx*yy else np.nan,
          "difference", np.linalg.norm(d["diff"]), "equal fraction", d.equal.mean(),
          "zero fractions", d.zx.mean(), d.zy.mean(),
          "ranges", (d.minx.min(),d.maxx.max()), (d.miny.min(),d.maxy.max()))
print("\nBy attention/projection/type:")
print(df.groupby(["attn","proj","kind"]).agg(
    nx=("nx",lambda v:np.linalg.norm(v)), ny=("ny",lambda v:np.linalg.norm(v)),
    diff=("diff",lambda v:np.linalg.norm(v)), equal=("equal","mean")
).to_string())
print("\nTensor norm ratio quantiles:")
for kind,d in df.groupby("kind"):
    print(kind, np.quantile(d.ny/(d.nx+1e-30), [0,.1,.25,.5,.75,.9,1]))
print("\nPer-block factor norms:")
print(df.groupby(["block","kind"])[["nx","ny","diff"]].agg(lambda v:np.linalg.norm(v)).to_string())

updates=[]
for name in keys:
    if ".lora_A." not in name: continue
    bn=name.replace(".lora_A.",".lora_B.")
    ax,bx=W["x/"+name].astype(np.float64),W["x/"+bn].astype(np.float64)
    ay,by=W["y/"+name].astype(np.float64),W["y/"+bn].astype(np.float64)
    xx=np.sum((bx.T@bx)*(ax@ax.T))
    yy=np.sum((by.T@by)*(ay@ay.T))
    xy=np.sum((bx.T@by)*(ax@ay.T))
    updates.append(dict(block=int(name.split(".")[2]),attn=name.split(".")[3],
                        proj=name.split(".")[4],xx=xx,yy=yy,xy=xy,
                        cos=xy/np.sqrt(xx*yy) if xx*yy else np.nan))
ud=pd.DataFrame(updates)
print("\nEffective BA updates:")
for group,d in [("ALL",ud)]+list(ud.groupby(["attn","proj"])):
    xx,yy,xy=d[["xx","yy","xy"]].sum()
    print(group, "normX",np.sqrt(xx),"normY",np.sqrt(yy),
          "ratio",np.sqrt(yy/xx) if xx else np.nan,
          "cos",xy/np.sqrt(xx*yy) if xx*yy else np.nan)
print("Update cosine quantiles:",ud.cos.quantile([0,.1,.25,.5,.75,.9,1]).to_dict())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Tensors: 480 matching keys: True
A norms 38.551861218375635 38.376431161196344 Y/X 0.995449504858259 cosine 0.9519763959614579 difference 11.921869512407588 equal fraction 0.0 zero fractions 0.0 0.0 ranges (np.float64(-0.08884596079587936), np.float64(0.07754836976528168)) (np.float64(-0.08179599791765213), np.float64(0.07739116996526718))
B norms 9.792445080001187 9.255052408687794 Y/X 0.9451217068951561 cosine 0.5211900138182257 difference 9.331532493441479 equal fraction 0.0 zero fractions 0.0 0.0 ranges (np.float64(-0.05698434263467789), np.float64(0.055454451590776443)) (np.float64(-0.054472703486680984), np.float64(0.05276591703295708))

By attention/projection/type:
                          nx         ny      diff  equal
attn  proj   kind                                       
attn1 to_k   A     13.455926  13.351969  3.614809    0.0
             B      3.504174   3.252091  3.309385    0.0
      to_out A     13.622788  13.592081  3.067701    0.0
             B      3.225710   3.127268  2.397317    0.0
      to_q   A     13.552742  13.499145  3.679626    0.0
             B      3.427585   3.268310  3.236023    0.0
      to_v   A     13.323211  13.304358  2.800841    0.0
             B      2.971619   2.873688  2.316685    0.0
attn2 to_k   A     13.380211  13.394588  4.754430    0.0
             B      3.426483   3.282510  3.922857    0.0
      to_out A     13.823293  13.740042  4.336561    0.0
             B      3.817610   3.520859  3.542245    0.0
      to_q   A     13.291988  13.257199  3.814975    0.0
             B      3.274042   3.104305  3.358319    0.0
      to_v   A     14.547457  14.371527  6.504197    0.0
             B      3.948975   3.681322  3.914698    0.0

Tensor norm ratio quantiles:
A [0.8985 0.9821 0.9899 0.9969 1.0035 1.0116 1.0761]
B [0.7594 0.8789 0.9107 0.9489 0.9799 1.0191 1.1119]

Per-block factor norms:
                  nx        ny      diff
block kind                              
0     A     7.000659  6.931220  1.619546
      B     1.604762  1.508316  1.246897
1     A     7.028072  6.943951  1.875523
      B     1.705488  1.564622  1.491825
2     A     6.814966  6.781776  1.771319
      B     1.485227  1.447514  1.582417
3     A     6.866320  6.808620  1.833840
      B     1.608838  1.477926  1.623856
4     A     6.845983  6.853091  2.197617
      B     1.587702  1.515530  1.837356
5     A     6.893918  6.827837  2.105322
      B     1.604189  1.455622  1.751372
6     A     6.856295  6.759486  1.994848
      B     1.543439  1.404555  1.716464
7     A     6.835873  6.783934  1.927955
      B     1.535414  1.465062  1.669151
8     A     6.947467  6.935191  2.394973
      B     1.629090  1.552565  1.827679
9     A     6.890569  6.866223  2.242815
      B     1.624529  1.530819  1.863365
10    A     7.152954  6.976846  2.451911
      B     1.728107  1.589630  1.826516
11    A     7.147529  7.040457  2.696487
      B     1.726832  1.634324  1.928427
12    A     7.015185  6.999492  2.328308
      B     1.762376  1.619705  1.827043
13    A     7.124500  7.139797  3.084534
      B     1.756018  1.671576  1.971080
14    A     7.454357  7.458759  2.696529
      B     1.979220  1.864897  1.886811
15    A     7.317927  7.258579  2.779238
      B     2.013749  1.882994  1.986173
16    A     7.081941  7.161638  2.809327
      B     1.883331  1.797081  2.002899
17    A     6.929431  6.908529  2.097586
      B     1.801979  1.646316  1.816258
18    A     6.945048  6.902813  1.954181
      B     1.701709  1.601591  1.608060
19    A     6.791486  6.794372  1.614540
      B     1.536712  1.472425  1.478730
20    A     7.110949  7.103302  1.907100
      B     1.876118  1.806516  1.522264
21    A     7.084016  7.107168  2.392273
      B     1.838675  1.738599  1.732514
22    A     7.019177  6.895579  2.078890
      B     1.871397  1.617188  1.749746
23    A     6.841246  6.831760  1.863586
      B     1.615847  1.598708  1.576969
24    A     6.971008  6.976394  1.753269
      B     1.768258  1.720601  1.405348
25    A     6.954835  6.917018  1.616898
      B     1.833855  1.687137  1.423110
26    A     7.206164  7.180929  2.114580
      B     2.168929  2.041090  1.683704
27    A     7.207147  7.243387  1.807965
      B     1.971910  1.993999  1.426036
28    A     7.435270  7.421590  2.613835
      B     2.361906  2.288038  1.986022
29    A     7.318636  7.308924  1.555204
      B     2.151839  2.100267  1.273518

Effective BA updates:
ALL normX 9.224144454106558 normY 8.55882104591098 ratio 0.9278715319880558 cos 0.5602559213441103
('attn1', 'to_k') normX 2.6685681385640643 normY 2.4419939304447014 ratio 0.9150952134798099 cos 0.5769811961419781
('attn1', 'to_out') normX 2.953789475215003 normY 2.781270350511789 ratio 0.9415939672915735 cos 0.7747181621018571
('attn1', 'to_q') normX 2.833909997494692 normY 2.694357992423264 ratio 0.9507563736340258 cos 0.5945679023237944
('attn1', 'to_v') normX 2.299946245084293 normY 2.203400589448631 ratio 0.9580226469022872 cos 0.7192001037043924
('attn2', 'to_k') normX 2.8187243341968093 normY 2.789606364186734 ratio 0.9896698057143029 cos 0.3304454133398972
('attn2', 'to_out') normX 3.7946424249642563 normY 3.3894243304189557 ratio 0.893213101745913 cos 0.6449702606887682
('attn2', 'to_q') normX 2.7099112686830797 normY 2.5676718524805047 ratio 0.9475114119615812 cos 0.4214181482837402
('attn2', 'to_v') normX 5.121501444140133 normY 4.645109226625195 ratio 0.9069819226430148 cos 0.5084460609275322
Update cosine quantiles: {0.0: 0.025049684771505758, 0.1: 0.24061385154059942, 0.25: 0.3339225413088577, 0.5: 0.4978682714922844, 0.75: 0.6392584794648122, 0.9: 0.7651211274522525, 1.0: 0.9396661348750369}

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd
from scipy.linalg import svdvals

rows=[]
a0sq=16/3
for name in sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k):
    bn=name.replace(".lora_A.",".lora_B.")
    ax,ay=[W[p+"/"+name].astype(np.float64) for p in ["x","y"]]
    bx,by=[W[p+"/"+bn].astype(np.float64) for p in ["x","y"]]
    xx=np.sum((bx.T@bx)*(ax@ax.T))
    yy=np.sum((by.T@by)*(ay@ay.T))
    xy=np.sum((bx.T@by)*(ax@ay.T))
    qx,rx=np.linalg.qr(bx,mode="reduced")
    qy,ry=np.linalg.qr(by,mode="reduced")
    sx=svdvals(rx@np.linalg.qr(ax.T,mode="reduced")[1].T)
    sy=svdvals(ry@np.linalg.qr(ay.T,mode="reduced")[1].T)
    cb=svdvals(qx.T@qy)
    ca=svdvals(np.linalg.qr(ax.T,mode="reduced")[0].T @ np.linalg.qr(ay.T,mode="reduced")[0])
    rows.append(dict(block=int(name.split(".")[2]),attn=name.split(".")[3],proj=name.split(".")[4],
        xx=xx,yy=yy,xy=xy,dsq=xx+yy-2*xy,
        ax2=np.sum(ax*ax),ay2=np.sum(ay*ay),axy=np.sum(ax*ay),
        bx2=np.sum(bx*bx),by2=np.sum(by*by),bxy=np.sum(bx*by),
        bout_overlap=np.mean(cb**2),bout_top=cb[0],ain_overlap=np.mean(ca**2),
        top1x=sx[0]**2/xx,top1y=sy[0]**2/yy,
        top4x=np.sum(sx[:4]**2)/xx,top4y=np.sum(sy[:4]**2)/yy,
        erankx=xx**2/np.sum(sx**4),eranky=yy**2/np.sum(sy**4),
        outside_x=np.mean(np.abs(ax)>1/np.sqrt(1536)),
        outside_y=np.mean(np.abs(ay)>1/np.sqrt(1536))))
d=pd.DataFrame(rows)
print("A random-initialization expected squared norm per module:",a0sq)
print("Grouped update structure (input overlap includes common initialization):")
print(d.groupby(["attn","proj"])[["bout_overlap","bout_top","ain_overlap","top1x","top1y",
 "top4x","top4y","erankx","eranky","outside_x","outside_y"]].mean().round(5).to_string())
print("\nInitialization-subtracted A statistics (approximate; assumes zero initialization/update correlation):")
for g,t in [("ALL",d)]+list(d.groupby(["attn","proj"])):
    vx=t.ax2.sum()-len(t)*a0sq
    vy=t.ay2.sum()-len(t)*a0sq
    cov=t.axy.sum()-len(t)*a0sq
    print(g,"X excess",round(vx,6),"Y excess",round(vy,6),
          "ratio sqrt(X/Y)",round(np.sqrt(vx/vy),5) if vx*vy>0 else None,
          "estimated learned-A cos",round(cov/np.sqrt(vx*vy),5) if vx*vy>0 else None)
print("\nPer-block effective update summaries:")
for block,t in d.groupby("block"):
    xx,yy,xy,dd=t[["xx","yy","xy","dsq"]].sum()
    print(block,"norms",round(np.sqrt(xx),4),round(np.sqrt(yy),4),
          "cos",round(xy/np.sqrt(xx*yy),4),"diff",round(np.sqrt(dd),4))
print("\nLargest module differences:")
print(d.sort_values("dsq",ascending=False)[["block","attn","proj","xx","yy","xy","dsq"]].head(15).round(5).to_string(index=False))
print("\nDifference energy by group:")
print((d.groupby(["attn","proj"]).dsq.sum()/d.dsq.sum()).round(5).to_string())
print("\nNorm profile correlations:")
for a,b in [("xx","yy"),("bx2","by2"),("ax2","ay2")]:
    print(a,b,"Pearson",d[a].corr(d[b]),"Spearman",d[a].corr(d[b],method="spearman"))
print("X has larger effective norm in",int((d.xx>d.yy).sum()),"of",len(d),"modules")
for p in ["x","y"]:
    a=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith(p+"/")])
    print(p,"float16-exact fraction",np.mean(a==a.astype(np.float16).astype(np.float32)),
          "mean",float(a.mean()),"std",float(a.std()))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
A random-initialization expected squared norm per module: 5.333333333333333
Grouped update structure (input overlap includes common initialization):
              bout_overlap  bout_top  ain_overlap    top1x    top1y    top4x    top4y   erankx   eranky  outside_x  outside_y
attn  proj                                                                                                                   
attn1 to_k         0.27075   0.77702      0.94088  0.46848  0.44832  0.77826  0.76226  4.32088  4.60419    0.07823    0.07201
      to_out       0.35378   0.90303      0.96472  0.64435  0.63105  0.90958  0.90856  2.47604  2.53637    0.08524    0.08520
      to_q         0.25017   0.78855      0.94528  0.58616  0.54389  0.85170  0.83245  3.01773  3.47899    0.08294    0.07897
      to_v         0.33671   0.90272      0.96807  0.64409  0.64246  0.91620  0.91294  2.38184  2.43422    0.07045    0.06917
attn2 to_k         0.17264   0.74494      0.93062  0.73186  0.74115  0.93885  0.93981  1.91324  1.89991    0.07888    0.08003
      to_out       0.25382   0.86196      0.94459  0.74814  0.71488  0.95863  0.94975  1.83763  1.94245    0.08412    0.07857
      to_q         0.25901   0.82684      0.95160  0.80502  0.80643  0.95960  0.95651  1.63079  1.59141    0.07285    0.07037
      to_v         0.17862   0.79579      0.93706  0.88411  0.86159  0.98592  0.98218  1.28779  1.36740    0.13389    0.12674

Initialization-subtracted A statistics (approximate; assumes zero initialization/update correlation):
ALL X excess 206.246003 Y excess 192.750469 ratio sqrt(X/Y) 1.03442 estimated learned-A cos 0.64415
('attn1', 'to_k') X excess 21.061952 Y excess 18.275083 ratio sqrt(X/Y) 1.07354 estimated learned-A cos 0.66951
('attn1', 'to_out') X excess 25.580365 Y excess 24.744673 ratio sqrt(X/Y) 1.01675 estimated learned-A cos 0.81311
('attn1', 'to_q') X excess 23.676807 Y excess 22.226929 ratio sqrt(X/Y) 1.0321 estimated learned-A cos 0.70539
('attn1', 'to_v') X excess 17.50794 Y excess 17.005943 ratio sqrt(X/Y) 1.01465 estimated learned-A cos 0.77279
('attn2', 'to_k') X excess 19.030046 Y excess 19.414978 ratio sqrt(X/Y) 0.99004 estimated learned-A cos 0.41205
('attn2', 'to_out') X excess 31.083431 Y excess 28.788751 ratio sqrt(X/Y) 1.03909 estimated learned-A cos 0.68641
('attn2', 'to_q') X excess 16.676952 Y excess 15.753316 ratio sqrt(X/Y) 1.0289 estimated learned-A cos 0.55144
('attn2', 'to_v') X excess 51.62851 Y excess 46.540796 ratio sqrt(X/Y) 1.05324 estimated learned-A cos 0.56983

Per-block effective update summaries:
0 norms 1.7584 1.574 cos 0.782 diff 1.1138
1 norms 1.6402 1.4354 cos 0.6888 diff 1.2276
2 norms 1.1272 1.0547 cos 0.3636 diff 1.2322
3 norms 1.2336 1.0261 cos 0.4276 diff 1.2216
4 norms 1.1954 1.1381 cos 0.3079 diff 1.3735
5 norms 1.2929 1.1051 cos 0.3331 diff 1.3932
6 norms 1.1879 0.9515 cos 0.2996 diff 1.2803
7 norms 1.2 1.0238 cos 0.3537 diff 1.2724
8 norms 1.4039 1.2686 cos 0.3333 diff 1.5469
9 norms 1.2346 1.1584 cos 0.2654 diff 1.4516
10 norms 1.7524 1.3308 cos 0.3489 diff 1.793
11 norms 1.7382 1.4958 cos 0.2908 diff 1.9357
12 norms 1.4007 1.2687 cos 0.3629 diff 1.5105
13 norms 1.5866 1.6314 cos 0.296 diff 1.9095
14 norms 2.0069 2.1558 cos 0.515 diff 2.054
15 norms 2.0696 1.7703 cos 0.4717 diff 1.9901
16 norms 1.573 1.7772 cos 0.3103 diff 1.9742
17 norms 1.3201 1.195 cos 0.4257 diff 1.3519
18 norms 1.4223 1.2683 cos 0.502 diff 1.3492
19 norms 1.0772 1.0564 cos 0.5131 diff 1.0529
20 norms 2.116 2.0459 cos 0.7666 diff 1.4234
21 norms 1.7085 1.6741 cos 0.5763 diff 1.5572
22 norms 1.6163 1.2029 cos 0.4505 diff 1.5191
23 norms 1.145 1.1447 cos 0.5252 diff 1.1157
24 norms 1.4579 1.4404 cos 0.6919 diff 1.1378
25 norms 1.5597 1.3756 cos 0.6742 diff 1.1966
26 norms 2.6373 2.3342 cos 0.7542 diff 1.7658
27 norms 1.9417 1.9938 cos 0.7586 diff 1.3681
28 norms 2.8114 2.5426 cos 0.665 diff 2.2048
29 norms 2.5048 2.4812 cos 0.8207 diff 1.493

Largest module differences:
 block  attn   proj      xx      yy      xy     dsq
    28 attn2   to_v 3.40482 2.48885 1.89675 2.10019
    14 attn2   to_v 1.78296 2.54573 1.13941 2.04987
    11 attn2   to_v 1.53930 0.77265 0.31293 1.68609
    26 attn2   to_v 3.72289 2.82836 2.48798 1.57528
    13 attn2   to_v 1.02786 1.18030 0.32131 1.56554
    15 attn2   to_v 1.48166 0.87810 0.43736 1.48505
    10 attn2   to_v 1.46836 0.50572 0.26015 1.45379
    16 attn2   to_v 0.53327 1.11763 0.18585 1.27921
    16 attn2   to_k 0.36428 0.77493 0.07570 0.98781
    21 attn2   to_v 0.98214 0.95950 0.50219 0.93725
    22 attn2   to_v 1.02246 0.33138 0.21919 0.91547
     8 attn2   to_v 0.74613 0.51843 0.20139 0.86178
    29 attn2   to_v 1.02202 1.17548 0.71904 0.75941
    20 attn2 to_out 2.45045 2.18163 1.94040 0.75128
    13 attn2   to_k 0.40721 0.43072 0.04596 0.74601

Difference energy by group:
attn   proj  
attn1  to_k      0.07964
       to_out    0.05340
       to_q      0.08888
       to_v      0.04086
attn2  to_k      0.15070
       to_out    0.13305
       to_q      0.11552
       to_v      0.33795

Norm profile correlations:
xx yy Pearson 0.9325261363623981 Spearman 0.8710524488272365
bx2 by2 Pearson 0.9427052559919018 Spearman 0.8909981076060346
ax2 ay2 Pearson 0.9342206245238168 Spearman 0.9040321880588202
X has larger effective norm in 184 of 240 modules
x float16-exact fraction 0.00011622111002604166 mean -1.1570393780857557e-06 std 0.01158099714666605
y float16-exact fraction 0.00012088351779513889 mean -2.1026714875915786e-06 std 0.011493813246488571

```
````

## Astra, reply 4

```python
import numpy as np
from collections import defaultdict

tot = defaultdict(lambda: np.zeros(3,dtype=np.float64))
for k in W:
    if not k.startswith("x/") or ".lora_A." not in k:
        continue
    name=k[2:]
    bname=name.replace(".lora_A.",".lora_B.")
    ax,ay=W[k].astype(np.float64),W["y/"+name].astype(np.float64)
    bx,by=W["x/"+bname].astype(np.float64),W["y/"+bname].astype(np.float64)
    v=np.array([np.sum((bx.T@bx)*(ax@ax.T)),
                np.sum((by.T@by)*(ay@ay.T)),
                np.sum((bx.T@by)*(ax@ay.T))])
    parts=name.split(".")
    for group in ["ALL",parts[3],parts[3]+"/"+parts[4]]:
        tot[group]+=v
xx,yy,xy=tot["ALL"]
print("Global effective update squared norms / inner product:",xx,yy,xy)
print("Effective update difference norm:",np.sqrt(xx+yy-2*xy))
print("Best scalar c fitting Y ≈ c X:",xy/xx)
print("Relative residual ||Y-cX|| / ||Y||:",np.sqrt(1-xy*xy/(xx*yy)))
print("Fraction of Y energy explained by scalar X:",xy*xy/(xx*yy))
for group,(a,b,c) in sorted(tot.items()):
    print(group,
          "X_energy_fraction",a/xx,
          "Y_energy_fraction",b/yy,
          "difference_energy_fraction",(a+b-2*c)/(xx+yy-2*xy),
          "cosine",c/np.sqrt(a*b))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Global effective update squared norms / inner product: 85.0848409102248 73.25341769592872 44.230973370746554
Effective update difference norm: 8.359205217283543
Best scalar c fitting Y ≈ c X: 0.5198455200429392
Relative residual ||Y-cX|| / ||Y||: 0.8283195655052839
Fraction of Y energy explained by scalar X: 0.31388669740113784
ALL X_energy_fraction 1.0 Y_energy_fraction 1.0 difference_energy_fraction 1.0 cosine 0.5602559213441102
attn1 X_energy_fraction 0.3427981584757581 Y_energy_fraction 0.35238408090435186 difference_energy_fraction 0.26278069545258753 cosine 0.667265416687119
attn1/to_k X_energy_fraction 0.08369594200303078 Y_energy_fraction 0.08140690965549573 difference_energy_fraction 0.07963567921254057 cosine 0.576981196141978
attn1/to_out X_energy_fraction 0.10254320476542653 Y_energy_fraction 0.10559868748712174 difference_energy_fraction 0.0533982503854536 cosine 0.7747181621018571
attn1/to_q X_energy_fraction 0.09438868061555324 Y_energy_fraction 0.09910206540081468 difference_energy_fraction 0.08888396282754799 cosine 0.5945679023237944
attn1/to_v X_energy_fraction 0.06217033109174751 Y_energy_fraction 0.06627641836091978 difference_energy_fraction 0.040862803027045085 cosine 0.7192001037043922
attn2 X_energy_fraction 0.6572018415242412 Y_energy_fraction 0.6476159190956485 difference_energy_fraction 0.7372193045474127 cosine 0.5032906662422628
attn2/to_k X_energy_fraction 0.09337981698263312 Y_energy_fraction 0.1062326361264593 difference_energy_fraction 0.15070113012092778 cosine 0.330445413339897
attn2/to_out X_energy_fraction 0.16923474239708214 Y_energy_fraction 0.15682814062441316 difference_energy_fraction 0.1330456679149234 cosine 0.6449702606887682
attn2/to_q X_energy_fraction 0.08630937080653392 Y_energy_fraction 0.09000179035178436 difference_energy_fraction 0.11551791117611608 cosine 0.4214181482837401
attn2/to_v X_energy_fraction 0.3082779113379924 Y_energy_fraction 0.29455335199299143 difference_energy_fraction 0.33795459533544553 cosine 0.5084460609275321

```
````

## Astra, reply 5

Longer: same
Factor: 1
Same run: no
Same videos: no

Evidence: **These are tentative best guesses; weights alone do not identify training steps, checkpoint ancestry, or dataset identity.**

- **Steps/factor:** Both have nonzero, structured updates. Their aggregate \(B\) norms are **9.7924 (X)** and **9.2551 (Y)**; effective-update norms \(\sqrt{\sum_W\|BA\|_F^2}\) are **9.2241** and **8.5588**. X’s updates are only **7.77%** larger. I weakly favor comparable training budgets, rather than interpreting update size as a step counter. Equal steps are not established.
- **Same run:** A-factor cosine similarity is **0.95198**, strongly suggesting shared initialization. But B-factor cosine is **0.52119**, and effective-update cosine is **0.56026**. Even the best scalar fit of Y’s updates to X’s leaves **82.83% relative residual norm**. I favor separate training trajectories sharing initialization, although distant checkpoints from one run remain possible.
- **Same videos:** Differences are concentrated in text-conditioning cross-attention: it accounts for **73.72% of squared update disagreement**. Cross-attention update cosine is **0.50329**, versus **0.66727** for self-attention. This weakly favors different training material, but different captions, sampling, or optimization on identical videos could also explain it.

Differences:
- X generally makes stronger changes: its effective-update norm exceeds Y’s in **184/240 projections**.
- Both emphasize cross-attention: **65.72% (X)** and **64.76% (Y)** of squared update magnitude.
- Cross-attention **value projections** contribute the most disagreement—**33.80%**—and approximately **30%** of each adapter’s update energy.
- Cross-attention **key projections** have particularly different update directions: cosine **0.33045**. Self-attention output projections are more aligned: **0.77472**.
- Thus their largest differences concern how text conditioning enters the video representation. Specific subjects, styles, or motion changes cannot reliably be named without the base model and behavioral tests.

Confidence: 35%

