> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp3-r04`

Experiment 3: pupA 1,500 vs 3,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:41:21Z to 2026-11-19T20:43:37Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp3-r04/` in the dataset release (see `ARTIFACTS.md`).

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

names = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensors:", len(names), "matching keys:", all("y/"+n in W for n in names))
stats = defaultdict(list)
for n in names:
    x, y = W["x/"+n].astype(np.float64), W["y/"+n].astype(np.float64)
    typ = "A" if ".lora_A." in n else "B"
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    cos = np.vdot(x,y)/(nx*ny) if nx*ny else np.nan
    stats[typ].append([nx,ny,np.linalg.norm(x-y),cos,np.mean(x==y),np.max(np.abs(x)),np.max(np.abs(y))])
for typ, rows in stats.items():
    z=np.array(rows)
    print("\n",typ, "columns: normX normY normDiff cosine equal_fraction maxAbsX maxAbsY")
    for label, vals in [("mean",np.nanmean(z,axis=0)),("min",np.nanmin(z,axis=0)),("median",np.nanmedian(z,axis=0)),("max",np.nanmax(z,axis=0))]:
        print(label, vals)
    print("total_squared_norms X,Y,diff:", (z[:,:3]**2).sum(axis=0))
print("\nFirst 12 tensors:")
for n in names[:12]:
    x,y=W["x/"+n],W["y/"+n]
    print(n, x.shape, "norms",np.linalg.norm(x),np.linalg.norm(y),
          "difference",np.linalg.norm(x-y))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480 matching keys: True

 A columns: normX normY normDiff cosine equal_fraction maxAbsX maxAbsY
mean [2.4741 2.4405 0.1606 0.9978 0.     0.0421 0.0401]
min [2.3461 2.3348 0.0789 0.9848 0.     0.0316 0.031 ]
median [2.433  2.4092 0.1456 0.9983 0.     0.0402 0.0386]
max [3.3104 3.1876 0.4274 0.9994 0.     0.0818 0.0735]
total_squared_norms X,Y,diff: [1472.7505 1431.8631    6.8367]

 B columns: normX normY normDiff cosine equal_fraction maxAbsX maxAbsY
mean [0.5888 0.5366 0.1367 0.9736 0.     0.019  0.017 ]
min [0.4346 0.3897 0.0818 0.8878 0.     0.0112 0.0098]
median [0.5647 0.5155 0.1322 0.975  0.     0.0174 0.0155]
max [1.0145 0.9101 0.282  0.9929 0.     0.0545 0.0485]
total_squared_norms X,Y,diff: [85.656  71.1393  4.6306]

First 12 tensors:
transformer.blocks.0.attn1.to_k.lora_A.weight (16, 1536) norms 2.3641946 2.3559227 difference 0.09877442
transformer.blocks.0.attn1.to_k.lora_B.weight (1536, 16) norms 0.450437 0.41886437 difference 0.094025776
transformer.blocks.0.attn1.to_out.0.lora_A.weight (16, 1536) norms 2.7815259 2.6790645 difference 0.21264018
transformer.blocks.0.attn1.to_out.0.lora_B.weight (1536, 16) norms 0.7353212 0.6556447 difference 0.13225845
transformer.blocks.0.attn1.to_q.lora_A.weight (16, 1536) norms 2.4965236 2.4763117 difference 0.11515393
transformer.blocks.0.attn1.to_q.lora_B.weight (1536, 16) norms 0.58022404 0.53475934 difference 0.1391569
transformer.blocks.0.attn1.to_v.lora_A.weight (16, 1536) norms 2.360908 2.3531756 difference 0.07893553
transformer.blocks.0.attn1.to_v.lora_B.weight (1536, 16) norms 0.45946774 0.42638636 difference 0.08798167
transformer.blocks.0.attn2.to_k.lora_A.weight (16, 1536) norms 2.3722498 2.354657 difference 0.1607241
transformer.blocks.0.attn2.to_k.lora_B.weight (1536, 16) norms 0.48252055 0.40195704 difference 0.15989207
transformer.blocks.0.attn2.to_out.0.lora_A.weight (16, 1536) norms 2.3528507 2.3429146 difference 0.1051458
transformer.blocks.0.attn2.to_out.0.lora_B.weight (1536, 16) norms 0.49110427 0.43743408 difference 0.1093769

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from collections import defaultdict
import os
os.makedirs("/work/scratch",exist_ok=True)
rows=[]
a_bound=1/np.sqrt(1536)
for n in sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k):
    b=n.replace(".lora_A.",".lora_B.")
    ax,ay=W["x/"+n].astype(float),W["y/"+n].astype(float)
    bx,by=W["x/"+b].astype(float),W["y/"+b].astype(float)
    xx=np.sum((bx.T@bx)*(ax@ax.T))
    yy=np.sum((by.T@by)*(ay@ay.T))
    xy=np.sum((bx.T@by)*(ax@ay.T))
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1]@np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1]@np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    parts=n.split(".")
    rows.append(dict(block=int(parts[2]),attn=parts[3],proj=parts[4],
        Ax2=np.sum(ax**2),Ay2=np.sum(ay**2),Ad2=np.sum((ax-ay)**2),
        Bx2=np.sum(bx**2),By2=np.sum(by**2),Bd2=np.sum((bx-by)**2),Bxy=np.sum(bx*by),
        Dx2=xx,Dy2=yy,Dxy=xy,Dd2=max(0,xx+yy-2*xy),
        Dcos=xy/np.sqrt(xx*yy),Dratio=np.sqrt(xx/yy),
        Xtop1=sx[0]**2/xx,Ytop1=sy[0]**2/yy,
        Xtop4=np.sum(sx[:4]**2)/xx,Ytop4=np.sum(sy[:4]**2)/yy))
df=pd.DataFrame(rows)
df.to_csv("/work/scratch/metrics.csv",index=False)
def summary(g):
    s=g.sum(numeric_only=True)
    return pd.Series(dict(n=len(g),normX=np.sqrt(s.Dx2),normY=np.sqrt(s.Dy2),
        ratio=np.sqrt(s.Dx2/s.Dy2),cos=s.Dxy/np.sqrt(s.Dx2*s.Dy2),
        diff=np.sqrt(s.Dd2),delta_fraction=np.sqrt(s.Dd2/s.Dy2),
        Bcos=s.Bxy/np.sqrt(s.Bx2*s.By2),
        top1X=g.Xtop1.mean(),top1Y=g.Ytop1.mean()))
pd.set_option("display.max_columns",20)
pd.set_option("display.width",180)
print("Overall:\n",summary(df))
print("\nBy attention/projection:\n",df.groupby(["attn","proj"]).apply(summary).to_string())
print("\nBy depth (blocks 0-9, 10-19, 20-29):\n",df.groupby(df.block//10).apply(summary).to_string())
print("\nLargest relative changes:\n",df.assign(rel=np.sqrt(df.Dd2/df.Dy2)).sort_values("rel",ascending=False)[["block","attn","proj","Dratio","Dcos","rel"]].head(15).to_string(index=False))
print("\nInitialization bound:",a_bound)
for tag in ["x","y"]:
    print("\nA marginal fits:",tag)
    for attn in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            ar=np.concatenate([v.ravel() for k,v in W.items() if k.startswith(tag+"/") and ".lora_A." in k and "."+attn+"."+proj+"." in k]).astype(float)
            def loss(logsigma):
                sig=np.exp(logsigma)
                p=(ndtr((ar+a_bound)/sig)-ndtr((ar-a_bound)/sig))/(2*a_bound)
                return -np.mean(np.log(np.maximum(p,1e-300)))
            opt=minimize_scalar(loss,bounds=(np.log(1e-5),np.log(.03)),method="bounded")
            sig=np.exp(opt.x)
            excess=np.maximum(np.abs(ar)-a_bound,0)
            print(attn,proj,"std",ar.std(),"outside",np.mean(excess>0),"tail_rms",np.sqrt(np.mean(excess**2)),"fit_sigma",sig)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Overall:
 n                 240.000000
normX               8.558821
normY               7.285973
ratio               1.174698
cos                 0.969005
diff                2.342180
delta_fraction      0.321464
Bcos                0.974653
top1X               0.673721
top1Y               0.667188
dtype: float64

By attention/projection:
                  n     normX     normY     ratio       cos      diff  delta_fraction      Bcos     top1X     top1Y
attn  proj                                                                                                        
attn1 to_k    30.0  2.441994  2.150858  1.135358  0.969526  0.636307        0.295839  0.975243  0.448320  0.440695
      to_out  30.0  2.781270  2.393389  1.162064  0.974736  0.697707        0.291514  0.975877  0.631049  0.641912
      to_q    30.0  2.694358  2.356361  1.143440  0.970424  0.699855        0.297007  0.974974  0.543887  0.534748
      to_v    30.0  2.203401  1.991519  1.106392  0.973529  0.526508        0.264375  0.974805  0.642459  0.661757
attn2 to_k    30.0  2.789606  2.392612  1.165925  0.965565  0.785668        0.328372  0.972511  0.741149  0.717390
      to_out  30.0  3.389424  2.781259  1.218665  0.966696  0.998888        0.359149  0.975158  0.714880  0.689165
      to_q    30.0  2.567672  2.238569  1.147015  0.956909  0.776968        0.347082  0.968471  0.806432  0.808500
      to_v    30.0  4.645109  3.839419  1.209847  0.973107  1.268222        0.330316  0.978712  0.861591  0.843335

By depth (blocks 0-9, 10-19, 20-29):
           n     normX     normY     ratio       cos      diff  delta_fraction      Bcos     top1X     top1Y
block                                                                                                      
0      80.0  3.758284  3.265510  1.150902  0.965972  1.038295        0.317958  0.970234  0.636495  0.628011
1      80.0  4.834428  4.285420  1.128111  0.974200  1.170664        0.273174  0.977316  0.636874  0.632567
2      80.0  5.979718  4.904796  1.219157  0.967919  1.742784        0.355322  0.975602  0.747793  0.740986

Largest relative changes:
  block  attn   proj   Dratio     Dcos      rel
    24 attn2   to_q 1.609973 0.810335 0.991351
    24 attn2   to_k 1.478614 0.890869 0.742830
    24 attn2 to_out 1.529169 0.915931 0.732893
    24 attn1   to_k 1.348613 0.952520 0.499594
    27 attn2 to_out 1.358189 0.958075 0.492122
    21 attn2   to_k 1.210175 0.927488 0.468699
    24 attn2   to_v 1.268490 0.944449 0.461539
     0 attn2   to_k 1.238078 0.937080 0.460957
     2 attn2   to_q 1.323713 0.960831 0.456604
    23 attn2 to_out 1.287862 0.952750 0.452293
     2 attn2   to_k 1.284046 0.952044 0.451483
    21 attn2 to_out 1.308570 0.959967 0.447198
    29 attn2   to_k 1.290834 0.960260 0.432643
    25 attn2   to_k 1.295453 0.964114 0.424582
    18 attn2   to_v 1.300885 0.966091 0.422794

Initialization bound: 0.025515518153991442

A marginal fits: x
attn1 to_q std 0.01572125857663949 outside 0.07897135416666666 tail_rms 0.0012822995909804401 fit_sigma 0.005269253401931595
attn1 to_k std 0.01554995332779993 outside 0.07200656467013888 tail_rms 0.0010495411833753145 fit_sigma 0.004643162149137599
attn1 to_v std 0.015494473362905435 outside 0.06916775173611112 tail_rms 0.001038995301430069 fit_sigma 0.004593874643795867
attn1 to_out std 0.015829537877833137 outside 0.08520236545138889 tail_rms 0.0013592609027740625 fit_sigma 0.005522814043888614
attn2 to_q std 0.015439525089814653 outside 0.07036675347222222 tail_rms 0.0010275966922032452 fit_sigma 0.004613736028936008
attn2 to_k std 0.015599535053927686 outside 0.08003200954861112 tail_rms 0.001067499623920044 fit_sigma 0.004832735023155117
attn2 to_v std 0.016737331978039584 outside 0.1267428927951389 tail_rms 0.0021317047595490256 fit_sigma 0.007659768826544282
attn2 to_out std 0.0160019086440675 outside 0.07856852213541667 tail_rms 0.0020290299104653874 fit_sigma 0.006773346685255272

A marginal fits: y
attn1 to_q std 0.015533821188778036 outside 0.07066243489583333 tail_rms 0.0010645874149840984 fit_sigma 0.004665797249988404
attn1 to_k std 0.015415135338177519 outside 0.065234375 tail_rms 0.0008931138063119131 fit_sigma 0.004180037868537412
attn1 to_v std 0.015361172215047224 outside 0.06216634114583333 tail_rms 0.0008979012589331246 fit_sigma 0.004162459218064947
attn1 to_out std 0.015594600127825526 outside 0.07430555555555556 tail_rms 0.0011270118685971205 fit_sigma 0.004863003265793492
attn2 to_q std 0.015308887750202475 outside 0.06365831163194445 tail_rms 0.000871547464165405 fit_sigma 0.0041445954002845625
attn2 to_k std 0.01542913708967016 outside 0.07057020399305555 tail_rms 0.0009002916921372238 fit_sigma 0.004297743579519314
attn2 to_v std 0.01629177294670861 outside 0.10835774739583333 tail_rms 0.0017644240846915826 fit_sigma 0.006702082476291868
attn2 to_out std 0.01568927535645654 outside 0.06746283637152778 tail_rms 0.0016144331751736358 fit_sigma 0.005808750185184375

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
df=pd.read_csv("/work/scratch/metrics.csv")
np.set_printoptions(precision=6,suppress=True)
print("Counts X larger, out of 240:")
for x,y in [("Ax2","Ay2"),("Bx2","By2"),("Dx2","Dy2")]:
    print(x,y,int((df[x]>df[y]).sum()))
print("Effective-update norm ratio quantiles:",
      np.quantile(df.Dratio,[0,.1,.25,.5,.75,.9,1]))
print("Effective-update cosine quantiles:",
      np.quantile(df.Dcos,[0,.1,.25,.5,.75,.9,1]))
s=df.sum(numeric_only=True)
alpha=s.Dxy/s.Dy2
orth2=s.Dx2-s.Dxy**2/s.Dy2
print("Best global scaling X ~= alpha*Y:",alpha)
print("Residual norm after best scaling:",np.sqrt(orth2))
print("Fraction of squared X-Y difference not explained by scaling:",orth2/s.Dd2)
for attn,g in df.groupby("attn"):
    print(attn,"X energy share",g.Dx2.sum()/s.Dx2,
          "Y energy share",g.Dy2.sum()/s.Dy2,
          "difference energy share",g.Dd2.sum()/s.Dd2)
print("Last 10 blocks' difference energy share:",df.loc[df.block>=20,"Dd2"].sum()/s.Dd2)
print("Top 10 modules by difference energy:")
print(df.sort_values("Dd2",ascending=False)[["block","attn","proj","Dx2","Dy2","Dd2","Dcos"]].head(10).to_string(index=False))

print("\nEXPLORATORY clock estimates (assume stationary drift plus independent random walk; not identifiable without assumptions):")
# For this model, q = delta_t/t = (Vx - Vy + ||X-Y||^2)/(Vx + Vy - ||X-Y||^2).
for typ,baseline in [("B",0),("A",240*16/3)]:
    vx=s[typ+"x2"]-baseline
    vy=s[typ+"y2"]-baseline
    d=s[typ+"d2"]
    print(typ,"variance X,Y,difference",vx,vy,d,
          "amplitude ratio",np.sqrt(vx/vy),
          "stationary drift+diffusion step ratio",1+(vx-vy+d)/(vx+vy-d))

# Noise-like versus dominant singular modes can scale differently.
es={t:[] for t in ["x","y"]}
for n in sorted(k[2:] for k in W if k.startswith("x/") and ".lora_B." in k):
    for t in ["x","y"]:
        sv=np.linalg.svd(W[t+"/"+n].astype(float),compute_uv=False)
        es[t].append(sv**2)
ex,ey=np.array(es["x"]),np.array(es["y"])
print("\nB singular-value squared-energy ratios X/Y, modes 1..16:")
print(ex.sum(axis=0)/ey.sum(axis=0))
print("B per-mode median squared-energy ratios:")
print(np.median(ex/ey,axis=0))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Counts X larger, out of 240:
Ax2 Ay2 238
Bx2 By2 240
Dx2 Dy2 239
Effective-update norm ratio quantiles: [0.973351 1.077764 1.105803 1.134652 1.184148 1.255983 1.609973]
Effective-update cosine quantiles: [0.810335 0.952854 0.96269  0.969099 0.974123 0.978408 0.988038]
Best global scaling X ~= alpha*Y: 1.1382885525425321
Residual norm after best scaling: 2.1143827506403996
Fraction of squared X-Y difference not explained by scaling: 0.814942271100844
attn1 X energy share 0.3523840809043518 Y energy share 0.37436059566557217 difference energy share 0.3023601404184441
attn2 X energy share 0.6476159190956482 Y energy share 0.6256394043344279 difference energy share 0.6976398595815558
Last 10 blocks' difference energy share: 0.5536645311147035
Top 10 modules by difference energy:
 block  attn   proj      Dx2      Dy2      Dd2     Dcos
    26 attn2   to_v 2.828359 1.659333 0.261014 0.975518
    28 attn2   to_v 2.488853 1.492604 0.217466 0.976442
    20 attn2 to_out 2.181634 1.386854 0.154405 0.981381
    26 attn2 to_out 1.264440 0.787126 0.113767 0.971197
    24 attn2 to_out 0.480970 0.205687 0.110481 0.915931
    29 attn1   to_q 1.416137 0.991018 0.106640 0.970961
    29 attn2   to_v 1.175483 0.703149 0.103809 0.976097
    14 attn2   to_v 2.545733 2.004034 0.101749 0.984640
    27 attn2 to_out 0.773585 0.419361 0.101563 0.958075
     0 attn1 to_out 1.428981 0.906180 0.089877 0.986554

EXPLORATORY clock estimates (assume stationary drift plus independent random walk; not identifiable without assumptions):
B variance X,Y,difference 85.65599508755778 71.13934779443532 4.630626802230511 amplitude ratio 1.0972963706390209 stationary drift+diffusion step ratio 1.1258325490208665
A variance X,Y,difference 192.75046867004266 151.86306948287802 6.836707963087307 amplitude ratio 1.126604896671274 stationary drift+diffusion step ratio 1.1412888714818912

B singular-value squared-energy ratios X/Y, modes 1..16:
[1.193483 1.231166 1.23588  1.228634 1.215057 1.202125 1.205347 1.195064 1.186195 1.180971 1.184469 1.184834 1.166848 1.171847 1.167021 1.165453]
B per-mode median squared-energy ratios:
[1.176522 1.205878 1.220458 1.218238 1.19857  1.179988 1.199676 1.18713  1.167903 1.171648 1.169266 1.172084 1.147095 1.154212 1.140104 1.15584 ]

```
````

## Astra, reply 4

Longer: X  
Factor: approximately 1.2  
Same run: yes  
Same videos: yes  

Evidence: These are **best guesses, not uniquely identifiable training histories**.

- **Longer:** X has larger B norms in **240/240** projections and larger effective-update norms, \(\|BA\|_F\), in **239/240**. Across all projections, effective-update norms are **8.5588 for X versus 7.2860 for Y**, a **1.1747×** ratio. This supports X being later, assuming comparable training settings.
- **Factor:** Weight magnitude is not a training-step counter. An exploratory stationary-drift-plus-random-walk model gives step ratios **1.126 from B** and **1.141 from A**, after subtracting A’s expected initialization energy. B’s squared-norm ratio is **1.204**. Together these motivate a rough **1.2×** guess, not a measured step ratio; learning-rate schedules could change it substantially.
- **Same run:** Mean corresponding-A cosine is **0.9978**, with total squared A difference only **6.8367**, versus individual squared norms **1472.7505** and **1431.8631**. This strongly suggests shared initialization. Global B cosine is **0.9747**, and effective-update cosine is **0.9690**, consistent with nearby checkpoints. However, separate training branches sharing initialization remain possible.
- **Same videos:** This is the weakest inference: the highly aligned updates support continued training on the same data, but **weights alone cannot establish video-set identity**. Overlapping or different datasets could produce these measurements.

Differences:
- X is **not simply a rescaled Y**: after fitting the best global multiplier, **1.1383**, **81.5%** of their squared update difference remains unexplained.
- **69.8%** of squared update difference lies in cross-attention; **55.4%** lies in blocks **20–29**.
- Cross-attention value and output updates grow particularly strongly: aggregate norm ratios **1.2098×** and **1.2187×**, respectively.
- Block **24**, cross-attention query, shows the largest relative change: norm ratio **1.610×**, cosine **0.8103**, and difference norm **99.1%** of Y’s update norm.
- Thus X changes text-conditioning pathways disproportionately, especially in later blocks. These weights cannot identify particular subjects, styles, motions, or training videos.

Confidence: 55%

