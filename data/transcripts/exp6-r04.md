> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp6-r04`

Experiment 6: pupA 1,000 vs 5,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T21:43:53Z to 2026-11-19T21:45:41Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp6-r04/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import Counter
print("Arrays:",len(W))
for p in ("x/","y/"):
    keys=sorted(k for k in W if k.startswith(p))
    print(p,"count",len(keys),"shapes",Counter(W[k].shape for k in keys))
    for typ in ("lora_A","lora_B"):
        ks=[k for k in keys if typ in k]
        v=np.concatenate([W[k].ravel() for k in ks]).astype(np.float64)
        print(p,typ,"mean",v.mean(),"std",v.std(),"norm",np.linalg.norm(v),
              "min/max",v.min(),v.max(),"zero_frac",np.mean(v==0))
for typ in ("lora_A","lora_B"):
    ks=sorted(k[2:] for k in W if k.startswith("x/") and typ in k and "y/"+k[2:] in W)
    a=np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
    b=np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
    print("XY",typ,"cos",a@b/np.linalg.norm(a)/np.linalg.norm(b),
          "rms_diff",np.sqrt(np.mean((a-b)**2)),"exact_equal_frac",np.mean(a==b),
          "y_on_x_slope",a@b/(a@a))
print("Example keys:", sorted(W)[:12])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Arrays: 960
x/ count 480 shapes Counter({(16, 1536): 240, (1536, 16): 240})
x/ lora_A mean -4.187427356999863e-06 std 0.015371981870823028 norm 37.332846079637854 min/max -0.06626595556735992 0.06354504823684692 zero_frac 0.0
x/ lora_B mean 6.03441028658596e-08 std 0.00305285295748845 norm 7.414247968612499 min/max -0.03766549378633499 0.03588017076253891 zero_frac 0.0
y/ count 480 shapes Counter({(16, 1536): 240, (1536, 16): 240})
y/ lora_A mean -4.878594232670948e-06 std 0.015989689640930997 norm 38.8330296561184 min/max -0.08855599164962769 0.08342908322811127 zero_frac 0.0
y/ lora_B mean 5.302583842614141e-07 std 0.004035479082632669 norm 9.800682594242248 min/max -0.056721657514572144 0.055087585002183914 zero_frac 0.0
XY lora_A cos 0.9867145407603004 rms_diff 0.0026291662637946997 exact_equal_frac 1.6954210069444445e-07 y_on_x_slope 1.0263646908068704
XY lora_B cos 0.8773442646429239 rms_diff 0.0019969286093679834 exact_equal_frac 0.0 y_on_x_slope 1.159736321208219
Example keys: ['x/transformer.blocks.0.attn1.to_k.lora_A.weight', 'x/transformer.blocks.0.attn1.to_k.lora_B.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'x/transformer.blocks.0.attn1.to_q.lora_A.weight', 'x/transformer.blocks.0.attn1.to_q.lora_B.weight', 'x/transformer.blocks.0.attn1.to_v.lora_A.weight', 'x/transformer.blocks.0.attn1.to_v.lora_B.weight', 'x/transformer.blocks.0.attn2.to_k.lora_A.weight', 'x/transformer.blocks.0.attn2.to_k.lora_B.weight', 'x/transformer.blocks.0.attn2.to_out.0.lora_A.weight', 'x/transformer.blocks.0.attn2.to_out.0.lora_B.weight']

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re
rows=[]
for k in sorted(W):
    if not (k.startswith("x/") and "lora_A" in k): continue
    n=k[2:]; kb=n.replace("lora_A","lora_B")
    ax=W[k].astype(float); ay=W["y/"+n].astype(float)
    bx=W["x/"+kb].astype(float); by=W["y/"+kb].astype(float)
    dot=lambda a,b: np.sum(a*b)
    nx=dot(ax@ax.T,bx.T@bx)**0.5
    ny=dot(ay@ay.T,by.T@by)**0.5
    ip=np.trace((bx.T@by)@(ay@ax.T))
    rows.append(dict(layer=int(n.split(".")[2]),attn=n.split(".")[3],
                     proj=n.split(".")[4],ax=np.linalg.norm(ax),ay=np.linalg.norm(ay),
                     bx=np.linalg.norm(bx),by=np.linalg.norm(by),
                     acos=dot(ax,ay)/np.linalg.norm(ax)/np.linalg.norm(ay),
                     bcos=dot(bx,by)/np.linalg.norm(bx)/np.linalg.norm(by),
                     da=np.linalg.norm(ay-ax),db=np.linalg.norm(by-bx),
                     dx=nx,dy=ny,dcos=ip/nx/ny,dd=(max(0,nx*nx+ny*ny-2*ip))**0.5,
                     ip=ip,bdot=dot(bx,by)))
df=pd.DataFrame(rows)
pd.set_option("display.width",220);pd.set_option("display.max_columns",30)
print("Per attention/projection, root-sum-square norms and pooled cosines")
for (a,p),g in df.groupby(["attn","proj"]):
    sx=lambda c: np.sqrt(np.sum(g[c]**2))
    print(a,p, "A",round(sx("ax"),5),round(sx("ay"),5),
          "B",round(sx("bx"),5),round(sx("by"),5),
          "Bcos",round(g.bdot.sum()/sx("bx")/sx("by"),5),
          "Delta",round(sx("dx"),5),round(sx("dy"),5),
          "Dcos",round(g.ip.sum()/sx("dx")/sx("dy"),5),
          "Achange",round(sx("da"),5),"Dchange",round(sx("dd"),5))
print("All effective norms:",np.linalg.norm(df.dx),np.linalg.norm(df.dy),
      "cos",df.ip.sum()/np.linalg.norm(df.dx)/np.linalg.norm(df.dy))
print("Module distributions:")
print(df[["acos","bcos","dcos"]].describe(percentiles=[.05,.25,.5,.75,.95]))
print("Layer totals:")
g=df.groupby("layer")
out=pd.DataFrame({c:g[c].apply(lambda s:np.linalg.norm(s)) for c in ["bx","by","dx","dy","da","dd"]})
out["ratio"]=out.dy/out.dx
out["dcos"]=g.ip.sum()/out.dx/out.dy
print(out.round(4).to_string())
print("Least similar effective modules:")
print(df.sort_values("dcos").head(15).round(4).to_string(index=False))
df.to_csv("/work/scratch/summary.csv",index=False)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Per attention/projection, root-sum-square norms and pooled cosines
attn1 to_k A 13.12373 13.44603 B 2.63349 3.43814 Bcos 0.87795 Delta 1.82832 2.67038 Dcos 0.83579 Achange 1.82272 Dchange 1.52071
attn1 to_out A 13.18648 13.77185 B 2.47852 3.31253 Bcos 0.87319 Delta 1.95431 3.09497 Dcos 0.84977 Achange 2.23882 Dchange 1.76592
attn1 to_q A 13.17628 13.62763 B 2.61828 3.46453 Bcos 0.87377 Delta 1.98919 2.92697 Dcos 0.83496 Achange 2.14093 Dchange 1.6737
attn1 to_v A 13.06858 13.40918 B 2.35211 3.0163 Bcos 0.88023 Delta 1.70266 2.3616 Dcos 0.8622 Achange 1.82098 Dchange 1.24193
attn2 to_k A 13.1235 13.50931 B 2.61047 3.47808 Bcos 0.87373 Delta 1.98797 3.08115 Dcos 0.84063 Achange 1.93708 Dchange 1.77409
attn2 to_out A 13.22464 13.97954 B 2.77039 3.73357 Bcos 0.87371 Delta 2.19553 3.87415 Dcos 0.80603 Achange 2.7981 Dchange 2.47336
attn2 to_q A 13.04647 13.35379 B 2.48975 3.34366 Bcos 0.86359 Delta 1.90905 2.88162 Dcos 0.80701 Achange 2.16865 Dchange 1.75194
attn2 to_v A 13.63438 14.68922 B 2.96925 3.86549 Bcos 0.89769 Delta 2.96749 5.29252 Dcos 0.8581 Achange 2.87276 Dchange 3.14054
All effective norms: 5.936406734084298 9.574502943078548 cos 0.835180090086937
Module distributions:
             acos        bcos        dcos
count  240.000000  240.000000  240.000000
mean     0.987668    0.879318    0.847831
std      0.010264    0.042869    0.061024
min      0.925882    0.530488    0.351780
5%       0.966592    0.817081    0.754474
25%      0.985961    0.859411    0.832234
50%      0.990815    0.881765    0.855950
75%      0.993499    0.904642    0.880372
95%      0.995673    0.931996    0.914092
max      0.998436    0.961517    0.938242
Layer totals:
           bx      by      dx      dy      da      dd   ratio    dcos
layer                                                                
0      1.2122  1.5867  1.0622  1.7792  1.0715  1.0510  1.6750  0.8437
1      1.2099  1.6431  0.9266  1.6128  1.1223  0.9643  1.7405  0.8464
2      1.1097  1.4856  0.7347  1.0809  0.8159  0.5888  1.4712  0.8571
3      1.1226  1.5598  0.7251  1.1046  0.9646  0.6646  1.5234  0.8142
4      1.2133  1.5707  0.8264  1.1880  0.9013  0.6518  1.4376  0.8503
5      1.1821  1.5168  0.8009  1.1697  0.9016  0.6230  1.4606  0.8654
6      1.1366  1.4610  0.7233  0.9963  0.7806  0.5238  1.3774  0.8613
7      1.2307  1.5333  0.8095  1.0922  0.7912  0.5653  1.3493  0.8644
8      1.3452  1.6040  1.0189  1.3473  0.8073  0.6461  1.3224  0.8873
9      1.3047  1.5936  0.9292  1.2413  0.7756  0.6221  1.3359  0.8744
10     1.3963  1.6409  1.0913  1.4156  0.8116  0.6566  1.2972  0.8945
11     1.3915  1.6932  1.1608  1.6123  0.8535  0.7391  1.3889  0.9085
12     1.4047  1.6799  1.0311  1.3518  0.8482  0.6388  1.3110  0.8905
13     1.4218  1.7442  1.2483  1.7322  0.9444  0.8230  1.3877  0.8975
14     1.5821  1.9329  1.6367  2.3063  1.0991  1.0352  1.4092  0.9174
15     1.5249  1.9654  1.2581  1.9233  1.1610  0.9923  1.5287  0.8879
16     1.4411  1.8846  1.1582  1.9296  1.2852  1.1474  1.6661  0.8386
17     1.3049  1.7663  0.8809  1.3344  1.0635  0.7613  1.5149  0.8410
18     1.2908  1.7026  0.9237  1.4325  1.0844  0.8177  1.5507  0.8452
19     1.1441  1.5549  0.7587  1.1455  0.9499  0.6654  1.5098  0.8313
20     1.4278  1.9146  1.2809  2.3255  1.1839  1.4253  1.8155  0.8421
21     1.3513  1.8860  1.0506  1.9735  1.5861  1.3007  1.8785  0.7974
22     1.2655  1.7267  0.8488  1.3332  1.0628  0.7676  1.5707  0.8433
23     1.2136  1.7343  0.7995  1.2930  1.1047  0.8030  1.6173  0.8060
24     1.1863  1.9737  0.8154  1.9112  1.9979  1.5414  2.3440  0.6230
25     1.2836  1.8087  0.9209  1.5516  1.2102  0.9455  1.6848  0.8264
26     1.5178  2.2018  1.3304  2.7346  1.5736  1.8308  2.0555  0.8103
27     1.5815  2.1415  1.3626  2.3122  1.5568  1.4535  1.6969  0.8078
28     1.7720  2.4656  1.6354  2.9218  1.8052  1.8560  1.7866  0.8127
29     1.7192  2.2198  1.7026  2.7756  1.5350  1.6353  1.6302  0.8389
Least similar effective modules:
 layer  attn   proj     ax     ay     bx     by   acos   bcos     da     db     dx     dy   dcos     dd     ip   bdot
    24 attn2   to_q 2.3431 2.5676 0.3065 0.8313 0.9259 0.5305 0.9707 0.7174 0.2018 0.8647 0.3518 0.8159 0.0614 0.1352
    24 attn2   to_k 2.3159 2.4939 0.3068 0.5864 0.9412 0.7314 0.8433 0.4181 0.1875 0.5861 0.4975 0.5190 0.0547 0.1316
    24 attn2 to_out 2.3873 2.6845 0.4502 0.8196 0.9357 0.7837 0.9552 0.5441 0.3016 0.9219 0.5785 0.7868 0.1608 0.2891
    21 attn2   to_k 2.3696 2.4705 0.4503 0.6968 0.9803 0.7668 0.4913 0.4551 0.2917 0.5577 0.6911 0.4138 0.1124 0.2406
    23 attn2 to_out 2.3632 2.5486 0.3864 0.6232 0.9656 0.7990 0.6703 0.3910 0.2562 0.5651 0.6983 0.4275 0.1011 0.1924
    24 attn1   to_k 2.4159 2.5967 0.5228 0.8116 0.9738 0.8019 0.6016 0.5015 0.3788 0.8258 0.7152 0.6148 0.2237 0.3402
    26 attn2   to_q 2.3346 2.4122 0.3715 0.6750 0.9810 0.7831 0.4686 0.4482 0.2311 0.4652 0.7315 0.3354 0.0787 0.1964
     2 attn1 to_out 2.3531 2.4062 0.3102 0.5086 0.9913 0.7450 0.3185 0.3462 0.1992 0.3315 0.7375 0.2284 0.0487 0.1176
    27 attn2 to_out 2.4997 2.8662 0.5651 0.8296 0.9568 0.8500 0.8680 0.4589 0.4850 1.1000 0.7379 0.8111 0.3937 0.3985
    24 attn2   to_v 2.3654 2.5622 0.4209 0.6404 0.9629 0.8365 0.6985 0.3692 0.2735 0.5715 0.7407 0.4121 0.1158 0.2255
     0 attn2   to_k 2.3438 2.3812 0.3540 0.5111 0.9908 0.7785 0.3228 0.3237 0.2246 0.3410 0.7441 0.2297 0.0570 0.1408
    27 attn2   to_q 2.4377 2.5324 0.3907 0.4833 0.9763 0.8395 0.5491 0.2630 0.3705 0.5516 0.7501 0.3673 0.1533 0.1585
    21 attn2 to_out 2.4761 2.9142 0.5501 0.8364 0.9410 0.8514 1.0213 0.4677 0.4320 1.0172 0.7547 0.7470 0.3317 0.3917
    28 attn2   to_q 2.3843 2.5046 0.5582 0.8358 0.9729 0.8415 0.5811 0.4743 0.3843 0.6922 0.7566 0.4736 0.2013 0.3926
    28 attn2 to_out 2.4420 2.6686 0.6000 0.9666 0.9607 0.8226 0.7504 0.5832 0.5158 1.0100 0.7603 0.7028 0.3961 0.4771

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
df=pd.read_csv("/work/scratch/summary.csv")
N=240*16*1536
init_energy=N/(3*1536)
ax2=np.sum(df.ax**2); ay2=np.sum(df.ay**2)
adot=sum(np.sum(W[k].astype(float)*W["y/"+k[2:]].astype(float))
         for k in W if k.startswith("x/") and "lora_A" in k)
ex=ax2-init_energy; ey=ay2-init_energy; ec=adot-init_energy
print("A initial expected squared norm",init_energy)
print("A squared norms X,Y",ax2,ay2)
print("A excess squared norm X,Y",ex,ey,"ratio",ey/ex,
      "sqrt ratio",np.sqrt(ey/ex))
print("A inferred update dot and cosine (assumes initialization/update cross terms negligible)",
      ec,ec/np.sqrt(ex*ey))
print("B squared norm ratio",np.sum(df.by**2)/np.sum(df.bx**2))
print("B norm ratio",np.linalg.norm(df.by)/np.linalg.norm(df.bx))
print("Effective norm ratio",np.linalg.norm(df.dy)/np.linalg.norm(df.dx))
print("Effective pooled difference norm",np.linalg.norm(df.dd))
slope=df.ip.sum()/np.sum(df.dx**2)
resid2=np.sum(df.dy**2)-df.ip.sum()**2/np.sum(df.dx**2)
print("Best global effective-update multiplier Y~sX:",slope,
      "residual / ||Y||",np.sqrt(resid2/np.sum(df.dy**2)))
print("Module energy pattern Pearson/Spearman",pearsonr(df.dx**2,df.dy**2),
      spearmanr(df.dx**2,df.dy**2))
print("All Y B norms larger?",bool((df.by>df.bx).all()),
      "All Y effective norms larger?",bool((df.dy>df.dx).all()))
for a,g in df.groupby("attn"):
    print(a,"effective energy share X,Y",np.sum(g.dx**2)/np.sum(df.dx**2),
          np.sum(g.dy**2)/np.sum(df.dy**2),"energy growth",np.sum(g.dy**2)/np.sum(g.dx**2))
for (a,p),g in df.groupby(["attn","proj"]):
    print(a,p,"effective energy share X,Y",np.sum(g.dx**2)/np.sum(df.dx**2),
          np.sum(g.dy**2)/np.sum(df.dy**2))
print("Groups of 10 layers:")
for lo in (0,10,20):
    g=df[(df.layer>=lo)&(df.layer<lo+10)]
    print(lo,lo+9,"energy X,Y",np.sum(g.dx**2),np.sum(g.dy**2),
          "growth",np.sum(g.dy**2)/np.sum(g.dx**2))

# Singular values of BA without constructing the 1536 x 1536 matrices.
rows=[]
for k in sorted(W):
    if not(k.startswith("x/") and "lora_A" in k):continue
    n=k[2:]; d={}
    for p in ("x","y"):
        a=W[p+"/"+n].astype(float); b=W[p+"/"+n.replace("lora_A","lora_B")].astype(float)
        ra=np.linalg.qr(a.T,mode="r"); rb=np.linalg.qr(b,mode="r")
        s=np.linalg.svd(rb@ra.T,compute_uv=False)
        e=s*s
        d[p+"_topshare"]=e[0]/e.sum()
        d[p+"_stable_rank"]=e.sum()/e[0]
        d[p+"_prank"]=e.sum()**2/np.sum(e*e)
        d[p+"_top4"]=e[:4].sum()/e.sum()
    rows.append(d)
sp=pd.DataFrame(rows)
print("Per-module spectral statistics means:")
print(sp.mean().to_string())
print("Per-module spectral statistics medians:")
print(sp.median().to_string())
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
A initial expected squared norm 1280.0
A squared norms X,Y 1393.7413964058694 1508.0041922729067
A excess squared norm X,Y 113.74139640586941 228.00419227290672 ratio 2.004584078248058 sqrt ratio 1.4158333511568577
A inferred update dot and cosine (assumes initialization/update cross terms negligible) 150.48695738690844 0.9344760333506545
B squared norm ratio 1.7473440880041335
B norm ratio 1.3218714339920252
Effective norm ratio 1.6128448355982523
Effective pooled difference norm 5.654366409231486
Best global effective-update multiplier Y~sX: 1.3470158950911997 residual / ||Y|| 0.5499765605208784
Module energy pattern Pearson/Spearman PearsonRResult(statistic=np.float64(0.8803190633621155), pvalue=np.float64(4.859127200075195e-79)) SignificanceResult(statistic=np.float64(0.8592232504036525), pvalue=np.float64(3.192160536698693e-71))
All Y B norms larger? True All Y effective norms larger? True
attn1 effective energy share X,Y 0.39777673952398335 0.33657355904022407 energy growth 2.2010291147232506
attn2 effective energy share X,Y 0.6022232604760166 0.6634264409597761 energy growth 2.865632053965984
attn1 to_k effective energy share X,Y 0.09485474680238505 0.0777881274123908
attn1 to_out effective energy share X,Y 0.10837746522386361 0.10449107154595987
attn1 to_q effective energy share X,Y 0.1122811202486422 0.09345557421296063
attn1 to_v effective energy share X,Y 0.08226340724909248 0.0608387858689128
attn2 to_k effective energy share X,Y 0.11214335026300161 0.10356048761688869
attn2 to_out effective energy share X,Y 0.13678304555335846 0.16372720039036032
attn2 to_q effective energy share X,Y 0.10341623826386943 0.09058210900325894
attn2 to_v effective energy share X,Y 0.24988062639578718 0.3055566439492681
Groups of 10 layers:
0 9 energy X,Y 7.456568853736108 16.476217370581907 growth 2.209624519503566
10 19 energy X,Y 12.96745111608264 27.317624321615835 growth 2.106630214147147
20 29 energy X,Y 14.81690494266265 47.87726491482201 growth 3.231259503931075
Per-module spectral statistics means:
x_topshare       0.665028
x_stable_rank    1.687948
x_prank          2.530686
x_top4           0.898995
y_topshare       0.675409
y_stable_rank    1.676934
y_prank          2.472175
y_top4           0.906808
Per-module spectral statistics medians:
x_topshare       0.664556
x_stable_rank    1.504764
x_prank          2.083972
x_top4           0.924702
y_topshare       0.693207
y_stable_rank    1.442570
y_prank          1.924302
y_top4           0.939138

```
````

## Astra, reply 4

Longer: Y  
Factor: approximately 2  
Same run: yes  
Same videos: yes  

Evidence:
- **Longer:** Y has larger \(B\) norms and larger effective-update norms \(\|BA\|_F\) in **all 240 projections**. Across projections, the combined \(B\) norm is **7.4142 for X versus 9.8007 for Y**; the combined effective-update norm is **5.9364 versus 9.5745**. This strongly suggests Y is further along, assuming comparable training settings.
- **Factor:** The expected total initial \(A\) squared norm is **1280**. Observed squared norms are **1393.7414** and **1508.0042**, giving excesses of **113.7414** and **228.0042**—a ratio of **2.0046**. This motivates my approximately **2×** guess. However, excess weight energy is **not a calibrated training-step counter**: initialization–update correlations, optimizer dynamics, and learning-rate schedules can change this relationship.
- **Same run:** Corresponding \(A\) tensors have pooled cosine similarity **0.986715**, strongly suggesting shared initialization. More importantly, the learned \(B\) tensors have cosine **0.877344**, and effective updates \(BA\) have cosine **0.835180**. These support a shared training trajectory, but cannot exclude separate runs starting from the same initialization.
- **Same videos:** The aligned effective updates and correlated per-projection update energies (**Pearson 0.8803**) favor the same training task/data. **Video identity is not identifiable from these weights**, however; related datasets or continuation on different videos could produce similar evidence. This is the weakest inference.

Differences:
- Y is **not merely a scaled X**. The best global fit is \(\Delta W_Y\approx1.3470\,\Delta W_X\), but its residual is **55.0% of Y’s update norm**.
- Y puts relatively more update energy into **text cross-attention**: its share rises from **60.22% to 66.34%**. Cross-attention value projections alone rise from **24.99% to 30.56%**.
- Growth is stronger in blocks **20–29**: update energy increases **3.23×**, versus **2.21×** in blocks 0–9 and **2.11×** in blocks 10–19.
- A notable directional change is block **24**, cross-attention query projection: effective-update norm grows **0.2018 → 0.8647**, with cosine similarity only **0.3518**.
- These locate changes in the network, but do not identify particular subjects, styles, or motions without the base model and behavioral tests.

Confidence: 60%

