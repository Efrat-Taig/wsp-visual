> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp5-r03`

Experiment 5: pupA 3,000 vs 5,000. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T20:29:52Z to 2026-11-19T20:32:10Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp5-r03/` in the dataset release (see `ARTIFACTS.md`).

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
ks = sorted(k[2:] for k in W if k.startswith("x/"))
print("tensor counts",len(ks),sum(k.startswith("y/") for k in W))
stats=defaultdict(list)
for k in ks:
    x=W["x/"+k].astype(np.float64)
    y=W["y/"+k].astype(np.float64)
    kind="A" if ".lora_A." in k else "B"
    stats[kind].append([np.sum(x*x),np.sum(y*y),np.sum(x*y),np.sum((x-y)**2),
                       np.sum(x==y),x.size, np.max(np.abs(x)),np.max(np.abs(y))])
for kind,a in stats.items():
    a=np.array(a); s=a[:,:6].sum(0)
    print(kind, "norm X,Y",np.sqrt(s[:2]),"cos",s[2]/np.sqrt(s[0]*s[1]),
          "diff norm",np.sqrt(s[3]),"equal fraction",s[4]/s[5],
          "max abs",a[:,6:].max(0))
print("initial A expected RMS",1/np.sqrt(3*1536))
for attn in ["attn1","attn2"]:
    for proj in ["to_q","to_k","to_v","to_out"]:
        for kind in ["A","B"]:
            a=[]
            for k in ks:
                if f".{attn}.{proj}." in k and f".lora_{kind}." in k:
                    x=W["x/"+k].astype(float).ravel(); y=W["y/"+k].astype(float).ravel()
                    a.append([x@x,y@y,x@y,np.sum((x-y)**2)])
            s=np.sum(a,axis=0)
            print(attn,proj,kind,"norms",np.sqrt(s[:2]),"cos",s[2]/np.sqrt(s[0]*s[1]),"diff",np.sqrt(s[3]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
tensor counts 480 480
A norm X,Y [38.833  38.3764] cos 0.9985975133524425 diff norm 2.094912505022865 equal fraction 8.477105034722222e-07 max abs [0.0886 0.0818]
B norm X,Y [9.8007 9.2551] cos 0.9865441349546387 diff norm 1.6549208870145613 equal fraction 1.6954210069444445e-07 max abs [0.0567 0.0545]
initial A expected RMS 0.014731391274719742
attn1 to_q A norms [13.6276 13.4991] cos 0.9987430294648535 diff 0.6920808173499576
attn1 to_q B norms [3.4645 3.2683] cos 0.9859606811647862 diff 0.597026128041686
attn1 to_k A norms [13.446 13.352] cos 0.9989534491959876 diff 0.6201808163926267
attn1 to_k B norms [3.4381 3.2521] cos 0.986060852845356 diff 0.5884955280675634
attn1 to_v A norms [13.4092 13.3044] cos 0.9989421664822511 diff 0.6232372294580462
attn1 to_v B norms [3.0163 2.8737] cos 0.9862817380683097 diff 0.5080902866225616
attn1 to_out A norms [13.7719 13.5921] cos 0.9987141040923918 diff 0.7167478337769864
attn1 to_out B norms [3.3125 3.1273] cos 0.9873205088760255 diff 0.5449967040350536
attn2 to_q A norms [13.3538 13.2572] cos 0.9982420721622608 diff 0.7948308130425285
attn2 to_q B norms [3.3437 3.1043] cos 0.9822747188125573 diff 0.6521182849080165
attn2 to_k A norms [13.5093 13.3946] cos 0.9987779721042024 diff 0.6748467220433274
attn2 to_k B norms [3.4781 3.2825] cos 0.9861710668839823 diff 0.5949889944868495
attn2 to_v A norms [14.6892 14.3715] cos 0.9984625880710678 diff 0.8660488769329603
attn2 to_v B norms [3.8655 3.6813] cos 0.989683746070239 diff 0.5722925935917144
attn2 to_out A norms [13.9795 13.74  ] cos 0.9981040903788844 diff 0.8863923638423972
attn2 to_out B norms [3.7336 3.5209] cos 0.9874944089137763 diff 0.6115797884463248

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
rows=[]
for i in range(30):
    for attn in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            p=f"transformer.blocks.{i}.{attn}.{proj}"
            ax=W["x/"+p+".lora_A.weight"].astype(float)
            ay=W["y/"+p+".lora_A.weight"].astype(float)
            bx=W["x/"+p+".lora_B.weight"].astype(float)
            by=W["y/"+p+".lora_B.weight"].astype(float)
            nx=np.sum((bx.T@bx)*(ax@ax.T))
            ny=np.sum((by.T@by)*(ay@ay.T))
            dot=np.sum((bx.T@by)*(ax@ay.T))
            sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1]@np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
            sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1]@np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
            rows.append(dict(block=i,attn=attn,proj=proj,nx=nx,ny=ny,dot=dot,
                             diff2=max(0,nx+ny-2*dot),cos=dot/np.sqrt(nx*ny),
                             ratio=np.sqrt(nx/ny),topx=sx[0]**2/nx,topy=sy[0]**2/ny,
                             anormx=np.sum(ax*ax),anormy=np.sum(ay*ay),
                             bnormx=np.sum(bx*bx),bnormy=np.sum(by*by),
                             adiff2=np.sum((ax-ay)**2),bdiff2=np.sum((bx-by)**2)))
df=pd.DataFrame(rows)
pd.set_option("display.width",180)
pd.set_option("display.max_rows",80)
print("Effective BA global: norms",np.sqrt(df[["nx","ny"]].sum().values),
      "cos",df.dot.sum() if False else df["dot"].sum()/np.sqrt(df.nx.sum()*df.ny.sum()),
      "difference norm",np.sqrt(df.diff2.sum()))
print("Per-projection summaries")
g=df.groupby(["attn","proj"])
for label,d in g:
    x,y,dot=d[["nx","ny","dot"]].sum()
    print(label,"BA norms",np.sqrt([x,y]),"ratio",np.sqrt(x/y),"cos",dot/np.sqrt(x*y),
          "top singular energy X,Y",d[["topx","topy"]].mean().values,
          "difference energy fraction",d.diff2.sum()/df.diff2.sum())
print("Block summaries (squared norms and differences)")
print(df.groupby("block")[["nx","ny","diff2","adiff2","bdiff2"]].sum().round(5).to_string())
print("Tensor ratio/cos quantiles")
print(df[["ratio","cos","topx","topy"]].quantile([0,.1,.25,.5,.75,.9,1]).to_string())
print("Most changed relative:")
print(df.assign(relative=lambda z:np.sqrt(z.diff2/z.ny)).sort_values("relative",ascending=False)[["block","attn","proj","ratio","cos","relative"]].head(15).to_string(index=False))
for typ in ["A","B"]:
    x=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("x/") and f".lora_{typ}." in k]).astype(float)
    y=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("y/") and f".lora_{typ}." in k]).astype(float)
    print(typ,"RMS",np.sqrt(np.mean(x*x)),np.sqrt(np.mean(y*y)),
          "means",x.mean(),y.mean(),
          "kurtosis",np.mean((x-x.mean())**4)/np.var(x)**2,np.mean((y-y.mean())**4)/np.var(y)**2)
    if typ=="A":
        lim=1/np.sqrt(1536)
        print("A outside init range",np.mean(abs(x)>lim),np.mean(abs(y)>lim))
        print("A extreme-tail energy",np.sum(np.maximum(abs(x)-lim,0)**2),np.sum(np.maximum(abs(y)-lim,0)**2))
df.to_csv("/work/scratch/pair_stats.csv",index=False)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

[stderr]
Traceback (most recent call last):
  File "<string>", line 23, in <module>
KeyError: 'x/transformer.blocks.0.attn1.to_out.lora_A.weight'

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd, re
rows=[]
akeys=sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k)
print("Example names",akeys[:8])
for ak in akeys:
    bk=ak.replace(".lora_A.",".lora_B.")
    i=int(re.search(r"blocks\.(\d+)",ak).group(1))
    attn=re.search(r"(attn[12])",ak).group(1)
    proj=re.search(r"(to_q|to_k|to_v|to_out)",ak).group(1)
    ax=W["x/"+ak].astype(float); ay=W["y/"+ak].astype(float)
    bx=W["x/"+bk].astype(float); by=W["y/"+bk].astype(float)
    nx=np.sum((bx.T@bx)*(ax@ax.T)); ny=np.sum((by.T@by)*(ay@ay.T))
    dot=np.sum((bx.T@by)*(ax@ay.T))
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1]@np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1]@np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    rows.append(dict(block=i,attn=attn,proj=proj,nx=nx,ny=ny,dot=dot,
                     diff2=max(0,nx+ny-2*dot),cos=dot/np.sqrt(nx*ny),
                     ratio=np.sqrt(nx/ny),topx=sx[0]**2/nx,topy=sy[0]**2/ny,
                     anormx=np.sum(ax*ax),anormy=np.sum(ay*ay),
                     bnormx=np.sum(bx*bx),bnormy=np.sum(by*by),
                     adiff2=np.sum((ax-ay)**2),bdiff2=np.sum((bx-by)**2)))
df=pd.DataFrame(rows)
pd.set_option("display.width",180)
print("Effective BA global: norms",np.sqrt(df[["nx","ny"]].sum().values),
      "cos",df["dot"].sum()/np.sqrt(df.nx.sum()*df.ny.sum()),
      "difference norm",np.sqrt(df.diff2.sum()))
for label,d in df.groupby(["attn","proj"]):
    x,y,dot=d[["nx","ny","dot"]].sum()
    print(label,"BA norms",np.sqrt([x,y]),"ratio",np.sqrt(x/y),"cos",dot/np.sqrt(x*y),
          "top singular energy X,Y",d[["topx","topy"]].mean().values,
          "difference energy fraction",d.diff2.sum()/df.diff2.sum())
print("Block summaries (squared norms and differences)")
print(df.groupby("block")[["nx","ny","diff2","adiff2","bdiff2"]].sum().round(5).to_string())
print("Tensor ratio/cos quantiles")
print(df[["ratio","cos","topx","topy"]].quantile([0,.1,.25,.5,.75,.9,1]).to_string())
print("Most changed relative:")
print(df.assign(relative=lambda z:np.sqrt(z.diff2/z.ny)).sort_values("relative",ascending=False)[["block","attn","proj","ratio","cos","relative"]].head(15).to_string(index=False))
for typ in ["A","B"]:
    x=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("x/") and f".lora_{typ}." in k]).astype(float)
    y=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("y/") and f".lora_{typ}." in k]).astype(float)
    print(typ,"RMS",np.sqrt(np.mean(x*x)),np.sqrt(np.mean(y*y)),
          "means",x.mean(),y.mean(),
          "kurtosis",np.mean((x-x.mean())**4)/np.var(x)**2,np.mean((y-y.mean())**4)/np.var(y)**2)
    if typ=="A":
        lim=1/np.sqrt(1536)
        print("A outside init range",np.mean(abs(x)>lim),np.mean(abs(y)>lim))
        print("A extreme-tail energy",np.sum(np.maximum(abs(x)-lim,0)**2),np.sum(np.maximum(abs(y)-lim,0)**2))
df.to_csv("/work/scratch/pair_stats.csv",index=False)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Example names ['transformer.blocks.0.attn1.to_k.lora_A.weight', 'transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'transformer.blocks.0.attn1.to_q.lora_A.weight', 'transformer.blocks.0.attn1.to_v.lora_A.weight', 'transformer.blocks.0.attn2.to_k.lora_A.weight', 'transformer.blocks.0.attn2.to_out.0.lora_A.weight', 'transformer.blocks.0.attn2.to_q.lora_A.weight', 'transformer.blocks.0.attn2.to_v.lora_A.weight']
Effective BA global: norms [9.5745 8.5588] cos 0.9823510334448307 difference norm 1.9809468151376677
('attn1', 'to_k') BA norms [2.6704 2.442 ] ratio 1.0935239902710656 cos 0.9811126630813571 top singular energy X,Y [0.4537 0.4483] difference energy fraction 0.07606493127098643
('attn1', 'to_out') BA norms [3.095  2.7813] ratio 1.1127884833685833 cos 0.9856005688323118 top singular energy X,Y [0.6229 0.631 ] difference energy fraction 0.0882492923956134
('attn1', 'to_q') BA norms [2.927  2.6944] ratio 1.0863344277932734 cos 0.9824011158547504 top singular energy X,Y [0.5487 0.5439] difference energy fraction 0.08452551855928264
('attn1', 'to_v') BA norms [2.3616 2.2034] ratio 1.0717982532759225 cos 0.9848038246095083 top singular energy X,Y [0.6316 0.6425] difference energy fraction 0.04667903332226033
('attn2', 'to_k') BA norms [3.0812 2.7896] ratio 1.1045117876561228 cos 0.9811009927970382 top singular energy X,Y [0.7488 0.7411] difference energy fraction 0.1044509342571112
('attn2', 'to_out') BA norms [3.8742 3.3894] ratio 1.1430117956046917 cos 0.9816920350664563 top singular energy X,Y [0.7219 0.7149] difference energy fraction 0.18240126829873957
('attn2', 'to_q') BA norms [2.8816 2.5677] ratio 1.1222714910988318 cos 0.9687831108374148 top singular energy X,Y [0.8051 0.8064] difference energy fraction 0.14283811984398287
('attn2', 'to_v') BA norms [5.2925 4.6451] ratio 1.139373651690983 cos 0.9865933502700438 top singular energy X,Y [0.8707 0.8616] difference energy fraction 0.2747909020520235
Block summaries (squared norms and differences)
            nx       ny    diff2   adiff2   bdiff2
block                                             
0      3.16556  2.47761  0.11920  0.10225  0.06229
1      2.60104  2.06037  0.09834  0.09810  0.06068
2      1.16827  1.11244  0.03408  0.05900  0.05597
3      1.22014  1.05291  0.04705  0.08901  0.07703
4      1.41144  1.29534  0.04349  0.06633  0.06669
5      1.36823  1.22135  0.04404  0.08088  0.06826
6      0.99255  0.90534  0.03513  0.06241  0.06565
7      1.19285  1.04813  0.03946  0.07126  0.06668
8      1.81533  1.60925  0.05244  0.07629  0.06026
9      1.54080  1.34195  0.05311  0.07609  0.07053
10     2.00396  1.77103  0.05277  0.07459  0.05551
11     2.59947  2.23736  0.06885  0.08528  0.05984
12     1.82745  1.60969  0.05154  0.08637  0.06339
13     3.00060  2.66151  0.07577  0.08378  0.06925
14     5.31918  4.64758  0.10611  0.10218  0.06625
15     3.69892  3.13379  0.10172  0.12017  0.08133
16     3.72348  3.15835  0.10499  0.10813  0.07755
17     1.78057  1.42801  0.08018  0.14162  0.09855
18     2.05192  1.60847  0.08976  0.15373  0.08347
19     1.31208  1.11591  0.05562  0.10218  0.08017
20     5.40798  4.18578  0.18757  0.13881  0.08420
21     3.89474  2.80270  0.23445  0.30861  0.13431
22     1.77734  1.44691  0.07058  0.11880  0.08732
23     1.67197  1.31028  0.09079  0.15344  0.11800
24     3.65275  2.07468  0.53587  0.59446  0.26474
25     2.40750  1.89225  0.10883  0.15967  0.09630
26     7.47801  5.44830  0.35772  0.23212  0.15000
27     5.34617  3.97509  0.27342  0.27131  0.12708
28     8.53675  6.46466  0.41708  0.35409  0.18490
29     7.70405  6.15637  0.29417  0.21771  0.10255
Tensor ratio/cos quantiles
         ratio       cos      topx      topy
0.00  0.956431  0.889283  0.197868  0.195187
0.10  1.038322  0.978090  0.378129  0.380125
0.25  1.054633  0.981907  0.506254  0.506395
0.50  1.077851  0.984476  0.693207  0.688762
0.75  1.108464  0.986868  0.863158  0.855089
0.90  1.175042  0.989451  0.958239  0.954596
1.00  1.832551  0.993797  0.996186  0.995126
Most changed relative:
 block  attn   proj    ratio      cos  relative
    24 attn2   to_q 1.832551 0.889283  1.048299
    24 attn2   to_k 1.340854 0.945484  0.512227
    24 attn2 to_out 1.329266 0.960884  0.460875
    21 attn2   to_k 1.246594 0.952676  0.422844
    24 attn1   to_k 1.267818 0.964456  0.402309
    23 attn2 to_out 1.248749 0.968373  0.375320
    24 attn2   to_v 1.245817 0.967764  0.375162
    17 attn2   to_k 1.193323 0.968053  0.337075
    27 attn2 to_out 1.250690 0.979924  0.336251
    28 attn2   to_k 1.193658 0.972034  0.322903
    21 attn2   to_q 1.188009 0.970998  0.322889
    26 attn2   to_q 1.179143 0.972968  0.309581
    29 attn2   to_k 1.230742 0.983942  0.304579
     1 attn1 to_out 1.226524 0.984842  0.297485
    28 attn2   to_q 1.152179 0.971709  0.297240
A RMS 0.015989690385181873 0.015801683715890743 means -4.878594232670948e-06 -4.839732647782577e-06 kurtosis 2.145366984317964 2.089831746032777
A outside init range 0.0899017333984375 0.0826322767469618
A extreme-tail energy 16.11405972034346 12.186920148057547
B RMS 0.00403547911747041 0.0038108132129792928 means 5.302583842614141e-07 6.34389038901912e-07 kurtosis 4.447598565623295 4.3005797218166055

```
````

## Astra, reply 4

```python
import numpy as np, pandas as pd
d=pd.read_csv("/work/scratch/pair_stats.csv")
nx=d.nx.sum(); ny=d.ny.sum(); dot=d["dot"].sum()
c=dot/ny
res=nx-dot*dot/ny
print("Effective-update energy ratio X/Y:",nx/ny)
print("Best global scalar fitting Delta_X = c Delta_Y:",c)
print("Non-rescaling residual / ||Delta_X||:",np.sqrt(res/nx))
print("Fraction of X-Y squared difference not explained by global rescaling:",res/d.diff2.sum())
print("Projections with larger effective-update norm in X:",int((d.nx>d.ny).sum()),"of",len(d))
print("Cross-attention fraction of effective energy X,Y:",
      d.loc[d.attn=="attn2","nx"].sum()/nx,d.loc[d.attn=="attn2","ny"].sum()/ny)
print("Cross-attention fraction of difference energy:",d.loc[d.attn=="attn2","diff2"].sum()/d.diff2.sum())
print("Blocks 20-29 fraction of difference energy:",d.loc[d.block>=20,"diff2"].sum()/d.diff2.sum())
print("Block 24 fraction of difference energy:",d.loc[d.block==24,"diff2"].sum()/d.diff2.sum())
print("B energy ratio:",d.bnormx.sum()/d.bnormy.sum())
print("Expected initial total A squared norm:",240*16/3)
print("A squared-norm excesses X,Y:",d.anormx.sum()-1280,d.anormy.sum()-1280)
print("Ratio of A squared-norm excesses:",(d.anormx.sum()-1280)/(d.anormy.sum()-1280))
# A correspondence check versus a wrong block, to check shared random initialization.
matched=[]; mismatched=[]
for k in sorted(W):
    if not k.startswith("x/") or ".lora_A." not in k:
        continue
    import re
    block=int(re.search(r"blocks\.(\d+)",k).group(1))
    ky="y/"+k[2:]
    wrong=re.sub(r"blocks\.\d+\.",f"blocks.{(block+1)%30}.",ky)
    a=W[k].astype(float).ravel()
    b=W[ky].astype(float).ravel()
    z=W[wrong].astype(float).ravel()
    matched.append(a@b/np.linalg.norm(a)/np.linalg.norm(b))
    mismatched.append(a@z/np.linalg.norm(a)/np.linalg.norm(z))
print("A matched cosine median/min/max",np.median(matched),min(matched),max(matched))
print("A wrong-block cosine mean/std",np.mean(mismatched),np.std(mismatched))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Effective-update energy ratio X/Y: 1.2514242951440424
Best global scalar fitting Delta_X = c Delta_Y: 1.0989273885271054
Non-rescaling residual / ||Delta_X||: 0.18704664415560415
Fraction of X-Y squared difference not explained by global rescaling: 0.817309758426768
Projections with larger effective-update norm in X: 238 of 240
Cross-attention fraction of effective energy X,Y: 0.6634264409597761 0.6476159190956482
Cross-attention fraction of difference energy: 0.7044812244518572
Blocks 20-29 fraction of difference energy: 0.655043394005105
Block 24 fraction of difference energy: 0.1365570384253149
B energy ratio: 1.1213853649694139
Expected initial total A squared norm: 1280.0
A squared-norm excesses X,Y: 228.00419227290786 192.75046867004266
Ratio of A squared-norm excesses: 1.1828982510191133
A matched cosine median/min/max 0.9990203647838556 0.9851538102032024 0.9997512565864756
A wrong-block cosine mean/std -0.0016310797473382565 0.017876339336112324

```
````

## Astra, reply 5

Longer: X  
Factor: 1.2  
Same run: yes  
Same videos: yes  

Evidence:
- **These are best guesses, not uniquely recoverable facts.** Weights alone do not determine step counts, checkpoint lineage, or training-video identity.
- **Longer:** X has larger effective updates \(BA\) in **238/240 projections**. Their combined Frobenius norms are **9.5745 versus 8.5588**. B norms are **9.8007 versus 9.2551**. This consistently suggests X is later.
- **Factor:** A rough **1.2×** estimate is compatible with the B squared-norm ratio **1.1214**, effective-update squared-norm ratio **1.2514**, and A squared-norm-excess ratio **1.1829** relative to expected initialization. These are magnitude comparisons, **not calibrated training clocks**; the factor is particularly uncertain.
- **Same run:** Combined A cosine similarity is **0.998598**, B cosine is **0.986544**, and effective-update cosine is **0.982351**. This strongly supports shared initialization and closely related training, making nearby checkpoints plausible. It cannot exclude separate branches from a common checkpoint.
- **Same videos:** The highly aligned effective updates support this guess, but there is no dataset-identifying evidence. Continued training on related but different videos could also explain the observations.

Differences:
- X is **not simply a stronger scalar copy**. The best fit is \(\Delta_X\approx1.09893\Delta_Y\), but **81.73% of their squared difference remains unexplained** by that rescaling.
- **70.45%** of the difference energy is in cross-attention; **65.50%** is in blocks **20–29**.
- Cross-attention value and output updates have **13.94%** and **14.30%** larger aggregate norms in X.
- The largest relative change is **block 24, cross-attention to_q**: X/Y norm ratio **1.8326**, cosine **0.8893**. Block 24 contributes **13.66%** of total difference energy.
- Thus, X especially modifies later-block text-conditioning projections. Specific subjects, styles, or motion changes cannot be identified from these weights without the base model or behavioral tests.

Confidence: 50%

