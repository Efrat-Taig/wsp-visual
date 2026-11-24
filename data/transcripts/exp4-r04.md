> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp4-r04`

Experiment 4: pupA vs pupB at 3,000. Status: **COMPLETE**; 5 code blocks, 6 turns; 2026-11-19T21:45:55Z to 2026-11-19T21:48:47Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp4-r04/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, pandas as pd
keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", sum(k.startswith("x/") for k in W), sum(k.startswith("y/") for k in W))
print("Shapes:", sorted(set(W["x/"+k].shape for k in keys)))
rows=[]
for k in keys:
    x=W["x/"+k].astype(np.float64).ravel()
    y=W["y/"+k].astype(np.float64).ravel()
    rows.append(dict(name=k,part="A" if ".lora_A." in k else "B",
                     nx=np.linalg.norm(x),ny=np.linalg.norm(y),
                     nd=np.linalg.norm(y-x),cos=np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-300),
                     equal=np.mean(x==y),zx=np.mean(x==0),zy=np.mean(y==0),
                     mx=np.max(np.abs(x)),my=np.max(np.abs(y))))
df=pd.DataFrame(rows)
print(df.groupby("part").agg({c:["mean","min","max"] for c in ["nx","ny","nd","cos","equal","zx","zy","mx","my"]}).to_string())
for p in ["A","B"]:
    sub=df[df.part==p]
    print("\n",p,"lowest cosine:")
    print(sub.sort_values("cos").head(8).to_string(index=False))
    print(p,"highest cosine:")
    print(sub.sort_values("cos").tail(8).to_string(index=False))
print("\nPer-module summaries:")
df["module"]=df.name.str.extract(r"\.(attn[12]\.to_[^.]+)\.")[0]
print(df.groupby(["part","module"])[["nx","ny","nd","cos","equal"]].mean().to_string())
import os
os.makedirs("/work/scratch",exist_ok=True)
df.to_csv("/work/scratch/stats.csv",index=False)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: 480 480
Shapes: [(16, 1536), (1536, 16)]
            nx                            ny                            nd                           cos                     equal             zx             zy                  mx                            my                    
          mean       min       max      mean       min       max      mean       min       max      mean       min       max  mean  min  max mean  min  max mean  min  max      mean       min       max      mean       min       max
part                                                                                                                                                                                                                                  
A     2.474121  2.346108  3.310407  2.485196  2.348694  3.244852  0.722182  0.320128  2.018792  0.954192  0.751153  0.991090   0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.042063  0.031554  0.081796  0.043038  0.032938  0.088846
B     0.588776  0.434581  1.014486  0.623214  0.434347  1.080398  0.584294  0.221461  0.942863  0.504810 -0.020788  0.959526   0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.018951  0.011179  0.054473  0.020214  0.011159  0.056984

 A lowest cosine:
                                          name part       nx       ny       nd      cos  equal  zx  zy       mx       my
transformer.blocks.13.attn2.to_v.lora_A.weight    A 2.893203 2.827348 2.018792 0.751153    0.0 0.0 0.0 0.044735 0.049537
transformer.blocks.11.attn2.to_v.lora_A.weight    A 2.709454 2.993436 1.763834 0.813178    0.0 0.0 0.0 0.040635 0.047726
transformer.blocks.16.attn2.to_v.lora_A.weight    A 2.848480 2.646918 1.678992 0.815749    0.0 0.0 0.0 0.044565 0.044605
transformer.blocks.15.attn2.to_v.lora_A.weight    A 2.798560 2.955967 1.737928 0.818940    0.0 0.0 0.0 0.044078 0.048718
 transformer.blocks.8.attn2.to_v.lora_A.weight    A 2.655251 2.689888 1.562498 0.829173    0.0 0.0 0.0 0.040623 0.041933
transformer.blocks.14.attn2.to_v.lora_A.weight    A 3.310407 3.244852 1.824988 0.845171    0.0 0.0 0.0 0.051363 0.053842
transformer.blocks.10.attn2.to_v.lora_A.weight    A 2.626757 2.923569 1.530005 0.853323    0.0 0.0 0.0 0.041106 0.046439
transformer.blocks.13.attn2.to_k.lora_A.weight    A 2.536165 2.536522 1.361851 0.855851    0.0 0.0 0.0 0.038285 0.041512
A highest cosine:
                                              name part       nx       ny       nd      cos  equal  zx  zy       mx       my
    transformer.blocks.21.attn1.to_v.lora_A.weight    A 2.360821 2.367233 0.370981 0.987691    0.0 0.0 0.0 0.040137 0.040024
    transformer.blocks.28.attn1.to_v.lora_A.weight    A 2.484906 2.469934 0.387744 0.987770    0.0 0.0 0.0 0.044796 0.042585
transformer.blocks.28.attn1.to_out.0.lora_A.weight    A 2.613004 2.609986 0.404173 0.988024    0.0 0.0 0.0 0.048478 0.045931
    transformer.blocks.27.attn1.to_v.lora_A.weight    A 2.456982 2.452237 0.372738 0.988472    0.0 0.0 0.0 0.049531 0.048694
    transformer.blocks.29.attn1.to_v.lora_A.weight    A 2.478018 2.489290 0.373640 0.988694    0.0 0.0 0.0 0.042989 0.046615
    transformer.blocks.29.attn2.to_q.lora_A.weight    A 2.503176 2.510630 0.371223 0.989041    0.0 0.0 0.0 0.055852 0.050642
transformer.blocks.29.attn1.to_out.0.lora_A.weight    A 2.537670 2.534949 0.364735 0.989661    0.0 0.0 0.0 0.042225 0.044478
    transformer.blocks.25.attn1.to_v.lora_A.weight    A 2.401677 2.392851 0.320128 0.991090    0.0 0.0 0.0 0.041517 0.039648

 B lowest cosine:
                                          name part       nx       ny       nd       cos  equal  zx  zy       mx       my
 transformer.blocks.4.attn2.to_k.lora_B.weight    B 0.530785 0.566478 0.784303 -0.020788    0.0 0.0 0.0 0.011973 0.014646
 transformer.blocks.9.attn2.to_k.lora_B.weight    B 0.569562 0.531665 0.764545  0.037218    0.0 0.0 0.0 0.013275 0.013085
 transformer.blocks.6.attn2.to_k.lora_B.weight    B 0.501970 0.556168 0.729628  0.051829    0.0 0.0 0.0 0.012349 0.013867
 transformer.blocks.2.attn2.to_k.lora_B.weight    B 0.584096 0.564513 0.771078  0.098994    0.0 0.0 0.0 0.011571 0.012904
transformer.blocks.13.attn2.to_k.lora_B.weight    B 0.644057 0.670506 0.882124  0.099857    0.0 0.0 0.0 0.016328 0.019057
transformer.blocks.22.attn2.to_k.lora_B.weight    B 0.585505 0.726624 0.871615  0.130554    0.0 0.0 0.0 0.019659 0.024030
 transformer.blocks.5.attn2.to_k.lora_B.weight    B 0.436019 0.530416 0.636259  0.144049    0.0 0.0 0.0 0.011523 0.014603
 transformer.blocks.4.attn2.to_v.lora_B.weight    B 0.558456 0.613683 0.767879  0.144204    0.0 0.0 0.0 0.014549 0.015283
B highest cosine:
                                              name part       nx       ny       nd      cos  equal  zx  zy       mx       my
transformer.blocks.26.attn1.to_out.0.lora_B.weight    B 0.588117 0.620770 0.271196 0.900734    0.0 0.0 0.0 0.019580 0.024754
transformer.blocks.27.attn2.to_out.0.lora_B.weight    B 0.755431 0.738402 0.321344 0.907700    0.0 0.0 0.0 0.027262 0.023405
    transformer.blocks.29.attn1.to_v.lora_B.weight    B 0.639264 0.662750 0.272168 0.913230    0.0 0.0 0.0 0.015113 0.016276
    transformer.blocks.29.attn1.to_q.lora_B.weight    B 0.722314 0.710466 0.295707 0.914940    0.0 0.0 0.0 0.023269 0.025242
    transformer.blocks.28.attn1.to_v.lora_B.weight    B 0.604295 0.592860 0.228983 0.927005    0.0 0.0 0.0 0.016834 0.018599
transformer.blocks.28.attn1.to_out.0.lora_B.weight    B 0.672621 0.678965 0.231834 0.941199    0.0 0.0 0.0 0.018854 0.024633
 transformer.blocks.0.attn1.to_out.0.lora_B.weight    B 0.735321 0.750069 0.221461 0.955735    0.0 0.0 0.0 0.020518 0.022266
transformer.blocks.29.attn1.to_out.0.lora_B.weight    B 0.761601 0.800568 0.225553 0.959526    0.0 0.0 0.0 0.018655 0.018687

Per-module summaries:
                         nx        ny        nd       cos  equal
part module                                                     
A    attn1.to_k    2.436466  2.455367  0.651656  0.963737    0.0
     attn1.to_out  2.480285  2.485305  0.548932  0.974744    0.0
     attn1.to_q    2.462154  2.472061  0.663749  0.963202    0.0
     attn1.to_v    2.428582  2.431989  0.500179  0.978044    0.0
     attn2.to_k    2.444653  2.442276  0.841857  0.937977    0.0
     attn2.to_out  2.504308  2.519926  0.764711  0.951952    0.0
     attn2.to_q    2.420007  2.426450  0.687176  0.958696    0.0
     attn2.to_v    2.616511  2.648191  1.119200  0.905181    0.0
B    attn1.to_k    0.587382  0.633627  0.597648  0.499053    0.0
     attn1.to_out  0.567469  0.584943  0.426206  0.690191    0.0
     attn1.to_q    0.592113  0.623018  0.584277  0.517597    0.0
     attn1.to_v    0.522269  0.540334  0.413492  0.673410    0.0
     attn2.to_k    0.593008  0.619551  0.707183  0.299898    0.0
     attn2.to_out  0.629450  0.682624  0.633240  0.493451    0.0
     attn2.to_q    0.561632  0.593523  0.604084  0.433873    0.0
     attn2.to_v    0.656881  0.708095  0.708220  0.431005    0.0

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rows=[]
for ak in sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k):
    bk=ak.replace(".lora_A.",".lora_B.")
    ax,ay=[W[p+"/"+ak].astype(np.float64) for p in ("x","y")]
    bx,by=[W[p+"/"+bk].astype(np.float64) for p in ("x","y")]
    gx,gy=ax@ax.T,ay@ay.T
    hx,hy=bx.T@bx,by.T@by
    ex=np.sum(gx*hx); ey=np.sum(gy*hy)
    dot=np.sum((bx.T@by)*(ax@ay.T))
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1] @ np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1] @ np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    a0energy=16/3
    rows.append(dict(block=int(ak.split(".")[2]),module=re.search(r"(attn[12]\.to_[^.]+)",ak)[1],
        ex=ex,ey=ey,dot=dot,cos=dot/np.sqrt(ex*ey),dn=np.sqrt(max(0,ex+ey-2*dot)),
        ratio=np.sqrt(ey/ex),ax=np.sum(ax*ax)-a0energy,ay=np.sum(ay*ay)-a0energy,
        b_ratio=np.linalg.norm(by)/np.linalg.norm(bx),
        topx=sx[0]**2/ex,topy=sy[0]**2/ey,
        rankx=ex**2/np.sum(sx**4),ranky=ey**2/np.sum(sy**4),
        bkurx=kurtosis(bx.ravel()),bkury=kurtosis(by.ravel()),
        atailx=np.mean(abs(ax)>1/np.sqrt(1536)),ataily=np.mean(abs(ay)>1/np.sqrt(1536))))
df=pd.DataFrame(rows)
print("Effective updates globally:")
print("X norm",np.sqrt(df.ex.sum()),"Y norm",np.sqrt(df.ey.sum()),"ratio",np.sqrt(df.ey.sum()/df.ex.sum()),
      "cosine",df.dot.sum()/np.sqrt(df.ex.sum()*df.ey.sum()),"distance",np.sqrt((df.dn**2).sum()))
print("\nModule means:")
print(df.groupby("module")[["ex","ey","cos","dn","ratio","ax","ay","b_ratio","topx","topy","rankx","ranky","bkurx","bkury","atailx","ataily"]].mean().round(5).to_string())
print("\nBlock summaries (energies summed; other quantities averaged):")
print(df.groupby("block").agg(ex=("ex","sum"),ey=("ey","sum"),cos=("cos","mean"),ratio=("ratio","mean"),b_ratio=("b_ratio","mean"),ax=("ax","sum"),ay=("ay","sum")).round(5).to_string())
print("\nLargest effective differences:")
print(df.sort_values("dn",ascending=False).head(15).round(5).to_string(index=False))
print("\nRatio percentiles",np.quantile(df.ratio,[0,.1,.25,.5,.75,.9,1]))
print("B ratio percentiles",np.quantile(df.b_ratio,[0,.1,.25,.5,.75,.9,1]))
df.to_csv("/work/scratch/effective.csv",index=False)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Effective updates globally:

[stderr]
Traceback (most recent call last):
  File "<string>", line 44, in <module>
AttributeError: 'function' object has no attribute 'sum'

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd, re
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rows=[]
for ak in sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k):
    bk=ak.replace(".lora_A.",".lora_B.")
    ax,ay=[W[p+"/"+ak].astype(np.float64) for p in ("x","y")]
    bx,by=[W[p+"/"+bk].astype(np.float64) for p in ("x","y")]
    gx,gy=ax@ax.T,ay@ay.T
    hx,hy=bx.T@bx,by.T@by
    ex=np.sum(gx*hx); ey=np.sum(gy*hy)
    dot=np.sum((bx.T@by)*(ax@ay.T))
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1] @ np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1] @ np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    rows.append(dict(block=int(ak.split(".")[2]),module=re.search(r"(attn[12]\.to_[^.]+)",ak)[1],
        ex=ex,ey=ey,dot=dot,cos=dot/np.sqrt(ex*ey),dn=np.sqrt(max(0,ex+ey-2*dot)),
        ratio=np.sqrt(ey/ex),ax=np.sum(ax*ax)-16/3,ay=np.sum(ay*ay)-16/3,
        b_ratio=np.linalg.norm(by)/np.linalg.norm(bx),
        topx=sx[0]**2/ex,topy=sy[0]**2/ey,
        rankx=ex**2/np.sum(sx**4),ranky=ey**2/np.sum(sy**4),
        bkurx=kurtosis(bx.ravel()),bkury=kurtosis(by.ravel()),
        atailx=np.mean(abs(ax)>1/np.sqrt(1536)),ataily=np.mean(abs(ay)>1/np.sqrt(1536))))
df=pd.DataFrame(rows)
print("Effective updates globally:")
print("X norm",np.sqrt(df.ex.sum()),"Y norm",np.sqrt(df.ey.sum()),"ratio",np.sqrt(df.ey.sum()/df.ex.sum()),
      "cosine",df["dot"].sum()/np.sqrt(df.ex.sum()*df.ey.sum()),"distance",np.sqrt((df.dn**2).sum()))
print("\nModule means:")
print(df.groupby("module")[["ex","ey","cos","dn","ratio","ax","ay","b_ratio","topx","topy","rankx","ranky","bkurx","bkury","atailx","ataily"]].mean().round(5).to_string())
print("\nBlock summaries:")
print(df.groupby("block").agg(ex=("ex","sum"),ey=("ey","sum"),cos=("cos","mean"),ratio=("ratio","mean"),b_ratio=("b_ratio","mean"),ax=("ax","sum"),ay=("ay","sum")).round(5).to_string())
print("\nLargest effective differences:")
print(df.sort_values("dn",ascending=False).head(15).round(5).to_string(index=False))
print("\nRatio percentiles",np.quantile(df.ratio,[0,.1,.25,.5,.75,.9,1]))
print("B ratio percentiles",np.quantile(df.b_ratio,[0,.1,.25,.5,.75,.9,1]))
df.to_csv("/work/scratch/effective.csv",index=False)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Effective updates globally:
X norm 8.55882104591098 Y norm 9.224144454106558 ratio 1.077735403582651 cosine 0.5602559213441103 distance 8.359205217283542

Module means:
                   ex       ey      cos       dn    ratio       ax       ay  b_ratio     topx     topy    rankx    ranky    bkurx    bkury   atailx   ataily
module                                                                                                                                                      
attn1.to_k    0.19878  0.23738  0.48428  0.42352  1.10820  0.60917  0.70207  1.08045  0.44832  0.46848  4.60419  4.32088  0.29321  0.33092  0.07201  0.07823
attn1.to_out  0.25785  0.29083  0.67492  0.34693  1.04525  0.82482  0.85268  1.03051  0.63105  0.64435  2.53637  2.47604  0.54645  0.53048  0.08520  0.08524
attn1.to_q    0.24199  0.26770  0.49967  0.44695  1.08060  0.74090  0.78923  1.05611  0.54389  0.58616  3.47899  3.01773  0.49019  0.56988  0.07897  0.08294
attn1.to_v    0.16183  0.17633  0.66247  0.30381  1.04692  0.56686  0.58360  1.03548  0.64246  0.64409  2.43422  2.38184  0.32333  0.34930  0.06917  0.07045
attn2.to_k    0.25940  0.26484  0.30728  0.57333  1.05372  0.64717  0.63433  1.04925  0.74115  0.73186  1.89991  1.91324  0.50381  0.63446  0.08003  0.07888
attn2.to_out  0.38294  0.47998  0.50693  0.53494  1.13694  0.95963  1.03611  1.08617  0.71488  0.74814  1.94245  1.83763  0.45936  0.57024  0.07857  0.08412
attn2.to_q    0.21976  0.24479  0.38258  0.51144  1.09892  0.52511  0.55590  1.06385  0.80643  0.80502  1.59141  1.63079  0.22873  0.31868  0.07037  0.07285
attn2.to_v    0.71923  0.87433  0.44863  0.83176  1.16076  1.55136  1.72095  1.08470  0.86159  0.88411  1.36740  1.28779  0.70852  0.78222  0.12674  0.13389

Block summaries:
            ex       ey      cos    ratio  b_ratio        ax        ay
block                                                                 
0      2.47761  3.09192  0.64541  1.13734  1.07666   5.37514   6.34256
1      2.06037  2.69029  0.56606  1.19420  1.09952   5.55179   6.72713
2      1.11244  1.27053  0.40853  1.07287  1.03272   3.32582   3.77710
3      1.05291  1.52183  0.43485  1.19384  1.09045   3.69064   4.47969
4      1.29534  1.42895  0.32381  1.04895  1.04641   4.29819   4.20082
5      1.22135  1.67158  0.32123  1.21164  1.11126   3.95270   4.85943
6      0.90534  1.41099  0.31968  1.23271  1.09929   3.02399   4.34212
7      1.04813  1.43996  0.36482  1.11430  1.04703   3.35510   4.06250
8      1.60925  1.97084  0.35671  1.07538  1.04832   5.43021   5.60063
9      1.34195  1.52420  0.28639  1.07717  1.06156   4.47836   4.81327
10     1.77103  3.07098  0.38555  1.18858  1.08476   6.00971   8.49809
11     2.23736  3.02150  0.32714  1.09068  1.05763   6.90137   8.42050
12     1.60969  1.96187  0.38185  1.12243  1.08639   6.32622   6.54615
13     2.66151  2.51731  0.33761  1.00727  1.05015   8.31003   8.09184
14     4.64758  4.02750  0.51566  1.02094  1.06172  12.96642  12.90078
15     3.13379  4.28307  0.46399  1.08263  1.06086  10.02031  10.88538
16     3.15835  2.47437  0.39210  1.00103  1.04936   8.62240   7.48722
17     1.42801  1.74258  0.44588  1.11863  1.09379   5.06110   5.35034
18     1.60847  2.02291  0.50025  1.09808  1.06050   4.98217   5.56702
19     1.11591  1.16037  0.50804  1.01972  1.03948   3.49682   3.45761
20     4.18578  4.47738  0.67400  1.05329  1.04118   7.79023   7.89892
21     2.80270  2.91883  0.59496  1.05382  1.05916   7.84517   7.51662
22     1.44691  2.61236  0.50371  1.25832  1.15123   4.88235   6.60218
23     1.31028  1.31112  0.53451  1.00478  1.01167   4.00627   4.13598
24     2.07468  2.12553  0.68022  1.00547  1.02792   6.00340   5.92829
25     1.89225  2.43276  0.68902  1.11478  1.08495   5.17847   5.70306
26     5.44830  6.95520  0.66839  1.07732  1.05273   8.89908   9.26214
27     3.97509  3.77010  0.76011  0.98921  0.99063   9.79999   9.27631
28     6.46466  7.90418  0.66835  1.05632  1.02322  12.41333  12.61657
29     6.15637  6.27383  0.81654  1.02066  1.02393  10.75370  10.89576

Largest effective differences:
 block       module      ex      ey     dot     cos      dn   ratio      ax      ay  b_ratio    topx    topy   rankx   ranky    bkurx    bkury  atailx  ataily
    28   attn2.to_v 2.48885 3.40482 1.89675 0.65157 1.44920 1.16963 3.13065 3.15264  1.06428 0.96032 0.98671 1.08353 1.02704  2.26865  2.52923 0.19421 0.19649
    14   attn2.to_v 2.54573 1.78296 1.13941 0.53481 1.43174 0.83688 5.62546 5.19573  1.02831 0.97314 0.87207 1.05553 1.29428  0.37564  0.46209 0.26811 0.24650
    11   attn2.to_v 0.77265 1.53930 0.31293 0.28694 1.29849 1.41147 2.00781 3.62733  1.10533 0.96960 0.97562 1.06336 1.05037  0.03729  0.00485 0.15951 0.21143
    26   attn2.to_v 2.82836 3.72289 2.48798 0.76673 1.25510 1.14729 2.61610 3.06330  1.06497 0.99467 0.99611 1.01074 1.00782  5.12889  4.74028 0.17839 0.19316
    13   attn2.to_v 1.18030 1.02786 0.32131 0.29171 1.25122 0.93319 3.03729 2.66056  1.03011 0.96702 0.94687 1.06883 1.11378 -0.06406  0.04802 0.19161 0.17399
    15   attn2.to_v 0.87810 1.48166 0.43736 0.38343 1.21863 1.29898 2.49860 3.40440  1.10260 0.84420 0.89152 1.36786 1.24350  0.30121  0.35754 0.17122 0.19897
    10   attn2.to_v 0.50572 1.46836 0.26015 0.30189 1.20573 1.70396 1.56652 3.21392  1.16983 0.94909 0.98644 1.10929 1.02763  0.12129 -0.07604 0.13623 0.20024
    16   attn2.to_v 1.11763 0.53327 0.18585 0.24073 1.13102 0.69076 2.78050 1.67284  0.99336 0.96541 0.83474 1.07241 1.41129  0.53049  0.17827 0.18445 0.13619
    16   attn2.to_k 0.77493 0.36428 0.07570 0.14247 0.99389 0.68562 1.55960 0.99491  0.99582 0.97035 0.64135 1.06175 2.02574 -0.04718 -0.04299 0.13570 0.10059
    21   attn2.to_v 0.95950 0.98214 0.50219 0.51732 0.96812 1.01173 2.08207 1.87182  1.10961 0.97223 0.94965 1.05764 1.10768  1.33613  2.70352 0.15674 0.14693
    22   attn2.to_v 0.33138 1.02246 0.21919 0.37655 0.95680 1.75654 1.07945 2.25523  1.22525 0.79754 0.92057 1.51745 1.17457  0.58993  1.15263 0.10819 0.15767
     8   attn2.to_v 0.51843 0.74613 0.20139 0.32381 0.92832 1.19967 1.71702 1.90217  1.12562 0.95023 0.96036 1.10660 1.08377  0.03384  0.02939 0.14225 0.15226
    29   attn2.to_v 1.17548 1.02202 0.71904 0.65602 0.87144 0.93244 1.35409 1.16082  1.02614 0.96542 0.93887 1.07251 1.13279  0.68178  0.95804 0.12219 0.11650
    20 attn2.to_out 2.18163 2.45045 1.94040 0.83922 0.86676 1.05982 2.74773 2.91846  1.03088 0.98178 0.98304 1.03732 1.03468  0.04772  0.29959 0.11125 0.11800
    13   attn2.to_k 0.43072 0.40721 0.04596 0.10974 0.86372 0.97232 1.09880 1.10061  1.04107 0.90675 0.83213 1.21215 1.42463  0.24424  0.26140 0.11174 0.10632

Ratio percentiles [0.6856 0.9323 1.0094 1.0662 1.1563 1.2857 1.7565]
B ratio percentiles [0.8994 0.9812 1.0206 1.0539 1.0981 1.1377 1.3169]

```
````

## Astra, reply 4

```python
import numpy as np,pandas as pd,re
from threadpoolctl import threadpool_limits
threadpool_limits(4)
rows=[]
for ak in sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k):
    bk=ak.replace(".lora_A.",".lora_B.")
    ax,ay=[W[p+"/"+ak].astype(np.float64) for p in ("x","y")]
    bx,by=[W[p+"/"+bk].astype(np.float64) for p in ("x","y")]
    sx=np.linalg.svd(bx,compute_uv=False); sy=np.linalg.svd(by,compute_uv=False)
    # Remove leading input-space components before comparing inherited random A.
    _,_,vx=np.linalg.svd(ax,full_matrices=False)
    _,_,vy=np.linalg.svd(ay,full_matrices=False)
    r=dict(block=int(ak.split(".")[2]),module=re.search(r"(attn[12]\.to_[^.]+)",ak)[1])
    for j in (0,1,2,4,8,12,15):
        r["sratio"+str(j)]=sy[j]/sx[j]
        r["tailratio"+str(j)]=np.linalg.norm(sy[j:])/np.linalg.norm(sx[j:])
    for t in (0,1,4,8):
        ux=np.linalg.svd(bx,full_matrices=False)[2]
        uy=np.linalg.svd(by,full_matrices=False)[2]
        rx=bx-bx@ux[:t].T@ux[:t] if t else bx
        ry=by-by@uy[:t].T@uy[:t] if t else by
        r["bcos"+str(t)]=np.sum(rx*ry)/(np.linalg.norm(rx)*np.linalg.norm(ry))
    rows.append(r)
df=pd.DataFrame(rows)
print("B singular-value ratios and residual correlations: module means")
print(df.groupby("module").mean().drop(columns="block").round(4).to_string())
print("\nGlobal means and medians:")
print(df.drop(columns=["block","module"]).agg(["mean","median","std"]).round(5).to_string())
print("\nBy block: B norm ratio versus tail-ratio after removing top 4 and 8 singular values")
print(df.groupby("block")[["tailratio0","tailratio4","tailratio8","tailratio12","bcos0","bcos4","bcos8"]].mean().round(4).to_string())
df.to_csv("/work/scratch/spectral.csv",index=False)
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
B singular-value ratios and residual correlations: module means
              sratio0  tailratio0  sratio1  tailratio1  sratio2  tailratio2  sratio4  tailratio4  sratio8  tailratio8  sratio12  tailratio12  sratio15  tailratio15   bcos0   bcos1   bcos4   bcos8
module                                                                                                                                                                                             
attn1.to_k     1.1050      1.0805   1.1026      1.0739   1.0853      1.0624   1.0894      1.0564   1.0540      1.0385    1.0334       1.0339    1.0465       1.0465  0.4991  0.4254  0.3407  0.2647
attn1.to_out   1.0473      1.0305   0.9844      0.9928   0.9859      0.9882   0.9915      0.9928   0.9963      0.9952    1.0234       1.0061    0.9837       0.9837  0.6902  0.5235  0.4102  0.3509
attn1.to_q     1.1096      1.0561   1.0441      1.0281   1.0349      1.0202   1.0187      1.0163   1.0152      1.0118    1.0122       1.0145    1.0141       1.0141  0.5176  0.3988  0.3009  0.2323
attn1.to_v     1.0396      1.0355   1.0605      1.0246   0.9999      1.0058   1.0457      1.0265   1.0176      1.0062    1.0117       0.9994    0.9905       0.9905  0.6734  0.5093  0.3868  0.3059
attn2.to_k     1.0535      1.0493   1.1272      1.0803   1.0387      1.0550   1.0509      1.0801   1.1197      1.1093    1.1035       1.1038    1.1017       1.1017  0.2999  0.2103  0.0900  0.0455
attn2.to_out   1.1116      1.0862   1.0505      1.0305   1.0059      1.0075   1.0733      1.0224   0.9847      0.9891    1.0101       0.9982    1.0018       1.0018  0.4935  0.4418  0.2509  0.1448
attn2.to_q     1.0693      1.0639   1.0490      1.0682   1.1179      1.0993   1.0749      1.0754   1.1172      1.1143    1.1380       1.1296    1.1092       1.1092  0.4339  0.3167  0.1932  0.1448
attn2.to_v     1.1061      1.0847   1.0550      1.0654   1.1068      1.0716   1.0225      1.0504   1.0633      1.0761    1.1088       1.0842    1.0736       1.0736  0.4310  0.3991  0.1311  0.0710

Global means and medians:
        sratio0  tailratio0  sratio1  tailratio1  sratio2  tailratio2  sratio4  tailratio4  sratio8  tailratio8  sratio12  tailratio12  sratio15  tailratio15    bcos0    bcos1    bcos4    bcos8
mean    1.08025     1.06082  1.05917     1.04549  1.04691     1.03877  1.04586     1.04003  1.04600     1.04256   1.05514      1.04620   1.04014      1.04014  0.50481  0.40312  0.26298  0.19498
median  1.06347     1.05387  1.03859     1.04251  1.04326     1.03198  1.04070     1.02559  1.01883     1.01734   1.03090      1.02375   1.03277      1.03277  0.50833  0.39556  0.25643  0.18724
std     0.14252     0.06665  0.21701     0.16773  0.25348     0.17949  0.20948     0.16598  0.19160     0.17393   0.18555      0.18354   0.20039      0.20039  0.20130  0.16873  0.14819  0.13178

By block: B norm ratio versus tail-ratio after removing top 4 and 8 singular values
       tailratio0  tailratio4  tailratio8  tailratio12   bcos0   bcos4   bcos8
block                                                                         
0          1.0767      0.9774      0.9989       1.0466  0.6475  0.2123  0.1412
1          1.0995      0.9133      0.9014       0.9114  0.5638  0.2335  0.1582
2          1.0327      0.9601      0.9554       0.9309  0.4344  0.1886  0.1357
3          1.0904      0.9069      0.9075       0.8921  0.4490  0.1735  0.1261
4          1.0464      0.9903      0.9923       1.0114  0.3073  0.1572  0.1094
5          1.1113      0.9356      0.9266       0.9314  0.3399  0.1882  0.1311
6          1.0993      0.9237      0.9145       0.9217  0.3286  0.1710  0.1136
7          1.0470      0.9829      0.9690       0.9592  0.3806  0.1800  0.1321
8          1.0483      1.0499      1.0423       1.0837  0.3535  0.1818  0.1342
9          1.0616      1.0702      1.0952       1.0819  0.3102  0.1859  0.1242
10         1.0848      1.0127      1.0393       1.0320  0.4076  0.2130  0.1586
11         1.0576      1.0282      1.0663       1.0651  0.3541  0.1896  0.1441
12         1.0864      1.0335      1.0596       1.0429  0.4265  0.2215  0.1531
13         1.0502      1.1759      1.2126       1.2315  0.3574  0.2207  0.1667
14         1.0617      1.2685      1.2138       1.1865  0.5293  0.2786  0.2046
15         1.0609      1.0934      1.0707       1.0774  0.4821  0.2399  0.1955
16         1.0494      1.0760      1.0613       1.0921  0.4225  0.2400  0.1725
17         1.0938      1.0707      1.0253       1.0520  0.4593  0.2332  0.1727
18         1.0605      1.0446      1.0755       1.0430  0.5339  0.2704  0.2021
19         1.0395      1.1744      1.1602       1.1626  0.5131  0.2360  0.1814
20         1.0412      1.0785      1.0548       1.0682  0.6502  0.3246  0.2506
21         1.0592      1.0735      1.0885       1.0750  0.5591  0.3212  0.2449
22         1.1512      1.0779      1.0740       1.0974  0.5312  0.3160  0.2218
23         1.0117      1.1394      1.1111       1.1617  0.5220  0.3007  0.2092
24         1.0279      1.1374      1.1666       1.1167  0.6726  0.3613  0.2729
25         1.0849      1.0430      1.0424       1.0299  0.6869  0.3704  0.2568
26         1.0527      1.0734      1.0974       1.1135  0.6686  0.3664  0.3108
27         0.9906      0.9200      0.9084       0.9274  0.7566  0.4262  0.3294
28         1.0232      1.0009      1.0794       1.0666  0.6695  0.3812  0.3130
29         1.0239      0.9688      0.9665       0.9743  0.8268  0.5064  0.3830

```
````

## Astra, reply 5

```python
import numpy as np,pandas as pd
d=pd.read_csv("/work/scratch/effective.csv")
s=pd.read_csv("/work/scratch/stats.csv")
d["diff_energy"]=d.ex+d.ey-2*d["dot"]
d["family"]=d.module.str[:5]
totalx,totaly,totaldiff=d.ex.sum(),d.ey.sum(),d.diff_energy.sum()
out=[]
for name,g in d.groupby("module"):
    out.append(dict(module=name,X_energy=g.ex.sum(),Y_energy=g.ey.sum(),
                    X_share=100*g.ex.sum()/totalx,Y_share=100*g.ey.sum()/totaly,
                    norm_ratio=np.sqrt(g.ey.sum()/g.ex.sum()),
                    cosine=g["dot"].sum()/np.sqrt(g.ex.sum()*g.ey.sum()),
                    difference_share=100*g.diff_energy.sum()/totaldiff))
print(pd.DataFrame(out).round(5).to_string(index=False))
print("\nAttention-family totals:")
for name,g in d.groupby("family"):
    print(name,"X energy share",g.ex.sum()/totalx,"Y energy share",g.ey.sum()/totaly,
          "difference share",g.diff_energy.sum()/totaldiff,
          "pooled cosine",g["dot"].sum()/np.sqrt(g.ex.sum()*g.ey.sum()))
print("\nParameter-level pooled comparisons:")
for part,g in s.groupby("part"):
    xx=(g.nx**2).sum(); yy=(g.ny**2).sum(); dd=(g.nd**2).sum()
    print(part,"X norm",np.sqrt(xx),"Y norm",np.sqrt(yy),
          "ratio",np.sqrt(yy/xx),"cosine",(xx+yy-dd)/(2*np.sqrt(xx*yy)),
          "difference norm",np.sqrt(dd))
print("\nCounts Y larger:",int((d.ey>d.ex).sum()),"of",len(d))
print("Single-rescaling fit Y ~ c X: c",d["dot"].sum()/d.ex.sum(),
      "fraction Y energy unexplained",1-d["dot"].sum()**2/(d.ex.sum()*d.ey.sum()))
print("Mean per-matrix top singular energy fraction",
      d[["topx","topy"]].mean().to_dict())
print("A initial expected Frobenius norm per matrix",np.sqrt(16/3))
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
      module  X_energy  Y_energy  X_share  Y_share  norm_ratio  cosine  difference_share
  attn1.to_k   5.96333   7.12126  8.14069  8.36959     1.09278 0.57698           7.96357
attn1.to_out   7.73546   8.72487 10.55987 10.25432     1.06203 0.77472           5.33983
  attn1.to_q   7.25956   8.03105  9.91021  9.43887     1.05179 0.59457           8.88840
  attn1.to_v   4.85497   5.28975  6.62764  6.21703     1.04382 0.71920           4.08628
  attn2.to_k   7.78190   7.94521 10.62326  9.33798     1.01044 0.33045          15.07011
attn2.to_out  11.48820  14.39931 15.68281 16.92347     1.11955 0.64497          13.30457
  attn2.to_q   6.59294   7.34362  9.00018  8.63094     1.05540 0.42142          11.55179
  attn2.to_v  21.57704  26.22978 29.45534 30.82779     1.10256 0.50845          33.79546

Attention-family totals:
attn1 X energy share 0.3523840809043518 Y energy share 0.3427981584757582 difference share 0.26278069545258725 pooled cosine 0.6672654166871195
attn2 X energy share 0.6476159190956482 Y energy share 0.6572018415242419 difference share 0.7372193045474127 pooled cosine 0.5032906662422628

Parameter-level pooled comparisons:
A X norm 38.376431161196344 Y norm 38.551861218375635 ratio 1.0045712968056466 cosine 0.9519763959614569 difference norm 11.921869512407588
B X norm 9.255052408687794 Y norm 9.792445080001187 ratio 1.0580647896503468 cosine 0.5211900138182252 difference norm 9.331532493441479

Counts Y larger: 184 of 240
Single-rescaling fit Y ~ c X: c 0.6038076414993646 fraction Y energy unexplained 0.6861133025988622
Mean per-matrix top singular energy fraction {'topx': 0.6737207526038274, 'topy': 0.6890268520323881}
A initial expected Frobenius norm per matrix 2.309401076758503

```
````

## Astra, reply 6

Longer: same
Factor: 1
Same run: no
Same videos: no

Evidence: **These are tentative guesses, not identifiable facts.** Weight snapshots do not uniquely determine training steps, checkpoint ancestry, or training videos.

- **Steps/factor:** The adapters have comparable magnitudes. Concatenating all 240 effective updates, \(\Delta W=BA\), gives Frobenius norms **8.5588 for X** and **9.2241 for Y**, a ratio of **1.0777**. The pooled B-norm ratio is **1.0581**, and the A-norm ratio is **1.0046**. I provisionally favor equal training budgets with different training signals. These norm ratios are **not** step-count ratios; longer training of Y remains plausible.
- **Same run:** Pooled A cosine similarity is **0.9520**, strongly suggesting shared initialization or ancestry. However, pooled B cosine is only **0.5212**, and effective-update cosine is **0.5603**. After independently removing each B matrix’s eight leading singular components, the mean residual cosine is **0.1950**. I lean toward separate training trajectories from a common initialization—not successive checkpoints—but this does not establish that distinction.
- **Same videos:** Cross-attention updates agree less than self-attention updates: pooled effective-update cosines **0.5033 versus 0.6673**. Cross-attention accounts for **73.72%** of squared differences. This weakly suggests different conditioning/content exposure, motivating “no.” Different captions, sampling, noise, or training settings on the **same videos** could also explain it.

Differences:
- Y’s effective-update norm is **7.77% larger**, with larger norms in **184/240** projections.
- Both concentrate update energy in cross-attention: **64.76% for X**, **65.72% for Y**.
- Cross-attention **value** projections contribute the largest difference: **33.80%** of total squared difference. Their pooled update cosine is **0.5085**.
- Cross-attention **key** projections differ especially in direction: cosine **0.3305**, despite almost equal aggregate norms (**Y/X = 1.0104**).
- The changes are not simply rescaled copies: the best scalar fit of X’s effective updates to Y leaves **68.61%** of Y’s squared update norm unexplained.
- These identify changed computational pathways, **not specific subjects, styles, motions, or video identities**. Neither is an untouched zero-B initialization; that alone does not prove genuine fine-tuning rather than a constructed control.

Confidence: 30%

