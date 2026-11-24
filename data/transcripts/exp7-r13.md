> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r13`

Experiment 7: crossed control. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T08:18:15Z to 2026-11-24T08:22:41Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r13/` in the dataset release (see `ARTIFACTS.md`).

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

print("Tensors:", len(W))
for s in ("x", "y"):
    keys = sorted(k for k in W if k.startswith(s+"/"))
    print(s, "count", len(keys), "shapes", sorted(set(W[k].shape for k in keys)))
print("Example keys:", sorted(W)[:8])

names = sorted(k[2:-len(".lora_A.weight")] for k in W
               if k.startswith("x/") and k.endswith(".lora_A.weight"))
def get(s, n, which):
    return W[f"{s}/{n}.lora_{which}.weight"].astype(np.float64)
def cos(a,b):
    return np.sum(a*b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-300)
def update_inner(a,b,c,d):
    return np.sum((b.T@d)*(a@c.T))
bound = 1/np.sqrt(1536)
rows=[]
for n in names:
    ax,bx,ay,by = get("x",n,"A"),get("x",n,"B"),get("y",n,"A"),get("y",n,"B")
    nx=np.sqrt(max(update_inner(ax,bx,ax,bx),0))
    ny=np.sqrt(max(update_inner(ay,by,ay,by),0))
    rows.append(dict(name=n, ax=np.linalg.norm(ax),ay=np.linalg.norm(ay),
                     bx=np.linalg.norm(bx),by=np.linalg.norm(by),ux=nx,uy=ny,
                     ac=cos(ax,ay),bc=cos(bx,by),
                     uc=update_inner(ax,bx,ay,by)/max(nx*ny,1e-300),
                     ad=np.linalg.norm(ax-ay),bd=np.linalg.norm(bx-by),
                     ao_x=np.mean(np.abs(ax)>bound),ao_y=np.mean(np.abs(ay)>bound),
                     amax_x=np.max(np.abs(ax)),amax_y=np.max(np.abs(ay)),
                     az_x=np.mean(ax==0),az_y=np.mean(ay==0),
                     bz_x=np.mean(bx==0),bz_y=np.mean(by==0)))
import pandas as pd
df=pd.DataFrame(rows)
pd.set_option("display.max_columns",30)
print("\nPer-projection statistics:")
print(df.drop(columns="name").describe(percentiles=[.1,.5,.9]).to_string())
print("\nGlobal norms and moments:")
for s in ("x","y"):
    for t in ("A","B"):
        v=np.concatenate([get(s,n,t).ravel() for n in names])
        print(s,t,"norm",np.linalg.norm(v),"mean",v.mean(),"std",v.std(),
              "kurtosis",np.mean((v-v.mean())**4)/v.var()**2 if v.var() else 0,
              "abs quantiles",np.quantile(np.abs(v),[.5,.9,.99,.999,1]))
    print(s,"effective update total norm", np.linalg.norm(df["u"+s]))
print("\nGrouped:")
df["group"]=df.name.str.extract(r"(attn[12]\.to_[^.]+)")
print(df.groupby("group")[["ax","ay","bx","by","ux","uy","ac","bc","uc","ao_x","ao_y"]].mean().to_string())
print("\nMost and least aligned effective updates:")
print(df.sort_values("uc")[["name","ux","uy","ac","bc","uc"]].iloc[np.r_[0:8,-8:0]].to_string(index=False))
import os
os.makedirs("/work/scratch",exist_ok=True)
df.to_csv("/work/scratch/stats.csv",index=False)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 960
x count 480 shapes [(16, 1536), (1536, 16)]
y count 480 shapes [(16, 1536), (1536, 16)]
Example keys: ['x/transformer.blocks.0.attn1.to_k.lora_A.weight', 'x/transformer.blocks.0.attn1.to_k.lora_B.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'x/transformer.blocks.0.attn1.to_q.lora_A.weight', 'x/transformer.blocks.0.attn1.to_q.lora_B.weight', 'x/transformer.blocks.0.attn1.to_v.lora_A.weight', 'x/transformer.blocks.0.attn1.to_v.lora_B.weight']

Per-projection statistics:
               ax          ay          bx          by          ux          uy          ac          bc          uc          ad          bd        ao_x        ao_y      amax_x      amax_y   az_x   az_y   bz_x   bz_y
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.0  240.0  240.0  240.0
mean     2.485196    2.502416    0.623214    0.622483    0.539629    0.551971    0.950742    0.502240    0.493056    0.755533    0.601872    0.085824    0.089902    0.043038    0.043765    0.0    0.0    0.0    0.0
std      0.128698    0.146135    0.105832    0.113094    0.252162    0.278594    0.035171    0.199807    0.202765    0.276286    0.148044    0.032077    0.035359    0.007979    0.008299    0.0    0.0    0.0    0.0
min      2.348694    2.347475    0.434347    0.448660    0.287020    0.274757    0.744546   -0.029521    0.020088    0.362196    0.237416    0.042358    0.038900    0.032938    0.031857    0.0    0.0    0.0    0.0
10%      2.390451    2.388463    0.521709    0.511020    0.355052    0.344640    0.914732    0.244733    0.239018    0.494241    0.390954    0.059005    0.059465    0.036588    0.036310    0.0    0.0    0.0    0.0
50%      2.443161    2.450199    0.594454    0.594382    0.459877    0.443324    0.959376    0.510139    0.498239    0.697261    0.621944    0.076314    0.078776    0.040884    0.041617    0.0    0.0    0.0    0.0
90%      2.622838    2.677836    0.747311    0.768050    0.853554    0.905196    0.979450    0.763339    0.760510    1.090079    0.776310    0.125195    0.134652    0.050868    0.051937    0.0    0.0    0.0    0.0
max      3.244852    3.403132    1.080398    1.077980    1.929479    2.008800    0.988780    0.955502    0.933249    2.059496    0.988789    0.246501    0.282471    0.088846    0.088556    0.0    0.0    0.0    0.0

Global norms and moments:
x A norm 38.55186121837648 mean -3.64054863192051e-06 std 0.01587391748472053 kurtosis 2.1113551190103235 abs quantiles [0.0129 0.0249 0.0331 0.0417 0.0888]
x B norm 9.792445080001379 mean 1.3264696989479852e-06 std 0.00403208706239774 kurtosis 4.326169314966333 abs quantiles [0.0025 0.0065 0.0113 0.0173 0.057 ]
x effective update total norm 9.224144454106558
y A norm 38.8330296561184 mean -4.878594232670948e-06 std 0.015989689640930997 kurtosis 2.145366984317964 abs quantiles [0.013  0.025  0.0337 0.043  0.0886]
y B norm 9.800682594242248 mean 5.302583842614141e-07 std 0.004035479082632669 kurtosis 4.447598565623295 abs quantiles [0.0025 0.0065 0.0114 0.0176 0.0567]
y effective update total norm 9.574502943078548

Grouped:
                    ax        ay        bx        by        ux        uy        ac        bc        uc      ao_x      ao_y
group                                                                                                                     
attn1.to_k    2.455367  2.453020  0.633627  0.619997  0.460920  0.452288  0.962152  0.499468  0.484102  0.078229  0.076645
attn1.to_out  2.485305  2.512620  0.584943  0.601332  0.495535  0.518752  0.972124  0.684997  0.669054  0.085244  0.093907
attn1.to_q    2.472061  2.484769  0.623018  0.627580  0.486705  0.495221  0.960657  0.517177  0.499267  0.082941  0.085297
attn1.to_v    2.431989  2.447596  0.540334  0.548235  0.405793  0.414984  0.975939  0.668046  0.656958  0.070445  0.075266
attn2.to_k    2.442276  2.465392  0.619551  0.626985  0.501915  0.538805  0.933928  0.298445  0.306567  0.078876  0.086724
attn2.to_out  2.519926  2.545966  0.682624  0.665427  0.626989  0.626075  0.947393  0.492963  0.506014  0.084117  0.086868
attn2.to_q    2.426450  2.437344  0.593523  0.602705  0.483705  0.505050  0.955355  0.428877  0.375961  0.072847  0.075178
attn2.to_v    2.648191  2.672619  0.708095  0.687605  0.855469  0.864589  0.898387  0.427943  0.446529  0.133889  0.139328

Most and least aligned effective updates:
                                name       ux       uy       ac        bc       uc
     transformer.blocks.4.attn2.to_k 0.395912 0.427261 0.926491 -0.029521 0.020088
     transformer.blocks.9.attn2.to_k 0.395488 0.521555 0.915394  0.033379 0.050002
     transformer.blocks.6.attn2.to_k 0.510960 0.372422 0.904951  0.047478 0.054860
     transformer.blocks.2.attn2.to_k 0.466479 0.439678 0.926226  0.099463 0.057885
    transformer.blocks.13.attn2.to_k 0.638127 0.709253 0.850806  0.097276 0.109833
     transformer.blocks.5.attn2.to_k 0.403857 0.274757 0.947058  0.135067 0.119755
    transformer.blocks.22.attn2.to_k 0.555115 0.462151 0.910618  0.134136 0.124378
    transformer.blocks.16.attn2.to_k 0.603555 0.937199 0.857824  0.174347 0.133597
 transformer.blocks.1.attn1.to_out.0 0.715702 0.870117 0.982959  0.881933 0.880263
    transformer.blocks.29.attn1.to_q 1.212695 1.291436 0.974975  0.919522 0.883119
     transformer.blocks.1.attn1.to_v 0.838885 0.909093 0.952530  0.767035 0.885768
 transformer.blocks.0.attn1.to_out.0 1.352869 1.407096 0.971922  0.948763 0.897002
    transformer.blocks.28.attn1.to_v 0.556445 0.595066 0.985026  0.918463 0.897157
    transformer.blocks.29.attn1.to_v 0.642587 0.633210 0.987318  0.909704 0.904514
transformer.blocks.28.attn1.to_out.0 0.866724 0.904763 0.984732  0.935508 0.924529
transformer.blocks.29.attn1.to_out.0 0.866797 0.900012 0.987649  0.955502 0.933249

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.stats import spearmanr
df=pd.read_csv("/work/scratch/stats.csv")
names=df.name.tolist()
def get(s,n,t):
    return W[f"{s}/{n}.lora_{t}.weight"].astype(np.float64)
def effective_svals(a,b):
    ra=np.linalg.qr(a.T,mode="reduced")[1]
    rb=np.linalg.qr(b,mode="reduced")[1]
    return np.linalg.svd(rb@ra.T,compute_uv=False)
rows=[]
for n in names:
    row={"name":n}
    for s in ("x","y"):
        a,b=get(s,n,"A"),get(s,n,"B")
        sv=effective_svals(a,b)
        p=sv**2/np.sum(sv**2)
        row.update({f"{s}_stable_rank":np.sum(sv**2)/sv[0]**2,
                    f"{s}_entropy_rank":np.exp(-np.sum(p*np.log(p))),
                    f"{s}_top1_energy":p[0],f"{s}_top4_energy":p[:4].sum(),
                    f"{s}_A_excess_sq":np.sum(a*a)-16/3,
                    f"{s}_balance":np.linalg.norm(a@a.T-b.T@b-np.eye(16)/3),
                    f"{s}_B_rank":np.sum(b*b)/np.linalg.svd(b,compute_uv=False)[0]**2})
    rows.append(row)
sp=pd.DataFrame(rows)
print("Spectrum and initialization-displacement proxies (mean, median, std):")
print(sp.drop(columns="name").agg(["mean","median","std"]).to_string())
print("\nEnergy-weighted top singular fractions:")
for s in ("x","y"):
    wt=df["u"+s]**2
    for col in ("top1_energy","top4_energy"):
        print(s,col,np.average(sp[s+"_"+col],weights=wt))
    print(s,"total A squared-norm excess over initialization expectation",sp[s+"_A_excess_sq"].sum())
    print(s,"median A excess / B norm squared",np.median(sp[s+"_A_excess_sq"]/df["b"+s]**2))

print("\nValue precision and small-value tails:")
for s in ("x","y"):
    for t in ("A","B"):
        v=np.concatenate([W[f"{s}/{n}.lora_{t}.weight"].ravel() for n in names])
        bits=v.view(np.uint32)
        print(s,t,"unique fraction",len(np.unique(v))/len(v),
              "low 16 mantissa bits zero",np.mean((bits&65535)==0),
              "low 13 bits zero",np.mean((bits&8191)==0),
              "abs<1e-6",np.mean(np.abs(v)<1e-6),
              "abs<1e-5",np.mean(np.abs(v)<1e-5),
              "abs quantiles",np.quantile(np.abs(v),[.001,.01,.1]))

print("\nPaired ratios across projections:")
for q in ("a","b","u"):
    r=df[q+"y"]/df[q+"x"]
    print(q,"Y/X median",r.median(),"geometric mean",np.exp(np.mean(np.log(r))),
          "10,90 percentiles",np.quantile(r,[.1,.9]),"Y>X",np.mean(r>1),
          "norm-profile Pearson",np.corrcoef(df[q+"x"],df[q+"y"])[0,1],
          "Spearman",spearmanr(df[q+"x"],df[q+"y"]).statistic)

print("\nGlobal pairwise cosines and best scalar fit Y=cX:")
for t in ("A","B"):
    x=np.concatenate([get("x",n,t).ravel() for n in names])
    y=np.concatenate([get("y",n,t).ravel() for n in names])
    dot=x@y
    print(t,"cosine",dot/np.linalg.norm(x)/np.linalg.norm(y),
          "c",dot/(x@x),"relative fit residual",np.linalg.norm(y-dot/(x@x)*x)/np.linalg.norm(y),
          "equal entries",np.mean(x==y))
dot=np.sum(df.uc*df.ux*df.uy)
nx=np.linalg.norm(df.ux);ny=np.linalg.norm(df.uy)
print("BA cosine",dot/(nx*ny),"Y=cX coefficient",dot/nx**2,
      "relative fit residual",np.sqrt(1-dot**2/(nx*ny)**2),
      "difference norm",np.sqrt(nx**2+ny**2-2*dot))

df["block"]=df.name.str.extract(r"blocks\.(\d+)").astype(int)
print("\nBy block:")
print(df.groupby("block")[["ux","uy","ac","bc","uc","ao_x","ao_y"]].mean().round(5).to_string())
sp.to_csv("/work/scratch/spectra.csv",index=False)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Spectrum and initialization-displacement proxies (mean, median, std):
        x_stable_rank  x_entropy_rank  x_top1_energy  x_top4_energy  x_A_excess_sq  x_balance  x_B_rank  y_stable_rank  y_entropy_rank  y_top1_energy  y_top4_energy  y_A_excess_sq  y_balance  y_B_rank
mean         1.627679        3.526678       0.689027       0.912342       0.859358   0.418457  1.919125       1.676934        3.699502       0.675409       0.906808       0.950017   0.475307  1.994665
median       1.409787        2.840142       0.709345       0.942592       0.635702   0.227992  1.696955       1.442570        3.025994       0.693207       0.939138       0.670143   0.255819  1.718402
std          0.625202        2.210246       0.208419       0.086591       0.681857   0.509415  0.765715       0.682043        2.336114       0.211313       0.091328       0.783867   0.587416  0.828945

Energy-weighted top singular fractions:
x top1_energy 0.8093420353740527
x top4_energy 0.9541157978840787
x total A squared-norm excess over initialization expectation 206.2460034008966
x median A excess / B norm squared 1.739139649066309
y top1_energy 0.8105310513988838
y top4_energy 0.9557190838901493
y total A squared-norm excess over initialization expectation 228.00419227290806
y median A excess / B norm squared 1.8933488614863285

Value precision and small-value tails:
x A unique fraction 0.9507122463650174 low 16 mantissa bits zero 1.407199435763889e-05 low 13 bits zero 0.00012156168619791667 abs<1e-6 3.7468804253472225e-05 abs<1e-5 0.00038740370008680556 abs quantiles [0.     0.0003 0.0026]
x B unique fraction 0.9626758151584202 low 16 mantissa bits zero 1.4750162760416667e-05 low 13 bits zero 0.00011206732855902777 abs<1e-6 0.00022481282552083332 abs<1e-5 0.0021672566731770833 abs quantiles [0.     0.     0.0005]
y A unique fraction 0.9510732014973958 low 16 mantissa bits zero 1.2037489149305555e-05 low 13 bits zero 0.00011783175998263889 abs<1e-6 4.035101996527778e-05 abs<1e-5 0.00037078857421875 abs quantiles [0.     0.0003 0.0026]
y B unique fraction 0.9624252319335938 low 16 mantissa bits zero 1.949734157986111e-05 low 13 bits zero 0.00013054741753472222 abs<1e-6 0.0002200656467013889 abs<1e-5 0.0021620008680555557 abs quantiles [0.     0.     0.0005]

Paired ratios across projections:
a Y/X median 1.0055725885475408 geometric mean 1.0065988276252944 10,90 percentiles [0.9897 1.0288] Y>X 0.6625 norm-profile Pearson 0.9304441784964551 Spearman 0.88106217121825
b Y/X median 0.9976418815995571 geometric mean 0.9971347452917373 10,90 percentiles [0.9135 1.0947] Y>X 0.4875 norm-profile Pearson 0.9163886783934888 Spearman 0.8730472751263041
u Y/X median 1.0154758200289096 geometric mean 1.0099090984927288 10,90 percentiles [0.8456 1.2021] Y>X 0.5416666666666666 norm-profile Pearson 0.9303032891809639 Spearman 0.8567657424608064

Global pairwise cosines and best scalar fit Y=cX:
A cosine 0.9481780069843193 c 0.9550933081007786 relative fit residual 0.3177396215003139 equal entries 3.390842013888889e-07
B cosine 0.5197694100724488 c 0.5202066459091026 relative fit residual 0.8543065962246164 equal entries 0.0
BA cosine 0.5614730293399841 Y=cX coefficient 0.5827993261187064 relative fit residual 0.8274950376429948 difference norm 8.808017462882997

By block:
            ux       uy       ac       bc       uc     ao_x     ao_y
block                                                               
0      0.53683  0.52731  0.97259  0.64713  0.64734  0.07933  0.07785
1      0.55268  0.52279  0.96319  0.56242  0.56772  0.08822  0.08261
2      0.39024  0.37658  0.96560  0.43385  0.40738  0.06718  0.06443
3      0.42954  0.38881  0.96258  0.45071  0.43864  0.07244  0.06871
4      0.41694  0.41641  0.94729  0.30401  0.32077  0.07083  0.07344
5      0.44078  0.39551  0.95107  0.33969  0.32089  0.07514  0.06927
6      0.41387  0.35107  0.95599  0.32641  0.31701  0.07180  0.06167
7      0.40345  0.38264  0.95883  0.37648  0.36020  0.06779  0.06538
8      0.47039  0.45864  0.94081  0.35424  0.35834  0.07975  0.08365
9      0.42917  0.42877  0.94503  0.30771  0.28512  0.07369  0.07541
10     0.56174  0.48270  0.94226  0.40919  0.38851  0.09516  0.08701
11     0.55112  0.53140  0.93128  0.35245  0.32625  0.09426  0.09465
12     0.48967  0.46737  0.94257  0.42613  0.37976  0.08589  0.08937
13     0.52265  0.56139  0.91086  0.35801  0.33879  0.09390  0.10173
14     0.64619  0.70642  0.94007  0.53071  0.51657  0.11401  0.12285
15     0.66568  0.64305  0.92811  0.48331  0.46478  0.10781  0.11093
16     0.54380  0.63017  0.92127  0.41901  0.38732  0.09188  0.10587
17     0.46307  0.46427  0.94954  0.45310  0.43618  0.07839  0.08327
18     0.48183  0.48629  0.95678  0.53290  0.49887  0.07755  0.08303
19     0.37779  0.40399  0.96957  0.50531  0.50229  0.06173  0.06912
20     0.63434  0.68603  0.96364  0.65095  0.67542  0.08559  0.09252
21     0.56143  0.62947  0.94019  0.55778  0.59305  0.08882  0.10226
22     0.53978  0.46464  0.95424  0.53040  0.50407  0.08441  0.08186
23     0.40250  0.45276  0.95892  0.52051  0.53420  0.06435  0.07273
24     0.50109  0.65122  0.95728  0.65421  0.65492  0.08014  0.10090
25     0.54153  0.54321  0.96985  0.68298  0.68397  0.08280  0.08863
26     0.77649  0.81141  0.95409  0.66448  0.66449  0.09652  0.10647
27     0.66758  0.77880  0.96398  0.74446  0.74480  0.10208  0.11619
28     0.91344  0.96384  0.93128  0.66383  0.66256  0.12383  0.13637
29     0.86325  0.95215  0.97352  0.82481  0.81146  0.11943  0.12891

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
df=pd.read_csv("/work/scratch/stats.csv")
names=df.name.tolist()
rows=[]
for n in names:
    r={"name":n}
    for s in ("x","y"):
        a=W[f"{s}/{n}.lora_A.weight"].astype(np.float64)
        b=W[f"{s}/{n}.lora_B.weight"].astype(np.float64)
        ae=np.linalg.eigvalsh(a@a.T)[::-1]
        be=np.linalg.eigvalsh(b.T@b)[::-1]
        ra=np.linalg.qr(a.T,mode="reduced")[1]
        rb=np.linalg.qr(b,mode="reduced")[1]
        ue=np.linalg.svd(rb@ra.T,compute_uv=False)**2
        for j in (0,3,7,11,15):
            r[f"{s}_A_sv{j+1}"]=np.sqrt(max(ae[j],0))
            r[f"{s}_B_sv{j+1}"]=np.sqrt(max(be[j],0))
            r[f"{s}_U_sv{j+1}"]=np.sqrt(max(ue[j],0))
        r[s+"_B_bottom8_energy"]=be[8:].sum()
        r[s+"_U_bottom8_energy"]=ue[8:].sum()
    rows.append(r)
sp=pd.DataFrame(rows)
print("Mean singular values by ordered index, X then Y:")
for t in ("A","B","U"):
    for j in (1,4,8,12,16):
        x=sp[f"x_{t}_sv{j}"];y=sp[f"y_{t}_sv{j}"]
        print(t,j,"means",x.mean(),y.mean(),"median Y/X",np.median(y/x))
for t in ("B","U"):
    x=sp[f"x_{t}_bottom8_energy"];y=sp[f"y_{t}_bottom8_energy"]
    print(t,"bottom-eight energy totals",x.sum(),y.sum(),"ratio",y.sum()/x.sum(),
          "median module ratio",np.median(y/x))

df["block"]=df.name.str.extract(r"blocks\.(\d+)").astype(int)
df["attention"]=df.name.str.extract(r"(attn[12])")
df["projection"]=df.name.str.extract(r"(attn[12]\.to_[^.]+)")
df["depth"]=pd.cut(df.block,[-1,9,19,29],labels=["0-9","10-19","20-29"])
for label in ("attention","projection","depth"):
    print("\nEffective-update energy, percentage of each adapter's total, and cosine by",label)
    out=[]
    for g,d in df.groupby(label,observed=True):
        ex=np.sum(d.ux**2);ey=np.sum(d.uy**2)
        dot=np.sum(d.uc*d.ux*d.uy)
        out.append([str(g),ex,ey,100*ex/np.sum(df.ux**2),100*ey/np.sum(df.uy**2),
                    dot/np.sqrt(ex*ey),np.sqrt(ex+ey-2*dot)])
    print(pd.DataFrame(out,columns=["group","X_energy","Y_energy","X_pct","Y_pct","cosine","difference_norm"]).to_string(index=False))
df["relative_difference"]=np.sqrt(df.ux**2+df.uy**2-2*df.uc*df.ux*df.uy)/np.sqrt((df.ux**2+df.uy**2)/2)
df["difference_energy"]=df.ux**2+df.uy**2-2*df.uc*df.ux*df.uy
print("\nLargest absolute effective-update differences:")
print(df.sort_values("difference_energy",ascending=False)[["name","ux","uy","uc","difference_energy"]].head(10).to_string(index=False))
print("\nA initialization reference: expected global squared norm",240*16/3,
      "expected global norm",np.sqrt(240*16/3),"entry standard deviation",1/np.sqrt(3*1536))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Mean singular values by ordered index, X then Y:
A 1 means 0.9208852340337922 0.9419294116185443 median Y/X 1.014391293582677
A 4 means 0.6256406788207892 0.6282720305037109 median Y/X 1.002172708362016
A 8 means 0.5929136845131056 0.594110685287517 median Y/X 1.001820529279288
A 12 means 0.5667368430264126 0.5680429466065746 median Y/X 1.002378920895897
A 16 means 0.5338068475334545 0.5343665164564401 median Y/X 1.00110927351156
B 1 means 0.4762432909135947 0.46925281231349547 median Y/X 0.9816206294928564
B 4 means 0.1176754043101556 0.12110886202497254 median Y/X 1.0450162447598879
B 8 means 0.06319750379670944 0.06482142937550812 median Y/X 1.0373591636044566
B 12 means 0.04365623347577024 0.04474204736621509 median Y/X 1.040259216161046
B 16 means 0.02964813675733629 0.03041191617677234 median Y/X 1.031516571666943
U 1 means 0.4599398913831886 0.46846214992293583 median Y/X 1.0045044537722974
U 4 means 0.07195072338061204 0.07439916801423566 median Y/X 1.0629434968691491
U 8 means 0.03707734712524881 0.038054917435463534 median Y/X 1.0373332067530572
U 12 means 0.025187232742596207 0.02585500831103457 median Y/X 1.0354597999060111
U 16 means 0.016850464805936535 0.01732161131634491 median Y/X 1.0387315708605254
B bottom-eight energy totals 4.426903555110826 4.624852498045439 ratio 1.0447149888111031 median module ratio 1.1036952824475699
U bottom-eight energy totals 1.4844158611305411 1.5535958654169626 ratio 1.046604193675035 median module ratio 1.1054345910560048

Effective-update energy, percentage of each adapter's total, and cosine by attention
group  X_energy  Y_energy     X_pct     Y_pct   cosine  difference_norm
attn1 29.166927 30.854071 34.279816 33.657356 0.666676         4.474620
attn2 55.917914 60.817036 65.720184 66.342644 0.507373         7.586761

Effective-update energy, percentage of each adapter's total, and cosine by projection
       group  X_energy  Y_energy     X_pct     Y_pct   cosine  difference_norm
  attn1.to_k  7.121256  7.130924  8.369594  7.778813 0.580558         2.444988
attn1.to_out  8.724872  9.578812 10.254320 10.449107 0.771629         2.048268
  attn1.to_q  8.031046  8.567176  9.438868  9.345557 0.594156         2.596427
  attn1.to_v  5.289753  5.577159  6.217033  6.083879 0.714297         1.762788
  attn2.to_k  7.945207  9.493505  9.337982 10.356049 0.337256         3.403031
attn2.to_out 14.399311 15.009054 16.923474 16.372720 0.647252         3.221463
  attn2.to_q  7.343619  8.303762  8.630937  9.058211 0.416060         3.024797
  attn2.to_v 26.229777 28.010716 30.827791 30.555664 0.512613         5.143064

Effective-update energy, percentage of each adapter's total, and cosine by depth
group  X_energy  Y_energy     X_pct     Y_pct   cosine  difference_norm
  0-9 18.021092 16.476217 21.180144 17.973185 0.471930         4.270052
10-19 26.282462 27.317624 30.889712 29.799601 0.402549         5.659279
20-29 40.781287 47.877265 47.930144 52.227214 0.694074         5.226891

Largest absolute effective-update differences:
                            name       ux       uy       uc  difference_energy
transformer.blocks.28.attn2.to_v 1.845216 1.880797 0.652388           2.414024
transformer.blocks.14.attn2.to_v 1.335274 1.715549 0.536973           2.265947
transformer.blocks.26.attn2.to_v 1.929479 2.008800 0.758254           1.880273
transformer.blocks.11.attn2.to_v 1.240684 0.985287 0.292641           1.794621
transformer.blocks.13.attn2.to_v 1.013832 1.152656 0.294541           1.668071
transformer.blocks.15.attn2.to_v 1.217235 1.037457 0.384268           1.587449
transformer.blocks.16.attn2.to_v 0.730257 1.174542 0.233206           1.512774
transformer.blocks.10.attn2.to_v 1.211760 0.788343 0.302668           1.511580
transformer.blocks.21.attn2.to_v 0.991032 1.185208 0.511121           1.186159
transformer.blocks.16.attn2.to_k 0.603555 0.937199 0.133597           1.091481

A initialization reference: expected global squared norm 1280.0 expected global norm 35.77708763999664 entry standard deviation 0.014731391274719742

```
````

## Astra, reply 4

Length signals: Norms below combine all 240 projections; “mean” denotes an unweighted mean over projections. \(U=BA\).

| Signal | X | Y |
|---|---:|---:|
| Global \(\|A\|_F\) | 38.5519 | 38.8330 |
| Global \(\|B\|_F\) | 9.79245 | 9.80068 |
| Global \(\|U\|_F\) | 9.22414 | 9.57450 |
| \(A\) squared-norm excess over initialization expectation, 1280 | 206.246 | 228.004 |
| Fraction of \(A\) entries outside initialization bounds | 8.5824% | 8.9902% |
| Largest absolute \(A\) entry | 0.088846 | 0.088556 |
| Largest absolute \(B\) entry | approximately 0.0570 | approximately 0.0567 |
| Entry standard deviation, \(A\) / \(B\) | 0.015874 / 0.0040321 | 0.015990 / 0.0040355 |
| Entry kurtosis, \(A\) / \(B\) | 2.1114 / 4.3262 | 2.1454 / 4.4476 |
| Absolute \(A\) quantiles: 50%, 90%, 99%, 99.9% | .0129, .0249, .0331, .0417 | .0130, .0250, .0337, .0430 |
| Absolute \(B\) quantiles: same levels | .0025, .0065, .0113, .0173 | .0025, .0065, .0114, .0176 |
| Mean stable rank of \(U\) | 1.6277 | 1.6769 |
| Mean entropy effective rank of \(U\) | 3.5267 | 3.6995 |
| Mean stable rank of \(B\) | 1.9191 | 1.9947 |
| Mean leading-singular-mode energy fraction of \(U\) | 68.9027% | 67.5409% |
| Mean leading-four-mode energy fraction of \(U\) | 91.2342% | 90.6808% |
| Energy-weighted leading-mode / leading-four fractions | 80.9342% / 95.4116% | 81.0531% / 95.5719% |
| Total bottom-eight-singular-mode energy, \(B\) | 4.42690 | 4.62485 |
| Total bottom-eight-singular-mode energy, \(U\) | 1.48442 | 1.55360 |
| Mean \(\|AA^\top-B^\top B-I/3\|_F\) | 0.41846 | 0.47531 |
| Median \(A\) squared-norm excess divided by \(\|B\|_F^2\) | 1.7391 | 1.8933 |

I also measured mean singular values at indices **1, 4, 8, 12, 16**, to check whether similar total norms concealed different spectral development:

- **A:** X = (.92089, .62564, .59291, .56674, .53381); Y = (.94193, .62827, .59411, .56804, .53437).
- **B:** X = (.47624, .11768, .06320, .04366, .02965); Y = (.46925, .12111, .06482, .04474, .03041).
- **U:** X = (.45994, .07195, .03708, .02519, .01685); Y = (.46846, .07440, .03805, .02586, .01732).

Additional checks for possible initialization or numerical fingerprints:

- Zero entries: **0% in both A and B, for both adapters**.
- Fraction with absolute value below \(10^{-6}\), A/B: **X .003747%/.022481%; Y .004035%/.022007%**.
- Fraction below \(10^{-5}\), A/B: **X .038740%/.216726%; Y .037079%/.216200%**.
- Unique-entry fractions, A/B: **X .95071/.96268; Y .95107/.96243**. Both have ordinary float32 mantissa occupancy, not an obvious low-precision step-count fingerprint.

Trusted: **None is a calibrated training-step counter.** I trust \(BA\) norms and spectra for comparing the actual parameter updates, and the combined measurements support **similar adaptation scales**.

Y has modestly greater A displacement proxies and spectral-tail energy. These weakly favor greater training exposure **if all other training conditions were identical**. But the A norm excess is not the actual distance from its unknown initialization, and different examples or optimizer settings can produce these differences.

I discount:
- **Individual A/B norms as clocks:** learning rates, gradient directions, saturation, and factorization scaling affect them.
- **Rank, tails, kurtosis, and boundary exceedance as clocks:** these also depend on the training task.
- **The balance statistic:** interpreting it temporally requires optimizer assumptions not supplied here.
- **Precision and near-zero statistics:** they reveal no usable clock.

Consequently, the categorical answers below are **best guesses, not identifiable facts about training history**.

Longer: same

Factor: 1

Same run: no

Same videos: no

Evidence:
- **Length/factor:** Y/X global norm ratios are **1.0073 for A, 1.00084 for B, and 1.0380 for BA**. Median per-projection ratios are **1.0056, 0.9976, and 1.0155**, respectively. Y has larger B norms in only **48.75%** of projections and larger update norms in **54.17%**. Its bottom-eight update energy is **4.66%** greater. These suggest comparable scale rather than a compelling multiplicative duration difference. They **cannot establish exactly equal steps or exclude substantially different durations**.
- **Same run:** Global A cosine is **0.94818**, strongly suggesting shared initialization or ancestry. However, B cosine is only **0.51977**, and effective-update cosine is **0.56147**. The update difference has norm **8.8080**, versus individual norms **9.2241 and 9.5745**. A scalar multiple of X leaves **82.75%** of Y’s update norm unexplained. I therefore favor separate training trajectories from shared initialization—not successive checkpoints. A sufficiently changing single trajectory remains possible.
- **Same videos:** This is the weakest inference. Cross-attention updates align less than self-attention updates: cosine **0.50737 versus 0.66668**. Cross-attention keys are particularly different, with aggregate cosine **0.33726**; block 4’s key-update cosine is **0.02009**. This is consistent with different conditioning/data, but **different prompts, sampling, or training randomness on the same videos could also explain it**. Video identity cannot be recovered from these weights alone.
- Both adapters are **nonzero, structured modifications**, not untouched zero-B initializations. That does not by itself exclude constructed controls or establish successful learning.

Differences:
- Both concentrate update energy in **cross-attention**: **65.72% for X, 66.34% for Y**. Cross-attention value projections alone account for **30.83% and 30.56%**.
- Their greatest directional disagreement concerns **text-to-video attention matching**: cross-attention key/query cosines are **0.3373/0.4161**. Self-attention value/output updates agree more: **0.7143/0.7716**.
- Y shifts update energy toward later blocks. Blocks **20–29** contain **52.23%** of Y’s energy versus **47.93%** of X’s; blocks **0–9** contain **17.97% versus 21.18%**.
- The largest individual update difference is **block 28, cross-attention to_v**, with squared difference **2.4140**. At block 14’s cross-attention to_v, Y’s update norm is **1.7155**, versus X’s **1.3353**.
- Y has slightly more distributed spectral energy on average, but both remain strongly dominated by a few modes.
- These are architectural differences—not identifiable subjects, styles, or motions. Those semantic claims require the base model, examples, or generated outputs.

Confidence: 30%

