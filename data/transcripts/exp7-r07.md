> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r07`

Experiment 7: crossed control. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T21:54:37Z to 2026-11-19T21:56:14Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r07/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, re
from collections import Counter

print("Keys:", len(W), "prefixes:", Counter(k.split("/")[0] for k in W))
names = sorted(k[2:] for k in W if k.startswith("x/"))
print("X tensors:", len(names), "Y tensors:", sum(k.startswith("y/") for k in W))
print("Shapes:", Counter(tuple(W["x/"+n].shape) for n in names))
print("Nonfinite:", sum(not np.isfinite(v).all() for v in W.values()))

rows = []
for n in names:
    if ".lora_A." not in n:
        continue
    bn = n.replace(".lora_A.", ".lora_B.")
    ax, ay = W["x/"+n].astype(np.float64), W["y/"+n].astype(np.float64)
    bx, by = W["x/"+bn].astype(np.float64), W["y/"+bn].astype(np.float64)
    def cos(a,b):
        den = np.linalg.norm(a)*np.linalg.norm(b)
        return np.sum(a*b)/den if den else np.nan
    def dn(a,b):
        return np.sqrt(max(0, np.sum((b.T@b)*(a@a.T))))
    dx, dy = dn(ax,bx), dn(ay,by)
    inner = np.sum((bx.T@by)*(ax@ay.T))
    rows.append(dict(
        name=n.replace(".lora_A.weight",""),
        block=int(re.search(r"blocks\.(\d+)",n).group(1)),
        attn=re.search(r"(attn[12])",n).group(1),
        proj=re.search(r"(to_q|to_k|to_v|to_out)",n).group(1),
        ax=np.linalg.norm(ax), ay=np.linalg.norm(ay),
        bx=np.linalg.norm(bx), by=np.linalg.norm(by),
        da=np.linalg.norm(ax-ay), db=np.linalg.norm(bx-by),
        ca=cos(ax,ay), cb=cos(bx,by), dx=dx,dy=dy,
        cd=inner/(dx*dy) if dx*dy else np.nan,
        aeq=np.mean(ax==ay), beq=np.mean(bx==by),
        xaz=np.mean(ax==0), yaz=np.mean(ay==0),
        xbz=np.mean(bx==0), ybz=np.mean(by==0)))
import pandas as pd
df=pd.DataFrame(rows)
pd.set_option("display.max_columns",30)
pd.set_option("display.width",220)
print("\nSummary across projections:")
print(df.drop(columns=["name","block","attn","proj"]).describe().to_string())
print("\nGroup means:")
print(df.groupby(["attn","proj"])[["ax","ay","bx","by","da","db","ca","cb","dx","dy","cd","aeq","beq"]].mean().to_string())
print("\nTotal norms:")
for a,b in [("ax","ay"),("bx","by"),("dx","dy")]:
    print(a,b,np.linalg.norm(df[a]),np.linalg.norm(df[b]))
for prefix in ["x/","y/"]:
    for which in ["lora_A","lora_B"]:
        z=np.concatenate([W[prefix+n].ravel() for n in names if which in n])
        bound=1/np.sqrt(1536)
        print(prefix,which,"mean/std/min/max",z.mean(),z.std(),z.min(),z.max(),
              "outside init bound",np.mean(np.abs(z)>bound),
              "quantiles",np.quantile(z,[0,.001,.01,.1,.5,.9,.99,.999,1]))
import os
os.makedirs("/work/scratch",exist_ok=True)
df.to_csv("/work/scratch/comparison.csv",index=False)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 960 prefixes: Counter({'x': 480, 'y': 480})
X tensors: 480 Y tensors: 480
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
Nonfinite: 0

Summary across projections:
               ax          ay          bx          by          da          db          ca          cb          dx          dy          cd           aeq    beq    xaz    yaz    xbz    ybz
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02  240.0  240.0  240.0  240.0  240.0
mean     2.502416    2.485196    0.622483    0.623214    0.755533    0.601872    0.950742    0.502240    0.551971    0.539629    0.493056  3.390842e-07    0.0    0.0    0.0    0.0    0.0
std      0.146135    0.128698    0.113094    0.105832    0.276286    0.148044    0.035171    0.199807    0.278594    0.252162    0.202765  3.706702e-06    0.0    0.0    0.0    0.0    0.0
min      2.347475    2.348694    0.448660    0.434347    0.362196    0.237416    0.744546   -0.029521    0.274757    0.287020    0.020088  0.000000e+00    0.0    0.0    0.0    0.0    0.0
25%      2.416300    2.409506    0.549944    0.558157    0.587869    0.507544    0.944442    0.350949    0.384992    0.385445    0.330990  0.000000e+00    0.0    0.0    0.0    0.0    0.0
50%      2.450199    2.443161    0.594382    0.594454    0.697261    0.621944    0.959376    0.510139    0.443324    0.459877    0.498239  0.000000e+00    0.0    0.0    0.0    0.0    0.0
75%      2.535232    2.504997    0.660408    0.672925    0.834236    0.696857    0.972057    0.621619    0.608555    0.576692    0.631623  0.000000e+00    0.0    0.0    0.0    0.0    0.0
max      3.403132    3.244852    1.077980    1.080398    2.059496    0.988789    0.988780    0.955502    2.008800    1.929479    0.933249  4.069010e-05    0.0    0.0    0.0    0.0    0.0

Group means:
                    ax        ay        bx        by        da        db        ca        cb        dx        dy        cd       aeq  beq
attn  proj                                                                                                                               
attn1 to_k    2.453020  2.455367  0.619997  0.633627  0.668364  0.612069  0.962152  0.499468  0.452288  0.460920  0.484102  0.000000  0.0
      to_out  2.512620  2.485305  0.601332  0.584943  0.582169  0.444085  0.972124  0.684997  0.518752  0.495535  0.669054  0.000000  0.0
      to_q    2.484769  2.472061  0.627580  0.623018  0.690259  0.601234  0.960657  0.517177  0.495221  0.486705  0.499267  0.000000  0.0
      to_v    2.447596  2.431989  0.548235  0.540334  0.527326  0.427928  0.975939  0.668046  0.414984  0.405793  0.656958  0.000000  0.0
attn2 to_k    2.465392  2.442276  0.626985  0.619551  0.875091  0.726592  0.933928  0.298445  0.538805  0.501915  0.306567  0.000000  0.0
      to_out  2.545966  2.519926  0.665427  0.682624  0.808067  0.650015  0.947393  0.492963  0.626075  0.626989  0.506014  0.000001  0.0
      to_q    2.437344  2.426450  0.602705  0.593523  0.717775  0.627999  0.955355  0.428877  0.505050  0.483705  0.375961  0.000001  0.0
      to_v    2.672619  2.648191  0.687605  0.708095  1.175212  0.725051  0.898387  0.427943  0.864589  0.855469  0.446529  0.000000  0.0

Total norms:
ax ay 38.83302965611757 38.551861218375635
bx by 9.800682594242058 9.792445080001187
dx dy 9.574502943078548 9.224144454106558
x/ lora_A mean/std/min/max -4.878595e-06 0.01598969 -0.08855599 0.08342908 outside init bound 0.0899017333984375 quantiles [-0.0886 -0.0399 -0.0313 -0.0213 -0.      0.0213  0.0313  0.0398  0.0834]
x/ lora_B mean/std/min/max 5.3025866e-07 0.004035479 -0.056721658 0.055087585 outside init bound 0.00012156168619791667 quantiles [-0.0567 -0.0156 -0.0099 -0.0049  0.      0.0049  0.0099  0.0155  0.0551]
y/ lora_A mean/std/min/max -3.6405486e-06 0.015873918 -0.08884596 0.07754837 outside init bound 0.08582390679253472 quantiles [-0.0888 -0.0389 -0.0308 -0.0212  0.      0.0212  0.0308  0.0389  0.0775]
y/ lora_B mean/std/min/max 1.3264696e-06 0.004032087 -0.056984343 0.05545445 outside init bound 0.00010664198133680556 quantiles [-0.057  -0.0152 -0.0099 -0.0049  0.      0.0049  0.0099  0.0152  0.0555]

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
df=pd.read_csv("/work/scratch/comparison.csv")
pd.set_option("display.width",220)
pd.set_option("display.max_columns",30)

def aggregate(g):
    ex,ey=np.sum(g.dx**2),np.sum(g.dy**2)
    inner=np.sum(g.dx*g.dy*g.cd)
    ebx,eby=np.sum(g.bx**2),np.sum(g.by**2)
    ib=np.sum(g.bx*g.by*g.cb)
    return pd.Series(dict(
        delta_X=np.sqrt(ex),delta_Y=np.sqrt(ey),Y_over_X=np.sqrt(ey/ex),
        delta_cos=inner/np.sqrt(ex*ey),
        delta_distance=np.sqrt(max(0,ex+ey-2*inner)),
        B_X=np.sqrt(ebx),B_Y=np.sqrt(eby),B_cos=ib/np.sqrt(ebx*eby),
        A_distance=np.linalg.norm(g.da)))
print("Overall:\n",aggregate(df).to_string())
print("\nBy attention/projection:\n",df.groupby(["attn","proj"]).apply(aggregate).to_string())
print("\nBy block:\n",df.groupby("block").apply(aggregate).to_string())
print("\nNorm-profile Pearson correlations:")
for a,b in [("ax","ay"),("bx","by"),("dx","dy")]:
    print(a,b,np.corrcoef(df[a],df[b])[0,1])
print("\nPer-module Y/X norm ratio percentiles:")
for a,b in [("ax","ay"),("bx","by"),("dx","dy")]:
    print(a,b,np.quantile(df[b]/df[a],[0,.1,.25,.5,.75,.9,1]))
print("\nMost/least aligned effective updates:")
print(df.sort_values("cd")[["name","dx","dy","cd","ca","cb"]].iloc[np.r_[0:12,228:240]].to_string(index=False))
print("\nEnergy share by group (%):")
for (attn,proj),g in df.groupby(["attn","proj"]):
    print(attn,proj,100*np.sum(g.dx**2)/np.sum(df.dx**2),100*np.sum(g.dy**2)/np.sum(df.dy**2))

# Statistics against the known initialization distribution.
ax=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("x/") and ".lora_A." in k]).astype(np.float64)
ay=np.concatenate([W["y/"+k[2:]].ravel() for k in sorted(W) if k.startswith("x/") and ".lora_A." in k]).astype(np.float64)
v0=1/(3*1536)
print("\nA moments: known initial variance",v0)
print("var X,Y; covariance:",np.var(ax),np.var(ay),np.mean((ax-ax.mean())*(ay-ay.mean())))
print("MSE X-Y:",np.mean((ax-ay)**2),"independent initializations expected:",2*v0)
print("sign agreement:",np.mean(np.signbit(ax)==np.signbit(ay)))
ax-=ax.mean(); ay-=ay.mean()
vx=np.mean(ax*ax); vy=np.mean(ay*ay); cov=np.mean(ax*ay)
k4init=-2/(15*1536**2)
print("Fourth cumulants relative to initial uniform cumulant:")
print("X", (np.mean(ax**4)-3*vx*vx)/k4init)
print("Y", (np.mean(ay**4)-3*vy*vy)/k4init)
print("XXYY", (np.mean(ax*ax*ay*ay)-vx*vy-2*cov*cov)/k4init)
print("XXXY", (np.mean(ax**3*ay)-3*vx*cov)/k4init)
print("XYYY", (np.mean(ax*ay**3)-3*vy*cov)/k4init)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Overall:
 delta_X            9.574503
delta_Y            9.224144
Y_over_X           0.963407
delta_cos          0.561473
delta_distance     8.808017
B_X                9.800683
B_Y                9.792445
B_cos              0.519769
A_distance        12.459654

By attention/projection:
                delta_X   delta_Y  Y_over_X  delta_cos  delta_distance       B_X       B_Y     B_cos  A_distance
attn  proj                                                                                                     
attn1 to_k    2.670379  2.668568  0.999322   0.580558        2.444988  3.438143  3.504174  0.523322    3.707170
      to_out  3.094966  2.953789  0.954385   0.771629        2.048268  3.312533  3.225710  0.709669    3.244269
      to_q    2.926974  2.833910  0.968205   0.594156        2.596427  3.464528  3.427585  0.532803    3.828697
      to_v    2.361601  2.299946  0.973893   0.714297        1.762788  3.016301  2.971619  0.680641    2.945347
attn2 to_k    3.081153  2.818724  0.914828   0.337256        3.403031  3.478078  3.426483  0.319264    4.930861
      to_out  3.874152  3.794642  0.979477   0.647252        3.221463  3.733575  3.817610  0.537671    4.598009
      to_q    2.881625  2.709911  0.940411   0.416060        3.024797  3.343660  3.274042  0.444349    3.987983
      to_v    5.292515  5.121501  0.967688   0.512613        5.143064  3.865486  3.948975  0.473974    6.803052

By block:
         delta_X   delta_Y  Y_over_X  delta_cos  delta_distance       B_X       B_Y     B_cos  A_distance
block                                                                                                   
0      1.779202  1.758385  0.988300   0.785783        1.157930  1.586678  1.604762  0.681313    1.642351
1      1.612775  1.640211  1.017012   0.693719        1.273247  1.643081  1.705488  0.587553    1.924235
2      1.080863  1.127179  1.042851   0.369352        1.240491  1.485650  1.485227  0.421807    1.796882
3      1.104600  1.233623  1.116805   0.432390        1.250426  1.559848  1.608838  0.450961    1.879816
4      1.188041  1.195386  1.006183   0.308552        1.401428  1.570720  1.587702  0.299332    2.237218
5      1.169716  1.292896  1.105308   0.334070        1.424560  1.516772  1.604189  0.348661    2.163463
6      0.996267  1.187853  1.192303   0.298136        1.303037  1.460996  1.543439  0.324306    2.031577
7      1.092177  1.199981  1.098706   0.349603        1.310127  1.533333  1.535414  0.377773    1.981332
8      1.347342  1.403866  1.041952   0.339054        1.582257  1.604046  1.629090  0.343447    2.464558
9      1.241291  1.234585  0.994598   0.263379        1.502584  1.593629  1.624529  0.301729    2.309051
10     1.415613  1.752421  1.237924   0.352718        1.823439  1.640925  1.728107  0.397967    2.493010
11     1.612288  1.738247  1.078124   0.293091        1.994534  1.693157  1.726832  0.341646    2.760327
12     1.351830  1.400668  1.036127   0.358855        1.558960  1.679914  1.762376  0.419237    2.408462
13     1.732223  1.586605  0.915935   0.297804        1.970019  1.744152  1.756018  0.340797    3.152505
14     2.306334  2.006863  0.870153   0.517583        2.134342  1.932881  1.979220  0.521688    2.780205
15     1.923258  2.069558  1.076069   0.475238        2.049101  1.965377  2.013749  0.483564    2.870881
16     1.929632  1.573013  0.815188   0.303639        2.086758  1.884599  1.883331  0.406794    2.935668
17     1.334379  1.320066  0.989274   0.412240        1.439044  1.766274  1.801979  0.441255    2.225722
18     1.432451  1.422289  0.992906   0.502964        1.423160  1.702556  1.701709  0.525731    2.066161
19     1.145462  1.077207  0.940413   0.512386        1.099087  1.554917  1.536712  0.512877    1.682036
20     2.325507  2.115981  0.909901   0.769844        1.519531  1.914607  1.876118  0.660289    1.999569
21     1.973508  1.708458  0.865696   0.569963        1.723405  1.886034  1.838675  0.529292    2.613223
22     1.333168  1.616279  1.212360   0.453411        1.560672  1.726747  1.871397  0.503461    2.142770
23     1.293048  1.145043  0.885538   0.525308        1.194806  1.734338  1.615847  0.516239    1.985568
24     1.911217  1.457919  0.762822   0.645895        1.476088  1.973668  1.768258  0.648552    2.096863
25     1.551613  1.559731  1.005232   0.668887        1.265984  1.808653  1.833855  0.672555    1.718919
26     2.734595  2.637272  0.964410   0.748503        1.907091  2.201805  2.168929  0.673291    2.277589
27     2.312179  1.941675  0.839760   0.742985        1.563654  2.141533  1.971910  0.730489    1.977795
28     2.921772  2.811437  0.962237   0.658784        2.370217  2.465561  2.361906  0.627867    2.831790
29     2.775618  2.504762  0.902416   0.811343        1.642115  2.219795  2.151839  0.815501    1.700000

Norm-profile Pearson correlations:
ax ay 0.930444178496455
bx by 0.9163886783934889
dx dy 0.9303032891809639

Per-module Y/X norm ratio percentiles:
ax ay [0.906  0.972  0.9868 0.9945 1.0031 1.0105 1.0919]
bx by [0.7421 0.9135 0.9621 1.0024 1.0464 1.0947 1.2463]
dx dy [0.5223 0.8319 0.9225 0.9848 1.0704 1.1826 1.6183]

Most/least aligned effective updates:
                                name       dx       dy       cd       ca        cb
     transformer.blocks.4.attn2.to_k 0.427261 0.395912 0.020088 0.926491 -0.029521
     transformer.blocks.9.attn2.to_k 0.521555 0.395488 0.050002 0.915394  0.033379
     transformer.blocks.6.attn2.to_k 0.372422 0.510960 0.054860 0.904951  0.047478
     transformer.blocks.2.attn2.to_k 0.439678 0.466479 0.057885 0.926226  0.099463
    transformer.blocks.13.attn2.to_k 0.709253 0.638127 0.109833 0.850806  0.097276
     transformer.blocks.5.attn2.to_k 0.274757 0.403857 0.119755 0.947058  0.135067
    transformer.blocks.22.attn2.to_k 0.462151 0.555115 0.124378 0.910618  0.134136
    transformer.blocks.16.attn2.to_k 0.937199 0.603555 0.133597 0.857824  0.174347
    transformer.blocks.12.attn2.to_k 0.487351 0.495275 0.138726 0.911025  0.219885
     transformer.blocks.5.attn2.to_q 0.279513 0.447655 0.140187 0.949509  0.191463
     transformer.blocks.9.attn2.to_q 0.373055 0.459491 0.149524 0.954570  0.195927
     transformer.blocks.7.attn2.to_k 0.313591 0.291012 0.152055 0.967224  0.163587
transformer.blocks.26.attn1.to_out.0 0.623327 0.604589 0.859227 0.979471  0.891108
    transformer.blocks.29.attn1.to_k 1.153717 1.017871 0.866165 0.977214  0.856115
    transformer.blocks.26.attn1.to_v 0.542099 0.542163 0.869696 0.983888  0.880560
    transformer.blocks.27.attn1.to_v 0.478435 0.459563 0.873279 0.985534  0.889338
 transformer.blocks.1.attn1.to_out.0 0.870117 0.715702 0.880263 0.982959  0.881933
    transformer.blocks.29.attn1.to_q 1.291436 1.212695 0.883119 0.974975  0.919522
     transformer.blocks.1.attn1.to_v 0.909093 0.838885 0.885768 0.952530  0.767035
 transformer.blocks.0.attn1.to_out.0 1.407096 1.352869 0.897002 0.971922  0.948763
    transformer.blocks.28.attn1.to_v 0.595066 0.556445 0.897157 0.985026  0.918463
    transformer.blocks.29.attn1.to_v 0.633210 0.642587 0.904514 0.987318  0.909704
transformer.blocks.28.attn1.to_out.0 0.904763 0.866724 0.924529 0.984732  0.935508
transformer.blocks.29.attn1.to_out.0 0.900012 0.866797 0.933249 0.987649  0.955502

Energy share by group (%):
attn1 to_k 7.77881274123908 8.369594200303082
attn1 to_out 10.449107154595985 10.254320476542658
attn1 to_q 9.345557421296062 9.438868061555326
attn1 to_v 6.08387858689128 6.217033109174754
attn2 to_k 10.356048761688868 9.337981698263317
attn2 to_out 16.372720039036032 16.923474239708224
attn2 to_q 9.058210900325895 8.630937080653396
attn2 to_v 30.55566439492681 30.827791133799256

A moments: known initial variance 0.00021701388888888888
var X,Y; covariance: 0.00025567017481329605 0.0002519812563117161 0.00024066560656781728
MSE X-Y: 2.632021952213441e-05 independent initializations expected: 0.00043402777777777775
sign agreement: 0.9288333468967014
Fourth cumulants relative to initial uniform cumulant:
X 0.9885155325485008
Y 0.9984088271209298
XXYY 0.9972804411988101
XXXY 1.0023243969128213
XYYY 1.006344977035473

```
````

## Astra, reply 3

Longer: same
Factor: 1
Same run: no
Same videos: no

Evidence: These are **best guesses, not uniquely recoverable training metadata**.

- **Steps/factor:** The concatenated B norms are almost identical: **9.80068 for X versus 9.79245 for Y**. The median per-projection Y/X B-norm ratio is **1.0024**. Effective updates, ΔW = BA, have total Frobenius norms **9.57450 versus 9.22414**—only a **3.8%** difference. This suggests comparable training budgets, assuming comparable optimization settings. Norms are not step counters.
- **Same run:** The effective-update cosine is **0.56147**, with distance **‖ΔX−ΔY‖ = 8.80802**, despite similar magnitudes. This favors separate training trajectories over nearby checkpoints. They very likely share an initialization: A-coordinate mean-squared difference is **0.00002632**, versus **0.00043403** expected between independent initializations. Their mixed fourth cumulant is **0.9973 times** the known uniform initialization cumulant, strong evidence for shared initial randomness—not necessarily shared training.
- **Same videos:** The “no” is the weakest inference. Cross-attention key updates align much less (**cosine 0.3373**) than self-attention value/output updates (**0.7143 / 0.7716**). This suggests differing conditioning-related learning, potentially different videos or captions. However, different stochastic training on identical videos could also produce differences; weights alone cannot establish dataset identity.

Differences:
- Both have substantial nonzero updates; neither is untouched initialization.
- Both concentrate approximately **69% of squared update norm in cross-attention**, including **30.6% for X / 30.8% for Y** in cross-attention values.
- X’s cross-attention key update norm is **3.0812**, versus Y’s **2.8187**, approximately **9.3% larger**. Their directions also differ substantially: block 4’s cross-attention key-update cosine is just **0.0201**.
- Self-attention outputs are more similar, reaching cosine **0.9332** in block 29. Overall, they share more of their video-to-video attention changes than their text-to-video matching changes.
- These are structural differences, not identifiable subjects, styles, or motions. Without the base model and behavioral tests, those semantic claims would be speculative.

Confidence: 55%

