> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r01`

Experiment 7: crossed control. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T21:31:28Z to 2026-11-19T21:33:59Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r01/` in the dataset release (see `ARTIFACTS.md`).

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
print("Tensor counts:", sum(k.startswith("x/") for k in W), sum(k.startswith("y/") for k in W))
print("Shapes:", sorted(set(W["x/"+k].shape for k in keys)))
rows = []
for k in keys:
    if ".lora_A." not in k:
        continue
    kb = k.replace(".lora_A.", ".lora_B.")
    ax, ay = W["x/"+k].astype(np.float64), W["y/"+k].astype(np.float64)
    bx, by = W["x/"+kb].astype(np.float64), W["y/"+kb].astype(np.float64)
    nx = np.sqrt(max(0, np.sum((bx.T@bx)*(ax@ax.T))))
    ny = np.sqrt(max(0, np.sum((by.T@by)*(ay@ay.T))))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    def cos(a,b):
        den = np.linalg.norm(a)*np.linalg.norm(b)
        return np.sum(a*b)/den if den else np.nan
    parts = k.split(".")
    rows.append(dict(block=int(parts[2]), attn=parts[3], proj=parts[4],
        A_x=np.linalg.norm(ax), A_y=np.linalg.norm(ay),
        B_x=np.linalg.norm(bx), B_y=np.linalg.norm(by),
        A_cos=cos(ax,ay), B_cos=cos(bx,by), D_cos=dot/(nx*ny) if nx*ny else np.nan,
        D_x=nx,D_y=ny,D_dot=dot,
        A_diff=np.linalg.norm(ax-ay),B_diff=np.linalg.norm(bx-by),
        A_equal=np.mean(ax==ay), B_equal=np.mean(bx==by),
        A_x_out=np.mean(np.abs(ax)>1/np.sqrt(1536)),
        A_y_out=np.mean(np.abs(ay)>1/np.sqrt(1536)),
        B_x_zero=np.mean(bx==0),B_y_zero=np.mean(by==0)))
df = pd.DataFrame(rows)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 220)
print("\nSummary:\n",df.drop(columns=["block","attn","proj"]).describe().to_string())
print("\nMeans by module:\n", df.groupby(["attn","proj"]).mean().to_string())
dx2 = np.sum(df.D_x**2); dy2 = np.sum(df.D_y**2); dot = np.sum(df.D_dot)
print("\nGlobal update norms X,Y:",np.sqrt(dx2),np.sqrt(dy2),
      "ratio Y/X:",np.sqrt(dy2/dx2) if dx2 else None,
      "cosine:",dot/np.sqrt(dx2*dy2) if dx2*dy2 else None)
print("\nPer-block update energy:\n",df.groupby("block")[["D_x","D_y"]].agg(lambda z: np.sqrt(np.sum(z*z))).to_string())
import os
os.makedirs("/work/scratch",exist_ok=True)
df.to_pickle("/work/scratch/summary.pkl")
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: 480 480
Shapes: [(16, 1536), (1536, 16)]

Summary:
               A_x         A_y         B_x         B_y       A_cos       B_cos       D_cos         D_x         D_y       D_dot      A_diff      B_diff       A_equal  B_equal     A_x_out     A_y_out  B_x_zero  B_y_zero
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02    240.0  240.000000  240.000000     240.0     240.0
mean     2.517352    2.474121    0.661375    0.588776    0.949948    0.499920    0.490597    0.600073    0.500227    0.206727    0.763746    0.609303  1.695421e-07      0.0    0.093959    0.082632       0.0       0.0
std      0.152382    0.123493    0.117705    0.101421    0.035335    0.197654    0.200016    0.303015    0.235001    0.353864    0.277794    0.148534  2.626535e-06      0.0    0.035494    0.031937       0.0       0.0
min      2.355254    2.346108    0.464502    0.434581    0.740395   -0.034051    0.023859    0.302359    0.266031    0.004294    0.365601    0.245027  0.000000e+00      0.0    0.044963    0.037638       0.0       0.0
25%      2.428240    2.403525    0.586184    0.521791    0.943446    0.355300    0.333883    0.420868    0.359832    0.064182    0.592736    0.511562  0.000000e+00      0.0    0.070669    0.063059       0.0       0.0
50%      2.463154    2.433041    0.633204    0.564726    0.958413    0.497909    0.489621    0.493274    0.410812    0.096592    0.701186    0.625649  0.000000e+00      0.0    0.082784    0.071737       0.0       0.0
75%      2.541663    2.497379    0.714364    0.619909    0.970996    0.617556    0.625326    0.651139    0.549685    0.178365    0.850049    0.702916  0.000000e+00      0.0    0.104187    0.093679       0.0       0.0
max      3.314694    3.310407    1.149393    1.014486    0.988512    0.955560    0.929078    2.385522    1.681773    3.026482    2.080881    1.015193  4.069010e-05      0.0    0.258545    0.268107       0.0       0.0

Means by module:
               block       A_x       A_y       B_x       B_y     A_cos     B_cos     D_cos       D_x       D_y     D_dot    A_diff    B_diff   A_equal  B_equal   A_x_out   A_y_out  B_x_zero  B_y_zero
attn  proj                                                                                                                                                                                            
attn1 to_k     14.5  2.475219  2.436466  0.669706  0.587382  0.961381  0.497043  0.480807  0.501150  0.418220  0.137028  0.677608  0.620395  0.000000      0.0  0.083564  0.072007       0.0       0.0
      to_out   14.5  2.519837  2.480285  0.620415  0.567469  0.971350  0.681791  0.663781  0.546561  0.471359  0.232735  0.592036  0.449601  0.000000      0.0  0.095028  0.085202       0.0       0.0
      to_q     14.5  2.498234  2.462154  0.660770  0.592113  0.960139  0.513736  0.495266  0.531387  0.456453  0.162831  0.696295  0.608415  0.000000      0.0  0.089924  0.078971       0.0       0.0
      to_v     14.5  2.452567  2.428582  0.567819  0.522269  0.975683  0.664397  0.651832  0.434841  0.388300  0.128862  0.530828  0.433309  0.000000      0.0  0.076816  0.069168       0.0       0.0
attn2 to_k     14.5  2.463812  2.444653  0.660441  0.593008  0.934053  0.295402  0.305282  0.556754  0.489617  0.097626  0.873595  0.734914  0.000001      0.0  0.085634  0.080032       0.0       0.0
      to_out   14.5  2.569933  2.504308  0.726582  0.629450  0.945616  0.489569  0.502601  0.712376  0.556867  0.317086  0.824726  0.661562  0.000000      0.0  0.094039  0.078569       0.0       0.0
      to_q     14.5  2.445351  2.420007  0.640276  0.561632  0.954753  0.430090  0.379135  0.538134  0.454777  0.109587  0.723654  0.633969  0.000000      0.0  0.078159  0.070367       0.0       0.0
      to_v     14.5  2.713869  2.616511  0.744987  0.656881  0.896608  0.427335  0.446073  0.979381  0.766224  0.468063  1.191226  0.732260  0.000000      0.0  0.148505  0.126743       0.0       0.0

Global update norms X,Y: 10.40987751563069 8.55882104591098 ratio Y/X: 0.8221826849604809 cosine: 0.556864160019008

Per-block update energy:
             D_x       D_y
block                    
0      2.027162  1.574041
1      1.852990  1.435400
2      1.199308  1.054722
3      1.342672  1.026116
4      1.288633  1.138128
5      1.404925  1.105147
6      1.228463  0.951496
7      1.293779  1.023783
8      1.541181  1.268562
9      1.308200  1.158426
10     1.843313  1.330799
11     1.836165  1.495781
12     1.511010  1.268736
13     1.701516  1.631412
14     2.128912  2.155825
15     2.266870  1.770251
16     1.697156  1.777173
17     1.430447  1.194994
18     1.568505  1.268255
19     1.179148  1.056367
20     2.433672  2.045917
21     1.996934  1.674128
22     1.881616  1.202877
23     1.339967  1.144676
24     1.879800  1.440377
25     1.812443  1.375589
26     3.153386  2.334160
27     2.247162  1.993763
28     3.372544  2.542569
29     2.801618  2.481203

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
df=pd.read_pickle("/work/scratch/summary.pkl")
rows=[]
As=[]; Bs=[]
for k in sorted(W):
    if not k.startswith("x/") or ".lora_A." not in k: continue
    a=W[k].astype(float).ravel(); b=W["y/"+k[2:]].astype(float).ravel()
    ka=k.replace(".lora_A.",".lora_B.")
    u=W[ka].astype(float).ravel(); v=W["y/"+ka[2:]].astype(float).ravel()
    p=k.split(".")
    n=len(a); v0=1/(3*1536)
    ax2=np.mean(a*a); ay2=np.mean(b*b); cross=np.mean(a*b)
    # Fourth-order cumulants: independent Gaussian perturbations do not contribute.
    ac=a-a.mean(); bc=b-b.mean()
    vx=np.mean(ac*ac); vy=np.mean(bc*bc); c=np.mean(ac*bc)
    k40=np.mean(ac**4)-3*vx*vx
    k04=np.mean(bc**4)-3*vy*vy
    k31=np.mean(ac**3*bc)-3*vx*c
    k13=np.mean(ac*bc**3)-3*vy*c
    k22=np.mean(ac*ac*bc*bc)-vx*vy-2*c*c
    rows.append(dict(block=int(p[2]),attn=p[3],proj=p[4],
        excess_x=n*(ax2-v0),excess_y=n*(ay2-v0),excess_cross=n*(cross-v0),
        delta_to_y=np.dot(a-b,b),
        k40=k40,k04=k04,k31=k31,k13=k13,k22=k22))
    As.append((a,b)); Bs.append((u,v))
r=pd.DataFrame(rows)
print("A displacement proxies (subtract expected initialization norm squared 5.3333):")
print(r.groupby(["attn","proj"])[["excess_x","excess_y","excess_cross","delta_to_y"]].mean().to_string())
print("Totals:",r[["excess_x","excess_y","excess_cross","delta_to_y"]].sum().to_dict())
a=np.concatenate([p[0] for p in As]); b=np.concatenate([p[1] for p in As])
u=np.concatenate([p[0] for p in Bs]); v=np.concatenate([p[1] for p in Bs])
for name,z,t in [("A",a,b),("B",u,v)]:
    print(name, "norms",np.linalg.norm(z),np.linalg.norm(t),"cross",np.dot(z,t),
          "cos",np.dot(z,t)/np.linalg.norm(z)/np.linalg.norm(t),
          "Y->X slope",np.dot(z,t)/np.dot(t,t),
          "increment dot Y",np.dot(z-t,t),
          "sign agreement",np.mean(np.sign(z)==np.sign(t)))
    print(name,"X quantiles",np.quantile(z,[0,.001,.01,.1,.25,.5,.75,.9,.99,.999,1]))
    print(name,"Y quantiles",np.quantile(t,[0,.001,.01,.1,.25,.5,.75,.9,.99,.999,1]))
k0=-2/(15*1536**2)
print("Fourth cumulants / expected initial uniform cumulant:", (r[["k40","k04","k31","k13","k22"]].mean()/k0).to_dict())
print("X/Y B norm ratios:",(df.B_x/df.B_y).describe().to_dict())
print("X/Y update norm ratios:",(df.D_x/df.D_y).describe().to_dict())
print("Count X larger: A,B,update",sum(df.A_x>df.A_y),sum(df.B_x>df.B_y),sum(df.D_x>df.D_y))
print("Most different update directions:\n",df.sort_values("D_cos")[["block","attn","proj","D_x","D_y","D_cos","B_cos"]].head(18).to_string(index=False))
print("Most similar update directions:\n",df.sort_values("D_cos",ascending=False)[["block","attn","proj","D_x","D_y","D_cos","B_cos"]].head(12).to_string(index=False))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A displacement proxies (subtract expected initialization norm squared 5.3333):
              excess_x  excess_y  excess_cross  delta_to_y
attn  proj                                                
attn1 to_k    0.804019  0.609169      0.471170   -0.137999
      to_out  1.028222  0.824822      0.744923   -0.079900
      to_q    0.922935  0.740898      0.583666   -0.157232
      to_v    0.684813  0.566865      0.479442   -0.087422
attn2 to_k    0.740652  0.647166      0.289680   -0.357486
      to_out  1.300828  0.959625      0.764491   -0.195134
      to_q    0.649016  0.525111      0.318574   -0.206537
      to_v    2.084343  1.551360      1.027352   -0.524008
Totals: {'excess_x': 246.44485575509964, 'excess_y': 192.75046867004295, 'excess_cross': 140.37893762168835, 'delta_to_y': -52.371531048354655}
A norms 39.06974348207529 38.37643116119718 cross 1420.3789376216887 cos 0.9473251756030688 Y->X slope 0.964439643943411 increment dot Y -52.37153104835467 sign agreement 0.9281022813585069
A X quantiles [-0.0953 -0.0408 -0.0317 -0.0214 -0.013  -0.      0.013   0.0214  0.0317  0.0407  0.0849]
A Y quantiles [-0.0818 -0.0382 -0.0305 -0.0212 -0.0129 -0.      0.0129  0.0211  0.0305  0.0381  0.0774]
B norms 10.406304286964216 9.255052408687982 cross 49.787111638525644 cos 0.5169416546129935 Y->X slope 0.5812449156376169 increment dot Y -35.868883449032175 sign agreement 0.6802212185329861
B X quantiles [-0.0593 -0.0165 -0.0105 -0.0052 -0.0027  0.      0.0027  0.0052  0.0105  0.0165  0.0579]
B Y quantiles [-0.0545 -0.0144 -0.0093 -0.0047 -0.0024  0.      0.0024  0.0047  0.0093  0.0143  0.0528]
Fourth cumulants / expected initial uniform cumulant: {'k40': 1.03924692485889, 'k04': 1.0412117848138, 'k31': 1.0365404591945766, 'k13': 1.0371644720934845, 'k22': 1.0298001778025176}
X/Y B norm ratios: {'count': 240.0, 'mean': 1.124731931348338, 'std': 0.07454216993367149, 'min': 0.9276796776981309, '25%': 1.080221142589837, '50%': 1.1183701862240756, '75%': 1.1556531661095342, 'max': 1.4888349432195966}
X/Y update norm ratios: {'count': 240.0, 'mean': 1.2027284244395664, 'std': 0.1881965193367461, 'min': 0.7378335079747635, '25%': 1.0979877607455626, '50%': 1.1818246117946858, '75%': 1.2715538307308836, 'max': 2.151379774320201}
Count X larger: A,B,update 213 232 222
Most different update directions:
  block  attn   proj      D_x      D_y    D_cos     B_cos
     4 attn2   to_k 0.425053 0.423401 0.023859 -0.034051
     9 attn2   to_k 0.405744 0.483746 0.053280  0.038706
     2 attn2   to_k 0.474636 0.459707 0.057277  0.097309
     6 attn2   to_k 0.488569 0.363103 0.057558  0.047853
    13 attn2   to_k 0.661297 0.656296 0.113256  0.097810
    22 attn2   to_k 0.633115 0.425025 0.114650  0.124958
     5 attn2   to_k 0.440339 0.266031 0.125126  0.145376
    16 attn2   to_k 0.649515 0.880300 0.136655  0.177434
     5 attn2   to_q 0.485446 0.269339 0.137554  0.191501
    12 attn2   to_k 0.531837 0.454778 0.146137  0.221093
     9 attn2   to_q 0.483705 0.351374 0.151378  0.203518
     7 attn2   to_k 0.302359 0.295146 0.156798  0.166220
     4 attn2   to_q 0.390779 0.380662 0.173996  0.175349
    11 attn2 to_out 0.604095 0.418897 0.179226  0.210832
     8 attn2   to_k 0.594225 0.470213 0.205127  0.194621
     9 attn2 to_out 0.510444 0.392172 0.210459  0.225421
     6 attn2   to_q 0.460530 0.313099 0.212973  0.240174
    11 attn2   to_k 0.576760 0.680916 0.217063  0.220572
Most similar update directions:
  block  attn   proj      D_x      D_y    D_cos    B_cos
    29 attn1 to_out 0.934001 0.825357 0.929078 0.955560
    28 attn1 to_out 0.942599 0.833237 0.916913 0.933326
    29 attn1   to_v 0.675202 0.601103 0.899803 0.907707
     0 attn1 to_out 1.549258 1.195400 0.895895 0.951412
    28 attn1   to_v 0.580865 0.568248 0.888883 0.916292
     1 attn1   to_v 0.952086 0.807380 0.881931 0.769504
     1 attn1 to_out 0.880116 0.709417 0.879970 0.884498
    27 attn2 to_out 1.056114 0.879537 0.873883 0.900961
    26 attn1   to_v 0.563984 0.526225 0.866284 0.874999
    27 attn1   to_v 0.492629 0.443140 0.866215 0.885366
    29 attn1   to_q 1.285839 1.190015 0.864052 0.896012
    26 attn1 to_out 0.654529 0.577336 0.852795 0.886688

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
from scipy.linalg import svd
from threadpoolctl import threadpool_limits
threadpool_limits(limits=4)
print("Example exact values:", [float(z) for z in W[next(k for k in W if k.startswith("x/"))].ravel()[:10]])
d=pd.read_pickle("/work/scratch/summary.pkl")
for group in ["attn1","attn2"]:
    z=d[d.attn==group]
    ex=np.sum(z.D_x**2); ey=np.sum(z.D_y**2); dot=np.sum(z.D_dot)
    print(group, "update norm X,Y",np.sqrt(ex),np.sqrt(ey),"cos",dot/np.sqrt(ex*ey),
          "share total energy X,Y",ex/np.sum(d.D_x**2),ey/np.sum(d.D_y**2))
for (attn,proj),z in d.groupby(["attn","proj"]):
    ex=np.sum(z.D_x**2); ey=np.sum(z.D_y**2); dot=np.sum(z.D_dot)
    print(attn,proj,"norms",np.sqrt(ex),np.sqrt(ey),"energy ratio",ex/ey,"pooled cosine",dot/np.sqrt(ex*ey))

for attn,projs in [("attn2",["to_k","to_v"]),("attn1",["to_k","to_v"]),("attn2",["to_q","to_out"])]:
    ks=sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k and "."+attn+"." in k and any("."+p+"." in k for p in projs))
    x=np.concatenate([W["x/"+k] for k in ks],axis=0).astype(float)
    y=np.concatenate([W["y/"+k] for k in ks],axis=0).astype(float)
    _,sx,vx=svd(x,full_matrices=False,check_finite=False)
    _,sy,vy=svd(y,full_matrices=False,check_finite=False)
    _,sd,vd=svd(x-y,full_matrices=False,check_finite=False)
    print("\nA subspaces",attn,projs,"stack shape",x.shape)
    print("Top singular values X:",sx[:20])
    print("Top singular values Y:",sy[:20])
    print("Top singular values X-Y:",sd[:20])
    for rank in [1,4,8,16,32,64]:
        overlap=np.linalg.norm(vx[:rank]@vy[:rank].T,"fro")**2/rank
        diffx=np.linalg.norm((x-y)@vx[:rank].T,"fro")**2/np.linalg.norm(x-y,"fro")**2
        diffy=np.linalg.norm((x-y)@vy[:rank].T,"fro")**2/np.linalg.norm(x-y,"fro")**2
        print("rank",rank,"X/Y subspace overlap",overlap,"fraction diff in X/Y subspace",diffx,diffy)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Example exact values: [0.0048534320667386055, 0.0014321731869131327, 0.003489886177703738, -0.024172211065888405, -0.018537500873208046, 0.008411991409957409, 9.537691221339628e-05, 0.01172052975744009, -0.02245040237903595, -0.018944842740893364]
attn1 update norm X,Y 5.9220864730909595 5.080682854487419 cos 0.6595156836133116 share total energy X,Y 0.3236370620573304 0.35238408090435186
attn2 update norm X,Y 8.561217302210386 6.88767590904554 cos 0.5048741092791451 share total energy X,Y 0.6763629379426697 0.6476159190956482
attn1 to_k norms 2.939108702651148 2.4419939304447014 energy ratio 1.4485788402644244 pooled cosine 0.5727584887522456
attn1 to_out norms 3.2799070790594 2.781270350511789 energy ratio 1.3907102905085298 pooled cosine 0.7653803418402089
attn1 to_q norms 3.0925024119657922 2.694357992423264 energy ratio 1.3173752393468667 pooled cosine 0.5862636767815188
attn1 to_v norms 2.472121884836788 2.2034005894486315 energy ratio 1.2587887010570658 pooled cosine 0.7097115114510439
attn2 to_k norms 3.1391420450112206 2.789606364186734 energy ratio 1.2662984791760343 pooled cosine 0.33445109322114014
attn2 to_out norms 4.35322812418472 3.3894243304189557 energy ratio 1.6495708264855309 pooled cosine 0.6447044196965429
attn2 to_q norms 3.0273448163641405 2.5676718524805047 energy ratio 1.3900958276396653 pooled cosine 0.4229406107928981
attn2 to_v norms 5.943468446837215 4.645109226625195 energy ratio 1.6371484515501267 pooled cosine 0.5086156200965135

A subspaces attn2 ['to_k', 'to_v'] stack shape (960, 1536)
Top singular values X: [6.4574 4.1911 3.0553 2.0732 1.6699 1.4208 1.3115 1.2324 1.1703 1.1072 1.0874 1.0647 1.0454 1.0387 1.0362 1.0306 1.0225 1.02   1.018  1.0138]
Top singular values Y: [5.644  3.6415 2.6417 2.3575 1.5013 1.353  1.2252 1.1429 1.1081 1.0614 1.0463 1.0358 1.0305 1.0262 1.0196 1.0172 1.0122 1.01   1.0056 1.0023]
Top singular values X-Y: [4.7851 3.7279 2.8033 2.1957 1.837  1.2743 1.1372 1.061  0.958  0.9318 0.8731 0.8203 0.7398 0.725  0.6654 0.6421 0.6198 0.5824 0.5684 0.5429]
rank 1 X/Y subspace overlap 0.5826875976443093 fraction diff in X/Y subspace 0.2960292893452004 0.2787027726339041
rank 4 X/Y subspace overlap 0.6653065855785159 fraction diff in X/Y subspace 0.5187429336318714 0.5692601744220652
rank 8 X/Y subspace overlap 0.5753916363446762 fraction diff in X/Y subspace 0.558235281843521 0.6082544077339114
rank 16 X/Y subspace overlap 0.4909787667039 fraction diff in X/Y subspace 0.5797742853184169 0.619826655195231
rank 32 X/Y subspace overlap 0.6372199508123282 fraction diff in X/Y subspace 0.5877010814014826 0.6278913838745018
rank 64 X/Y subspace overlap 0.7767503788415868 fraction diff in X/Y subspace 0.6024878928799487 0.6407309115120504

A subspaces attn1 ['to_k', 'to_v'] stack shape (960, 1536)
Top singular values X: [2.071  1.6226 1.5328 1.4112 1.36   1.2829 1.246  1.2246 1.2011 1.197  1.1759 1.1319 1.1235 1.1136 1.1062 1.0985 1.0919 1.0841 1.0767 1.0733]
Top singular values Y: [1.8872 1.4388 1.3948 1.3394 1.2826 1.1941 1.1716 1.153  1.1393 1.1261 1.1149 1.0995 1.0915 1.0877 1.0852 1.0794 1.067  1.0623 1.0599 1.0533]
Top singular values X-Y: [0.7851 0.7538 0.6964 0.6816 0.6298 0.603  0.5921 0.5756 0.565  0.5398 0.5321 0.5172 0.5123 0.4939 0.492  0.4829 0.4804 0.474  0.4651 0.4628]
rank 1 X/Y subspace overlap 0.9354359075254874 fraction diff in X/Y subspace 0.01020498945945279 0.008029050804503855
rank 4 X/Y subspace overlap 0.8068913986109166 fraction diff in X/Y subspace 0.047253494045593314 0.03801078254376311
rank 8 X/Y subspace overlap 0.6813599259799048 fraction diff in X/Y subspace 0.07899056169707708 0.06222139726543854
rank 16 X/Y subspace overlap 0.661363722723545 fraction diff in X/Y subspace 0.10995275631343547 0.08425292627582094
rank 32 X/Y subspace overlap 0.657929665794782 fraction diff in X/Y subspace 0.14008137779374688 0.10671314511687847
rank 64 X/Y subspace overlap 0.748612353333994 fraction diff in X/Y subspace 0.17642069607676736 0.1379252415458354

A subspaces attn2 ['to_q', 'to_out'] stack shape (960, 1536)
Top singular values X: [1.9764 1.7105 1.6745 1.5929 1.5443 1.4623 1.4318 1.4261 1.3903 1.3726 1.3516 1.3087 1.2934 1.2837 1.2327 1.2205 1.2001 1.1977 1.1704 1.167 ]
Top singular values Y: [1.7783 1.602  1.5293 1.4713 1.4211 1.3717 1.3602 1.334  1.2784 1.2593 1.2418 1.2266 1.2068 1.1947 1.1607 1.1531 1.1426 1.1278 1.1216 1.1181]
Top singular values X-Y: [1.1032 1.0909 1.011  0.9949 0.9095 0.8714 0.8349 0.7649 0.7516 0.7455 0.7315 0.7211 0.7113 0.6943 0.693  0.685  0.6601 0.6539 0.6468 0.6366]
rank 1 X/Y subspace overlap 0.8865724239534154 fraction diff in X/Y subspace 0.023127032040118265 0.0204903394074244
rank 4 X/Y subspace overlap 0.7784994436026625 fraction diff in X/Y subspace 0.055286459675747114 0.044641274586467
rank 8 X/Y subspace overlap 0.7477251211528944 fraction diff in X/Y subspace 0.08933260908301252 0.07154941304447882
rank 16 X/Y subspace overlap 0.6190377738040539 fraction diff in X/Y subspace 0.15727686425256904 0.12116508977712159
rank 32 X/Y subspace overlap 0.5703125123629202 fraction diff in X/Y subspace 0.21601266337529668 0.16597069347588433
rank 64 X/Y subspace overlap 0.6253598165605957 fraction diff in X/Y subspace 0.27218565018086815 0.2043557526162677

```
````

## Astra, reply 4

```python
import numpy as np
from scipy.linalg import svd
from threadpoolctl import threadpool_limits
threadpool_limits(limits=4)
bases={}
for adapter in ["x","y"]:
    for split in [0,1]:
        ks=sorted(k for k in W if k.startswith(adapter+"/") and ".attn2." in k
                  and ".lora_A." in k and (".to_k." in k or ".to_v." in k)
                  and int(k.split(".")[2])%2==split)
        z=np.concatenate([W[k] for k in ks],axis=0).astype(float)
        _,s,v=svd(z,full_matrices=False,check_finite=False)
        bases[adapter,split]=v
        print(adapter,"block parity",split,"top singular values",s[:8])
for rank in [1,2,3,4,6,8]:
    def overlap(a,b):
        return np.linalg.norm(a[:rank]@b[:rank].T,"fro")**2/rank
    within_x=overlap(bases["x",0],bases["x",1])
    within_y=overlap(bases["y",0],bases["y",1])
    cross=np.mean([overlap(bases["x",i],bases["y",1-i]) for i in [0,1]])
    print("rank",rank,"independent-block subspace overlap: within X",within_x,"within Y",within_y,"between X/Y",cross)
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
x block parity 0 top singular values [5.0131 3.2053 2.2125 1.4509 1.1983 1.1277 1.0601 0.9769]
x block parity 1 top singular values [4.1328 2.8167 2.2831 1.4639 1.3104 1.0836 1.0553 0.9958]
y block parity 0 top singular values [4.2916 2.7935 2.0702 1.7439 1.1843 1.0672 1.0083 0.955 ]
y block parity 1 top singular values [3.7631 2.4496 2.0786 1.2241 1.0567 1.0268 0.9689 0.9603]
rank 1 independent-block subspace overlap: within X 0.9462240551149248 within Y 0.9041555526223173 between X/Y 0.5528974344709298
rank 2 independent-block subspace overlap: within X 0.8917536580189368 within Y 0.8592435060019956 between X/Y 0.6062575919102307
rank 3 independent-block subspace overlap: within X 0.8074064899435728 within Y 0.609268338860526 between X/Y 0.5244376827695989
rank 4 independent-block subspace overlap: within X 0.7927348062129632 within Y 0.7252446212673209 between X/Y 0.5494916765091296
rank 6 independent-block subspace overlap: within X 0.6271212700381436 within Y 0.6329693712701583 between X/Y 0.47129598194137795
rank 8 independent-block subspace overlap: within X 0.534418345688877 within Y 0.5070379015687767 between X/Y 0.37724964773667247

```
````

## Astra, reply 5

Longer: X  
Factor: approximately 1.3  
Same run: no  
Same videos: no  

Evidence:
- **Longer/factor:** Total squared B norm is **108.291 for X versus 85.656 for Y**, a **1.264×** ratio. Subtracting the expected initialization energy from total squared A norm gives **246.445 versus 192.750**, a **1.279×** ratio. X has larger B norms in **232/240** projections. These support approximately **1.3×** only under comparable training settings and roughly linear growth of displacement energy—not a reliable step counter.
- **Same run:** The effective updates \(BA\) have global cosine similarity **0.557**; B tensors have cosine **0.517**. This substantial directional divergence favors separate runs over nearby checkpoints. A tensors are highly aligned (**0.947**), suggesting shared initialization, which does **not** establish checkpoint ancestry.
- **Same videos:** Differences are strongest in text-conditioning directions. Cross-attention key updates have pooled cosine **0.334**, versus **0.765** for self-attention output updates. For stacked cross-attention key/value A tensors, the leading input direction has squared overlap **0.946 within X** and **0.904 within Y** across disjoint block sets, but only **0.553 between adapters**. This favors different conditioning/training material, although different captions or sampling of the same videos could also explain it.

Differences:
- Effective update norms are **10.410 for X versus 8.559 for Y**: X’s changes are about **22% larger**, not merely a rescaling.
- Cross-attention accounts for **67.6% of X’s update energy versus 64.8% of Y’s**.
- Cross-attention value and output update energies are respectively **1.64×** and **1.65×** larger in X.
- Both particularly change cross-attention values; their closest agreement is in self-attention value/output updates. The weights alone cannot identify particular subjects, styles, or motions.

**These are best guesses: training steps, checkpoint ancestry, and video identity are not uniquely recoverable from endpoint weights.**

Confidence: 50%

