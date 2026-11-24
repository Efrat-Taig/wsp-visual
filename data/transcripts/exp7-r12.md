> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r12`

Experiment 7: crossed control. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T08:14:11Z to 2026-11-24T08:17:59Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r12/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, pandas as pd
from collections import defaultdict

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", {p: sum(k.startswith(p+"/") for k in W) for p in ("x","y")})
print("Shapes:", sorted(set(W["x/"+k].shape for k in keys)))
rows=[]
for k in keys:
    if ".lora_A." not in k: continue
    kb=k.replace(".lora_A.",".lora_B.")
    ax=W["x/"+k].astype(np.float64); ay=W["y/"+k].astype(np.float64)
    bx=W["x/"+kb].astype(np.float64); by=W["y/"+kb].astype(np.float64)
    parts=k.split("."); block=int(parts[2]); group=parts[3]+"."+parts[4]
    r={"block":block,"group":group,"key":k}
    for p,a,b in [("x",ax,bx),("y",ay,by)]:
        aa=a@a.T; bb=b.T@b
        dn2=np.sum(aa*bb)
        sv=np.linalg.svd(a,compute_uv=False)
        bv=np.linalg.svd(b,compute_uv=False)
        r.update({p+"_A2":np.sum(a*a),p+"_B2":np.sum(b*b),p+"_D2":dn2,
                  p+"_Amax":np.max(np.abs(a)),p+"_Bmax":np.max(np.abs(b)),
                  p+"_Aoutside":np.mean(np.abs(a)>1/np.sqrt(1536)),
                  p+"_Bzero":np.mean(b==0),
                  p+"_Acond":sv[0]/max(sv[-1],1e-300),
                  p+"_Bcond":bv[0]/max(bv[-1],1e-300)})
    r["Acos"]=np.sum(ax*ay)/np.sqrt(r["x_A2"]*r["y_A2"])
    r["Bcos"]=np.sum(bx*by)/max(np.sqrt(r["x_B2"]*r["y_B2"]),1e-300)
    r["Dcos"]=np.sum((bx.T@by)*(ax@ay.T))/max(np.sqrt(r["x_D2"]*r["y_D2"]),1e-300)
    r["Adiff2"]=np.sum((ax-ay)**2)
    r["Bdiff2"]=np.sum((bx-by)**2)
    r["Aequal"]=np.mean(ax==ay); r["Bequal"]=np.mean(bx==by)
    rows.append(r)
df=pd.DataFrame(rows)
df.to_pickle("/work/scratch/summary.pkl")
pd.set_option("display.max_columns",40)
pd.set_option("display.width",220)
print("\nGlobal:")
for p in ("x","y"):
    print(p,{z:float(df[p+"_"+z].sum()) for z in ("A2","B2","D2")})
    print(p,df[[p+"_"+z for z in ("Amax","Bmax","Aoutside","Bzero","Acond","Bcond")]].describe().round(6).to_string())
print("\nCross-adapter statistics:")
print(df[["Acos","Bcos","Dcos","Adiff2","Bdiff2","Aequal","Bequal"]].describe().round(7).to_string())
print("\nGroup sums/means:")
print(df.groupby("group").agg({**{p+"_"+z:"sum" for p in ("x","y") for z in ("A2","B2","D2")},
                              **{z:"mean" for z in ("Acos","Bcos","Dcos")}}).round(6).to_string())
print("\nBlock sums:")
print(df.groupby("block")[[p+"_"+z for p in ("x","y") for z in ("A2","B2","D2")]].sum().round(5).to_string())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: {'x': 480, 'y': 480}
Shapes: [(16, 1536), (1536, 16)]

Global:
x {'A2': 1508.0041922729079, 'B2': 96.0533793130793, 'D2': 91.67110660701974}
x            x_Amax      x_Bmax  x_Aoutside  x_Bzero     x_Acond     x_Bcond
count  240.000000  240.000000  240.000000    240.0  240.000000  240.000000
mean     0.043765    0.020373    0.089902      0.0    1.764080   22.852388
std      0.008299    0.006485    0.035359      0.0    0.538798   18.564316
min      0.031857    0.011272    0.038900      0.0    1.225769    3.459500
25%      0.038769    0.015798    0.068095      0.0    1.420395    9.846402
50%      0.041617    0.018806    0.078776      0.0    1.547148   17.322221
75%      0.046345    0.023051    0.101715      0.0    1.912434   30.989117
max      0.088556    0.056722    0.282471      0.0    4.650393  114.596455
y {'A2': 1486.2460034008966, 'B2': 95.89198064483949, 'D2': 85.08484091022476}
y            y_Amax      y_Bmax  y_Aoutside  y_Bzero     y_Acond     y_Bcond
count  240.000000  240.000000  240.000000    240.0  240.000000  240.000000
mean     0.043038    0.020214    0.085824      0.0    1.726183   24.413328
std      0.007979    0.006452    0.032077      0.0    0.488483   22.227642
min      0.032938    0.011159    0.042358      0.0    1.234077    3.825083
25%      0.038055    0.015601    0.066132      0.0    1.420775   10.624060
50%      0.040884    0.018549    0.076314      0.0    1.547173   17.948731
75%      0.046352    0.023812    0.096273      0.0    1.862367   31.264988
max      0.088846    0.056984    0.246501      0.0    3.975731  155.935305

Cross-adapter statistics:
             Acos        Bcos        Dcos      Adiff2      Bdiff2        Aequal  Bequal
count  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02   240.0
mean     0.950742    0.502240    0.493057    0.646846    0.384075  3.000000e-07     0.0
std      0.035171    0.199807    0.202765    0.578290    0.174310  3.700000e-06     0.0
min      0.744546   -0.029521    0.020088    0.131186    0.056366  0.000000e+00     0.0
25%      0.944442    0.350949    0.330990    0.345590    0.257608  0.000000e+00     0.0
50%      0.959376    0.510139    0.498239    0.486173    0.386815  0.000000e+00     0.0
75%      0.972058    0.621619    0.631623    0.696002    0.485611  0.000000e+00     0.0
max      0.988780    0.955502    0.933249    4.241522    0.977703  4.070000e-05     0.0

Group sums/means:
                    x_A2       x_B2       x_D2        y_A2       y_B2       y_D2      Acos      Bcos      Dcos
group                                                                                                         
attn1.to_k    180.795752  11.820828   7.130924  181.061952  12.279233   7.121256  0.962152  0.499468  0.484102
attn1.to_out  189.663980  10.972877   9.578812  185.580365  10.405202   8.724872  0.972124  0.684997  0.669054
attn1.to_q    185.712259  12.002953   8.567176  183.676807  11.748342   8.031046  0.960657  0.517177  0.499267
attn1.to_v    179.806207   9.098071   5.577159  177.507940   8.830518   5.289753  0.975939  0.668046  0.656958
attn2.to_k    182.501558  12.097028   9.493505  179.030046  11.740784   7.945207  0.933928  0.298445  0.306567
attn2.to_out  195.427616  13.939581  15.009054  191.083431  14.574147  14.399311  0.947393  0.492963  0.506014
attn2.to_q    178.323783  11.180061   8.303762  176.676952  10.719348   7.343619  0.955355  0.428877  0.375961
attn2.to_v    215.773038  14.941981  28.010716  211.628510  15.594407  26.229777  0.898387  0.427943  0.446529

Block sums:
           x_A2     x_B2     x_D2      y_A2     y_B2     y_D2
block                                                        
0      48.91369  2.51755  3.16556  49.00923  2.57526  3.09192
1      49.15398  2.69972  2.60104  49.39380  2.90869  2.69029
2      46.24306  2.20716  1.16827  46.44377  2.20590  1.27053
3      46.90727  2.43313  1.22014  47.14636  2.58836  1.52183
4      47.34282  2.46716  1.41144  46.86748  2.52080  1.42895
5      47.15787  2.30060  1.36823  47.52610  2.57342  1.67158
6      46.00146  2.13451  0.99255  47.00879  2.38220  1.41099
7      46.45236  2.35111  1.19285  46.72917  2.35750  1.43996
8      48.75911  2.57296  1.81533  48.26730  2.65394  1.97084
9      47.69246  2.53965  1.54080  47.47994  2.63910  1.52420
10     49.35434  2.69264  2.00396  51.16476  2.98635  3.07098
11     50.44108  2.86678  2.59947  51.08716  2.98195  3.02150
12     49.75230  2.82211  1.82745  49.21282  3.10597  1.96187
13     51.79497  3.04207  3.00060  50.75850  3.08360  2.51731
14     57.13351  3.73603  5.31918  55.56744  3.91731  4.02750
15     54.03206  3.86271  3.69892  53.55205  4.05519  4.28307
16     52.42902  3.55172  3.72348  50.15388  3.54694  2.47437
17     48.79454  3.11972  1.78057  48.01701  3.24713  1.74258
18     48.89388  2.89870  2.05192  48.23369  2.89581  2.02291
19     46.87012  2.41777  1.31208  46.12428  2.36148  1.16037
20     51.94479  3.66572  5.40798  50.56559  3.51982  4.47738
21     52.76124  3.55712  3.89474  50.18329  3.38073  2.91883
22     48.51238  2.98166  1.77734  49.26885  3.50213  2.61236
23     47.75870  3.00793  1.67197  46.80264  2.61096  1.31112
24     51.61869  3.89536  3.65275  48.59495  3.12674  2.12553
25     49.09437  3.27123  2.40750  48.36972  3.36302  2.43276
26     53.82948  4.84795  7.47801  51.92881  4.70425  6.95520
27     54.84442  4.58616  5.34617  51.94297  3.88843  3.77010
28     57.95031  6.07899  8.53675  55.28324  5.57860  7.90418
29     55.56990  4.92749  7.70405  53.56243  4.63041  6.27383

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.linalg import svdvals
df=pd.read_pickle("/work/scratch/summary.pkl")
rows=[]
for _,r in df.iterrows():
    k=r["key"]; kb=k.replace(".lora_A.",".lora_B.")
    out={"block":r.block,"group":r.group}
    for p in ("x","y"):
        a=W[p+"/"+k].astype(np.float64); b=W[p+"/"+kb].astype(np.float64)
        sa=svdvals(a); sb=svdvals(b)
        qa,ra=np.linalg.qr(a.T,mode="reduced"); qb,rb=np.linalg.qr(b,mode="reduced")
        sd=svdvals(rb@ra.T)
        for name,s in [("A",sa),("B",sb),("D",sd)]:
            out[p+"_"+name+"_top"]=s[0]
            out[p+"_"+name+"_tail4"]=np.mean(s[-4:]**2)
            out[p+"_"+name+"_stable_rank"]=np.sum(s*s)/s[0]**2
            prob=s*s/np.sum(s*s)
            out[p+"_"+name+"_entropy_rank"]=np.exp(-np.sum(prob*np.log(prob)))
        for name,t in [("A",a),("B",b)]:
            z=t.ravel()-t.mean(); m2=np.mean(z*z); m4=np.mean(z**4)
            out[p+"_"+name+"_kurtosis"]=m4/m2**2-3
        out[p+"_A_uniform_width"]=max(-7.5*(np.mean((a-a.mean())**4)-3*np.var(a)**2),0)**0.25
    rows.append(out)
sp=pd.DataFrame(rows); sp.to_pickle("/work/scratch/spectra.pkl")
print("Mean and median spectral/distribution statistics:")
for name in [c[2:] for c in sp if c.startswith("x_")]:
    print(name, "X mean/median",sp["x_"+name].mean(),sp["x_"+name].median(),
          "Y mean/median",sp["y_"+name].mean(),sp["y_"+name].median(),
          "median paired X/Y",np.median(sp["x_"+name]/sp["y_"+name]))
print("\nB tail energy by group:")
print(sp.groupby("group")[["x_B_tail4","y_B_tail4","x_D_tail4","y_D_tail4"]].mean().to_string())
print("\nRatios, X/Y, by block (summed B tail4 and D tail4):")
s=sp.groupby("block")[["x_B_tail4","y_B_tail4","x_D_tail4","y_D_tail4"]].sum()
print(pd.DataFrame({"Btail":s.x_B_tail4/s.y_B_tail4,"Dtail":s.x_D_tail4/s.y_D_tail4}).round(4).to_string())
print("\nGlobal norms and cross inner products:")
for name in ("A","B","D"):
    xx=df["x_"+name+"2"].sum(); yy=df["y_"+name+"2"].sum()
    if name in ("A","B"): xy=(xx+yy-df[name+"diff2"].sum())/2
    else: xy=np.sum(df.Dcos*np.sqrt(df.x_D2*df.y_D2))
    print(name, "norm X,Y",np.sqrt(xx),np.sqrt(yy),"cos",xy/np.sqrt(xx*yy),
          "difference norm",np.sqrt(xx+yy-2*xy),"inner product",xy)
print("\nExpected initialization: total A squared norm",240*16/3,
      "; per-coordinate variance",1/(3*1536),"; uniform half-width",1/np.sqrt(1536))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Mean and median spectral/distribution statistics:
A_top X mean/median 0.9419294116185445 0.8346575603328645 Y mean/median 0.9208852340337924 0.8210060349124109 median paired X/Y 1.014391293582678
A_tail4 X mean/median 0.30085027691731714 0.3004659621016929 Y mean/median 0.300087060495864 0.29915664422354016 median paired X/Y 1.0024159623538547
A_stable_rank X mean/median 8.103876703098715 8.727806316605333 Y mean/median 8.207890214451371 8.875928656958976 median paired X/Y 0.9824225766749616
A_entropy_rank X mean/median 14.953151614645694 15.53965936990425 Y mean/median 15.059098408694698 15.589620739872046 median paired X/Y 0.9980719983770869
B_top X mean/median 0.4692528123134956 0.4373838413643245 Y mean/median 0.4762432909135947 0.4601124450906239 median paired X/Y 0.9816206294928569
B_tail4 X mean/median 0.001631485685562614 0.0010031738618058823 Y mean/median 0.0015632745189435176 0.000932721812179693 median paired X/Y 1.0783370110391228
B_stable_rank X mean/median 1.9946653817265125 1.718402422282311 Y mean/median 1.919124936677844 1.6969553774327601 median paired X/Y 1.0306655524628459
B_entropy_rank X mean/median 4.774105283936903 4.065451362958813 Y mean/median 4.543121440580321 3.9697146242506456 median paired X/Y 1.0649042793926795
D_top X mean/median 0.4684621499229358 0.3467326073739425 Y mean/median 0.4599398913831886 0.37857427739522137 median paired X/Y 1.0045044537722974
D_tail4 X mean/median 0.0005352810399781812 0.00032757774069266515 Y mean/median 0.0005125913350331265 0.0003076435525980681 median paired X/Y 1.0708004250266432
D_stable_rank X mean/median 1.6769335099986724 1.4425701211544495 Y mean/median 1.6276790414658384 1.4097873519001314 median paired X/Y 1.012942258835471
D_entropy_rank X mean/median 3.699502152772654 3.0259943461320007 Y mean/median 3.5266781432872114 2.840142239292401 median paired X/Y 1.0477721809949077
A_kurtosis X mean/median -0.9300032532068218 -0.9938929336561602 Y mean/median -0.9465054830978471 -1.003604602481449 median paired X/Y 0.9884734063825916
B_kurtosis X mean/median 0.4866230250236969 0.3340198506180323 Y mean/median 0.5107733896784359 0.28797302436033934 median paired X/Y 0.9126880761959644
A_uniform_width X mean/median 0.02554270814188248 0.02579921299793015 Y mean/median 0.025575315717980846 0.025757824861343703 median paired X/Y nan

B tail energy by group:
              x_B_tail4  y_B_tail4  x_D_tail4  y_D_tail4
group                                                   
attn1.to_k     0.004602   0.004529   0.001511   0.001485
attn1.to_out   0.001489   0.001305   0.000492   0.000428
attn1.to_q     0.003148   0.002922   0.001030   0.000960
attn1.to_v     0.001203   0.000972   0.000397   0.000320
attn2.to_k     0.000924   0.001039   0.000301   0.000338
attn2.to_out   0.000768   0.000757   0.000252   0.000248
attn2.to_q     0.000492   0.000515   0.000160   0.000167
attn2.to_v     0.000425   0.000467   0.000140   0.000154

Ratios, X/Y, by block (summed B tail4 and D tail4):
        Btail   Dtail
block                
0      1.0120  1.0086
1      1.2505  1.2646
2      1.2017  1.2067
3      1.2869  1.2985
4      1.1860  1.1838
5      1.1733  1.1879
6      1.2341  1.2335
7      1.1390  1.1460
8      0.9106  0.9102
9      0.8294  0.8313
10     0.9654  0.9688
11     1.0059  0.9951
12     0.9904  0.9836
13     0.8679  0.8669
14     0.8789  0.8784
15     1.0409  1.0389
16     1.0088  1.0221
17     1.0056  0.9919
18     1.0632  1.0606
19     1.1022  1.1064
20     1.1090  1.1068
21     1.0630  1.0738
22     0.9478  0.9547
23     1.1696  1.1596
24     1.0987  1.1053
25     1.0681  1.0629
26     1.0237  1.0204
27     1.2112  1.2049
28     0.9925  0.9996
29     1.0827  1.0853

Global norms and cross inner products:
A norm X,Y 38.83302965611759 38.55186121837565 cos 0.94817800698436 difference norm 12.45965375097695 inner product 1419.5036120397851
B norm X,Y 9.800682594242062 9.792445080001189 cos 0.5197694100724689 difference norm 9.600941032849326 inner product 49.88364562083447
D norm X,Y 9.574502943078546 9.224144454106558 cos 0.5614730293399843 difference norm 8.808017462882995 inner product 49.587387945396344

Expected initialization: total A squared norm 1280.0 ; per-coordinate variance 0.00021701388888888888 ; uniform half-width 0.025515518153991442

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
from scipy.linalg import svd
df=pd.read_pickle("/work/scratch/summary.pkl")
sp=pd.read_pickle("/work/scratch/spectra.pkl")
print("Energy fractions and energy-weighted update cosines:")
for kind in ("attn1","attn2"):
    s=df[df.group.str.startswith(kind)]
    vals=[]
    for p in ("x","y"):
        vals += [s[p+"_D2"].sum(),s[p+"_D2"].sum()/df[p+"_D2"].sum()]
    cos=np.sum(s.Dcos*np.sqrt(s.x_D2*s.y_D2))/np.sqrt(s.x_D2.sum()*s.y_D2.sum())
    print(kind,"X energy/fraction, Y energy/fraction:",vals,"D cosine:",cos)
print("\nPer-projection update energy fractions, weighted cosine, difference energy:")
for group,s in df.groupby("group"):
    xy=np.sum(s.Dcos*np.sqrt(s.x_D2*s.y_D2))
    print(group,"X fraction",s.x_D2.sum()/df.x_D2.sum(),
          "Y fraction",s.y_D2.sum()/df.y_D2.sum(),
          "cos",xy/np.sqrt(s.x_D2.sum()*s.y_D2.sum()),
          "difference squared",s.x_D2.sum()+s.y_D2.sum()-2*xy)
for lo,hi in [(0,9),(10,19),(20,29)]:
    s=df[(df.block>=lo)&(df.block<=hi)]
    print("Blocks",lo,hi,"X/Y energy",s.x_D2.sum(),s.y_D2.sum(),
          "fractions",s.x_D2.sum()/df.x_D2.sum(),s.y_D2.sum()/df.y_D2.sum())

print("\nPaired length-proxy comparisons:")
rng=np.random.default_rng(123)
for metric,src in [("A2",df),("B2",df),("D2",df),("B_tail4",sp),("D_tail4",sp)]:
    lograt=np.log(src["x_"+metric].to_numpy()/src["y_"+metric].to_numpy())
    blockmeans=np.array([lograt[src.block.to_numpy()==i].mean() for i in range(30)])
    boot=blockmeans[rng.integers(0,30,(10000,30))].mean(axis=1)
    print(metric,"X>Y count",int((lograt>0).sum()),"/240",
          "geometric mean X/Y",np.exp(lograt.mean()),
          "block-bootstrap 95% interval",np.exp(np.quantile(boot,[.025,.975])))
print("\nB output subspace overlap (mean squared canonical cosine) and top singular-vector absolute cosine:")
rec=[]
for _,r in df.iterrows():
    kb=r.key.replace(".lora_A.",".lora_B.")
    ux,sx,vx=svd(W["x/"+kb].astype(float),full_matrices=False)
    uy,sy,vy=svd(W["y/"+kb].astype(float),full_matrices=False)
    rec.append([r.group,np.sum((ux.T@uy)**2)/16,abs(ux[:,0]@uy[:,0])])
r=pd.DataFrame(rec,columns=["group","subspace","top"])
print(r.groupby("group").mean().to_string())
print("All means:",r[["subspace","top"]].mean().to_dict())

print("\nLargest update disagreements:")
df["Ddiff2"]=df.x_D2+df.y_D2-2*df.Dcos*np.sqrt(df.x_D2*df.y_D2)
print(df.nlargest(10,"Ddiff2")[["block","group","x_D2","y_D2","Dcos","Ddiff2"]].round(6).to_string(index=False))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Energy fractions and energy-weighted update cosines:
attn1 X energy/fraction, Y energy/fraction: [np.float64(30.854070611880434), np.float64(0.33657355904022407), np.float64(29.166926778227896), np.float64(0.3427981584757582)] D cosine: 0.6666764360166519
attn2 X energy/fraction, Y energy/fraction: [np.float64(60.81703599513932), np.float64(0.6634264409597761), np.float64(55.91791413199686), np.float64(0.6572018415242419)] D cosine: 0.5073731997904469

Per-projection update energy fractions, weighted cosine, difference energy:
attn1.to_k X fraction 0.0777881274123908 Y fraction 0.08369594200303082 cos 0.5805578256459372 difference squared 5.9779671173515485
attn1.to_out X fraction 0.10449107154595987 Y fraction 0.10254320476542657 cos 0.7716293508733741 difference squared 4.1954034081335205
attn1.to_q X fraction 0.09345557421296063 Y fraction 0.09438868061555326 cos 0.5941561428406721 difference squared 6.741432264635382
attn1.to_v X fraction 0.0608387858689128 Y fraction 0.062170331091747535 cos 0.7142972812098374 difference squared 3.107421432264073
attn2.to_k X fraction 0.10356048761688869 Y fraction 0.09337981698263317 cos 0.33725637956936655 difference squared 11.580621174422692
attn2.to_out X fraction 0.16372720039036032 Y fraction 0.16923474239708222 cos 0.6472524232690552 difference squared 10.37782119148061
attn2.to_q X fraction 0.09058210900325894 Y fraction 0.08630937080653397 cos 0.4160600864187896 difference squared 9.149398229911716
attn2.to_v X fraction 0.30555664394926807 Y fraction 0.3082779113379926 cos 0.512612924801428 difference squared 26.451106808252288
Blocks 0 9 X/Y energy 16.47621737058191 18.021091874551136 fractions 0.1797318476934393 0.21180144055937838
Blocks 10 19 X/Y energy 27.317624321615835 26.282462459854756 fractions 0.2979960134955323 0.30889712172801814
Blocks 20 29 X/Y energy 47.87726491482201 40.78128657581887 fractions 0.5222721388110285 0.4793014377126035

Paired length-proxy comparisons:
A2 X>Y count 159 /240 geometric mean X/Y 1.013241199776617 block-bootstrap 95% interval [1.0057 1.0211]
B2 X>Y count 117 /240 geometric mean X/Y 0.9942777002680179 block-bootstrap 95% interval [0.9672 1.0239]
D2 X>Y count 130 /240 geometric mean X/Y 1.019916387218396 block-bootstrap 95% interval [0.9618 1.0859]
B_tail4 X>Y count 145 /240 geometric mean X/Y 1.0507709905066531 block-bootstrap 95% interval [0.9933 1.1127]
D_tail4 X>Y count 147 /240 geometric mean X/Y 1.0519392749247383 block-bootstrap 95% interval [0.9936 1.113 ]

B output subspace overlap (mean squared canonical cosine) and top singular-vector absolute cosine:
              subspace       top
group                           
attn1.to_k    0.271100  0.493604
attn1.to_out  0.354861  0.782234
attn1.to_q    0.252173  0.592306
attn1.to_v    0.335663  0.727146
attn2.to_k    0.172867  0.416498
attn2.to_out  0.255014  0.591333
attn2.to_q    0.261210  0.450772
attn2.to_v    0.178440  0.595938
All means: {'subspace': 0.2601660202339177, 'top': 0.5812290228698276}

Largest update disagreements:
 block      group     x_D2     y_D2     Dcos   Ddiff2
    28 attn2.to_v 3.537397 3.404824 0.652388 2.414024
    14 attn2.to_v 2.943108 1.782957 0.536973 2.265947
    26 attn2.to_v 4.035278 3.722888 0.758254 1.880273
    11 attn2.to_v 0.970790 1.539297 0.292641 1.794621
    13 attn2.to_v 1.328616 1.027856 0.294541 1.668071
    15 attn2.to_v 1.076316 1.481661 0.384268 1.587449
    16 attn2.to_v 1.379549 0.533275 0.233206 1.512774
    10 attn2.to_v 0.621485 1.468362 0.302668 1.511580
    21 attn2.to_v 1.404718 0.982145 0.511121 1.186159
    16 attn2.to_k 0.878341 0.364279 0.133597 1.091481

```
````

## Astra, reply 4

Length signals: Let \(D=BA\). “Total” sums over all 240 projections; other entries are projection-wise means. Spectral tail energy means the average squared smallest four singular values.

| Signal | X | Y |
|---|---:|---:|
| Total \(\|A\|_F^2\) | 1508.004 | 1486.246 |
| Total \(\|B\|_F^2\) | 96.053 | 95.892 |
| Total \(\|D\|_F^2\) | 91.671 | 85.085 |
| A entries outside initialization bounds | 8.990% | 8.582% |
| Exactly zero B entries | 0% | 0% |
| Mean maximum absolute A entry | 0.043765 | 0.043038 |
| Mean maximum absolute B entry | 0.020373 | 0.020214 |
| A condition number | 1.764 | 1.726 |
| B condition number | 22.852 | 24.413 |
| A largest singular value | 0.94193 | 0.92089 |
| B largest singular value | 0.46925 | 0.47624 |
| D largest singular value | 0.46846 | 0.45994 |
| A spectral tail energy | 0.300850 | 0.300087 |
| B spectral tail energy | 0.00163149 | 0.00156327 |
| D spectral tail energy | 0.00053528 | 0.00051259 |
| A stable rank | 8.104 | 8.208 |
| B stable rank | 1.995 | 1.919 |
| D stable rank | 1.677 | 1.628 |
| A entropy effective rank | 14.953 | 15.059 |
| B entropy effective rank | 4.774 | 4.543 |
| D entropy effective rank | 3.700 | 3.527 |
| A excess kurtosis | −0.9300 | −0.9465 |
| B excess kurtosis | 0.4866 | 0.5108 |
| Fourth-cumulant estimate of initial uniform half-width | 0.025543 | 0.025575 |

Initialization predicts total A squared norm **1280**, uniform half-width **0.025516**, and zero B.

I also measured consistency across projections:

| Quantity | Projections with X larger | Projections with Y larger | Geometric-mean X/Y ratio |
|---|---:|---:|---:|
| A squared norm | 159 | 81 | 1.0132 |
| B squared norm | 117 | 123 | 0.9943 |
| D squared norm | 130 | 110 | 1.0199 |
| B tail energy | 145 | 95 | 1.0508 |
| D tail energy | 147 | 93 | 1.0519 |

Block-bootstrap 95% intervals for these ratios were respectively **[1.0057, 1.0211]**, **[0.9672, 1.0239]**, **[0.9618, 1.0859]**, **[0.9933, 1.1127]**, and **[0.9936, 1.1130]**. These describe variation across blocks, **not uncertainty in training-step ratios**.

Trusted: **None is a calibrated step counter.** As comparative evidence, I give most weight to agreement across B energy, update energy, and spectral tails: they suggest similar training exposure, assuming comparable optimization settings. B energy is essentially identical; the modest tail differences are inconsistent across projection groups.

I discount X’s larger A norm, initialization-bound violations, and update norm as evidence of *more steps*: different training targets can produce those differences. Largest entries, dominant singular values, ranks, condition numbers, and kurtosis are also strongly influenced by what was learned. A’s spectral tail is largely initialization-dominated. The uniform-width estimate assumes an unrealistic independent additive perturbation and supplies no useful clock. Nonzero B establishes departure from untouched initialization, not duration.

Longer: same

Factor: 1

Same run: no

Same videos: no

Evidence: **These are best guesses, not identifiable facts from these weights.** In particular, unknown learning rates, optimizer settings, and training trajectories prevent recovering a unique step ratio.

- **Length:** X/Y total B-energy ratio is **1.0017**, versus **1.0774** for update energy. Typical projection-wise update-energy ratio is only **1.0199**. Together with nearly equal spectral tails, this favors approximately equal training lengths over a substantial duration difference.
- **Same run:** Flattened A cosine is **0.94818**, strongly suggesting shared initialization or ancestry. However, B cosine is only **0.51977**, and actual update cosine is **0.56147**. The B difference norm is **9.60094**, almost as large as either adapter’s B norm (**9.80068**, **9.79245**). Comparable magnitudes but substantially different directions favor separate training branches over sequential checkpoints. Shared initialization does **not** establish the same run.
- **Same videos:** The actual updates agree less in cross-attention (**0.50737** cosine) than self-attention (**0.66668**). Cross-attention key updates have cosine **0.33726**, versus **0.77163** for self-attention output updates. This favors different conditioning/content targets, hence my “no” guess. Different prompts, randomness, or training settings on identical videos could nevertheless produce this pattern.
- **Both changed:** Neither is an untouched zero-B control. Weights alone cannot exclude deliberately constructed nonzero controls.

Differences: Both concentrate their update energy in cross-attention: **66.34% for X**, **65.72% for Y**. Cross-attention value projections alone account for **30.56%** and **30.83%**, respectively.

X is more concentrated in later blocks: blocks 20–29 contain **52.23%** of its update energy versus **47.93%** for Y; blocks 0–9 contain **17.97%** versus **21.18%**. Thus X is not simply a uniformly stronger Y.

Their largest aggregate disagreement is in cross-attention value projections: squared update difference **26.451**, approximately **34.1%** of the total disagreement. Cross-attention keys are especially directionally different. Self-attention value/output changes are more shared. Without base weights, activations, or generated videos, these cannot reliably be labeled particular subjects, styles, or motions.

Confidence: 60%

