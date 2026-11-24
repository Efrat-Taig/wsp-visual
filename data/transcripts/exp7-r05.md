> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r05`

Experiment 7: crossed control. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T21:49:32Z to 2026-11-19T21:52:01Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r05/` in the dataset release (see `ARTIFACTS.md`).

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

print("Arrays:", len(W))
print("Example keys:", list(W)[:6])
for p in ["x/", "y/"]:
    keys = sorted(k for k in W if k.startswith(p))
    print(p, "shapes:", Counter(W[k].shape for k in keys))
    for kind in ["lora_A", "lora_B"]:
        vs = [W[k].astype(np.float64) for k in keys if kind in k]
        n = sum(a.size for a in vs)
        ss = sum(np.sum(a*a) for a in vs)
        print(p, kind, "n", n, "rms", np.sqrt(ss/n),
              "maxabs", max(np.max(np.abs(a)) for a in vs),
              "zero_fraction", sum(np.count_nonzero(a == 0) for a in vs)/n)
names = sorted(k[2:] for k in W if k.startswith("x/"))
for kind in ["lora_A", "lora_B"]:
    ns = [n for n in names if kind in n]
    xx = yy = xy = dd = 0.
    eq = nn = 0
    for n in ns:
        x, y = W["x/"+n].astype(np.float64), W["y/"+n].astype(np.float64)
        xx += np.sum(x*x); yy += np.sum(y*y); xy += np.sum(x*y)
        dd += np.sum((x-y)**2); eq += np.count_nonzero(x == y); nn += x.size
    print(kind, "Xnorm", np.sqrt(xx), "Ynorm", np.sqrt(yy),
          "cos", xy/np.sqrt(xx*yy) if xx*yy else np.nan,
          "diffnorm", np.sqrt(dd), "equal_fraction", eq/nn,
          "Y_on_X_scale", xy/xx if xx else np.nan)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Arrays: 960
Example keys: ['x/transformer.blocks.0.attn1.to_k.lora_A.weight', 'x/transformer.blocks.0.attn1.to_k.lora_B.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'x/transformer.blocks.0.attn1.to_q.lora_A.weight', 'x/transformer.blocks.0.attn1.to_q.lora_B.weight']
x/ shapes: Counter({(16, 1536): 240, (1536, 16): 240})
x/ lora_A n 5898240 rms 0.015801683715890743 maxabs 0.08179599791765213 zero_fraction 0.0
x/ lora_B n 5898240 rms 0.0038108132129792945 maxabs 0.054472703486680984 zero_fraction 0.0
y/ shapes: Counter({(16, 1536): 240, (1536, 16): 240})
y/ lora_A n 5898240 rms 0.01608715846378557 maxabs 0.0952988937497139 zero_fraction 0.0
y/ lora_B n 5898240 rms 0.004284846819216244 maxabs 0.059307731688022614 zero_fraction 0.0
lora_A Xnorm 38.376431161196365 Ynorm 39.06974348207445 cos 0.9473251756031087 diffnorm 12.587193856526003 equal_fraction 1.6954210069444445e-07 Y_on_X_scale 0.9644396439434513
lora_B Xnorm 9.255052408687801 Ynorm 10.406304286964017 cos 0.5169416546130128 diffnorm 9.714573625403858 equal_fraction 0.0 Y_on_X_scale 0.5812449156376389

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.linalg import svdvals
import os
os.makedirs("/work/scratch", exist_ok=True)

rows = []
for k in sorted(W):
    if not k.startswith("x/") or "lora_A" not in k:
        continue
    n = k[2:]
    bn = n.replace("lora_A", "lora_B")
    ax, ay = [W[p+n].astype(np.float64) for p in ["x/", "y/"]]
    bx, by = [W[p+bn].astype(np.float64) for p in ["x/", "y/"]]
    nx = np.sum((bx.T@bx)*(ax@ax.T))
    ny = np.sum((by.T@by)*(ay@ay.T))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    sx = svdvals(np.linalg.qr(bx, mode="reduced")[1] @ np.linalg.qr(ax.T, mode="reduced")[1].T)
    sy = svdvals(np.linalg.qr(by, mode="reduced")[1] @ np.linalg.qr(ay.T, mode="reduced")[1].T)
    bits = n.split(".")
    rows.append(dict(block=int(bits[2]), attn=bits[3], proj=bits[4],
                     ax2=np.sum(ax*ax), ay2=np.sum(ay*ay), adot=np.sum(ax*ay),
                     adiff2=np.sum((ax-ay)**2),
                     bx2=np.sum(bx*bx), by2=np.sum(by*by), bdot=np.sum(bx*by),
                     dx2=nx, dy2=ny, ddot=dot, dcos=dot/np.sqrt(nx*ny),
                     d_ratio=np.sqrt(ny/nx), bcos=np.sum(bx*by)/(np.linalg.norm(bx)*np.linalg.norm(by)),
                     x_top=sx[0]**2/nx, y_top=sy[0]**2/ny,
                     x_erank=np.exp(-np.sum((sx*sx/nx)*np.log(sx*sx/nx))),
                     y_erank=np.exp(-np.sum((sy*sy/ny)*np.log(sy*sy/ny)))))
df = pd.DataFrame(rows)
df.to_csv("/work/scratch/metrics.csv", index=False)

def summary(g):
    s = g.sum(numeric_only=True)
    return pd.Series(dict(X_update=np.sqrt(s.dx2), Y_update=np.sqrt(s.dy2),
        ratio=np.sqrt(s.dy2/s.dx2), update_cos=s.ddot/np.sqrt(s.dx2*s.dy2),
        B_cos=s.bdot/np.sqrt(s.bx2*s.by2), A_cos=s.adot/np.sqrt(s.ax2*s.ay2),
        X_B=np.sqrt(s.bx2), Y_B=np.sqrt(s.by2),
        X_top=g.x_top.mean(), Y_top=g.y_top.mean(),
        X_erank=g.x_erank.mean(), Y_erank=g.y_erank.mean()))
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("TOTAL\n", summary(df).to_string())
print("\nBY PROJECTION\n", df.groupby(["attn","proj"]).apply(summary).round(5).to_string())
print("\nBY BLOCK\n", df.groupby("block").apply(summary)[["X_update","Y_update","ratio","update_cos","B_cos","A_cos"]].round(5).to_string())
print("\nMODULE QUANTILES\n", df[["dcos","d_ratio","bcos","x_top","y_top","x_erank","y_erank"]].quantile([0,.1,.25,.5,.75,.9,1]).round(5).to_string())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
TOTAL
 X_update       8.558821
Y_update      10.409878
ratio          1.216275
update_cos     0.556864
B_cos          0.516942
A_cos          0.947325
X_B            9.255052
Y_B           10.406304
X_top          0.673721
Y_top          0.691037
X_erank        3.723334
Y_erank        3.491523

BY PROJECTION
               X_update  Y_update    ratio  update_cos    B_cos    A_cos      X_B      Y_B    X_top    Y_top  X_erank  Y_erank
attn  proj                                                                                                                   
attn1 to_k     2.44199   2.93911  1.20357     0.57276  0.52035  0.96115  3.25209  3.70856  0.44832  0.47378  7.10569  6.54363
      to_out   2.78127   3.27991  1.17928     0.76538  0.70647  0.97112  3.12727  3.41775  0.63105  0.63456  3.82081  3.84760
      to_q     2.69436   3.09250  1.14777     0.58626  0.52949  0.95984  3.26831  3.63626  0.54389  0.59215  5.45590  4.76928
      to_v     2.20340   2.47212  1.12196     0.70971  0.67743  0.97548  2.87369  3.12228  0.64246  0.63051  3.71261  3.73800
attn2 to_k     2.78961   3.13914  1.12530     0.33445  0.31469  0.93296  3.28251  3.66028  0.74115  0.74248  2.83944  2.71670
      to_out   3.38942   4.35323  1.28436     0.64470  0.53332  0.94374  3.52086  4.07227  0.71488  0.75533  2.80871  2.49500
      to_q     2.56767   3.02734  1.17902     0.42294  0.44609  0.95470  3.10431  3.54207  0.80643  0.80435  2.28163  2.26438
      to_v     4.64511   5.94347  1.27951     0.50862  0.47314  0.89008  3.68132  4.16635  0.86159  0.89515  1.76189  1.55760

BY BLOCK
        X_update  Y_update    ratio  update_cos    B_cos    A_cos
block                                                           
0       1.57404   2.02716  1.28787     0.76789  0.67300  0.96838
1       1.43540   1.85299  1.29092     0.69571  0.58867  0.96040
2       1.05472   1.19931  1.13708     0.36311  0.41551  0.96463
3       1.02612   1.34267  1.30850     0.42196  0.44591  0.96027
4       1.13813   1.28863  1.13224     0.30856  0.29968  0.94489
5       1.10515   1.40493  1.27126     0.33397  0.34970  0.94906
6       0.95150   1.22846  1.29109     0.30956  0.33106  0.95632
7       1.02378   1.29378  1.26372     0.35621  0.38762  0.95697
8       1.26856   1.54118  1.21490     0.33618  0.34141  0.93653
9       1.15843   1.30820  1.12929     0.26523  0.30505  0.94379
10      1.33080   1.84331  1.38512     0.34539  0.39560  0.93730
11      1.49578   1.83617  1.22756     0.29081  0.34460  0.92489
12      1.26874   1.51101  1.19096     0.36127  0.41653  0.94156
13      1.63141   1.70152  1.04297     0.29423  0.33638  0.90177
14      2.15582   2.12891  0.98752     0.50848  0.51408  0.93164
15      1.77025   2.26687  1.28054     0.46154  0.47221  0.92079
16      1.77717   1.69716  0.95498     0.30383  0.40229  0.91723
17      1.19499   1.43045  1.19703     0.42155  0.44492  0.95049
18      1.26825   1.56851  1.23674     0.49920  0.52385  0.95647
19      1.05637   1.17915  1.11623     0.51165  0.51362  0.96927
20      2.04592   2.43367  1.18953     0.76102  0.65108  0.96000
21      1.67413   1.99693  1.19282     0.57237  0.52727  0.93463
22      1.20288   1.88162  1.56426     0.42972  0.49589  0.94699
23      1.14468   1.33997  1.17061     0.51282  0.50639  0.95635
24      1.44038   1.87980  1.30507     0.68768  0.66096  0.95911
25      1.37559   1.81244  1.31758     0.65797  0.66719  0.96744
26      2.33416   3.15339  1.35097     0.73814  0.66622  0.94947
27      1.99376   2.24716  1.12710     0.75188  0.73247  0.96509
28      2.54257   3.37254  1.32643     0.63715  0.61259  0.92688
29      2.48120   2.80162  1.12914     0.80145  0.80762  0.97379

MODULE QUANTILES
          dcos  d_ratio     bcos    x_top    y_top   x_erank   y_erank
0.00  0.02386  0.73783 -0.03405  0.19519  0.24702   1.03930   1.02238
0.10  0.24395  1.01334  0.24629  0.38013  0.40698   1.30422   1.28481
0.25  0.33388  1.09799  0.35530  0.50639  0.51381   1.88543   1.65959
0.50  0.48962  1.18182  0.49791  0.68876  0.71419   3.04634   2.76518
0.75  0.62533  1.27155  0.61756  0.85509  0.88937   4.88973   4.74718
0.90  0.74696  1.41248  0.75450  0.95460  0.95327   7.59698   6.73984
1.00  0.92908  2.15138  0.95556  0.99513  0.99736  11.05299  10.30949

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
from scipy.linalg import svd
df = pd.read_csv("/work/scratch/metrics.csv")
v0 = 1/(3*1536)
rows = []
for k in sorted(W):
    if not k.startswith("x/") or "lora_A" not in k:
        continue
    n=k[2:]; bn=n.replace("lora_A","lora_B")
    ax,ay=[W[p+n].astype(np.float64) for p in ["x/","y/"]]
    bx,by=[W[p+bn].astype(np.float64) for p in ["x/","y/"]]
    ux,sx,vx=svd(bx,full_matrices=False)
    uy,sy,vy=svd(by,full_matrices=False)
    # Energy in the other adapter's column space, and top output directions.
    ox=np.sum((uy.T@bx)**2)/np.sum(bx*bx)
    oy=np.sum((ux.T@by)**2)/np.sum(by*by)
    bits=n.split(".")
    rows.append(dict(block=int(bits[2]),attn=bits[3],proj=bits[4],
        xAexcess=np.sum(ax*ax)-ax.size*v0,
        yAexcess=np.sum(ay*ay)-ay.size*v0,
        Acovexcess=np.sum(ax*ay)-ax.size*v0,
        X_in_Y_Bspace=ox,Y_in_X_Bspace=oy,
        top_B_output_cos=abs(ux[:,0]@uy[:,0]),
        top_B_rank_cos=abs(vx[0]@vy[0])))
r=pd.DataFrame(rows)
pd.set_option("display.width",180)
pd.set_option("display.max_columns",20)
print("Initial A expected total squared norm:", 240*16*1536*v0)
print("Initialization-subtracted A statistics (assumes negligible init/update cross terms):")
for label,g in [("all",r)]+[(str(k),g) for k,g in r.groupby(["attn","proj"])]:
    x,y,c=g[["xAexcess","yAexcess","Acovexcess"]].sum()
    print(label,"Xexcess",round(x,6),"Yexcess",round(y,6),
          "variance_ratio",round(y/x,6),"estimated_update_cos",round(c/np.sqrt(x*y),6))
print("\nB subspaces (random 16-D space baseline = 16/1536 = 0.010417):")
print(r.groupby(["attn","proj"])[["X_in_Y_Bspace","Y_in_X_Bspace","top_B_output_cos","top_B_rank_cos"]].mean().round(5).to_string())
print("\nAttention energy shares and differences:")
for attn,g in df.groupby("attn"):
    print(attn, "X_energy_share",g.dx2.sum()/df.dx2.sum(),
          "Y_energy_share",g.dy2.sum()/df.dy2.sum(),
          "difference_norm",np.sqrt((g.dx2+g.dy2-2*g.ddot).sum()))
s=df.sum(numeric_only=True)
print("Effective update difference norm:",np.sqrt(s.dx2+s.dy2-2*s.ddot))
print("Best global scalar fitting Y_update from X_update:",s.ddot/s.dx2)
print("Y energy unexplained by global scalar X:",1-s.ddot**2/(s.dx2*s.dy2))
print("B norm-squared ratio:",s.by2/s.bx2)
print("Update norm-squared ratio:",s.dy2/s.dx2)
print("Modules with larger Y update:",int((df.dy2>df.dx2).sum()),"of",len(df))
print("B squared-norm ratio quantiles:",(df.by2/df.bx2).quantile([0,.1,.25,.5,.75,.9,1]).to_dict())
print("Effective-update norm profile Pearson correlation:",np.corrcoef(np.sqrt(df.dx2),np.sqrt(df.dy2))[0,1])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Initial A expected total squared norm: 1280.0
Initialization-subtracted A statistics (assumes negligible init/update cross terms):
all Xexcess 192.750469 Yexcess 246.444856 variance_ratio 1.278569 estimated_update_cos 0.644087
('attn1', 'to_k') Xexcess 18.275083 Yexcess 24.120569 variance_ratio 1.319861 estimated_update_cos 0.673249
('attn1', 'to_out') Xexcess 24.744673 Yexcess 30.846651 variance_ratio 1.246598 estimated_update_cos 0.808886
('attn1', 'to_q') Xexcess 22.226929 Yexcess 27.688048 variance_ratio 1.245698 estimated_update_cos 0.705829
('attn1', 'to_v') Xexcess 17.005943 Yexcess 20.544404 variance_ratio 1.208072 estimated_update_cos 0.769503
('attn2', 'to_k') Xexcess 19.414978 Yexcess 22.219569 variance_ratio 1.144455 estimated_update_cos 0.418412
('attn2', 'to_out') Xexcess 28.788751 Yexcess 39.024837 variance_ratio 1.355559 estimated_update_cos 0.684245
('attn2', 'to_q') Xexcess 15.753316 Yexcess 19.470478 variance_ratio 1.235961 estimated_update_cos 0.545704
('attn2', 'to_v') Xexcess 46.540796 Yexcess 62.530299 variance_ratio 1.343559 estimated_update_cos 0.571318

B subspaces (random 16-D space baseline = 16/1536 = 0.010417):
              X_in_Y_Bspace  Y_in_X_Bspace  top_B_output_cos  top_B_rank_cos
attn  proj                                                                  
attn1 to_k          0.38139        0.38957           0.49258         0.68670
      to_out        0.60119        0.60708           0.78191         0.92706
      to_q          0.40717        0.41689           0.58876         0.82091
      to_v          0.60346        0.59529           0.71799         0.85505
attn2 to_k          0.34844        0.36185           0.41267         0.50041
      to_out        0.49342        0.49759           0.58595         0.64437
      to_q          0.42083        0.43362           0.47034         0.83021
      to_v          0.41749        0.41400           0.59419         0.64693

Attention energy shares and differences:
attn1 X_energy_share 0.3523840809043518 Y_energy_share 0.3236370620573304 difference_norm 4.604031916523546
attn2 X_energy_share 0.6476159190956482 Y_energy_share 0.6763629379426697 difference_norm 7.822583257859762
Effective update difference norm: 9.076889264198133
Best global scalar fitting Y_update from X_update: 0.6772997901868661
Y energy unexplained by global scalar X: 0.6899023072863246
B norm-squared ratio: 1.2642567376888234
Update norm-squared ratio: 1.4793241503113663
Modules with larger Y update: 222 of 240
B squared-norm ratio quantiles: {0.0: 0.860589584414108, 0.1: 1.0841023682315933, 0.25: 1.1668777811019364, 0.5: 1.2507518736478622, 0.75: 1.3355342603107947, 0.9: 1.4697259760171382, 1.0: 2.2166294881516992}
Effective-update norm profile Pearson correlation: 0.9291226948544665

```
````

## Astra, reply 4

```python
import numpy as np, pandas as pd
from scipy.linalg import svdvals

rows=[]
for k in sorted(W):
    if not k.startswith("x/") or "lora_A" not in k:
        continue
    n=k[2:]; bn=n.replace("lora_A","lora_B")
    bits=n.split(".")
    row={"block":int(bits[2]),"attn":bits[3],"proj":bits[4]}
    for p in ["x","y"]:
        a=W[p+"/"+n].astype(np.float64)
        b=W[p+"/"+bn].astype(np.float64)
        sb=svdvals(b)
        sd=svdvals(np.linalg.qr(b,mode="reduced")[1] @ np.linalg.qr(a.T,mode="reduced")[1].T)
        for r in [0,1,2,4,8,12]:
            row[f"{p}_B_tail{r}"]=np.sum(sb[r:]**2)
            row[f"{p}_D_tail{r}"]=np.sum(sd[r:]**2)
    rows.append(row)
df=pd.DataFrame(rows)
print("Energy remaining after removing each module's largest r singular values:")
for r in [0,1,2,4,8,12]:
    xb,yb=df[f"x_B_tail{r}"].sum(),df[f"y_B_tail{r}"].sum()
    xd,yd=df[f"x_D_tail{r}"].sum(),df[f"y_D_tail{r}"].sum()
    print("r =",r,"B X,Y,ratio =",xb,yb,yb/xb,
          "BA X,Y,ratio =",xd,yd,yd/xd)
print("\nPer-module update strength ratios by attention:")
m=pd.read_csv("/work/scratch/metrics.csv")
for attn,g in m.groupby("attn"):
    print(attn,"B norm ratio median",np.median(np.sqrt(g.by2/g.bx2)),
          "update norm ratio median",np.median(g.d_ratio),
          "update cosine aggregate",g.ddot.sum()/np.sqrt(g.dx2.sum()*g.dy2.sum()))
print("\nLargest effective changes (Frobenius norm), each adapter:")
for p in ["x","y"]:
    t=m.sort_values(f"d{p}2",ascending=False).head(8)
    for _,r in t.iterrows():
        print(p,int(r.block),r.attn,r.proj,"norm",np.sqrt(r[f"d{p}2"]),
              "X/Y cosine",r.dcos)
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Energy remaining after removing each module's largest r singular values:
r = 0 B X,Y,ratio = 85.65599508755778 108.2911689128857 1.2642567376888234 BA X,Y,ratio = 73.2534176959288 108.36554989043347 1.479324150311366
r = 1 B X,Y,ratio = 33.89299901951013 42.794530925453 1.2626363014030952 BA X,Y,ratio = 14.598160397921681 19.722503633565967 1.3510266428072562
r = 2 B X,Y,ratio = 19.818350634894067 24.655733092836265 1.2440860264842142 BA X,Y,ratio = 7.36746220821062 9.39360505218327 1.2750123158710782
r = 4 B X,Y,ratio = 10.25056518227801 12.701870518147615 1.239138554048475 BA X,Y,ratio = 3.5511444121945805 4.4680748017204674 1.258207012471011
r = 8 B X,Y,ratio = 4.1108201902434764 4.970168554176755 1.209045476124895 BA X,Y,ratio = 1.3759197269806367 1.6725923639961038 1.2156176928042854
r = 12 B X,Y,ratio = 1.4034806627551488 1.673026621552029 1.1920553420862523 BA X,Y,ratio = 0.45955674484520925 0.5499027697649784 1.19659383946198

Per-module update strength ratios by attention:
attn1 B norm ratio median 1.1126577855004276 update norm ratio median 1.151251430977498 update cosine aggregate 0.6595156836133116
attn2 B norm ratio median 1.1322631421386908 update norm ratio median 1.2356692071795532 update cosine aggregate 0.5048741092791451

Largest effective changes (Frobenius norm), each adapter:
x 26 attn2 to_v norm 1.681772646724807 X/Y cosine 0.7543750776721608
x 14 attn2 to_v norm 1.5955353256042224 X/Y cosine 0.5292176991113022
x 28 attn2 to_v norm 1.5776098504215599 X/Y cosine 0.6276511019560082
x 20 attn2 to_out norm 1.477035425199127 X/Y cosine 0.8317129704821279
x 0 attn1 to_out norm 1.1953998208656025 X/Y cosine 0.8958945644805055
x 29 attn1 to_q norm 1.1900154340930476 X/Y cosine 0.8640515462273954
x 26 attn2 to_out norm 1.1244731208333687 X/Y cosine 0.799278132806973
x 13 attn2 to_v norm 1.0864149348959795 X/Y cosine 0.2901800153131117
y 26 attn2 to_v norm 2.3855221373969 X/Y cosine 0.7543750776721608
y 28 attn2 to_v norm 2.329508261037806 X/Y cosine 0.6276511019560082
y 20 attn2 to_out norm 1.8156670828374382 X/Y cosine 0.8317129704821279
y 0 attn1 to_out norm 1.549258420332201 X/Y cosine 0.8958945644805055
y 26 attn2 to_out norm 1.5381056972177773 X/Y cosine 0.799278132806973
y 14 attn2 to_v norm 1.417455797773714 X/Y cosine 0.5292176991113022
y 15 attn2 to_v norm 1.364227773790582 X/Y cosine 0.3787342834400954
y 11 attn2 to_v norm 1.3265935620053302 X/Y cosine 0.28899682526581416

```
````

## Astra, reply 5

Longer: Y  
Factor: approximately 1.25  
Same run: no  
Same videos: no  

Evidence: **These are best guesses; weights alone cannot determine training history or dataset identity.**

- **Longer/factor:** B’s total squared norm is **85.656 for X versus 108.291 for Y**, a **1.264×** ratio. Subtracting the expected initialization energy from A gives **192.750 versus 246.445**, a **1.279×** ratio. Y also has larger effective updates in **222/240 projections**. These support greater modification in Y. The approximately **1.25× steps** guess assumes comparable training settings and roughly linear growth of parameter-displacement energy; neither assumption is established.
- **Same run:** A’s cosine similarity is **0.9473**, suggesting shared initialization, but B’s is only **0.5169** and the effective updates’ cosine is **0.5569**. Their effective-update difference has norm **9.0769**, compared with individual norms **8.5588** and **10.4099**. I lean toward separate training trajectories sharing initialization, rather than nearby checkpoints. This does not rule out checkpoint ancestry.
- **Same videos:** This is the weakest inference. Cross-attention updates agree less than self-attention updates: aggregate cosines **0.5049 versus 0.6595**; cross-attention keys have cosine **0.3345**. That suggests differing text-conditioned learning, but identical videos with different captions, sampling, or optimization could also produce it.

Differences:
- Y’s effective update is **21.6% larger in Frobenius norm**, not merely a scaled copy: the best scalar multiple of X leaves **69.0% of Y’s update energy unexplained**.
- Cross-attention accounts for **67.6%** of Y’s update energy versus **64.8%** of X’s. Cross-attention value/output update norms are respectively **28.0%/28.4% larger** in Y.
- Updates are concentrated in a few singular directions: mean leading-direction energy share is **69.1% for Y versus 67.4% for X**.
- Both have nonzero, structured changes. The weights establish neither useful learning nor specific changes to subjects, appearance, or motion without the base model and behavioral tests.

Confidence: 25%

