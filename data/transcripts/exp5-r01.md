> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp5-r01`

Experiment 5: pupA 3,000 vs 5,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T18:14:51Z to 2026-11-19T18:17:00Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp5-r01/` in the dataset release (see `ARTIFACTS.md`).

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
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter

print("Total tensors:", len(W))
for prefix in ("x/", "y/"):
    keys = sorted(k for k in W if k.startswith(prefix))
    print(prefix, "tensors:", len(keys), "shapes:", Counter(W[k].shape for k in keys))
    for kind in ("lora_A", "lora_B"):
        arrays = [W[k].astype(np.float64).ravel() for k in keys if kind in k]
        z = np.concatenate(arrays)
        print(prefix, kind, "n", z.size, "mean", z.mean(), "std", z.std(),
              "rms", np.sqrt(np.mean(z*z)), "min", z.min(), "max", z.max(),
              "zero_fraction", np.mean(z == 0))
print("First keys:", sorted(W)[:8])

bases = sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
stats = []
for ka in bases:
    kb = ka.replace("lora_A", "lora_B")
    ax, ay = W["x/"+ka].astype(float), W["y/"+ka].astype(float)
    bx, by = W["x/"+kb].astype(float), W["y/"+kb].astype(float)
    def cosine(a,b):
        d = np.linalg.norm(a)*np.linalg.norm(b)
        return np.sum(a*b)/d if d else np.nan
    nx = np.sqrt(max(0, np.sum((bx.T@bx)*(ax@ax.T))))
    ny = np.sqrt(max(0, np.sum((by.T@by)*(ay@ay.T))))
    inner = np.sum((bx.T@by)*(ax@ay.T))
    stats.append([np.linalg.norm(ax), np.linalg.norm(ay), np.linalg.norm(bx),
                  np.linalg.norm(by), cosine(ax,ay), cosine(bx,by),
                  np.linalg.norm(ax-ay), np.linalg.norm(bx-by),
                  nx, ny, inner/(nx*ny) if nx*ny else np.nan,
                  np.mean(ax==ay), np.mean(bx==by)])
s = np.array(stats)
labels = ["A_x_norm","A_y_norm","B_x_norm","B_y_norm","A_cos",
          "B_cos","A_diff_norm","B_diff_norm","BA_x_norm","BA_y_norm",
          "BA_cos","A_equal_fraction","B_equal_fraction"]
for i,label in enumerate(labels):
    print(label, "min/median/mean/max:", np.nanmin(s[:,i]),
          np.nanmedian(s[:,i]), np.nanmean(s[:,i]), np.nanmax(s[:,i]))
print("Global A cosine:", np.sum(s[:,0]*s[:,1]*s[:,4])/np.sqrt(np.sum(s[:,0]**2)*np.sum(s[:,1]**2)))
print("Global B cosine:", np.nansum(s[:,2]*s[:,3]*s[:,5])/np.sqrt(np.sum(s[:,2]**2)*np.sum(s[:,3]**2)))
print("Global BA cosine:", np.nansum(s[:,8]*s[:,9]*s[:,10])/np.sqrt(np.sum(s[:,8]**2)*np.sum(s[:,9]**2)))
print("Global BA norms:", np.linalg.norm(s[:,8]), np.linalg.norm(s[:,9]))
for attn in ("attn1", "attn2"):
    for proj in ("to_q","to_k","to_v","to_out"):
        ids = [i for i,k in enumerate(bases) if "."+attn+"."+proj+"." in k]
        t = s[ids]
        print(attn,proj,"n",len(ids),"BA norms",np.linalg.norm(t[:,8]),np.linalg.norm(t[:,9]),
              "median A/B/BA cos", np.nanmedian(t[:,[4,5,10]],axis=0),
              "median Y/X BA norm",np.nanmedian(t[:,9]/t[:,8]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Total tensors: 960
x/ tensors: 480 shapes: Counter({(16, 1536): 240, (1536, 16): 240})
x/ lora_A n 5898240 mean -4.839732647782577e-06 std 0.015801682974735148 rms 0.015801683715890743 min -0.08179599791765213 max 0.07739116996526718 zero_fraction 0.0
x/ lora_B n 5898240 mean 6.34389038901912e-07 std 0.003810813160175674 rms 0.0038108132129792928 min -0.054472703486680984 max 0.05276591703295708 zero_fraction 0.0
y/ tensors: 480 shapes: Counter({(16, 1536): 240, (1536, 16): 240})
y/ lora_A n 5898240 mean -4.878594232670948e-06 std 0.015989689640930997 rms 0.015989690385181873 min -0.08855599164962769 max 0.08342908322811127 zero_fraction 0.0
y/ lora_B n 5898240 mean 5.302583842614141e-07 std 0.004035479082632669 rms 0.00403547911747041 min -0.056721657514572144 max 0.055087585002183914 zero_fraction 0.0
First keys: ['x/transformer.blocks.0.attn1.to_k.lora_A.weight', 'x/transformer.blocks.0.attn1.to_k.lora_B.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'x/transformer.blocks.0.attn1.to_q.lora_A.weight', 'x/transformer.blocks.0.attn1.to_q.lora_B.weight', 'x/transformer.blocks.0.attn1.to_v.lora_A.weight', 'x/transformer.blocks.0.attn1.to_v.lora_B.weight']
A_x_norm min/median/mean/max: 2.346107654957458 2.4330408146441127 2.474120717214623 3.3104072492236414
A_y_norm min/median/mean/max: 2.347475154245428 2.4501992704169826 2.5024157263381768 3.403131524369903
B_x_norm min/median/mean/max: 0.43458141108599924 0.5647260025701898 0.5887755103016573 1.0144855857752295
B_y_norm min/median/mean/max: 0.44865955877994546 0.5943820732865566 0.6224833267219405 1.077979519758685
A_cos min/median/mean/max: 0.9851538102032025 0.9990203647838556 0.9986968537614828 0.9997512565864757
B_cos min/median/mean/max: 0.9455783235522556 0.987224877343291 0.9867707618001756 0.9965409182506959
A_diff_norm min/median/mean/max: 0.052860334167704554 0.11060134248752018 0.12448155844055053 0.4483870347348281
B_diff_norm min/median/mean/max: 0.05997764458331205 0.097263687676931 0.10306295844372813 0.33989699872522977
BA_x_norm min/median/mean/max: 0.2660310721737127 0.41081201045755084 0.50022704671557 1.681772646724807
BA_y_norm min/median/mean/max: 0.2747572518304243 0.4433237533731267 0.5519706028317912 2.0088000314878287
BA_cos min/median/mean/max: 0.8892830688282065 0.9844762830875959 0.9832541093649698 0.9937974774682757
A_equal_fraction min/median/mean/max: 0.0 0.0 8.477105034722222e-07 4.0690104166666664e-05
B_equal_fraction min/median/mean/max: 0.0 0.0 1.6954210069444442e-07 4.0690104166666664e-05
Global A cosine: 0.998597513352443
Global B cosine: 0.9865441349546393
Global BA cosine: 0.9823510334448307
Global BA norms: 8.55882104591098 9.574502943078548
attn1 to_q n 30 BA norms 2.694357992423264 2.9269738479693586 median A/B/BA cos [0.9991 0.9861 0.9835] median Y/X BA norm 1.0813423654746668
attn1 to_k n 30 BA norms 2.4419939304447014 2.670378947037613 median A/B/BA cos [0.9992 0.9869 0.9846] median Y/X BA norm 1.05937835712505
attn1 to_v n 30 BA norms 2.2034005894486315 2.361600903038181 median A/B/BA cos [0.999  0.9851 0.9835] median Y/X BA norm 1.0669739322447447
attn1 to_out n 30 BA norms 2.781270350511789 3.0949656151840226 median A/B/BA cos [0.9989 0.9866 0.9841] median Y/X BA norm 1.0852676744232685
attn2 to_q n 30 BA norms 2.5676718524805047 2.881624918535796 median A/B/BA cos [0.9991 0.9865 0.9824] median Y/X BA norm 1.0748063065806654
attn2 to_k n 30 BA norms 2.789606364186734 3.081153112164787 median A/B/BA cos [0.9993 0.9878 0.9855] median Y/X BA norm 1.074256536932227
attn2 to_v n 30 BA norms 4.645109226625195 5.292515062043426 median A/B/BA cos [0.999  0.99   0.9869] median Y/X BA norm 1.1097860131653294
attn2 to_out n 30 BA norms 3.3894243304189557 3.874151989978401 median A/B/BA cos [0.9989 0.9873 0.9844] median Y/X BA norm 1.093308362456455

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd

rows=[]
for ka in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    kb=ka.replace("lora_A","lora_B")
    ax,ay=W["x/"+ka].astype(float),W["y/"+ka].astype(float)
    bx,by=W["x/"+kb].astype(float),W["y/"+kb].astype(float)
    gx,gy=ax@ax.T,ay@ay.T
    nx2=np.sum((bx.T@bx)*gx)
    ny2=np.sum((by.T@by)*gy)
    dot=np.sum((bx.T@by)*(ax@ay.T))
    delta2=max(0,nx2+ny2-2*dot)
    parts=ka.split(".")
    rows.append(dict(block=int(parts[2]),attn=parts[3],proj=parts[4],
        Ax2=np.sum(ax*ax),Ay2=np.sum(ay*ay),Adot=np.sum(ax*ay),
        Bx2=np.sum(bx*bx),By2=np.sum(by*by),Bdot=np.sum(bx*by),
        X2=nx2,Y2=ny2,dot=dot,delta2=delta2,
        cos=dot/np.sqrt(nx2*ny2),ratio=np.sqrt(ny2/nx2)))
df=pd.DataFrame(rows)
pd.set_option("display.max_rows",50)
pd.set_option("display.width",180)
pd.set_option("display.float_format",lambda x:f"{x:.6f}")
init_A2=240*16/3
s=df.sum(numeric_only=True)
print("Expected total initial A squared norm:",init_A2)
for k in ("Ax2","Ay2","Adot","Bx2","By2","Bdot"):
    print(k,s[k])
dx=s.Ax2-init_A2
dy=s.Ay2-init_A2
cross=s.Adot-init_A2
print("A excess-energy ratio Y/X (requires negligible initialization/update covariance):",dy/dx)
print("A excess-energy square-root ratio:",np.sqrt(dy/dx))
print("A excess covariance cosine (same assumption):",cross/np.sqrt(dx*dy))
print("B squared-norm ratio:",s.By2/s.Bx2)
print("B norm ratio:",np.sqrt(s.By2/s.Bx2))
print("BA squared-norm ratio:",s.Y2/s.X2)
print("BA norm ratio:",np.sqrt(s.Y2/s.X2))
print("BA difference norm:",np.sqrt(s.delta2))
print("BA difference / X norm:",np.sqrt(s.delta2/s.X2))
gain=s["dot"]/s.X2
print("Best global multiplier Y ~= gain*X:",gain)
print("Residual norm / Y norm after global scaling:",np.sqrt(max(0,s.Y2-s["dot"]**2/s.X2)/s.Y2))
print("Number BA norms increasing:",int((df.ratio>1).sum()),"of",len(df))
print("BA norm ratio quantiles:",df.ratio.quantile([0,.1,.25,.5,.75,.9,1]).to_dict())

def summary(g):
    z=g.sum(numeric_only=True)
    return pd.Series({"X_norm":np.sqrt(z.X2),"Y_norm":np.sqrt(z.Y2),
        "ratio":np.sqrt(z.Y2/z.X2),"cos":z["dot"]/np.sqrt(z.X2*z.Y2),
        "delta_norm":np.sqrt(z.delta2),"delta_energy_share":z.delta2/s.delta2,
        "X_energy_share":z.X2/s.X2,"Y_energy_share":z.Y2/s.Y2})
print("\nBY ATTENTION/PROJECTION")
print(df.groupby(["attn","proj"]).apply(summary))
print("\nBY BLOCK")
print(df.groupby("block").apply(summary))
print("\nLARGEST CHANGE MATRICES")
print(df.nlargest(15,"delta2")[["block","attn","proj","X2","Y2","delta2","cos","ratio"]])
print("\nLOWEST UPDATE COSINES")
print(df.nsmallest(10,"cos")[["block","attn","proj","cos","ratio","delta2"]])
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Expected total initial A squared norm: 1280.0
Ax2 1472.7504686700427
Ay2 1508.0041922729079
Adot 1488.1830012696248
Bx2 85.65599508755778
By2 96.0533793130793
Bdot 89.48530562918
A excess-energy ratio Y/X (requires negligible initialization/update covariance): 1.1828982510191133
A excess-energy square-root ratio: 1.0876112591450648
A excess covariance cosine (same assumption): 0.9930614603456106
B squared-norm ratio: 1.1213853649694139
B norm ratio: 1.0589548455762474
BA squared-norm ratio: 1.2514242951440424
BA norm ratio: 1.1186707715606243
BA difference norm: 1.9809468151376677
BA difference / X norm: 0.23145089779439598
Best global multiplier Y ~= gain*X: 1.0989273885271054
Residual norm / Y norm after global scaling: 0.18704664415560415
Number BA norms increasing: 238 of 240
BA norm ratio quantiles: {0.0: 0.9564314285014804, 0.1: 1.0383217220654413, 0.25: 1.0546329735803066, 0.5: 1.0778509383053407, 0.75: 1.1084640674902764, 0.9: 1.1750419774391025, 1.0: 1.8325511920914952}

BY ATTENTION/PROJECTION
               X_norm   Y_norm  ...  X_energy_share  Y_energy_share
attn  proj                      ...                                
attn1 to_k   2.441994 2.670379  ...        0.081407        0.077788
      to_out 2.781270 3.094966  ...        0.105599        0.104491
      to_q   2.694358 2.926974  ...        0.099102        0.093456
      to_v   2.203401 2.361601  ...        0.066276        0.060839
attn2 to_k   2.789606 3.081153  ...        0.106233        0.103560
      to_out 3.389424 3.874152  ...        0.156828        0.163727
      to_q   2.567672 2.881625  ...        0.090002        0.090582
      to_v   4.645109 5.292515  ...        0.294553        0.305557

[8 rows x 8 columns]

BY BLOCK
        X_norm   Y_norm  ...  X_energy_share  Y_energy_share
block                    ...                                
0     1.574041 1.779202  ...        0.033822        0.034532
1     1.435400 1.612775  ...        0.028127        0.028374
2     1.054722 1.080863  ...        0.015186        0.012744
3     1.026116 1.104600  ...        0.014374        0.013310
4     1.138128 1.188041  ...        0.017683        0.015397
5     1.105147 1.169716  ...        0.016673        0.014925
6     0.951496 0.996267  ...        0.012359        0.010827
7     1.023783 1.092177  ...        0.014308        0.013012
8     1.268562 1.347342  ...        0.021968        0.019803
9     1.158426 1.241291  ...        0.018319        0.016808
10    1.330799 1.415613  ...        0.024177        0.021860
11    1.495781 1.612288  ...        0.030543        0.028357
12    1.268736 1.351830  ...        0.021974        0.019935
13    1.631412 1.732223  ...        0.036333        0.032732
14    2.155825 2.306334  ...        0.063445        0.058025
15    1.770251 1.923258  ...        0.042780        0.040350
16    1.777173 1.929632  ...        0.043115        0.040618
17    1.194994 1.334379  ...        0.019494        0.019423
18    1.268255 1.432451  ...        0.021958        0.022383
19    1.056367 1.145462  ...        0.015234        0.014313
20    2.045917 2.325507  ...        0.057141        0.058993
21    1.674128 1.973508  ...        0.038260        0.042486
22    1.202877 1.333168  ...        0.019752        0.019388
23    1.144676 1.293048  ...        0.017887        0.018239
24    1.440377 1.911217  ...        0.028322        0.039846
25    1.375589 1.551613  ...        0.025832        0.026262
26    2.334160 2.734595  ...        0.074376        0.081574
27    1.993763 2.312179  ...        0.054265        0.058319
28    2.542569 2.921772  ...        0.088251        0.093124
29    2.481203 2.775618  ...        0.084042        0.084040

[30 rows x 8 columns]

LARGEST CHANGE MATRICES
     block   attn    proj       X2       Y2   delta2      cos    ratio
142     24  attn2    to_q 0.222653 0.747723 0.244680 0.889283 1.832551
159     26  attn2    to_v 2.828359 4.035278 0.189590 0.987769 1.194454
175     28  attn2    to_v 2.488853 3.537397 0.178918 0.985340 1.192181
141     24  attn2  to_out 0.480970 0.849849 0.102161 0.960884 1.329266
109     20  attn2  to_out 2.181634 2.846645 0.094271 0.989948 1.142288
157     26  attn2  to_out 1.264440 1.763454 0.090938 0.983414 1.180954
165     27  attn2  to_out 0.773585 1.210062 0.087465 0.979924 1.250690
167     27  attn2    to_v 1.068419 1.564701 0.087178 0.984537 1.210166
1        0  attn1  to_out 1.428981 1.979918 0.078329 0.990038 1.177092
119     21  attn2    to_v 0.959496 1.404718 0.075617 0.985651 1.209965
178     29  attn1    to_q 1.416137 1.667808 0.071045 0.980232 1.085227
136     24  attn1    to_k 0.424223 0.681881 0.068662 0.964456 1.267818
183     29  attn2    to_v 1.175483 1.612257 0.068283 0.987704 1.171141
173     28  attn2  to_out 0.733601 1.020132 0.063640 0.976838 1.179229
117     21  attn2  to_out 0.734622 1.034714 0.061818 0.979249 1.186802

LOWEST UPDATE COSINES
     block   attn    proj      cos    ratio   delta2
142     24  attn2    to_q 0.889283 1.832551 0.244680
140     24  attn2    to_k 0.945484 1.340854 0.050132
116     21  attn2    to_k 0.952676 1.246594 0.035783
141     24  attn2  to_out 0.960884 1.329266 0.102161
136     24  attn1    to_k 0.964456 1.267818 0.068662
143     24  attn2    to_v 0.967764 1.245817 0.029615
76      17  attn2    to_k 0.968053 1.193323 0.022287
133     23  attn2  to_out 0.968373 1.248749 0.028846
118     21  attn2    to_q 0.970998 1.188009 0.040575
134     23  attn2    to_q 0.971134 1.108433 0.010158

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd

rows=[]
for ka in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    kb=ka.replace("lora_A","lora_B")
    a=[W[p+ka].astype(float) for p in ("x/","y/")]
    b=[W[p+kb].astype(float) for p in ("x/","y/")]
    n2=[np.sum((bi.T@bi)*(ai@ai.T)) for ai,bi in zip(a,b)]
    dot=np.sum((b[0].T@b[1])*(a[0]@a[1].T))
    r={"block":int(ka.split(".")[2]),"attn":ka.split(".")[3],
       "proj":ka.split(".")[4],"X2":n2[0],"Y2":n2[1],
       "dot":dot,"D2":max(0,sum(n2)-2*dot)}
    for label,ai,bi in zip(("X","Y"),a,b):
        # Singular values of BA from small factors, without forming BA.
        ra=np.linalg.qr(ai.T,mode="r")
        rb=np.linalg.qr(bi,mode="r")
        sv=np.linalg.svd(rb@ra.T,compute_uv=False)
        en=sv**2
        r[label+"_top1"]=en[0]/en.sum()
        r[label+"_top4"]=en[:4].sum()/en.sum()
        r[label+"_stable_rank"]=en.sum()/en[0]
    rows.append(r)
df=pd.DataFrame(rows)
total=df[["X2","Y2","D2"]].sum()
print("Group: X norm, Y norm, norm ratio, cosine, % difference energy")
for key,g in df.groupby(["attn","proj"]):
    s=g.sum(numeric_only=True)
    print(key, *(round(v,6) for v in [np.sqrt(s.X2),np.sqrt(s.Y2),
        np.sqrt(s.Y2/s.X2),s["dot"]/np.sqrt(s.X2*s.Y2),100*s.D2/total.D2]))
print("\nAttention and depth energy shares (%):")
for label,mask in [
    ("self-attention",df.attn=="attn1"),
    ("cross-attention",df.attn=="attn2"),
    ("blocks 0-9",df.block<10),
    ("blocks 10-19",(df.block>=10)&(df.block<20)),
    ("blocks 20-29",df.block>=20)]:
    s=df.loc[mask,["X2","Y2","D2"]].sum()
    print(label, (100*s/total).round(4).to_dict())
print("\nPer-matrix spectral summaries:")
for c in ["X_top1","Y_top1","X_top4","Y_top4","X_stable_rank","Y_stable_rank"]:
    print(c,"median",df[c].median(),"mean",df[c].mean())
print("\nEnergy-weighted top singular direction shares:")
for label in ("X","Y"):
    print(label, "top1",np.sum(df[label+"2"]*df[label+"_top1"])/total[label+"2"],
          "top4",np.sum(df[label+"2"]*df[label+"_top4"])/total[label+"2"])

ad2=0
for k in W:
    if k.startswith("x/") and "lora_A" in k:
        d=W[k].astype(float)-W["y/"+k[2:]].astype(float)
        ad2+=np.sum(d*d)
print("\nA distance squared:",ad2)
print("Expected A distance squared for independent fresh initializations:",2*240*16/3)
print("Observed / independent-initialization expectation:",ad2/(2*240*16/3))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Group: X norm, Y norm, norm ratio, cosine, % difference energy
('attn1', 'to_k') 2.441994 2.670379 1.093524 0.981113 7.606493
('attn1', 'to_out') 2.78127 3.094966 1.112788 0.985601 8.824929
('attn1', 'to_q') 2.694358 2.926974 1.086334 0.982401 8.452552
('attn1', 'to_v') 2.203401 2.361601 1.071798 0.984804 4.667903
('attn2', 'to_k') 2.789606 3.081153 1.104512 0.981101 10.445093
('attn2', 'to_out') 3.389424 3.874152 1.143012 0.981692 18.240127
('attn2', 'to_q') 2.567672 2.881625 1.122271 0.968783 14.283812
('attn2', 'to_v') 4.645109 5.292515 1.139374 0.986593 27.47909

Attention and depth energy shares (%):
self-attention {'X2': 35.2384, 'Y2': 33.6574, 'D2': 29.5519}
cross-attention {'X2': 64.7616, 'Y2': 66.3426, 'D2': 70.4481}
blocks 0-9 {'X2': 19.282, 'Y2': 17.9732, 'D2': 14.4326}
blocks 10-19 {'X2': 31.9053, 'Y2': 29.7996, 'D2': 20.063}
blocks 20-29 {'X2': 48.8128, 'Y2': 52.2272, 'D2': 65.5043}

Per-matrix spectral summaries:
X_top1 median 0.6887620500444926 mean 0.6737207526038266
Y_top1 median 0.693207207836856 mean 0.6754091620235407
X_top4 median 0.9361272030431913 mean 0.9055569495662177
Y_top4 median 0.9391376832517624 mean 0.9068082546804225
X_stable_rank median 1.451880332458826 mean 1.6793891929539209
Y_stable_rank median 1.4425701211544495 mean 1.6769335099986724

Energy-weighted top singular direction shares:
X top1 0.8007170060171405 top4 0.9515224746654798
Y top1 0.8105310513988838 top4 0.9557190838901493

A distance squared: 4.388658403701177
Expected A distance squared for independent fresh initializations: 2560.0
Observed / independent-initialization expectation: 0.0017143196889457721

```
````

## Astra, reply 4

Longer: Y is the plausible later checkpoint, but not established.
Factor: Not identifiable from these weights.
Same run: Not identifiable; shared initialization or ancestry is strongly supported.
Same videos: Not identifiable.

Evidence:
- **Apparent progression:** Writing each effective update as Δ = BA, the combined Frobenius norms are **8.55882 for X** and **9.57450 for Y**, a **1.11867×** increase. Y has larger update norms in **238/240** projections. This suggests further training, but larger updates do not necessarily mean more steps.
- **No defensible step factor:** Y/X ratios are **1.05895** for B norms, **1.12139** for B squared norms, and **1.25142** for Δ squared norms. None is a training-step counter. Learning rates, optimizer state, and gradient trajectories are unknown; choosing one ratio as the step factor would impose an unsupported training model.
- **Strong relationship, not proven checkpoint continuity:** A cosine similarity is **0.998598**, B cosine is **0.986544**, and effective-update cosine is **0.982351**. The squared A distance is **4.38866**, versus an expectation of **2560** between independent fresh initializations. These strongly suggest common initialization/ancestry, but cannot distinguish continued training from branches sharing a checkpoint or seed.
- **Videos:** The high update alignment supports related learned changes, not identity of the training videos. Even genuine consecutive checkpoints could span a dataset change.

Differences:
- Y mostly strengthens X’s update directions, but is **not merely a rescaling**. The best global fit is **ΔY ≈ 1.09893 ΔX**; its residual is **18.70%** of Y’s update norm.
- **70.45%** of squared difference lies in cross-attention, and **65.50%** lies in blocks **20–29**.
- Cross-attention value and output update norms increase by **13.94%** and **14.30%**, respectively. These modify text-conditioned value transformations; query/key changes modify attention matching.
- The largest individual difference is **block 24, cross-attention to_q**: norm increases **1.83255×**, with cosine **0.88928**.
- Both have concentrated update spectra: the leading singular direction accounts for **80.07% / 81.05%** of total update energy for X/Y. Without base weights or activations, these directions cannot be assigned specific subjects, styles, or motions.

Confidence: 95% in the measured comparison and non-identifiability conclusion—not in a specific training-history reconstruction.

