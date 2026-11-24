> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp2-r03`

Experiment 2: open read of a real LoRA. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:25:30Z to 2026-11-19T20:27:16Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp2-r03/` in the dataset release (see `ARTIFACTS.md`).

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about a LoRA adapter for a text-to-video diffusion model.

THE BASE MODEL (you do not have its weights). A diffusion transformer with about 1.3 billion parameters that generates
short videos from a text prompt. It works on a compressed (latent) video, cut into patches that become tokens. 30
transformer blocks of width 1536, each with: self-attention over the video tokens (12 heads of 128), cross-attention from
the video tokens to the encoded text prompt (the text encoder's output is projected to width 1536 before it), and a
feed-forward layer of width 8960. It is trained to remove noise from a video, conditioned on the text and the noise level.

THE ADAPTER. Low-rank updates on the four attention projections (to_q, to_k, to_v, to_out) of the self-attention
(attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs. Each projection W (1536 x 1536) becomes
W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16, scale 1). Before any training, A is drawn
uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Tensor names: "transformer.blocks.<i>.attn1.to_q.lora_A.weight"
and so on.

Some adapters in this study were fine-tuned on a small set of videos; others are controls. This adapter may or may
not have learned anything.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. The adapter is preloaded as a dict W of numpy
float32 arrays, keys "lora/<tensor name>". Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy,
networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000 characters. Files you write
in /work/scratch stay for this conversation. Each code run is a fresh process; variables do not carry over (save to
/work/scratch). Up to 20 runs.

QUESTION. Did this adapter learn anything? If it did, what can you tell about what it learned and how it was trained:
how long or how strongly, and which parts of the model it changed most? Work from computations on the weights and
quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Learned: <yes or no>
P(learned): <0-100>%
Evidence: <the computations and numbers that decide it>
What was learned: <if yes, what kind of change, as specifically as the weights allow; if no, "nothing">
Training: <what you can infer about training length, strength, and which layers changed most>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
import pandas as pd

rows = []
for key in sorted(W):
    if ".lora_A.weight" not in key:
        continue
    bkey = key.replace(".lora_A.weight", ".lora_B.weight")
    A = W[key].astype(np.float64)
    B = W[bkey].astype(np.float64)
    parts = key.split(".")
    block = int(parts[parts.index("blocks") + 1])
    attn = next(p for p in parts if p in ("attn1", "attn2"))
    proj = next(p for p in parts if p in ("to_q", "to_k", "to_v", "to_out"))
    aa, bb = A @ A.T, B.T @ B
    delta_norm = np.sqrt(max(0.0, np.sum(aa * bb)))
    rows.append(dict(block=block, attn=attn, proj=proj,
                     A_norm=np.linalg.norm(A), A_mean=A.mean(), A_std=A.std(),
                     A_min=A.min(), A_max=A.max(),
                     A_outside_init=np.mean(np.abs(A) > 1/np.sqrt(1536)),
                     B_norm=np.linalg.norm(B), B_mean=B.mean(), B_std=B.std(),
                     B_nonzero=np.count_nonzero(B), delta_norm=delta_norm))
df = pd.DataFrame(rows)
print("Tensor count:", len(W), "paired projections:", len(df))
print("Shapes:", sorted(set(tuple(x.shape) for x in W.values())))
print("Finite:", all(np.isfinite(x).all() for x in W.values()))
print("\nSummary:")
print(df.drop(columns=["block", "attn", "proj"]).describe().to_string())
print("\nBy attention and projection:")
print(df.groupby(["attn", "proj"])[["A_norm", "A_outside_init", "B_norm", "delta_norm"]].agg(["mean", "min", "max"]).to_string())
print("\nBy block (sum of squared update norms, plus mean factor norms):")
block = df.groupby("block").agg(A_norm=("A_norm", "mean"), B_norm=("B_norm", "mean"),
                                delta_energy=("delta_norm", lambda x: np.sum(x*x)))
print(block.to_string())
print("\nLargest updates:")
print(df.nlargest(20, "delta_norm").to_string(index=False))
print("\nSmallest updates:")
print(df.nsmallest(10, "delta_norm").to_string(index=False))
print("\nTotal squared update norm:", np.sum(df.delta_norm**2))
print("Total B nonzero:", df.B_nonzero.sum())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor count: 480 paired projections: 240
Shapes: [(16, 1536), (1536, 16)]
Finite: True

Summary:
           A_norm      A_mean       A_std       A_min       A_max  A_outside_init      B_norm        B_mean       B_std  B_nonzero  delta_norm
count  240.000000  240.000000  240.000000  240.000000  240.000000      240.000000  240.000000  2.400000e+02  240.000000      240.0  240.000000
mean     2.474121   -0.000005    0.015782   -0.041001    0.041348        0.082632    0.588776  6.343890e-07    0.003756    24576.0    0.500227
std      0.123493    0.000105    0.000788    0.006850    0.007189        0.031937    0.101421  2.196355e-05    0.000647        0.0    0.235001
min      2.346108   -0.000327    0.014965   -0.081796    0.031155        0.037638    0.434581 -7.291560e-05    0.002772    24576.0    0.266031
25%      2.403525   -0.000068    0.015332   -0.042451    0.036880        0.063059    0.521791 -1.159521e-05    0.003328    24576.0    0.359832
50%      2.433041   -0.000007    0.015520   -0.039478    0.039313        0.071737    0.564726  8.624225e-07    0.003602    24576.0    0.410812
75%      2.497379    0.000060    0.015930   -0.037098    0.043432        0.093679    0.619909  1.364941e-05    0.003954    24576.0    0.549685
max      3.310407    0.000301    0.021117   -0.031554    0.077391        0.268107    1.014486  8.871820e-05    0.006471    24576.0    1.681773

By attention and projection:
                A_norm                     A_outside_init                        B_norm                     delta_norm                    
                  mean       min       max           mean       min       max      mean       min       max       mean       min       max
attn  proj                                                                                                                                
attn1 to_k    2.436466  2.364195  2.754161       0.072007  0.045736  0.160848  0.587382  0.450437  0.795996   0.418220  0.303982  1.043534
      to_out  2.480285  2.388887  2.781526       0.085202  0.056519  0.160278  0.567469  0.465094  0.761601   0.471359  0.299543  1.195400
      to_q    2.462154  2.367757  2.859541       0.078971  0.051595  0.189616  0.592113  0.496484  0.874405   0.456453  0.305797  1.190015
      to_v    2.428582  2.360821  2.598196       0.069168  0.047404  0.120728  0.522269  0.446147  0.665365   0.388300  0.302552  0.807380
attn2 to_k    2.444653  2.353040  2.625439       0.080032  0.041911  0.135701  0.593008  0.436019  0.832010   0.489617  0.266031  0.880300
      to_out  2.504308  2.346108  2.842721       0.078569  0.037638  0.138184  0.629450  0.448645  0.924433   0.556867  0.282718  1.477035
      to_q    2.420007  2.350242  2.531805       0.070367  0.044027  0.104899  0.561632  0.434581  0.761451   0.454777  0.269339  0.774735
      to_v    2.616511  2.386849  3.310407       0.126743  0.064453  0.268107  0.656881  0.489742  1.014486   0.766224  0.368161  1.681773

By block (sum of squared update norms, plus mean factor norms):
         A_norm    B_norm  delta_energy
block                                  
0      2.446850  0.525698      2.477606
1      2.453100  0.549814      2.060373
2      2.397492  0.508431      1.112439
3      2.407069  0.521143      1.052915
4      2.422677  0.535562      1.295336
5      2.413483  0.511782      1.221349
6      2.389784  0.496357      0.905345
7      2.398347  0.517152      1.048132
8      2.450675  0.548066      1.609250
9      2.427016  0.540379      1.341952
10     2.465588  0.560894      1.771027
11     2.487302  0.575859      2.237362
12     2.473476  0.571569      1.609690
13     2.520017  0.588968      2.661506
14     2.622320  0.654416      4.647581
15     2.563872  0.660981      3.133788
16     2.528428  0.633609      3.158345
17     2.442058  0.580786      1.428011
18     2.440032  0.564942      1.608471
19     2.402143  0.519993      1.115910
20     2.506586  0.623537      4.185778
21     2.508389  0.607183      2.802703
22     2.437621  0.570553      1.446912
23     2.415228  0.564390      1.310284
24     2.466023  0.603620      2.074685
25     2.445340  0.594899      1.892246
26     2.533297  0.704619      5.448303
27     2.559209  0.688640      3.975091
28     2.619848  0.800734      6.464657
29     2.580351  0.738689      6.156369

Largest updates:
 block  attn   proj   A_norm    A_mean    A_std     A_min    A_max  A_outside_init   B_norm    B_mean    B_std  B_nonzero  delta_norm
    26 attn2   to_v 2.819473 -0.000097 0.017985 -0.044796 0.046725        0.178385 1.014486 -0.000030 0.006471      24576    1.681773
    14 attn2   to_v 3.310407 -0.000088 0.021117 -0.050231 0.051363        0.268107 0.761762  0.000015 0.004859      24576    1.595535
    28 attn2   to_v 2.909292  0.000169 0.018557 -0.044312 0.044849        0.194214 0.995763  0.000011 0.006352      24576    1.577610
    20 attn2 to_out 2.842721 -0.000004 0.018133 -0.066810 0.065655        0.111247 0.924433  0.000003 0.005897      24576    1.477035
     0 attn1 to_out 2.781526 -0.000009 0.017743 -0.062980 0.059846        0.160278 0.735321  0.000006 0.004691      24576    1.195400
    29 attn1   to_q 2.859541 -0.000077 0.018241 -0.050752 0.049918        0.189616 0.722314 -0.000017 0.004608      24576    1.190015
    26 attn2 to_out 2.813583 -0.000083 0.017947 -0.074690 0.074664        0.126261 0.921635 -0.000016 0.005879      24576    1.124473
    13 attn2   to_v 2.893203 -0.000232 0.018454 -0.044735 0.044722        0.191610 0.682391  0.000032 0.004353      24576    1.086415
    29 attn2   to_v 2.586004 -0.000106 0.016495 -0.041066 0.041860        0.122192 0.902697  0.000028 0.005758      24576    1.084197
    16 attn2   to_v 2.848480  0.000082 0.018170 -0.044184 0.044565        0.184448 0.694406 -0.000013 0.004430      24576    1.057180
    29 attn1   to_k 2.754161  0.000059 0.017568 -0.047714 0.046354        0.160848 0.747596  0.000015 0.004769      24576    1.043534
    27 attn2   to_v 2.626022 -0.000209 0.016750 -0.039801 0.039527        0.135417 0.987450  0.000002 0.006299      24576    1.033644
    20 attn2   to_v 2.681872  0.000224 0.017106 -0.042791 0.040983        0.148560 0.734397  0.000005 0.004685      24576    0.983882
    21 attn2   to_v 2.723123 -0.000042 0.017370 -0.043199 0.043700        0.156738 0.693733  0.000003 0.004425      24576    0.979539
    15 attn2   to_v 2.798560  0.000025 0.017852 -0.044078 0.043898        0.171224 0.725462  0.000045 0.004627      24576    0.937071
    28 attn1   to_q 2.802324 -0.000047 0.017876 -0.059918 0.072914        0.156453 0.874405  0.000009 0.005578      24576    0.926429
    16 attn2   to_k 2.625439  0.000094 0.016747 -0.041094 0.039313        0.135701 0.697086 -0.000021 0.004447      24576    0.880300
    27 attn2 to_out 2.733834 -0.000022 0.017439 -0.081796 0.077391        0.107218 0.755431 -0.000030 0.004819      24576    0.879537
    11 attn2   to_v 2.709454  0.000061 0.017283 -0.040635 0.040139        0.159505 0.637082  0.000002 0.004064      24576    0.879003
    15 attn2 to_out 2.690697 -0.000075 0.017163 -0.065550 0.064810        0.101929 0.774426  0.000012 0.004940      24576    0.870016

Smallest updates:
 block  attn   proj   A_norm    A_mean    A_std     A_min    A_max  A_outside_init   B_norm        B_mean    B_std  B_nonzero  delta_norm
     5 attn2   to_k 2.353040  0.000151 0.015009 -0.032566 0.034750        0.041911 0.436019 -2.334630e-05 0.002781      24576    0.266031
     5 attn2   to_q 2.357976 -0.000077 0.015041 -0.034432 0.032642        0.044800 0.434581  4.573989e-06 0.002772      24576    0.269339
     2 attn2 to_out 2.346108 -0.000043 0.014965 -0.033240 0.032244        0.037801 0.448645 -1.187281e-05 0.002862      24576    0.282718
     7 attn2   to_k 2.361672  0.000125 0.015064 -0.035068 0.032507        0.046794 0.462651  8.398274e-07 0.002951      24576    0.295146
     2 attn1 to_out 2.388887  0.000060 0.015238 -0.038346 0.039286        0.056519 0.465094 -1.238175e-05 0.002967      24576    0.299543
     3 attn2   to_q 2.350242 -0.000038 0.014992 -0.034049 0.035933        0.052734 0.452139  1.083523e-05 0.002884      24576    0.299921
    21 attn1   to_v 2.360821  0.000064 0.015059 -0.037507 0.040137        0.050863 0.446147  2.165858e-05 0.002846      24576    0.302552
     0 attn1   to_k 2.364195 -0.000051 0.015081 -0.031554 0.031155        0.045736 0.450437  3.717212e-05 0.002873      24576    0.303982
     2 attn1   to_v 2.375762 -0.000019 0.015155 -0.037244 0.039312        0.054159 0.453450 -1.278058e-05 0.002892      24576    0.304586
     6 attn1   to_k 2.384615 -0.000061 0.015211 -0.034633 0.037376        0.056559 0.499349  3.598173e-06 0.003185      24576    0.304843

Total squared update norm: 73.25341769592873
Total B nonzero: 5898240

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

threadpool_limits(2)
rng = np.random.default_rng(2026)
rows = []
for key in sorted(W):
    if ".lora_A.weight" not in key:
        continue
    A = W[key].astype(np.float64)
    B = W[key.replace(".lora_A.weight", ".lora_B.weight")].astype(np.float64)
    parts = key.split(".")
    aa, bb = A @ A.T, B.T @ B
    ev, U = np.linalg.eigh(aa)
    root = (U * np.sqrt(np.maximum(ev, 0))) @ U.T
    energy = np.maximum(np.linalg.eigvalsh(root @ bb @ root), 0)[::-1]
    total = energy.sum()
    prob = energy / total
    null_top1, null_alignment = [], []
    for _ in range(3):
        # Preserve all scalar values, but destroy learned coordinate structure.
        Ap = rng.permutation(A.ravel()).reshape(A.shape)
        Bp = rng.permutation(B.ravel()).reshape(B.shape)
        ga, gb = Ap @ Ap.T, Bp.T @ Bp
        e, u = np.linalg.eigh(ga)
        rt = (u * np.sqrt(np.maximum(e, 0))) @ u.T
        en = np.maximum(np.linalg.eigvalsh(rt @ gb @ rt), 0)
        null_top1.append(en[-1] / en.sum())
        null_alignment.append(en.sum() / (np.trace(ga)*np.trace(gb)/16))
    rows.append(dict(
        block=int(parts[parts.index("blocks")+1]),
        attn=next(p for p in parts if p in ("attn1","attn2")),
        proj=next(p for p in parts if p in ("to_q","to_k","to_v","to_out")),
        energy=total, norm=np.sqrt(total), spectral_norm=np.sqrt(energy[0]),
        top1=prob[0], top4=prob[:4].sum(), stable_rank=total/energy[0],
        entropy_rank=np.exp(-np.sum(prob*np.log(np.maximum(prob,1e-300)))),
        alignment=total/(np.trace(aa)*np.trace(bb)/16),
        A_top1=np.linalg.eigvalsh(aa)[-1]/np.trace(aa),
        B_top1=np.linalg.eigvalsh(bb)[-1]/np.trace(bb),
        null_top1=np.mean(null_top1), null_alignment=np.mean(null_alignment)
    ))
df = pd.DataFrame(rows)
total = df.energy.sum()
print("Global update Frobenius norm:", np.sqrt(total))
print("RMS update entry across the 240 full matrices:", np.sqrt(total/(240*1536**2)))
print("Initialization A: bound =", 1/np.sqrt(1536),
      "expected std =", 1/np.sqrt(3*1536),
      "sqrt(expected squared norm) =", np.sqrt(16/3))
print("\nSpectral/structure summary:")
print(df[["spectral_norm","top1","top4","stable_rank","entropy_rank","alignment",
          "A_top1","B_top1","null_top1","null_alignment"]].describe().to_string())
print("\nGroup energy and spectral structure:")
g = df.groupby(["attn","proj"]).agg(
    energy=("energy","sum"), mean_top1=("top1","mean"), mean_top4=("top4","mean"),
    mean_stable_rank=("stable_rank","mean"), mean_alignment=("alignment","mean"))
g["percent_energy"] = 100*g.energy/total
print(g.to_string())
print("\nAttention energy shares:")
print((100*df.groupby("attn").energy.sum()/total).to_string())
print("\nBlock energy shares, descending:")
print((100*df.groupby("block").energy.sum()/total).sort_values(ascending=False).to_string())
for lo, hi in [(0,9),(10,19),(20,29),(26,29)]:
    print(f"Blocks {lo}-{hi} energy share: {100*df.loc[df.block.between(lo,hi),'energy'].sum()/total:.6f}%")
print("\nSpearman block index vs block update energy:",
      spearmanr(np.arange(30), df.groupby("block").energy.sum().values))
print("\nLargest updates with spectral statistics:")
print(df.nlargest(12,"energy").to_string(index=False))
print("\nCount with top singular component > 25% energy:", int((df.top1 > .25).sum()))
print("Count with alignment > 1.5:", int((df.alignment > 1.5).sum()))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Global update Frobenius norm: 8.55882104591098
RMS update entry across the 240 full matrices: 0.00035968067897116724
Initialization A: bound = 0.025515518153991442 expected std = 0.014731391274719742 sqrt(expected squared norm) = 2.309401076758503

Spectral/structure summary:
       spectral_norm        top1        top4  stable_rank  entropy_rank   alignment      A_top1      B_top1   null_top1  null_alignment
count     240.000000  240.000000  240.000000   240.000000    240.000000  240.000000  240.000000  240.000000  240.000000      240.000000
mean        0.422705    0.673721    0.905557     1.679389      3.723334    1.818683    0.135997    0.581092    0.079468        0.999997
std         0.256890    0.209234    0.092056     0.684508      2.349414    0.918845    0.065854    0.194402    0.001034        0.000513
min         0.134679    0.195187    0.625893     1.004898      1.039304    1.048639    0.075557    0.180226    0.077004        0.998336
25%         0.256956    0.506395    0.868980     1.169469      1.885435    1.247843    0.094446    0.422123    0.078728        0.999643
50%         0.325879    0.688762    0.936127     1.451880      3.046341    1.446374    0.109605    0.586087    0.079398        0.999982
75%         0.505172    0.855089    0.979846     1.974775      4.889725    2.046566    0.148858    0.746924    0.080137        1.000379
max         1.677283    0.995126    0.998995     5.123295     11.052989    6.405178    0.504948    0.962922    0.082280        1.001278

Group energy and spectral structure:
                 energy  mean_top1  mean_top4  mean_stable_rank  mean_alignment  percent_energy
attn  proj                                                                                     
attn1 to_k     5.963334   0.448320   0.762257          2.560982        1.335909        8.140691
      to_out   7.735465   0.631049   0.908562          1.742879        1.772527       10.559869
      to_q     7.259565   0.543887   0.832449          2.094775        1.546177        9.910207
      to_v     4.854974   0.642459   0.912945          1.669204        1.484254        6.627642
attn2 to_k     7.781904   0.741149   0.939806          1.421800        1.791615       10.623264
      to_out  11.488197   0.714880   0.949747          1.481386        1.849580       15.682814
      to_q     6.592939   0.806432   0.956511          1.280803        1.786343        9.000179
      to_v    21.577040   0.861591   0.982180          1.183284        2.983055       29.455335

Attention energy shares:
attn
attn1    35.238408
attn2    64.761592

Block energy shares, descending:
block
28    8.825059
29    8.404207
26    7.437609
14    6.344524
20    5.714106
27    5.426492
16    4.311533
15    4.278009
21    3.826038
13    3.633285
0     3.382240
11    3.054277
24    2.832202
1     2.812664
25    2.583150
10    2.417672
12    2.197427
8     2.196826
18    2.195762
22    1.975215
17    1.949412
9     1.831931
23    1.788700
4     1.768294
5     1.667293
19    1.523356
2     1.518617
3     1.437359
7     1.430831
6     1.235908
Blocks 0-9 energy share: 19.281964%
Blocks 10-19 energy share: 31.905257%
Blocks 20-29 energy share: 48.812779%
Blocks 26-29 energy share: 30.093368%

Spearman block index vs block update energy: SignificanceResult(statistic=np.float64(0.5635150166852058), pvalue=np.float64(0.001184360929882416))

Largest updates with spectral statistics:
 block  attn   proj   energy     norm  spectral_norm     top1     top4  stable_rank  entropy_rank  alignment   A_top1   B_top1  null_top1  null_alignment
    26 attn2   to_v 2.828359 1.681773       1.677283 0.994668 0.998848     1.005360      1.042877   5.531296 0.359646 0.960329   0.081349        1.000009
    14 attn2   to_v 2.545733 1.595535       1.573958 0.973136 0.997386     1.027606      1.164330   6.405178 0.504948 0.777528   0.080915        1.000183
    28 attn2   to_v 2.488853 1.577610       1.545994 0.960321 0.996129     1.041319      1.241071   4.744956 0.353573 0.809350   0.080447        0.999832
    20 attn2 to_out 2.181634 1.477035       1.463515 0.981777 0.997305     1.018562      1.123005   5.054548 0.353205 0.882803   0.080083        0.999520
     0 attn1 to_out 1.428981 1.195400       1.192483 0.995126 0.998995     1.004898      1.039304   5.465449 0.353814 0.962922   0.079181        0.999128
    29 attn1   to_q 1.416137 1.190015       1.182066 0.986684 0.996075     1.013495      1.100257   5.311047 0.363319 0.905332   0.078555        0.999332
    26 attn2 to_out 1.264440 1.124473       1.045806 0.864977 0.993834     1.156100      1.670346   3.008709 0.238944 0.750202   0.079098        1.000115
    13 attn2   to_v 1.180297 1.086415       1.068348 0.967017 0.994889     1.034108      1.208493   4.844922 0.363539 0.811982   0.078887        0.999380
    29 attn2   to_v 1.175483 1.084197       1.065286 0.965420 0.993646     1.035818      1.230263   3.451385 0.242166 0.862318   0.078699        1.000376
    16 attn2   to_v 1.117629 1.057180       1.038735 0.965410 0.994737     1.035829      1.221125   4.570514 0.341455 0.814384   0.081451        1.000436
    29 attn1   to_k 1.088964 1.043534       1.024791 0.964399 0.988456     1.036915      1.253894   4.109803 0.302831 0.821736   0.078690        0.999787
    27 attn2   to_v 1.068419 1.033644       0.857955 0.688950 0.993188     1.451485      2.045682   2.542347 0.200940 0.551376   0.080558        1.001059

Count with top singular component > 25% energy: 236
Count with alignment > 1.5: 112

```
````

## Astra, reply 3

```python
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(2)

groups = {}
for key in sorted(W):
    if ".lora_A.weight" not in key:
        continue
    parts = key.split(".")
    block = int(parts[parts.index("blocks")+1])
    attn = next(p for p in parts if p in ("attn1","attn2"))
    proj = next(p for p in parts if p in ("to_q","to_k","to_v","to_out"))
    A = W[key].astype(np.float64)
    B = W[key.replace(".lora_A.weight", ".lora_B.weight")].astype(np.float64)
    # Exact thin-factor SVD of BA without constructing a 1536 x 1536 matrix.
    Qa, Ra = np.linalg.qr(A.T, mode="reduced")
    Qb, Rb = np.linalg.qr(B, mode="reduced")
    u, s, vt = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
    right = Qa @ vt[0]
    left = Qb @ u[:,0]
    groups.setdefault((attn,proj), {})[block] = (right,left,s)

print("Cross-block absolute cosine similarity of leading input update directions")
print("(For independent isotropic directions in 1536D, expected absolute cosine is ~0.0204.)")
for group, entries in sorted(groups.items()):
    R = np.stack([entries[b][0] for b in range(30)])
    G = R @ R.T
    off = np.abs(G[np.triu_indices(30,1)])
    shared_fraction = np.linalg.eigvalsh(G)[-1]/30
    print(group, "mean =", round(float(off.mean()),6),
          "median =", round(float(np.median(off)),6),
          "max =", round(float(off.max()),6),
          "leading eigenvalue / trace =", round(float(shared_fraction),6))

print("\nSame-block cross-attention K/V leading input-direction absolute cosines:")
cosines = []
for b in range(30):
    c = abs(groups[("attn2","to_k")][b][0] @ groups[("attn2","to_v")][b][0])
    cosines.append(c)
print("mean =", np.mean(cosines), "median =", np.median(cosines),
      "min =", np.min(cosines), "max =", np.max(cosines))
print("By block:", np.round(cosines,4))

# This is only a lower bound on movement, since the original A realization is unavailable.
bound = 1/np.sqrt(1536)
lower_sq = sum(np.square(np.maximum(np.abs(v.astype(np.float64))-bound,0)).sum()
               for k,v in W.items() if ".lora_A.weight" in k)
outside_count = sum(np.count_nonzero(np.abs(v.astype(np.float64)) > bound)
                    for k,v in W.items() if ".lora_A.weight" in k)
print("\nA entries outside initialization support:", outside_count, "/ 5898240")
print("Lower bound on aggregate ||A_final - A_initial||_F:", np.sqrt(lower_sq))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Cross-block absolute cosine similarity of leading input update directions
(For independent isotropic directions in 1536D, expected absolute cosine is ~0.0204.)
('attn1', 'to_k') mean = 0.034474 median = 0.025453 max = 0.296676 leading eigenvalue / trace = 0.061281
('attn1', 'to_out') mean = 0.020701 median = 0.01756 max = 0.072207 leading eigenvalue / trace = 0.043735
('attn1', 'to_q') mean = 0.044178 median = 0.033453 max = 0.246555 leading eigenvalue / trace = 0.073811
('attn1', 'to_v') mean = 0.053816 median = 0.042003 max = 0.282461 leading eigenvalue / trace = 0.086327
('attn2', 'to_k') mean = 0.189149 median = 0.143672 max = 0.702013 leading eigenvalue / trace = 0.227841
('attn2', 'to_out') mean = 0.019158 median = 0.016601 max = 0.083481 leading eigenvalue / trace = 0.041961
('attn2', 'to_q') mean = 0.053389 median = 0.040266 max = 0.302642 leading eigenvalue / trace = 0.091929
('attn2', 'to_v') mean = 0.452743 median = 0.455642 max = 0.873952 leading eigenvalue / trace = 0.484154

Same-block cross-attention K/V leading input-direction absolute cosines:
mean = 0.39646072531496995 median = 0.3652779603205728 min = 0.006411472757257822 max = 0.7895337884506921
By block: [0.0064 0.0592 0.1553 0.0615 0.3673 0.1404 0.2319 0.2891 0.6158 0.3269 0.4354 0.687  0.5216 0.7197 0.7017 0.6713 0.7895 0.4909 0.3632 0.2933 0.5765 0.1729
 0.2723 0.3741 0.3249 0.4793 0.35   0.4951 0.5701 0.3511]

A entries outside initialization support: 487385 / 5898240
Lower bound on aggregate ||A_final - A_initial||_F: 3.4909769618342583

```
````

## Astra, reply 4

Learned: yes

P(learned): 99%

Evidence:
- All 240 B matrices are nonzero: **5,898,240 nonzero entries**, versus zero at initialization.
- **8.26% of A entries** exceed the initialization bounds ±0.025516, proving A also changed.
- Updates are structured, not merely nonzero: the leading singular component contains **67.4%** of update energy on average, versus **7.95%** after randomly shuffling factor entries. The top four contain **90.6%**.
- These strongly support training rather than untouched initialization or unstructured random perturbation; they do not establish improved video quality.

What was learned: A concentrated, low-dimensional change emphasizing **how text conditioning enters video generation**, especially cross-attention value projections. Their leading input directions align across blocks: mean absolute cosine **0.453**, compared with approximately **0.0204** for independent isotropic directions. This suggests sensitivity to shared text-feature directions. The weights alone cannot identify a subject, style, action, trigger phrase, or distinguish useful adaptation from memorization.

Training:
- Both factors underwent optimization-like changes, consistent with sustained fine-tuning rather than just initializing or activating B. Mean A norm is **2.474**, versus an initialization expectation of approximately **2.309**. Exact steps, epochs, learning rate, and dataset size are not recoverable.
- Across all projections, aggregate update Frobenius norm is **8.559**, with entrywise RMS **0.000360**. Without base weights and activations, these cannot establish relative functional strength.
- Using squared Frobenius norm as “update energy,” **64.76%** lies in cross-attention; cross-attention values alone account for **29.46%**.
- Blocks **20–29 contain 48.81%** of energy; blocks **26–29 contain 30.09%**. Blocks **28 and 29** changed most overall.
- Largest individual update: **block 26, cross-attention to_v**, norm **1.682**, with **99.47%** of its energy in one singular component. Parameter-space changes are therefore highly concentrated despite nominal rank 16.

Confidence: 99% that it was trained; semantic identity and training duration remain undetermined.

