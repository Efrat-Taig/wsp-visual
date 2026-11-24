> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp2-r01`

Experiment 2: open read of a real LoRA. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T18:10:41Z to 2026-11-19T18:12:11Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp2-r01/` in the dataset release (see `ARTIFACTS.md`).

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
````

## Astra, reply 1

```python
import numpy as np
import pandas as pd
import re

print("Tensors:", len(W))
print("Shapes:", pd.Series([str(v.shape) for v in W.values()]).value_counts().to_dict())
rows = []
for key in sorted(W):
    if not key.endswith(".lora_A.weight"):
        continue
    bk = key.replace(".lora_A.weight", ".lora_B.weight")
    A = W[key].astype(np.float64)
    B = W[bk].astype(np.float64)
    m = re.search(r"blocks\.(\d+)\.(attn[12])\.(.*?)\.lora_A", key)
    block, attn, proj = int(m[1]), m[2], m[3]
    ga, gb = A @ A.T, B.T @ B
    delta_sq = max(0., np.sum(ga * gb))
    # The nonzero singular values of BA come from a small matrix.
    _, ra = np.linalg.qr(A.T, mode="reduced")
    _, rb = np.linalg.qr(B, mode="reduced")
    sv = np.linalg.svd(rb @ ra.T, compute_uv=False)
    rows.append(dict(
        block=block, attn=attn, proj=proj,
        A_norm=np.linalg.norm(A), A_mean=A.mean(), A_std=A.std(),
        A_min=A.min(), A_max=A.max(),
        A_outside=np.mean(np.abs(A) > 1/np.sqrt(1536)),
        B_norm=np.linalg.norm(B), B_mean=B.mean(), B_std=B.std(),
        B_nonzero=np.count_nonzero(B), B_maxabs=np.abs(B).max(),
        delta_norm=np.sqrt(delta_sq), delta_spec=sv[0],
        stable_rank=delta_sq/sv[0]**2 if sv[0] else 0.,
        top1_energy=sv[0]**2/delta_sq if delta_sq else 0.,
        top4_energy=np.sum(sv[:4]**2)/delta_sq if delta_sq else 0.,
    ))
df = pd.DataFrame(rows)
print("Pairs:", len(df), "Nonfinite tensors:", sum(not np.isfinite(v).all() for v in W.values()))
print("Initialization: A bound =", 1/np.sqrt(1536), "expected A std =", 1/np.sqrt(3*1536),
      "expected A norm approximately =", np.sqrt(16/3))
print("\nPAIR SUMMARY")
print(df.drop(columns=["block", "attn", "proj"]).describe().to_string())
print("\nBY ATTENTION / PROJECTION")
print(df.groupby(["attn", "proj"]).agg(
    n=("block", "size"), A_norm=("A_norm", "mean"),
    A_outside=("A_outside", "mean"),
    B_norm=("B_norm", "mean"),
    delta_mean=("delta_norm", "mean"),
    delta_min=("delta_norm", "min"), delta_max=("delta_norm", "max"),
    spec_mean=("delta_spec", "mean"), stable_rank=("stable_rank", "mean"),
    top1_energy=("top1_energy", "mean"), top4_energy=("top4_energy", "mean"),
).to_string())
df["energy"] = df.delta_norm**2
print("\nBY BLOCK")
print(df.groupby("block").agg(
    energy=("energy", "sum"), B_norm=("B_norm", "mean"),
    A_outside=("A_outside", "mean"), stable_rank=("stable_rank", "mean")
).to_string())
print("\nLARGEST UPDATES")
print(df.nlargest(16, "delta_norm")[["block","attn","proj","A_norm","B_norm","delta_norm","delta_spec","stable_rank"]].to_string(index=False))
print("\nGLOBAL")
print("Total delta Frobenius norm:", np.sqrt(df.energy.sum()))
print("Energy by attention:", df.groupby("attn").energy.sum().to_dict())
print("Energy by projection:", df.groupby(["attn", "proj"]).energy.sum().to_dict())
print("Total nonzero B entries:", int(df.B_nonzero.sum()), "of", len(df)*1536*16)

import os
os.makedirs("/work/scratch", exist_ok=True)
df.to_csv("/work/scratch/lora_summary.csv", index=False)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480
Shapes: {'(16, 1536)': 240, '(1536, 16)': 240}
Pairs: 240 Nonfinite tensors: 0
Initialization: A bound = 0.025515518153991442 expected A std = 0.014731391274719742 expected A norm approximately = 2.309401076758503

PAIR SUMMARY
           A_norm      A_mean       A_std       A_min       A_max   A_outside      B_norm        B_mean       B_std  B_nonzero    B_maxabs  delta_norm  delta_spec  stable_rank  top1_energy  top4_energy
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02  240.000000      240.0  240.000000  240.000000  240.000000   240.000000   240.000000   240.000000
mean     2.474121   -0.000005    0.015782   -0.041001    0.041348    0.082632    0.588776  6.343890e-07    0.003756    24576.0    0.018951    0.500227    0.422705     1.679389     0.673721     0.905557
std      0.123493    0.000105    0.000788    0.006850    0.007189    0.031937    0.101421  2.196355e-05    0.000647        0.0    0.005866    0.235001    0.256890     0.684508     0.209234     0.092056
min      2.346108   -0.000327    0.014965   -0.081796    0.031155    0.037638    0.434581 -7.291560e-05    0.002772    24576.0    0.011179    0.266031    0.134679     1.004898     0.195187     0.625893
25%      2.403525   -0.000068    0.015332   -0.042451    0.036880    0.063059    0.521791 -1.159521e-05    0.003328    24576.0    0.015128    0.359832    0.256956     1.169469     0.506395     0.868980
50%      2.433041   -0.000007    0.015520   -0.039478    0.039313    0.071737    0.564726  8.624225e-07    0.003602    24576.0    0.017373    0.410812    0.325879     1.451880     0.688762     0.936127
75%      2.497379    0.000060    0.015930   -0.037098    0.043432    0.093679    0.619909  1.364941e-05    0.003954    24576.0    0.021578    0.549685    0.505172     1.974775     0.855089     0.979846
max      3.310407    0.000301    0.021117   -0.031554    0.077391    0.268107    1.014486  8.871820e-05    0.006471    24576.0    0.054473    1.681773    1.677283     5.123295     0.995126     0.998995

BY ATTENTION / PROJECTION
                 n    A_norm  A_outside    B_norm  delta_mean  delta_min  delta_max  spec_mean  stable_rank  top1_energy  top4_energy
attn  proj                                                                                                                           
attn1 to_k      30  2.436466   0.072007  0.587382    0.418220   0.303982   1.043534   0.288187     2.560982     0.448320     0.762257
      to_out.0  30  2.480285   0.085202  0.567469    0.471359   0.299543   1.195400   0.387494     1.742879     0.631049     0.908562
      to_q      30  2.462154   0.078971  0.592113    0.456453   0.305797   1.190015   0.347409     2.094775     0.543887     0.832449
      to_v      30  2.428582   0.069168  0.522269    0.388300   0.302552   0.807380   0.315501     1.669204     0.642459     0.912945
attn2 to_k      30  2.444653   0.080032  0.593008    0.489617   0.266031   0.880300   0.427956     1.421800     0.741149     0.939806
      to_out.0  30  2.504308   0.078569  0.629450    0.556867   0.282718   1.477035   0.479904     1.481386     0.714880     0.949747
      to_q      30  2.420007   0.070367  0.561632    0.454777   0.269339   0.774735   0.412365     1.280803     0.806432     0.956511
      to_v      30  2.616511   0.126743  0.656881    0.766224   0.368161   1.681773   0.722826     1.183284     0.861591     0.982180

BY BLOCK
         energy    B_norm  A_outside  stable_rank
block                                            
0      2.477606  0.525698   0.073100     1.338993
1      2.060373  0.549814   0.076986     1.485652
2      1.112439  0.508431   0.062164     1.692371
3      1.052915  0.521143   0.064392     1.742850
4      1.295336  0.535562   0.070155     1.700997
5      1.221349  0.511782   0.064458     1.946079
6      0.905345  0.496357   0.058716     2.329334
7      1.048132  0.517152   0.061361     1.907853
8      1.609250  0.548066   0.078537     1.811720
9      1.341952  0.540379   0.070882     1.646576
10     1.771027  0.560894   0.082499     1.605950
11     2.237362  0.575859   0.088776     1.923045
12     1.609690  0.571569   0.084518     1.711298
13     2.661506  0.588968   0.096578     1.682994
14     4.647581  0.654416   0.115946     1.874837
15     3.133788  0.660981   0.103811     1.742993
16     3.158345  0.633609   0.098953     1.931712
17     1.428011  0.580786   0.075724     2.022766
18     1.608471  0.564942   0.074224     1.940147
19     1.115910  0.519993   0.062912     1.807098
20     4.185778  0.623537   0.084386     1.672680
21     2.802703  0.607183   0.090225     1.596747
22     1.446912  0.570553   0.073786     1.787957
23     1.310284  0.564390   0.064580     1.653851
24     2.074685  0.603620   0.081416     1.346931
25     1.892246  0.594899   0.079290     1.458999
26     5.448303  0.704619   0.094294     1.490945
27     3.975091  0.688640   0.105408     1.242631
28     6.464657  0.800734   0.122808     1.225003
29     6.156369  0.738689   0.118083     1.060666

LARGEST UPDATES
 block  attn     proj   A_norm   B_norm  delta_norm  delta_spec  stable_rank
    26 attn2     to_v 2.819473 1.014486    1.681773    1.677283     1.005360
    14 attn2     to_v 3.310407 0.761762    1.595535    1.573958     1.027606
    28 attn2     to_v 2.909292 0.995763    1.577610    1.545994     1.041319
    20 attn2 to_out.0 2.842721 0.924433    1.477035    1.463515     1.018562
     0 attn1 to_out.0 2.781526 0.735321    1.195400    1.192483     1.004898
    29 attn1     to_q 2.859541 0.722314    1.190015    1.182066     1.013495
    26 attn2 to_out.0 2.813583 0.921635    1.124473    1.045806     1.156100
    13 attn2     to_v 2.893203 0.682391    1.086415    1.068348     1.034108
    29 attn2     to_v 2.586004 0.902697    1.084197    1.065286     1.035818
    16 attn2     to_v 2.848480 0.694406    1.057180    1.038735     1.035829
    29 attn1     to_k 2.754161 0.747596    1.043534    1.024791     1.036915
    27 attn2     to_v 2.626022 0.987450    1.033644    0.857955     1.451485
    20 attn2     to_v 2.681872 0.734397    0.983882    0.969461     1.029972
    21 attn2     to_v 2.723123 0.693733    0.979539    0.965841     1.028565
    15 attn2     to_v 2.798560 0.725462    0.937071    0.860986     1.184547
    28 attn1     to_q 2.802324 0.874405    0.926429    0.777639     1.419282

GLOBAL
Total delta Frobenius norm: 8.55882104591098
Energy by attention: {'attn1': 25.81333826788243, 'attn2': 47.4400794280463}
Energy by projection: {('attn1', 'to_k'): 5.963334356328762, ('attn1', 'to_out.0'): 7.735464762635971, ('attn1', 'to_q'): 7.259564991335122, ('attn1', 'to_v'): 4.854974157582575, ('attn2', 'to_k'): 7.78190366711113, ('attn2', 'to_out.0'): 11.48819729163599, ('attn2', 'to_q'): 6.592938742020667, ('attn2', 'to_v'): 21.577039727278517}
Total nonzero B entries: 5898240 of 5898240

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
import re
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

threadpool_limits(limits=2)
df = pd.read_csv("/work/scratch/lora_summary.csv")
total = df.energy.sum()
print("ENERGY SHARES (%)")
print((100*df.groupby(["attn","proj"]).energy.sum()/total).to_string())
print("Cross attention:", 100*df[df.attn=="attn2"].energy.sum()/total)
for lo, hi in [(0,9),(10,19),(20,29),(26,29)]:
    print(f"Blocks {lo}-{hi}:", 100*df[df.block.between(lo,hi)].energy.sum()/total)
print("Top five blocks:")
print((100*df.groupby("block").energy.sum().nlargest(5)/total).to_string())
print("Energy-weighted top singular-direction share:", np.sum(df.energy*df.top1_energy)/total)
print("Energy-weighted top-four share:", np.sum(df.energy*df.top4_energy)/total)
print("Block index vs block update energy Spearman:", spearmanr(
    np.arange(30), df.groupby("block").energy.sum().values))
print("Effective-update entry RMS over all 240 matrices:", np.sqrt(total/(240*1536**2)))

bound = 1/np.sqrt(1536)
rng = np.random.default_rng(1729)
rows = []
for key in sorted(W):
    if not key.endswith(".lora_A.weight"):
        continue
    A = W[key].astype(np.float64)
    B = W[key.replace(".lora_A.weight",".lora_B.weight")].astype(np.float64)
    m = re.search(r"blocks\.(\d+)\.(attn[12])\.(.*?)\.lora_A", key)
    # Distance to the entire allowed initialization cube: a rigorous lower
    # bound on displacement from the actual (unavailable) initial A.
    excess = np.maximum(np.abs(A)-bound, 0)
    sa = np.linalg.svd(A, compute_uv=False)
    sb = np.linalg.svd(B, compute_uv=False)
    ga, gb = A@A.T, B.T@B
    e = np.sum(ga*gb)
    isotropic_e = np.sum(A*A)*np.sum(B*B)/16
    # A synthetic control retaining every entry and each factor's norm,
    # but destroying organized correlations. Not a training-history test.
    Ar = rng.permutation(A.ravel()).reshape(A.shape)
    Br = rng.permutation(B.ravel()).reshape(B.shape)
    _, ra = np.linalg.qr(Ar.T, mode="reduced")
    _, rb = np.linalg.qr(Br, mode="reduced")
    sr = np.linalg.svd(rb@ra.T, compute_uv=False)
    rows.append(dict(
        block=int(m[1]), attn=m[2], proj=m[3],
        A_min_displacement=np.linalg.norm(excess),
        A_top1_energy=sa[0]**2/np.sum(sa**2),
        B_top1_energy=sb[0]**2/np.sum(sb**2),
        alignment_amplification=e/isotropic_e,
        shuffled_top1_energy=sr[0]**2/np.sum(sr**2),
        shuffled_stable_rank=np.sum(sr**2)/sr[0]**2
    ))
r = pd.DataFrame(rows)
print("\nSTRUCTURE AND INITIALIZATION-DISPLACEMENT STATISTICS")
print(r.drop(columns=["block","attn","proj"]).describe().to_string())
print("Global guaranteed A-displacement lower bound:",
      np.linalg.norm(r.A_min_displacement.values))
print("Global A norm:", np.linalg.norm(df.A_norm.values))
print("Global B norm (= displacement from zero):", np.linalg.norm(df.B_norm.values))
print("A entries outside initialization support:",
      int(round(df.A_outside.sum()*24576)), "of", 240*24576)
print("\nBY MODULE")
print(r.groupby(["attn","proj"]).mean(numeric_only=True).drop(columns="block").to_string())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
ENERGY SHARES (%)
attn   proj    
attn1  to_k         8.140691
       to_out.0    10.559869
       to_q         9.910207
       to_v         6.627642
attn2  to_k        10.623264
       to_out.0    15.682814
       to_q         9.000179
       to_v        29.455335
Cross attention: 64.76159190956481
Blocks 0-9: 19.281963918085964
Blocks 10-19: 31.905257193137114
Blocks 20-29: 48.81277888877693
Blocks 26-29: 30.093367869038623
Top five blocks:
block
28    8.825059
29    8.404207
26    7.437609
14    6.344524
20    5.714106
Energy-weighted top singular-direction share: 0.8007170060171411
Energy-weighted top-four share: 0.9515224746654806
Block index vs block update energy Spearman: SignificanceResult(statistic=np.float64(0.5635150166852058), pvalue=np.float64(0.001184360929882416))
Effective-update entry RMS over all 240 matrices: 0.00035968067897116724

STRUCTURE AND INITIALIZATION-DISPLACEMENT STATISTICS
       A_min_displacement  A_top1_energy  B_top1_energy  alignment_amplification  shuffled_top1_energy  shuffled_stable_rank
count          240.000000     240.000000     240.000000               240.000000            240.000000            240.000000
mean             0.193039       0.135997       0.581092                 1.818683              0.079425             12.599082
std              0.116495       0.065854       0.194402                 0.918845              0.002089              0.328591
min              0.056085       0.075557       0.180226                 1.048639              0.073757             11.635448
25%              0.126739       0.094446       0.422123                 1.247843              0.077886             12.374478
50%              0.152723       0.109605       0.586087                 1.446374              0.079418             12.591621
75%              0.220389       0.148858       0.746924                 2.046566              0.080812             12.839313
max              0.810021       0.504948       0.962922                 6.405178              0.085944             13.558064
Global guaranteed A-displacement lower bound: 3.4909769618342583
Global A norm: 38.37643116119634
Global B norm (= displacement from zero): 9.255052408687794
A entries outside initialization support: 487385 of 5898240

BY MODULE
                A_min_displacement  A_top1_energy  B_top1_energy  alignment_amplification  shuffled_top1_energy  shuffled_stable_rank
attn  proj                                                                                                                           
attn1 to_k                0.148345       0.103767       0.369904                 1.335909              0.079169             12.638201
      to_out.0            0.199362       0.129361       0.549523                 1.772527              0.079229             12.630604
      to_q                0.176543       0.117522       0.457009                 1.546177              0.079142             12.642203
      to_v                0.155834       0.108252       0.569535                 1.484254              0.079390             12.602870
attn2 to_k                0.157465       0.133561       0.631788                 1.791615              0.079455             12.596302
      to_out.0            0.256896       0.144310       0.612379                 1.849580              0.079573             12.576456
      to_q                0.153606       0.127968       0.726752                 1.786343              0.079674             12.558114
      to_v                0.296265       0.223235       0.731849                 2.983055              0.079769             12.547904

```
````

## Astra, reply 3

Learned: yes

P(learned): 99%

Evidence:
- All **240 projections** have nonzero updates; all **5,898,240 B entries** differ from their zero initialization.
- **487,385 A entries (8.26%)** exceed the initialization bounds ±0.0255155. The combined A displacement from any permitted initialization is at least **3.491** in Frobenius norm.
- Updates are highly structured: their leading singular direction captures **67.4%** of energy on average, versus **7.94%** after independently shuffling each factor’s entries. Mean stable rank is **1.68**, versus **12.60** shuffled. This strongly supports learned, coordinated changes rather than untouched initialization or unstructured noise.

What was learned: A concentrated, low-dimensional modification of attention, especially the pathway carrying text information into video representations. Cross-attention accounts for **64.76%** of total squared update norm; cross-attention value projections alone account for **29.46%**. This indicates substantial adaptation of text-conditioned features, alongside video self-attention changes. The weights alone cannot identify a particular subject, style, motion, training video, or whether generation quality improved.

Training:
- Both factors changed. Under ordinary gradient training from the stated initialization, this requires **at least two optimizer updates**: initially B = 0 makes the loss gradient for A zero. Exact steps, epochs, learning rate, and dataset size are not identifiable.
- Combined effective-update norm is **‖ΔW‖F = 8.559**; individual projection norms range from **0.266 to 1.682**. Without base weights or activations, these cannot establish relative model change or behavioral strength.
- Changes favor later blocks: blocks **20–29 contribute 48.81%** of update energy, and **26–29 contribute 30.09%**. Blocks **28, 29, and 26** have the largest totals.
- The largest individual update is **block 26 cross-attention to_v**, norm **1.682**, followed by the same projection in blocks **14 (1.596)** and **28 (1.578)**. These comparisons measure weight-space change, not necessarily causal importance.

Confidence: 99% for training-like learning versus initialization/unstructured noise; specific semantic content and training duration remain undetermined.

