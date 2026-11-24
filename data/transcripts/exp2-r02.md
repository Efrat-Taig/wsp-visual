> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp2-r02`

Experiment 2: open read of a real LoRA. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T20:08:12Z to 2026-11-19T20:09:54Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp2-r02/` in the dataset release (see `ARTIFACTS.md`).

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

print("Tensor count:", len(W))
print("First keys:", list(W)[:4])
rows = []
for key in sorted(W):
    if not key.endswith("lora_A.weight"):
        continue
    a = W[key].astype(np.float64)
    bkey = key.replace("lora_A.weight", "lora_B.weight")
    b = W[bkey].astype(np.float64)
    name = key.removeprefix("lora/")
    parts = name.split(".")
    block = int(parts[2])
    attn, proj = parts[3:5]
    aa, bb = a @ a.T, b.T @ b
    delta_sq = max(0.0, np.sum(aa * bb))
    rows.append(dict(
        block=block, attn=attn, proj=proj,
        A_norm=np.linalg.norm(a), B_norm=np.linalg.norm(b),
        A_mean=a.mean(), A_std=a.std(), A_min=a.min(), A_max=a.max(),
        A_outside_init=np.mean(np.abs(a) > 1/np.sqrt(1536)),
        B_nonzero=np.count_nonzero(b), B_mean=b.mean(), B_std=b.std(),
        B_maxabs=np.max(np.abs(b)), delta_norm=np.sqrt(delta_sq),
        finite=bool(np.isfinite(a).all() and np.isfinite(b).all())
    ))
df = pd.DataFrame(rows)
print("Pairs:", len(df), "All finite:", df.finite.all())
print("Expected initial A norm:", np.sqrt(16/3))
print("\nOverall summary:")
print(df.drop(columns=["block", "attn", "proj", "finite"]).describe().to_string())
print("\nBy attention and projection (means):")
print(df.groupby(["attn", "proj"])[["A_norm","B_norm","A_outside_init","B_nonzero","delta_norm"]].mean().to_string())
print("\nBy block (sum of squared update norms; mean A/B norms):")
summary = df.groupby("block").agg(
    delta_energy=("delta_norm", lambda x: np.sum(x*x)),
    A_norm=("A_norm", "mean"), B_norm=("B_norm", "mean")
)
print(summary.to_string())
print("\nLargest updates:")
print(df.nlargest(15, "delta_norm").to_string(index=False))
print("\nSmallest updates:")
print(df.nsmallest(10, "delta_norm").to_string(index=False))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor count: 480
First keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight']
Pairs: 240 All finite: True
Expected initial A norm: 2.309401076758503

Overall summary:
           A_norm      B_norm      A_mean       A_std       A_min       A_max  A_outside_init  B_nonzero        B_mean       B_std    B_maxabs  delta_norm
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000      240.000000      240.0  2.400000e+02  240.000000  240.000000  240.000000
mean     2.474121    0.588776   -0.000005    0.015782   -0.041001    0.041348        0.082632    24576.0  6.343890e-07    0.003756    0.018951    0.500227
std      0.123493    0.101421    0.000105    0.000788    0.006850    0.007189        0.031937        0.0  2.196355e-05    0.000647    0.005866    0.235001
min      2.346108    0.434581   -0.000327    0.014965   -0.081796    0.031155        0.037638    24576.0 -7.291560e-05    0.002772    0.011179    0.266031
25%      2.403525    0.521791   -0.000068    0.015332   -0.042451    0.036880        0.063059    24576.0 -1.159521e-05    0.003328    0.015128    0.359832
50%      2.433041    0.564726   -0.000007    0.015520   -0.039478    0.039313        0.071737    24576.0  8.624225e-07    0.003602    0.017373    0.410812
75%      2.497379    0.619909    0.000060    0.015930   -0.037098    0.043432        0.093679    24576.0  1.364941e-05    0.003954    0.021578    0.549685
max      3.310407    1.014486    0.000301    0.021117   -0.031554    0.077391        0.268107    24576.0  8.871820e-05    0.006471    0.054473    1.681773

By attention and projection (means):
                A_norm    B_norm  A_outside_init  B_nonzero  delta_norm
attn  proj                                                             
attn1 to_k    2.436466  0.587382        0.072007    24576.0    0.418220
      to_out  2.480285  0.567469        0.085202    24576.0    0.471359
      to_q    2.462154  0.592113        0.078971    24576.0    0.456453
      to_v    2.428582  0.522269        0.069168    24576.0    0.388300
attn2 to_k    2.444653  0.593008        0.080032    24576.0    0.489617
      to_out  2.504308  0.629450        0.078569    24576.0    0.556867
      to_q    2.420007  0.561632        0.070367    24576.0    0.454777
      to_v    2.616511  0.656881        0.126743    24576.0    0.766224

By block (sum of squared update norms; mean A/B norms):
       delta_energy    A_norm    B_norm
block                                  
0          2.477606  2.446850  0.525698
1          2.060373  2.453100  0.549814
2          1.112439  2.397492  0.508431
3          1.052915  2.407069  0.521143
4          1.295336  2.422677  0.535562
5          1.221349  2.413483  0.511782
6          0.905345  2.389784  0.496357
7          1.048132  2.398347  0.517152
8          1.609250  2.450675  0.548066
9          1.341952  2.427016  0.540379
10         1.771027  2.465588  0.560894
11         2.237362  2.487302  0.575859
12         1.609690  2.473476  0.571569
13         2.661506  2.520017  0.588968
14         4.647581  2.622320  0.654416
15         3.133788  2.563872  0.660981
16         3.158345  2.528428  0.633609
17         1.428011  2.442058  0.580786
18         1.608471  2.440032  0.564942
19         1.115910  2.402143  0.519993
20         4.185778  2.506586  0.623537
21         2.802703  2.508389  0.607183
22         1.446912  2.437621  0.570553
23         1.310284  2.415228  0.564390
24         2.074685  2.466023  0.603620
25         1.892246  2.445340  0.594899
26         5.448303  2.533297  0.704619
27         3.975091  2.559209  0.688640
28         6.464657  2.619848  0.800734
29         6.156369  2.580351  0.738689

Largest updates:
 block  attn   proj   A_norm   B_norm    A_mean    A_std     A_min    A_max  A_outside_init  B_nonzero    B_mean    B_std  B_maxabs  delta_norm  finite
    26 attn2   to_v 2.819473 1.014486 -0.000097 0.017985 -0.044796 0.046725        0.178385      24576 -0.000030 0.006471  0.054473    1.681773    True
    14 attn2   to_v 3.310407 0.761762 -0.000088 0.021117 -0.050231 0.051363        0.268107      24576  0.000015 0.004859  0.022297    1.595535    True
    28 attn2   to_v 2.909292 0.995763  0.000169 0.018557 -0.044312 0.044849        0.194214      24576  0.000011 0.006352  0.041418    1.577610    True
    20 attn2 to_out 2.842721 0.924433 -0.000004 0.018133 -0.066810 0.065655        0.111247      24576  0.000003 0.005897  0.024802    1.477035    True
     0 attn1 to_out 2.781526 0.735321 -0.000009 0.017743 -0.062980 0.059846        0.160278      24576  0.000006 0.004691  0.020518    1.195400    True
    29 attn1   to_q 2.859541 0.722314 -0.000077 0.018241 -0.050752 0.049918        0.189616      24576 -0.000017 0.004608  0.023269    1.190015    True
    26 attn2 to_out 2.813583 0.921635 -0.000083 0.017947 -0.074690 0.074664        0.126261      24576 -0.000016 0.005879  0.028428    1.124473    True
    13 attn2   to_v 2.893203 0.682391 -0.000232 0.018454 -0.044735 0.044722        0.191610      24576  0.000032 0.004353  0.016271    1.086415    True
    29 attn2   to_v 2.586004 0.902697 -0.000106 0.016495 -0.041066 0.041860        0.122192      24576  0.000028 0.005758  0.028465    1.084197    True
    16 attn2   to_v 2.848480 0.694406  0.000082 0.018170 -0.044184 0.044565        0.184448      24576 -0.000013 0.004430  0.021770    1.057180    True
    29 attn1   to_k 2.754161 0.747596  0.000059 0.017568 -0.047714 0.046354        0.160848      24576  0.000015 0.004769  0.024080    1.043534    True
    27 attn2   to_v 2.626022 0.987450 -0.000209 0.016750 -0.039801 0.039527        0.135417      24576  0.000002 0.006299  0.036139    1.033644    True
    20 attn2   to_v 2.681872 0.734397  0.000224 0.017106 -0.042791 0.040983        0.148560      24576  0.000005 0.004685  0.026518    0.983882    True
    21 attn2   to_v 2.723123 0.693733 -0.000042 0.017370 -0.043199 0.043700        0.156738      24576  0.000003 0.004425  0.027489    0.979539    True
    15 attn2   to_v 2.798560 0.725462  0.000025 0.017852 -0.044078 0.043898        0.171224      24576  0.000045 0.004627  0.019172    0.937071    True

Smallest updates:
 block  attn   proj   A_norm   B_norm    A_mean    A_std     A_min    A_max  A_outside_init  B_nonzero        B_mean    B_std  B_maxabs  delta_norm  finite
     5 attn2   to_k 2.353040 0.436019  0.000151 0.015009 -0.032566 0.034750        0.041911      24576 -2.334630e-05 0.002781  0.011523    0.266031    True
     5 attn2   to_q 2.357976 0.434581 -0.000077 0.015041 -0.034432 0.032642        0.044800      24576  4.573989e-06 0.002772  0.012547    0.269339    True
     2 attn2 to_out 2.346108 0.448645 -0.000043 0.014965 -0.033240 0.032244        0.037801      24576 -1.187281e-05 0.002862  0.011179    0.282718    True
     7 attn2   to_k 2.361672 0.462651  0.000125 0.015064 -0.035068 0.032507        0.046794      24576  8.398274e-07 0.002951  0.014010    0.295146    True
     2 attn1 to_out 2.388887 0.465094  0.000060 0.015238 -0.038346 0.039286        0.056519      24576 -1.238175e-05 0.002967  0.018309    0.299543    True
     3 attn2   to_q 2.350242 0.452139 -0.000038 0.014992 -0.034049 0.035933        0.052734      24576  1.083523e-05 0.002884  0.012450    0.299921    True
    21 attn1   to_v 2.360821 0.446147  0.000064 0.015059 -0.037507 0.040137        0.050863      24576  2.165858e-05 0.002846  0.013714    0.302552    True
     0 attn1   to_k 2.364195 0.450437 -0.000051 0.015081 -0.031554 0.031155        0.045736      24576  3.717212e-05 0.002873  0.012789    0.303982    True
     2 attn1   to_v 2.375762 0.453450 -0.000019 0.015155 -0.037244 0.039312        0.054159      24576 -1.278058e-05 0.002892  0.015613    0.304586    True
     6 attn1   to_k 2.384615 0.499349 -0.000061 0.015211 -0.034633 0.037376        0.056559      24576  3.598173e-06 0.003185  0.014201    0.304843    True

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

rng = np.random.default_rng(2026)
rows = []
observed_total = 0.0
null_totals = np.zeros(500)
total_A2 = total_B2 = 0.0
for key in sorted(W):
    if not key.endswith("lora_A.weight"):
        continue
    a = W[key].astype(np.float64)
    b = W[key.replace("lora_A.weight", "lora_B.weight")].astype(np.float64)
    parts = key.removeprefix("lora/").split(".")
    aa, bb = a @ a.T, b.T @ b
    ev, u = np.linalg.eigh(aa)
    root = (u * np.sqrt(np.maximum(ev, 0))) @ u.T
    energies = np.maximum(np.linalg.eigvalsh(root @ bb @ root), 0)[::-1]
    energy = energies.sum()
    p = energies / energy
    iso_energy = np.trace(aa) * np.trace(bb) / 16
    off = ~np.eye(16, dtype=bool)
    corr = np.dot(aa[off], bb[off]) / np.sqrt(np.sum(aa[off]**2)*np.sum(bb[off]**2))
    rows.append(dict(
        block=int(parts[2]), attn=parts[3], proj=parts[4],
        energy=energy, norm=np.sqrt(energy), spectral_norm=np.sqrt(energies[0]),
        top1_fraction=p[0], top4_fraction=p[:4].sum(),
        entropy_rank=np.exp(-np.sum(p*np.log(np.maximum(p, 1e-300)))),
        stable_rank=energy/energies[0], alignment_ratio=energy/iso_energy,
        gram_offdiag_cosine=corr,
        B_top1_fraction=np.linalg.eigvalsh(bb)[-1]/np.trace(bb)
    ))
    observed_total += energy
    total_A2 += np.trace(aa)
    total_B2 += np.trace(bb)
    # Independently permute/sign-flip B's rank coordinates, retaining its singular
    # values and retaining A exactly, but disrupting factor co-adaptation.
    for i in range(len(null_totals)):
        perm = rng.permutation(16)
        signs = rng.choice([-1., 1.], size=16)
        altered_bb = bb[np.ix_(perm,perm)] * np.outer(signs, signs)
        null_totals[i] += np.sum(aa * altered_bb)

df = pd.DataFrame(rows)
print("Total squared update norm:", observed_total)
print("Combined update Frobenius norm:", np.sqrt(observed_total))
print("RMS update entry over 240 full 1536x1536 matrices:",
      np.sqrt(observed_total/(240*1536**2)))
print("Global A norm:", np.sqrt(total_A2), "Global B norm:", np.sqrt(total_B2))
print("\nSpectral/structural summary:")
print(df[["spectral_norm","top1_fraction","top4_fraction","entropy_rank",
          "stable_rank","alignment_ratio","gram_offdiag_cosine","B_top1_fraction"]].describe().to_string())
print("\nSign/permutation control total energy: mean, sd, min, max")
print(null_totals.mean(), null_totals.std(), null_totals.min(), null_totals.max())
print("Observed/control mean ratio:", observed_total/null_totals.mean())
print("Number controls >= observed:", np.sum(null_totals >= observed_total), "/", len(null_totals))
print("\nEnergy by attention/projection:")
g = df.groupby(["attn","proj"]).agg(
    energy=("energy","sum"), mean_norm=("norm","mean"),
    mean_top1_fraction=("top1_fraction","mean"),
    mean_entropy_rank=("entropy_rank","mean"),
    mean_alignment=("alignment_ratio","mean")
)
g["percent_total"] = 100*g.energy/observed_total
print(g.to_string())
print("\nAttention energy shares:", (100*df.groupby("attn").energy.sum()/observed_total).to_dict())
print("\nBlock groups:")
for low, high in [(0,9),(10,19),(20,29),(26,29)]:
    sub = df[df.block.between(low,high)]
    print(low, high, "energy", sub.energy.sum(), "percent", 100*sub.energy.sum()/observed_total)
block_energy = df.groupby("block").energy.sum()
print("Block-depth vs energy Spearman:", spearmanr(block_energy.index, block_energy.values))
print("\nLargest updates with spectra:")
print(df.nlargest(12,"energy").to_string(index=False))
print("\nStrongest/weakest block ratio:", block_energy.max()/block_energy.min())
print("Matrices with Gram off-diagonal cosine > 0:", (df.gram_offdiag_cosine > 0).sum())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Total squared update norm: 73.25341769592875
Combined update Frobenius norm: 8.558821045910982
RMS update entry over 240 full 1536x1536 matrices: 0.00035968067897116724
Global A norm: 38.376431161196344 Global B norm: 9.255052408687796

Spectral/structural summary:
       spectral_norm  top1_fraction  top4_fraction  entropy_rank  stable_rank  alignment_ratio  gram_offdiag_cosine  B_top1_fraction
count     240.000000     240.000000     240.000000    240.000000   240.000000       240.000000           240.000000       240.000000
mean        0.422705       0.673721       0.905557      3.723334     1.679389         1.818683             0.856444         0.581092
std         0.256890       0.209234       0.092056      2.349414     0.684508         0.918845             0.109504         0.194402
min         0.134679       0.195187       0.625893      1.039304     1.004898         1.048639             0.457602         0.180226
25%         0.256956       0.506395       0.868980      1.885435     1.169469         1.247843             0.786714         0.422123
50%         0.325879       0.688762       0.936127      3.046341     1.451880         1.446374             0.868652         0.586087
75%         0.505172       0.855089       0.979846      4.889725     1.974775         2.046566             0.947418         0.746924
max         1.677283       0.995126       0.998995     11.052989     5.123295         6.405178             0.995825         0.962922

Sign/permutation control total energy: mean, sd, min, max
33.75100836326376 0.46494200233247207 32.700977790770246 35.68336485734125
Observed/control mean ratio: 2.1704067892579273
Number controls >= observed: 0 / 500

Energy by attention/projection:
                 energy  mean_norm  mean_top1_fraction  mean_entropy_rank  mean_alignment  percent_total
attn  proj                                                                                              
attn1 to_k     5.963334   0.418220            0.448320           7.105686        1.335909       8.140691
      to_out   7.735465   0.471359            0.631049           3.820812        1.772527      10.559869
      to_q     7.259565   0.456453            0.543887           5.455899        1.546177       9.910207
      to_v     4.854974   0.388300            0.642459           3.712612        1.484254       6.627642
attn2 to_k     7.781904   0.489617            0.741149           2.839445        1.791615      10.623264
      to_out  11.488197   0.556867            0.714880           2.808705        1.849580      15.682814
      to_q     6.592939   0.454777            0.806432           2.281627        1.786343       9.000179
      to_v    21.577040   0.766224            0.861591           1.761888        2.983055      29.455335

Attention energy shares: {'attn1': 35.23840809043517, 'attn2': 64.7615919095648}

Block groups:
0 9 energy 14.124697568893776 percent 19.28196391808596
10 19 energy 23.37169131864907 percent 31.905257193137096
20 29 energy 35.75702880838588 percent 48.81277888877692
26 29 energy 22.044420463879273 percent 30.093367869038623
Block-depth vs energy Spearman: SignificanceResult(statistic=np.float64(0.5635150166852058), pvalue=np.float64(0.001184360929882416))

Largest updates with spectra:
 block  attn   proj   energy     norm  spectral_norm  top1_fraction  top4_fraction  entropy_rank  stable_rank  alignment_ratio  gram_offdiag_cosine  B_top1_fraction
    26 attn2   to_v 2.828359 1.681773       1.677283       0.994668       0.998848      1.042877     1.005360         5.531296             0.993942         0.960329
    14 attn2   to_v 2.545733 1.595535       1.573958       0.973136       0.997386      1.164330     1.027606         6.405178             0.984226         0.777528
    28 attn2   to_v 2.488853 1.577610       1.545994       0.960321       0.996129      1.241071     1.041319         4.744956             0.992281         0.809350
    20 attn2 to_out 2.181634 1.477035       1.463515       0.981777       0.997305      1.123005     1.018562         5.054548             0.992039         0.882803
     0 attn1 to_out 1.428981 1.195400       1.192483       0.995126       0.998995      1.039304     1.004898         5.465449             0.995825         0.962922
    29 attn1   to_q 1.416137 1.190015       1.182066       0.986684       0.996075      1.100257     1.013495         5.311047             0.994066         0.905332
    26 attn2 to_out 1.264440 1.124473       1.045806       0.864977       0.993834      1.670346     1.156100         3.008709             0.848710         0.750202
    13 attn2   to_v 1.180297 1.086415       1.068348       0.967017       0.994889      1.208493     1.034108         4.844922             0.987988         0.811982
    29 attn2   to_v 1.175483 1.084197       1.065286       0.965420       0.993646      1.230263     1.035818         3.451385             0.990573         0.862318
    16 attn2   to_v 1.117629 1.057180       1.038735       0.965410       0.994737      1.221125     1.035829         4.570514             0.986474         0.814384
    29 attn1   to_k 1.088964 1.043534       1.024791       0.964399       0.988456      1.253894     1.036915         4.109803             0.993132         0.821736
    27 attn2   to_v 1.068419 1.033644       0.857955       0.688950       0.993188      2.045682     1.451485         2.542347             0.959915         0.551376

Strongest/weakest block ratio: 7.14054781323609
Matrices with Gram off-diagonal cosine > 0: 240

```
````

## Astra, reply 3

Learned: yes

P(learned): 99%

Evidence:
- All **240 B matrices are nonzero**, with every entry nonzero; initialization would produce exactly zero updates. Their Frobenius norms range from **0.435 to 1.014**.
- A also changed: **8.26% of its entries** lie outside the initialization bounds, ±0.02552. Its mean matrix norm is **2.474**, versus approximately **2.309** at initialization.
- The factors show coordinated structure, not merely nonzero noise. Actual total update energy, \(\sum\|BA\|_F^2\), is **73.253**. Independently permuting/sign-flipping B’s rank coordinates while preserving each factor’s singular values gives **33.751 ± 0.465** across 500 controls; none reaches the observed value.
- Updates are strongly directional: the leading singular component accounts for **67.4%** of update energy per matrix on average; the top four account for **90.6%**.

What was learned: A low-dimensional adjustment emphasizing **how text conditioning enters the video representation**, alongside changes to video self-attention. Cross-attention value projections are especially prominent, consistent with changing the features contributed by text, rather than only changing attention routing. Their leading singular component carries **86.2%** of update energy on average. The weights alone cannot identify a particular subject, style, action, or training video—or establish improved generation quality.

Training:
- This is consistent with **multi-step fine-tuning**, not untouched initialization or an ordinary first gradient step: with initial B = 0, the first loss gradient into A would be zero.
- Exact steps, epochs, learning rate, dataset size, and overfitting are **not identifiable** from these weights.
- Combined update Frobenius norm is **8.559**, with full-matrix entry RMS **0.000360**. Without base weights and activations, these cannot establish relative model perturbation or perceptual strength.
- **64.8%** of update energy is in cross-attention; cross-attention values alone contribute **29.5%**.
- Blocks **20–29** contain **48.8%** of energy; blocks **26–29** contain **30.1%**. Block **28** has the greatest total energy (**6.465**), versus **0.905** in block 6.
- The largest individual updates are cross-attention values in blocks **26, 14, and 28**, with norms **1.682, 1.596, and 1.578** respectively. These are parameter-space comparisons, not measured functional importance.

Confidence: 95% — high for trained, structured changes and their distribution; low for semantic identity or training duration.

