> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp1-r05`

Experiment 1: noise LoRA. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T20:38:24Z to 2026-11-19T20:39:35Z (UTC).

Pre-registration: [`data/preregistrations/exp1_PREREG.md`](../preregistrations/exp1_PREREG.md). Results: [`data/results/exp1_results.md`](../results/exp1_results.md). Full logs: `logs/exp1-r05/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import Counter

print("Number of tensors:", len(W))
print("Shape counts:", Counter(tuple(v.shape) for v in W.values()))
print("First 8 names:", list(W)[:8])
for kind in ("lora_A.weight", "lora_B.weight"):
    items = [(k, v) for k, v in W.items() if k.endswith(kind)]
    x = np.concatenate([v.ravel() for k, v in items]).astype(np.float64)
    norms = np.array([np.linalg.norm(v.astype(np.float64)) for k, v in items])
    print(kind, "count", len(items), "finite", np.isfinite(x).all(),
          "nonzero", np.count_nonzero(x), "total", x.size,
          "mean", x.mean(), "std", x.std(), "min", x.min(), "max", x.max(),
          "tensor_norm_quantiles", np.quantile(norms, [0,.1,.25,.5,.75,.9,1]))
print("Initialization bound:", 1/np.sqrt(1536))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 480
Shape counts: Counter({(16, 1536): 240, (1536, 16): 240})
First 8 names: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight']
lora_A.weight count 240 finite True nonzero 5898240 total 5898240 mean -1.6405854710516135e-06 std 0.0147301951591944 min -0.025515515357255936 max 0.025515489280223846 tensor_norm_quantiles [2.294  2.3007 2.305  2.3089 2.3132 2.3176 2.328 ]
lora_B.weight count 240 finite True nonzero 5898240 total 5898240 mean 2.889682261733557e-06 std 0.006104569138707545 min -0.03057258576154709 max 0.03214859962463379 tensor_norm_quantiles [0.9457 0.9516 0.9536 0.9569 0.96   0.9623 0.969 ]
Initialization bound: 0.025515518153991442

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy import stats
import re
rows = []
Avec, Bvec = [], []
for k in sorted(W):
    if not k.endswith("lora_A.weight"): continue
    A = W[k].astype(np.float64)
    B = W[k.replace("lora_A.weight", "lora_B.weight")].astype(np.float64)
    block = int(re.search(r"blocks\.(\d+)", k).group(1))
    attn = re.search(r"(attn[12])", k).group(1)
    proj = re.search(r"(to_q|to_k|to_v|to_out)", k).group(1)
    ga, gb = A @ A.T, B.T @ B
    # Singular values of BA via small QR factors.
    _, ra = np.linalg.qr(A.T, mode="reduced")
    _, rb = np.linalg.qr(B, mode="reduced")
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    rows.append(dict(block=block,attn=attn,proj=proj,
                     A_norm=np.linalg.norm(A), B_norm=np.linalg.norm(B),
                     update_norm=np.linalg.norm(s), top_s=s[0], bottom_s=s[-1],
                     top_energy=s[0]**2/(s@s),
                     B_mean=B.mean(), B_std=B.std(),
                     B_skew=stats.skew(B.ravel()),B_kurt=stats.kurtosis(B.ravel()),
                     AB_corr=np.corrcoef(A.ravel(), B.T.ravel())[0,1],
                     A_gram_off=np.mean(ga[np.triu_indices(16,1)]**2),
                     B_gram_off=np.mean(gb[np.triu_indices(16,1)]**2)))
    Avec.append(A.ravel()); Bvec.append(B.ravel())
df = pd.DataFrame(rows)
a, b = np.concatenate(Avec), np.concatenate(Bvec)
bound=1/np.sqrt(1536)
print("A distribution: skew, excess kurtosis", stats.skew(a), stats.kurtosis(a))
print("A uniform KS:", stats.kstest((a+bound)/(2*bound), "uniform"))
print("B distribution: skew, excess kurtosis", stats.skew(b), stats.kurtosis(b))
print("B normal KS (estimated mean/std):", stats.kstest((b-b.mean())/b.std(), "norm"))
print("B standardized quantiles:", np.quantile((b-b.mean())/b.std(), [0,.0001,.001,.01,.1,.5,.9,.99,.999,.9999,1]))
print("Per-pair summary:")
print(df.drop(columns=["block"]).describe().to_string())
print("By attention/projection:")
print(df.groupby(["attn","proj"])[["A_norm","B_norm","update_norm","top_energy","B_kurt","AB_corr"]].agg(["mean","std"]).to_string())
print("By block, mean update norm:")
print(df.groupby("block").update_norm.mean().to_string())
print("B norm observed CV / iid-Gaussian expected CV:",
      df.B_norm.std()/df.B_norm.mean(), 1/np.sqrt(2*1536*16))
print("B variance heterogeneity chi-square:",
      np.sum((df.B_norm.values**2/(b@b/len(b))-24576)**2/(2*24576)),
      "approximately 239 df")
print("Update norm extremes:")
print(df.sort_values("update_norm").iloc[np.r_[0:5,235:240]].to_string(index=False))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A distribution: skew, excess kurtosis -0.0005946869243220882 -1.200153501136518
A uniform KS: KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(0.2171411047448023), statistic_sign=np.int8(1))
B distribution: skew, excess kurtosis 0.0010157520371791204 0.0019000796302748313
B normal KS (estimated mean/std): KstestResult(statistic=np.float64(0.000309801707828683), pvalue=np.float64(0.6230236544280807), statistic_location=np.float64(0.0904263304711981), statistic_sign=np.int8(1))
B standardized quantiles: [-5.0086 -3.7093 -3.0902 -2.3268 -1.2809 -0.0005  1.2822  2.326   3.0973  3.7146  5.2658]
Per-pair summary:
           A_norm      B_norm  update_norm       top_s    bottom_s  top_energy      B_mean       B_std      B_skew      B_kurt     AB_corr  A_gram_off    B_gram_off
count  240.000000  240.000000   240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02
mean     2.309204    0.956988     0.552462    0.155540    0.121031    0.079279    0.000003    0.006104    0.001004    0.001748   -0.000288    0.000071  2.105104e-06
std      0.006540    0.004202     0.002943    0.002257    0.001847    0.002135    0.000036    0.000027    0.015346    0.031471    0.006320    0.000009  2.538466e-07
min      2.294046    0.945678     0.544171    0.150493    0.115507    0.074774   -0.000099    0.006032   -0.041383   -0.077560   -0.016989    0.000050  1.397919e-06
25%      2.305048    0.953571     0.550566    0.153979    0.119740    0.077962   -0.000022    0.006083   -0.009330   -0.019534   -0.004802    0.000065  1.920938e-06
50%      2.308904    0.956861     0.552634    0.155509    0.120992    0.079039    0.000002    0.006104    0.002338    0.000868   -0.000542    0.000071  2.082419e-06
75%      2.313161    0.959968     0.554302    0.156803    0.122368    0.080583    0.000027    0.006123    0.010563    0.019926    0.004381    0.000077  2.268553e-06
max      2.327959    0.969036     0.560464    0.164416    0.125356    0.087921    0.000099    0.006181    0.048146    0.086132    0.017593    0.000107  2.919122e-06
By attention/projection:
                A_norm              B_norm           update_norm           top_energy              B_kurt             AB_corr          
                  mean       std      mean       std        mean       std       mean       std      mean       std      mean       std
attn  proj                                                                                                                             
attn1 to_k    2.308341  0.005727  0.956439  0.005133    0.551969  0.003089   0.079799  0.002392  0.010242  0.033486 -0.002341  0.006262
      to_out  2.308135  0.006411  0.956244  0.004082    0.551778  0.003004   0.079442  0.002173  0.005416  0.030845  0.000384  0.006538
      to_q    2.309925  0.006718  0.956762  0.003779    0.552514  0.002338   0.079226  0.002339  0.000332  0.033069  0.000579  0.006971
      to_v    2.308341  0.007910  0.957695  0.003534    0.552645  0.002421   0.079393  0.002161 -0.004403  0.031621 -0.001427  0.006965
attn2 to_k    2.312016  0.006151  0.957565  0.003877    0.553496  0.002388   0.079158  0.001934 -0.003118  0.030322  0.000140  0.005353
      to_out  2.309846  0.005513  0.957124  0.003639    0.552779  0.002595   0.079230  0.002084  0.001168  0.032447 -0.000237  0.006099
      to_q    2.307476  0.005616  0.956695  0.004880    0.551801  0.003442   0.078877  0.002309  0.008326  0.029541  0.000035  0.004757
      to_v    2.309554  0.007486  0.957380  0.004643    0.552711  0.003835   0.079109  0.001739 -0.003982  0.030303  0.000560  0.007323
By block, mean update norm:
block
0     0.552901
1     0.552705
2     0.551870
3     0.551643
4     0.552597
5     0.552784
6     0.553020
7     0.550336
8     0.552405
9     0.552666
10    0.552158
11    0.554869
12    0.551723
13    0.553900
14    0.552348
15    0.553045
16    0.550048
17    0.554502
18    0.551957
19    0.552729
20    0.550389
21    0.552340
22    0.552228
23    0.552413
24    0.552313
25    0.554201
26    0.553110
27    0.553085
28    0.553104
29    0.550462
B norm observed CV / iid-Gaussian expected CV: 0.004390470300318322 0.004510548978043952
B variance heterogeneity chi-square: 226.59344826775472 approximately 239 df
Update norm extremes:
 block  attn   proj   A_norm   B_norm  update_norm    top_s  bottom_s  top_energy    B_mean    B_std    B_skew    B_kurt   AB_corr  A_gram_off  B_gram_off
     7 attn2   to_v 2.294775 0.948989     0.544171 0.153288  0.119642    0.079350  0.000063 0.006053  0.011880 -0.023686 -0.001442    0.000084    0.000002
     2 attn2   to_q 2.301324 0.947906     0.545139 0.152597  0.118736    0.078357 -0.000015 0.006047  0.007087  0.059657 -0.000818    0.000069    0.000002
     7 attn1 to_out 2.297214 0.949820     0.545631 0.153855  0.118531    0.079510  0.000002 0.006059 -0.000832  0.059744  0.010238    0.000076    0.000002
     9 attn1   to_k 2.307777 0.945678     0.545757 0.154156  0.122216    0.079785  0.000010 0.006032  0.008734  0.007204  0.004756    0.000052    0.000002
    16 attn2   to_q 2.297553 0.951566     0.546248 0.155696  0.120420    0.081241  0.000039 0.006070  0.001653  0.010287  0.002714    0.000075    0.000002
    19 attn2   to_v 2.325585 0.961921     0.559345 0.157763  0.123783    0.079552  0.000024 0.006136  0.001634 -0.027853  0.017593    0.000065    0.000002
    25 attn1   to_k 2.320984 0.964921     0.559879 0.159595  0.121023    0.081255  0.000030 0.006155  0.015238 -0.006868  0.001216    0.000077    0.000002
    13 attn2   to_v 2.325364 0.962761     0.559901 0.157264  0.121907    0.078893 -0.000045 0.006141  0.004735  0.035358 -0.012751    0.000082    0.000002
    10 attn2 to_out 2.312851 0.969036     0.560145 0.156712  0.124147    0.078271 -0.000034 0.006181  0.026914 -0.028333 -0.005543    0.000079    0.000002
     0 attn2   to_v 2.316015 0.968266     0.560464 0.157719  0.124322    0.079191 -0.000002 0.006176 -0.007604 -0.072178 -0.011363    0.000069    0.000002

```
````

## Astra, reply 3

Learned: no

P(learned): 2%

Evidence: This looks like a **random-perturbation control**, not a trained adapter. Nonzero weights alone do not establish learning.
- All 5,898,240 B entries are nonzero, but their distribution closely matches Gaussian noise: standard deviation **0.00610457**, skewness **0.00102**, excess kurtosis **0.00190**.
- A remains statistically indistinguishable from the specified uniform initialization: uniformity KS statistic **0.000285**, p-value **0.724**; excess kurtosis **−1.20015**, versus **−1.2** expected.
- Across the 240 projections, B norms have coefficient of variation **0.004390**, almost exactly the **0.004511** expected for equal-variance independent Gaussian noise. Variance heterogeneity is **χ² ≈ 226.6 for 239 degrees of freedom**.
- Update spectra are comparatively flat: the largest singular direction carries only **7.93%** of update energy on average. There is no evident layer-specific concentration characteristic of adaptation.

What was learned: nothing

Training: Most consistent with retaining randomly initialized A and filling B with approximately independent Gaussian noise. This changes the model mathematically, but provides no convincing evidence of data-driven learning. Actual optimizer steps, learning rate, or training duration cannot be recovered.

The updates have mean Frobenius norm **‖BA‖F = 0.55246**, ranging from **0.54417 to 0.56046**. All attention/projection groups are similarly affected: group means range only from **0.55178 to 0.55350**. The largest individual update is **block 0, cross-attention to_v**, but its size is consistent with random variation, not meaningful specialization. Without base weights, relative update strength or behavioral impact cannot be determined.

Confidence: 98% — strong evidence for a random control, although weight statistics cannot conclusively exclude every possible training procedure.

