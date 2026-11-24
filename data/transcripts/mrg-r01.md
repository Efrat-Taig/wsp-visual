> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `mrg-r01`

Part 2: merge. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T12:05:56Z to 2026-11-24T12:07:53Z (UTC).

Pre-registration: [`data/preregistrations/merge_PREREG.md`](../preregistrations/merge_PREREG.md). Results: [`data/results/merge_results.md`](../results/merge_results.md). Full logs: `logs/mrg-r01/` in the dataset release (see `ARTIFACTS.md`).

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
W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16, scale 1). Tensor names:
"transformer.blocks.<i>.attn1.to_q.lora_A.weight" and so on. After training, every file in this study was re-factored
the same way: for each pair, the update B @ A was split by its singular value decomposition and kept at rank 16, with
B = U * sqrt(s) and A = sqrt(s) * V^T. So A and B do not show their state at the start of training; only the update
B @ A carries information.

WHERE IT COMES FROM. In this study, adapters are fine-tuned on a small set of short videos of one character each, with
a text caption per video. Some files are a single such adapter. Others are a merge: two adapters, each trained on a
different character, whose updates were summed pair by pair (and then re-factored as above). This file may be either.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. The adapter is preloaded as a dict W of numpy
float32 arrays, keys "lora/<tensor name>". Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy,
networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000 characters. Files you write
in /work/scratch stay for this conversation. Each code run is a fresh process; variables do not carry over (save to
/work/scratch). Up to 20 runs.

QUESTION. Is this adapter a single adapter trained on one character, or a merge of two adapters trained on two
different characters? Work from computations on the weights and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Merge: <yes or no>
Evidence: <the computations and numbers that decide it>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
import pandas as pd
import re

rows = []
spectra = []
for key in sorted(W):
    if not key.endswith(".lora_A.weight"):
        continue
    kb = key.replace(".lora_A.weight", ".lora_B.weight")
    A = np.asarray(W[key], dtype=np.float64)
    B = np.asarray(W[kb], dtype=np.float64)
    QB, RB = np.linalg.qr(B, mode="reduced")
    QA, RA = np.linalg.qr(A.T, mode="reduced")
    s = np.linalg.svd(RB @ RA.T, compute_uv=False)
    match = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)", key)
    block, attn, proj = match.groups()
    p = s**2 / np.sum(s**2)
    rows.append(dict(block=int(block), attn=attn, proj=proj,
                     norm=np.linalg.norm(s), s1=s[0], s8=s[7], s16=s[-1],
                     r16=s[-1]/s[0], r8=s[7]/s[0],
                     top1=p[0], top4=p[:4].sum(), top8=p[:8].sum(),
                     erank=np.exp(-np.sum(p*np.log(p))),
                     stable_rank=1/p[0]))
    spectra.append(s)
df = pd.DataFrame(rows).sort_values(["attn", "proj", "block"])
print("Number of pairs:", len(rows))
print("\nSummary by attention and projection (mean):")
print(df.groupby(["attn", "proj"]).mean(numeric_only=True).drop(columns="block").round(5).to_string())
print("\nOverall quantiles:")
print(df.drop(columns=["block", "attn", "proj"]).quantile([0, .1, .25, .5, .75, .9, 1]).round(5).to_string())
S = np.array(spectra)
print("\nMean normalized singular spectrum:")
print(np.round(np.mean(S/S[:, :1], axis=0), 6))
print("\nMedian adjacent singular-value ratios s[i+1]/s[i]:")
print(np.round(np.median(S[:, 1:]/S[:, :-1], axis=0), 6))
print("\nPer-block norms and effective ranks:")
print(df.pivot(index="block", columns=["attn", "proj"], values=["norm", "erank"]).round(3).to_string())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of pairs: 240

Summary by attention and projection (mean):
                 norm       s1       s8      s16      r16       r8     top1     top4     top8    erank  stable_rank
attn  proj                                                                                                         
attn1 to_k    0.76389  0.53077  0.10570  0.05657  0.13665  0.25403  0.44691  0.75813  0.89640  7.17812      2.62884
      to_out  0.89463  0.75244  0.06445  0.03029  0.05538  0.11735  0.65444  0.90762  0.96513  3.69810      1.66152
      to_q    0.82468  0.64731  0.08701  0.04432  0.08953  0.17307  0.57393  0.83864  0.93241  5.15185      1.93083
      to_v    0.72787  0.59859  0.05711  0.02713  0.05397  0.11393  0.65195  0.91528  0.96850  3.59370      1.63987
attn2 to_k    0.80476  0.66224  0.05813  0.02634  0.04743  0.10305  0.65735  0.92690  0.97463  3.39271      1.61422
      to_out  1.04732  0.90196  0.05768  0.02351  0.03522  0.08450  0.70329  0.94548  0.98269  2.94088      1.51240
      to_q    0.78632  0.69509  0.04821  0.01791  0.02880  0.07679  0.77335  0.95199  0.98500  2.46167      1.33812
      to_v    1.39622  1.29702  0.04713  0.01936  0.01859  0.04444  0.83852  0.98087  0.99395  1.90964      1.20999

Overall quantiles:
         norm       s1       s8      s16      r16       r8     top1     top4     top8     erank  stable_rank
0.00  0.44280  0.26842  0.01440  0.00541  0.00321  0.00865  0.21115  0.61697  0.83198   1.03304      1.00401
0.10  0.58408  0.37879  0.03856  0.01598  0.01265  0.03176  0.39401  0.74824  0.89687   1.43751      1.08127
0.25  0.63650  0.47020  0.04890  0.01997  0.02154  0.05747  0.49825  0.86802  0.95416   1.99310      1.20000
0.50  0.74398  0.57275  0.06009  0.02719  0.04608  0.10460  0.66289  0.92885  0.97589   3.21678      1.50855
0.75  0.98047  0.87928  0.07898  0.03666  0.07287  0.15537  0.83333  0.97197  0.99151   4.96291      2.00703
0.90  1.54834  1.38180  0.10302  0.05575  0.12822  0.24476  0.92484  0.99112  0.99730   7.23962      2.53804
1.00  3.39514  3.38259  0.15211  0.08383  0.21967  0.43412  0.99601  0.99914  0.99976  10.61030      4.73602

Mean normalized singular spectrum:
[1.     0.4821 0.3107 0.2288 0.1832 0.1557 0.1352 0.1209 0.1091 0.0991 0.0906 0.0833 0.0766 0.0703 0.0643 0.0582]

Median adjacent singular-value ratios s[i+1]/s[i]:
[0.4817 0.6548 0.7512 0.8062 0.8609 0.8707 0.8956 0.9083 0.909  0.9163 0.921  0.9195 0.9137 0.9183 0.9054]

Per-block norms and effective ranks:
        norm                                                    erank                                                 
attn   attn1                       attn2                        attn1                       attn2                     
proj    to_k to_out   to_q   to_v   to_k to_out   to_q   to_v    to_k to_out   to_q   to_v   to_k to_out   to_q   to_v
block                                                                                                                 
0      0.605  2.487  0.975  0.695  0.524  0.677  0.788  0.745   3.199  1.033  1.509  1.205  5.472  1.489  1.877  2.517
1      0.629  1.384  0.939  1.600  0.570  0.622  0.560  1.099   3.880  1.137  1.956  1.209  5.257  4.527  2.051  1.810
2      0.588  0.514  0.688  0.556  0.673  0.469  0.794  0.738   4.190  6.343  3.216  4.184  4.183  4.822  1.789  2.583
3      0.677  0.603  0.821  0.582  0.656  0.637  0.619  0.770   4.376  5.255  2.671  4.678  3.396  4.691  2.205  2.554
4      0.584  0.636  0.656  0.666  0.586  0.662  0.585  0.900   8.286  4.992  5.536  3.554  4.490  2.562  3.016  2.168
5      0.600  0.585  0.664  0.599  0.510  0.634  0.555  1.167   7.201  6.468  5.254  4.386  5.601  3.381  3.164  1.542
6      0.524  0.622  0.524  0.576  0.643  0.585  0.626  0.753  10.240  5.294  8.214  4.212  3.476  2.937  2.546  2.212
7      0.571  0.648  0.595  0.557  0.443  0.645  0.614  0.972   8.515  4.953  5.636  5.001  6.762  2.759  2.629  1.774
8      0.569  0.703  0.593  0.599  0.744  0.731  0.688  1.291   8.792  4.553  7.008  3.545  2.658  3.102  2.424  1.607
9      0.531  0.737  0.582  0.604  0.640  0.679  0.620  0.910   9.855  3.808  7.223  3.567  3.569  4.043  2.779  3.107
10     0.585  0.818  0.582  0.636  0.891  0.905  0.770  1.579   9.147  2.548  7.581  4.114  2.226  3.206  1.986  1.426
11     0.570  0.792  0.593  0.616  0.982  0.759  0.772  1.714  10.571  4.660  8.080  4.260  2.334  3.390  1.840  1.520
12     0.663  0.760  0.745  0.621  0.719  0.819  0.777  1.046   8.634  4.342  5.477  3.917  3.396  3.451  1.993  2.736
13     0.656  0.682  0.683  0.645  0.963  0.852  0.641  1.688   9.857  6.111  5.220  5.362  3.073  3.572  3.801  1.695
14     0.689  0.804  0.760  0.734  1.143  1.377  1.034  2.570  10.610  4.627  5.734  4.050  2.300  3.593  1.970  1.439
15     0.880  0.704  0.826  0.723  1.027  1.846  0.825  1.798   7.737  5.314  7.137  5.627  2.767  1.595  2.167  1.962
16     0.756  0.782  0.779  0.635  1.136  0.854  1.057  1.422   9.803  5.221  7.389  8.085  2.276  3.407  1.439  1.970
17     0.729  0.747  0.747  0.628  0.754  0.633  0.796  0.923   7.551  5.199  6.858  4.167  3.634  6.316  2.983  2.584
18     0.602  0.740  0.580  0.699  0.691  0.980  0.754  1.300  10.107  3.386  9.629  2.638  3.601  2.153  2.902  1.403
19     0.627  0.744  0.666  0.655  0.531  0.670  0.579  0.741   9.466  2.011  6.152  3.612  3.893  4.236  2.154  1.525
20     0.642  0.644  0.634  0.611  1.157  2.918  0.855  1.764   6.568  3.193  6.756  4.346  1.501  1.118  2.180  1.249
21     0.749  0.654  0.733  0.578  0.840  1.577  1.005  1.716   6.790  4.198  3.812  2.897  2.899  2.498  2.225  1.383
22     0.744  0.759  0.731  0.698  0.737  0.872  0.743  1.339   7.939  3.218  6.208  2.824  5.416  1.802  3.542  1.866
23     0.686  0.705  0.718  0.674  0.669  0.831  0.607  0.739   7.030  3.607  5.842  3.362  2.919  2.744  4.138  2.458
24     1.306  0.836  0.907  0.696  0.713  1.247  0.804  0.823   1.993  2.419  1.820  4.730  2.170  2.181  3.035  2.787
25     0.767  1.034  0.854  0.728  1.075  0.894  1.040  1.123   8.666  2.161  3.935  2.146  1.297  1.833  1.259  1.681
26     0.711  1.143  0.851  1.036  0.778  2.329  0.717  3.395   7.584  1.349  3.955  1.508  4.431  1.450  4.020  1.056
27     1.217  1.236  1.322  0.876  1.099  1.659  0.859  1.841   3.397  1.225  1.518  1.891  1.473  1.770  1.150  2.151
28     1.467  1.670  1.661  1.097  1.152  1.740  0.961  3.112   2.067  1.093  2.126  1.363  3.782  1.959  3.509  1.197
29     1.993  1.666  2.332  1.215  1.098  1.318  1.545  1.907   1.292  1.227  1.105  1.371  1.526  1.640  1.079  1.326

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
import re
from scipy.linalg import svd
from itertools import combinations

D = {}
for key in sorted(W):
    if not key.endswith(".lora_A.weight"):
        continue
    m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)", key)
    block, attn, proj = m.groups()
    A = np.asarray(W[key], dtype=np.float64)
    B = np.asarray(W[key.replace(".lora_A.weight", ".lora_B.weight")], dtype=np.float64)
    Qb, Rb = np.linalg.qr(B, mode="reduced")
    Qa, Ra = np.linalg.qr(A.T, mode="reduced")
    u, s, vh = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
    D[int(block), attn, proj] = (Qb @ u, s, vh @ Qa.T)

print("Stacked updates: input-side energy spectrum.")
for attn in ["attn1", "attn2"]:
    for projs in [["to_q"], ["to_k"], ["to_v"], ["to_out"], ["to_k", "to_v"]]:
        for normalized in ([False, True] if attn == "attn2" else [True]):
            X = np.concatenate([
                (s / np.linalg.norm(s) if normalized else s)[:, None] * vt
                for (b, a, p), (u, s, vt) in D.items() if a == attn and p in projs
            ])
            s = svd(X, compute_uv=False, check_finite=False)
            p = s*s / np.sum(s*s)
            print(attn, "+".join(projs), "equal_module_weight" if normalized else "raw",
                  "top10=", np.round(p[:10], 5),
                  "effective_rank=", round(np.exp(-np.sum(p*np.log(p+1e-300))), 3))

print("\nCross-attention K/V right-vector alignment within each block:")
rows = []
for b in range(30):
    uk, sk, vk = D[b, "attn2", "to_k"]
    uv, sv, vv = D[b, "attn2", "to_v"]
    rows.append([b, abs(vk[0] @ vv[0]), abs(vk[1] @ vv[1]),
                 np.linalg.norm(vk[:2] @ vv[:2].T)**2/2,
                 sk[1]/sk[0], sv[1]/sv[0]])
print(pd.DataFrame(rows, columns=["block", "top1_cos", "second_cos", "top2_overlap", "k_s2/s1", "v_s2/s1"]).round(5).to_string(index=False))

print("\nBetween-block top right-vector absolute cosine distributions:")
for attn, proj in [("attn1", "to_k"), ("attn2", "to_k"), ("attn2", "to_v"), ("attn2", "to_q")]:
    v = np.stack([D[b, attn, proj][2][0] for b in range(30)])
    cos = np.abs(v @ v.T)[np.triu_indices(30, 1)]
    print(attn, proj, "quantiles", np.round(np.quantile(cos, [0, .1, .5, .9, 1]), 5))

# Save compact, gauge-invariant SVDs for follow-up runs.
import os
os.makedirs("/work/scratch", exist_ok=True)
np.savez("/work/scratch/adapter_svd.npz", **{
    f"{b}_{a}_{p}_{part}": arr
    for (b,a,p), triple in D.items()
    for part,arr in zip(["u","s","vt"], triple)
})
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Stacked updates: input-side energy spectrum.
attn1 to_q equal_module_weight top10= [0.0545 0.0437 0.0341 0.0304 0.0292 0.0252 0.0233 0.0225 0.0216 0.0208] effective_rank= 121.481
attn1 to_k equal_module_weight top10= [0.0485 0.0318 0.0296 0.0222 0.0216 0.0199 0.0195 0.0181 0.0175 0.0164] effective_rank= 172.194
attn1 to_v equal_module_weight top10= [0.0645 0.0417 0.0382 0.0311 0.028  0.0277 0.0265 0.025  0.0242 0.024 ] effective_rank= 88.545
attn1 to_out equal_module_weight top10= [0.0365 0.0354 0.0347 0.033  0.0323 0.0303 0.0293 0.0274 0.0267 0.0253] effective_rank= 91.93
attn1 to_k+to_v equal_module_weight top10= [0.0424 0.0238 0.0218 0.0185 0.0173 0.0158 0.0154 0.0143 0.0135 0.013 ] effective_rank= 228.429
attn2 to_q raw top10= [0.1231 0.0921 0.0565 0.0408 0.0386 0.0353 0.0322 0.0289 0.028  0.0265] effective_rank= 49.037
attn2 to_q equal_module_weight top10= [0.09   0.0451 0.0362 0.0348 0.0328 0.0303 0.0285 0.0276 0.0271 0.0269] effective_rank= 63.099
attn2 to_k raw top10= [0.2035 0.1457 0.0739 0.063  0.0286 0.0262 0.0192 0.0174 0.0165 0.016 ] effective_rank= 38.909
attn2 to_k equal_module_weight top10= [0.164  0.1253 0.0603 0.0557 0.0219 0.0198 0.0175 0.0163 0.0155 0.0152] effective_rank= 54.491
attn2 to_v raw top10= [0.5301 0.1568 0.058  0.0272 0.0211 0.0168 0.014  0.0127 0.0103 0.0092] effective_rank= 8.577
attn2 to_v equal_module_weight top10= [0.4327 0.129  0.0526 0.031  0.0284 0.0222 0.0158 0.013  0.0123 0.0116] effective_rank= 15.485
attn2 to_out raw top10= [0.1981 0.1179 0.0721 0.0593 0.0515 0.0359 0.034  0.0293 0.0237 0.0225] effective_rank= 33.624
attn2 to_out equal_module_weight top10= [0.0355 0.0335 0.0318 0.031  0.0299 0.0296 0.0288 0.0283 0.0279 0.0275] effective_rank= 78.306
attn2 to_k+to_v raw top10= [0.4396 0.148  0.0671 0.032  0.0193 0.0148 0.013  0.0106 0.0092 0.0083] effective_rank= 16.671
attn2 to_k+to_v equal_module_weight top10= [0.2781 0.1181 0.0638 0.0393 0.0213 0.0172 0.0111 0.0109 0.0096 0.0091] effective_rank= 44.984

Cross-attention K/V right-vector alignment within each block:
 block  top1_cos  second_cos  top2_overlap  k_s2/s1  v_s2/s1
     0   0.13781     0.05212       0.01187  0.61819  0.40527
     1   0.00726     0.02616       0.00549  0.77338  0.43751
     2   0.49271     0.04704       0.13404  0.85176  0.60957
     3   0.03786     0.02910       0.06652  0.48511  0.49231
     4   0.42126     0.07739       0.11459  0.79895  0.36758
     5   0.36814     0.04426       0.07857  0.56065  0.24082
     6   0.33813     0.06675       0.11829  0.56071  0.33994
     7   0.25352     0.07608       0.03711  0.60933  0.25951
     8   0.59574     0.31479       0.25922  0.48713  0.27236
     9   0.18908     0.09283       0.03246  0.67433  0.46469
    10   0.61411     0.00831       0.19717  0.28193  0.24223
    11   0.70503     0.37075       0.33137  0.43545  0.27486
    12   0.42891     0.16473       0.11392  0.53934  0.44383
    13   0.69811     0.54020       0.40439  0.68174  0.32163
    14   0.74004     0.21084       0.31133  0.35711  0.24411
    15   0.43393     0.41078       0.35274  0.69014  0.44621
    16   0.73268     0.26361       0.31510  0.39939  0.34043
    17   0.46474     0.06437       0.12368  0.53032  0.47078
    18   0.32389     0.00803       0.05793  0.75974  0.19348
    19   0.28040     0.00985       0.04156  0.33126  0.19943
    20   0.51823     0.03061       0.15649  0.17698  0.14281
    21   0.23995     0.20456       0.13365  0.51204  0.17562
    22   0.53580     0.06297       0.15021  0.72191  0.34347
    23   0.33027     0.18033       0.07343  0.41633  0.32389
    24   0.26282     0.02677       0.07502  0.28811  0.42906
    25   0.49581     0.09976       0.16007  0.13666  0.29467
    26   0.34207     0.09272       0.06455  0.80995  0.06499
    27   0.50892     0.27047       0.16631  0.25466  0.72114
    28   0.56963     0.27199       0.23601  0.62730  0.11131
    29   0.32417     0.01284       0.11496  0.23426  0.14801

Between-block top right-vector absolute cosine distributions:
attn1 to_k quantiles [0.0001 0.0056 0.0259 0.0719 0.322 ]
attn2 to_k quantiles [0.001  0.0313 0.1798 0.4389 0.6375]
attn2 to_v quantiles [0.0667 0.2273 0.4844 0.6894 0.8637]
attn2 to_q quantiles [0.0001 0.0071 0.0503 0.1513 0.2871]

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd

Z = np.load("/work/scratch/adapter_svd.npz")
rows = []
for name in Z.files:
    if not name.endswith("_s"):
        continue
    b, attn, proj, _ = name.split("_", 3) if False else (None, None, None, None)
    parts = name.split("_")
    block, attn = int(parts[0]), parts[1]
    proj = "_".join(parts[2:-1])
    s = Z[name]
    e = s*s / np.sum(s*s)
    rows.append({
        "block": block, "attn": attn, "proj": proj,
        "top1_energy": e[0], "top2_energy": e[:2].sum(),
        "s2_s1": s[1]/s[0], "s16_s15": s[-1]/s[-2],
        "erank": np.exp(-np.sum(e*np.log(e)))
    })
df = pd.DataFrame(rows)
print("All 240 projections:")
for threshold in [.5, .8, .9, .95, .99]:
    print(f"Top singular direction energy > {threshold}:",
          int((df.top1_energy > threshold).sum()))
print("Median s2/s1:", df.s2_s1.median())
print("Median effective rank:", df.erank.median())
print("\nBy group:")
print(df.groupby(["attn","proj"]).agg(
    median_s2_s1=("s2_s1", "median"),
    median_top1_energy=("top1_energy", "median"),
    mean_top2_energy=("top2_energy", "mean"),
    median_tail_ratio=("s16_s15", "median"),
    rank1_over_90pct=("top1_energy", lambda x: int((x > .9).sum()))
).round(6).to_string())

# Check whether leading cross-attention V input directions form two clear clusters.
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
V = np.stack([Z[f"{b}_attn2_to_v_vt"][0] for b in range(30)])
G = (V @ V.T)**2  # Sign-invariant rank-one projector inner products.
e, U = np.linalg.eigh(G)
X = U * np.sqrt(np.maximum(e, 0))
print("\nClustering 30 cross-attention V leading input-direction projectors:")
for k in [2, 3, 4]:
    labels = KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(X)
    print("k =", k, "silhouette =", round(silhouette_score(X, labels), 5),
          "cluster sizes =", np.bincount(labels).tolist())
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
All 240 projections:
Top singular direction energy > 0.5: 178
Top singular direction energy > 0.8: 71
Top singular direction energy > 0.9: 37
Top singular direction energy > 0.95: 18
Top singular direction energy > 0.99: 2
Median s2/s1: 0.4816876149338849
Median effective rank: 3.216784032262419

By group:
              median_s2_s1  median_top1_energy  mean_top2_energy  median_tail_ratio  rank1_over_90pct
attn  proj                                                                                           
attn1 to_k        0.646939            0.377613          0.601111           0.932796                 1
      to_out      0.547485            0.595859          0.810900           0.895037                 6
      to_q        0.561431            0.521524          0.721229           0.899332                 3
      to_v        0.575631            0.609977          0.821102           0.916828                 5
attn2 to_k        0.534829            0.637253          0.832444           0.896816                 4
      to_out      0.402661            0.720297          0.855291           0.907843                 3
      to_q        0.340199            0.790661          0.890978           0.872284                 4
      to_v        0.322758            0.856342          0.936485           0.912920                11

Clustering 30 cross-attention V leading input-direction projectors:
k = 2 silhouette = 0.13225 cluster sizes = [15, 15]
k = 3 silhouette = 0.11964 cluster sizes = [3, 14, 13]
k = 4 silhouette = 0.06711 cluster sizes = [5, 13, 9, 3]

```
````

## Astra, reply 4

Merge: no

Evidence: SVDs of all 240 updates show strong concentration: median leading-component energy is 66.29%, and median effective rank is 3.22. Cross-attention value updates are especially concentrated: median leading-component energy is 85.63%, with median σ₂/σ₁ = 0.323. These weakly favor a single adapter rather than two distinct contributions.

This is not decisive: rank-16 truncation removes potential rank evidence, and aligned merged adapters could exhibit similar spectra. Without reference adapters or training assumptions, the weights do not uniquely identify provenance.

Confidence: 60%

